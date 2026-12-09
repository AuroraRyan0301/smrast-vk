// smrast_pipelines.cpp — Pipeline layouts, RenderPass, Framebuffer, PipelineCache & Shader Lowering
#include "smrast_icd_internal.h"

VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* ci, const VkAllocationCallbacks*, VkPipelineLayout* out) {
    if (!d || !ci || !out) return VK_ERROR_INITIALIZATION_FAILED;
    *out = VK_NULL_HANDLE;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* pl = new (std::nothrow) SmPipelineLayout();
    if (!pl) return VK_ERROR_OUT_OF_HOST_MEMORY;
    pl->app_dsls.assign(ci->pSetLayouts, ci->pSetLayouts + ci->setLayoutCount);
    pl->app_dsl_dyn_counts.resize(pl->app_dsls.size(), 0u);
    pl->app_dsl_dyn_slots.resize(pl->app_dsls.size());
    pl->app_dsl_dyn_ubos.resize(pl->app_dsls.size());
    pl->app_dsl_immut_samps.resize(pl->app_dsls.size());
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        for (size_t s = 0; s < pl->app_dsls.size(); ++s) {
            auto cit = dev->dsl_dyn_counts.find(pl->app_dsls[s]);
            if (cit != dev->dsl_dyn_counts.end()) pl->app_dsl_dyn_counts[s] = cit->second;
            auto sit = dev->dsl_dyn_slots.find(pl->app_dsls[s]);
            if (sit != dev->dsl_dyn_slots.end()) pl->app_dsl_dyn_slots[s] = sit->second;
            auto uit = dev->dsl_dyn_ubos.find(pl->app_dsls[s]);
            if (uit != dev->dsl_dyn_ubos.end()) pl->app_dsl_dyn_ubos[s] = uit->second;
            auto iit = dev->dsl_immut_samps.find(pl->app_dsls[s]);
            if (iit != dev->dsl_immut_samps.end()) pl->app_dsl_immut_samps[s] = iit->second;
        }
    }
    pl->sm_set_index = ci->setLayoutCount;
    if (ci->pushConstantRangeCount > 0 && ci->pPushConstantRanges) {
        uint32_t min_off = UINT32_MAX, max_end = 0;
        for (uint32_t i = 0; i < ci->pushConstantRangeCount; ++i) {
            uint32_t o = ci->pPushConstantRanges[i].offset;
            uint32_t e = o + ci->pPushConstantRanges[i].size;
            if (o < min_off) min_off = o;
            if (e > max_end) max_end = e;
        }
        if (max_end > min_off) {
            pl->push_ranges.push_back({VK_SHADER_STAGE_COMPUTE_BIT, min_off, max_end - min_off});
        }
    }

    // 1. Real layout for native compute shaders
    VkPipelineLayoutCreateInfo rci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)pl->app_dsls.size(), pl->app_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    VkResult r = dev->fn.CreatePipelineLayout(dev->real_dev, &rci, nullptr, &pl->real_layout);
    if (r != VK_SUCCESS) { sm_release_pipeline_layout(dev, pl); return r; }

    // 2. Extended VS, GS & FS layouts appending SmRast internal descriptor set at set = sm_set_index!
    auto vs_dsls = pl->app_dsls; vs_dsls.push_back(dev->rast.vs_int_dsl);
    if (dev->rast.has_bindless && dev->rast.bindless_dsl && pl->sm_set_index < 15u)
        vs_dsls.push_back(dev->rast.bindless_dsl);
    VkPipelineLayoutCreateInfo vci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)vs_dsls.size(), vs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    r = dev->fn.CreatePipelineLayout(dev->real_dev, &vci, nullptr, &pl->sm_vs_layout);
    if (r != VK_SUCCESS) { sm_release_pipeline_layout(dev, pl); return r; }

    auto gs_dsls = pl->app_dsls; gs_dsls.push_back(dev->rast.gs_int_dsl);
    VkPipelineLayoutCreateInfo gci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)gs_dsls.size(), gs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    r = dev->fn.CreatePipelineLayout(dev->real_dev, &gci, nullptr, &pl->sm_gs_layout);
    if (r != VK_SUCCESS) { sm_release_pipeline_layout(dev, pl); return r; }

    auto fs_dsls = pl->app_dsls; fs_dsls.push_back(dev->rast.fs_int_dsl);
    if (dev->rast.has_bindless && dev->rast.bindless_dsl && pl->sm_set_index < 15u)
        fs_dsls.push_back(dev->rast.bindless_dsl);
    VkPipelineLayoutCreateInfo fci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)fs_dsls.size(), fs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    r = dev->fn.CreatePipelineLayout(dev->real_dev, &fci, nullptr, &pl->sm_fs_layout);
    if (r != VK_SUCCESS) { sm_release_pipeline_layout(dev, pl); return r; }

    *out = to_h<VkPipelineLayout>(pl);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_pipe_layout(*out, ci);
    return VK_SUCCESS;
}
void sm_release_pipeline_layout(SmDevice* dev, SmPipelineLayout* pl) {
    if (!pl) return;
    if (pl->ref_cnt.fetch_sub(1, std::memory_order_acq_rel) != 1u) return;
    if (pl->real_layout)  dev->fn.DestroyPipelineLayout(dev->real_dev, pl->real_layout, nullptr);
    if (pl->sm_vs_layout) dev->fn.DestroyPipelineLayout(dev->real_dev, pl->sm_vs_layout, nullptr);
    if (pl->sm_gs_layout) dev->fn.DestroyPipelineLayout(dev->real_dev, pl->sm_gs_layout, nullptr);
    if (pl->sm_fs_layout) dev->fn.DestroyPipelineLayout(dev->real_dev, pl->sm_fs_layout, nullptr);
    delete pl;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, const VkAllocationCallbacks*) {
    if (!l) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_PL, (uint64_t)(uintptr_t)l);
    sm_release_pipeline_layout(reinterpret_cast<SmDevice*>(d), from_h<SmPipelineLayout>(l));
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRenderPass(VkDevice, const VkRenderPassCreateInfo* ci, const VkAllocationCallbacks*, VkRenderPass* out) {
    auto* rp = new SmRenderPass();
    rp->attachments.assign(ci->pAttachments, ci->pAttachments + ci->attachmentCount);
    const VkRenderPassMultiviewCreateInfo* mv = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO) {
            mv = reinterpret_cast<const VkRenderPassMultiviewCreateInfo*>(n);
            break;
        }
    }
    rp->subpasses.resize(ci->subpassCount);
    for (uint32_t s = 0; s < ci->subpassCount; ++s) {
        const auto& sp = ci->pSubpasses[s];
        auto& dst = rp->subpasses[s];
        dst.color_attach_count = std::min(sp.colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < dst.color_attach_count; ++i) {
            if (sp.pColorAttachments && sp.pColorAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.color_attach_idxs[i] = (int)sp.pColorAttachments[i].attachment;
            if (sp.pResolveAttachments && sp.pResolveAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.resolve_attach_idxs[i] = (int)sp.pResolveAttachments[i].attachment;
        }
        if (sp.pDepthStencilAttachment && sp.pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED)
            dst.depth_attach_idx = (int)sp.pDepthStencilAttachment->attachment;
        for (uint32_t i = 0; i < sp.inputAttachmentCount && sp.pInputAttachments; ++i) {
            if (sp.pInputAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.input_attach_idxs.push_back((int)sp.pInputAttachments[i].attachment);
        }
        if (mv && s < mv->subpassCount && mv->pViewMasks) dst.view_mask = mv->pViewMasks[s];
    }
    if (!rp->subpasses.empty()) {
        rp->color_attach_count = rp->subpasses[0].color_attach_count;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) rp->color_attach_idxs[i] = rp->subpasses[0].color_attach_idxs[i];
        rp->depth_attach_idx = rp->subpasses[0].depth_attach_idx;
    }
    *out = to_h<VkRenderPass>(rp);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && ci) {
        std::vector<VkAttachmentDescription> atts(ci->attachmentCount);
        for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
            const auto& s = ci->pAttachments[i];
            atts[i] = {s.flags, s.format, s.samples, s.loadOp, s.storeOp, s.stencilLoadOp, s.stencilStoreOp, s.initialLayout, s.finalLayout};
        }
        std::vector<std::vector<VkAttachmentReference>> col_refs(ci->subpassCount), inp_refs(ci->subpassCount);
        std::vector<VkAttachmentReference> dep_refs(ci->subpassCount);
        std::vector<VkSubpassDescription> sps(ci->subpassCount);
        for (uint32_t s = 0; s < ci->subpassCount; ++s) {
            const auto& sp = ci->pSubpasses[s];
            sps[s].flags = sp.flags; sps[s].pipelineBindPoint = sp.pipelineBindPoint;
            col_refs[s].resize(sp.colorAttachmentCount);
            for (uint32_t c = 0; c < sp.colorAttachmentCount; ++c) col_refs[s][c] = {sp.pColorAttachments[c].attachment, sp.pColorAttachments[c].layout};
            sps[s].colorAttachmentCount = sp.colorAttachmentCount; sps[s].pColorAttachments = col_refs[s].data();
            inp_refs[s].resize(sp.inputAttachmentCount);
            for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k) inp_refs[s][k] = {sp.pInputAttachments[k].attachment, sp.pInputAttachments[k].layout};
            sps[s].inputAttachmentCount = sp.inputAttachmentCount; sps[s].pInputAttachments = inp_refs[s].data();
            if (sp.pDepthStencilAttachment) {
                dep_refs[s] = {sp.pDepthStencilAttachment->attachment, sp.pDepthStencilAttachment->layout};
                sps[s].pDepthStencilAttachment = &dep_refs[s];
            }
        }
        VkRenderPassCreateInfo rp1{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, ci->flags,
            (uint32_t)atts.size(), atts.data(), (uint32_t)sps.size(), sps.data(), 0, nullptr};
        sm_calllog_on_create_render_pass(*out, &rp1);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyRenderPass(VkDevice, VkRenderPass rp, const VkAllocationCallbacks*) {
    if (rp) {
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_RP, (uint64_t)(uintptr_t)rp);
        delete from_h<SmRenderPass>(rp);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateFramebuffer(VkDevice, const VkFramebufferCreateInfo* ci, const VkAllocationCallbacks*, VkFramebuffer* out) {
    auto* fb = new SmFramebuffer();
    fb->rp = from_h<SmRenderPass>(ci->renderPass);
    fb->width = ci->width;
    fb->height = ci->height;
    uint32_t fb_msaa = 1u;
    if (ci->pAttachments) {
        for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
            auto* iv = from_h<SmImageView>(ci->pAttachments[i]);
            fb->attachments.push_back(iv);
            if (iv && iv->image && iv->image->msaa_scale > fb_msaa) fb_msaa = iv->image->msaa_scale;
        }
    }
    fb->width  *= fb_msaa;
    fb->height *= fb_msaa;
    *out = to_h<VkFramebuffer>(fb);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_framebuffer(*out, ci);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyFramebuffer(VkDevice, VkFramebuffer fb, const VkAllocationCallbacks*) {
    if (fb) {
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_FB, (uint64_t)(uintptr_t)fb);
        delete from_h<SmFramebuffer>(fb);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreatePipelineCache(VkDevice d, const VkPipelineCacheCreateInfo* ci, const VkAllocationCallbacks* a, VkPipelineCache* p) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreatePipelineCache(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, p);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyPipelineCache(VkDevice d, VkPipelineCache p, const VkAllocationCallbacks* a) {
    reinterpret_cast<SmDevice*>(d)->fn.DestroyPipelineCache(reinterpret_cast<SmDevice*>(d)->real_dev, p, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetPipelineCacheData(VkDevice d, VkPipelineCache p, size_t* s, void* data) {
    return reinterpret_cast<SmDevice*>(d)->fn.GetPipelineCacheData(reinterpret_cast<SmDevice*>(d)->real_dev, p, s, data);
}

static void sm_spirv_extract_local_size(const uint32_t* words, size_t nwords,
                                        const VkSpecializationInfo* spec, uint32_t out_ls[3]) {
    out_ls[0] = out_ls[1] = out_ls[2] = 1u;
    if (!words || nwords < 5u || words[0] != 0x07230203u) return;
    std::unordered_map<uint32_t, uint32_t> spec_id_map, const_u32;
    uint32_t wg_size_id = 0u, ls_ids[3] = {0u, 0u, 0u};
    bool has_ls_ids = false;
    for (size_t i = 5u; i < nwords; ) {
        uint32_t w = words[i], op = w & 0xFFFFu, wc = w >> 16u;
        if (wc == 0u || i + wc > nwords) break;
        if (op == 16u && wc >= 6u && words[i + 2] == 17u) { // OpExecutionMode LocalSize
            out_ls[0] = std::max(1u, words[i + 3]);
            out_ls[1] = std::max(1u, words[i + 4]);
            out_ls[2] = std::max(1u, words[i + 5]);
        } else if (op == 16u && wc >= 6u && words[i + 2] == 38u) { // OpExecutionMode LocalSizeId
            ls_ids[0] = words[i + 3]; ls_ids[1] = words[i + 4]; ls_ids[2] = words[i + 5];
            has_ls_ids = true;
        } else if (op == 71u && wc >= 4u && words[i + 2] == 1u) { // OpDecorate SpecId
            spec_id_map[words[i + 1]] = words[i + 3];
        } else if (op == 71u && wc >= 4u && words[i + 2] == 11u && words[i + 3] == 25u) { // BuiltIn WorkgroupSize
            wg_size_id = words[i + 1];
        } else if ((op == 43u || op == 50u) && wc >= 4u) { // OpConstant / OpSpecConstant
            uint32_t id = words[i + 2], val = words[i + 3];
            if (op == 50u && spec && spec->pMapEntries && spec->pData) {
                auto sit = spec_id_map.find(id);
                if (sit != spec_id_map.end()) {
                    for (uint32_t e = 0; e < spec->mapEntryCount; ++e) {
                        if (spec->pMapEntries[e].constantID == sit->second &&
                            spec->pMapEntries[e].size >= 4u &&
                            spec->pMapEntries[e].offset + 4u <= spec->dataSize) {
                            memcpy(&val, reinterpret_cast<const uint8_t*>(spec->pData) + spec->pMapEntries[e].offset, 4u);
                            break;
                        }
                    }
                }
            }
            const_u32[id] = val;
        } else if ((op == 44u || op == 51u) && wc >= 6u && words[i + 2] == wg_size_id && wg_size_id != 0u) {
            ls_ids[0] = words[i + 3]; ls_ids[1] = words[i + 4]; ls_ids[2] = words[i + 5];
            has_ls_ids = true;
        } else if (op == 54u) {
            break;
        }
        i += wc;
    }
    if (has_ls_ids) {
        for (int k = 0; k < 3; ++k) {
            auto it = const_u32.find(ls_ids[k]);
            if (it != const_u32.end() && it->second > 0u) out_ls[k] = it->second;
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateComputePipelines(
        VkDevice d, VkPipelineCache cache, uint32_t count, const VkComputePipelineCreateInfo* cis,
        const VkAllocationCallbacks*, VkPipeline* outs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    for (uint32_t i = 0; i < count; ++i) outs[i] = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < count; ++i) {
        VkComputePipelineCreateInfo m = cis[i];
        VkShaderModule tmp_sm = VK_NULL_HANDLE;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        bool has_req_sg = false;
        bool spv_sanitized = false;
        uint8_t comp_bda_mode = 0u;
        bool comp_wr_img = true;
        uint32_t comp_ls[3] = {1u, 1u, 1u};
        if (cis[i].stage.module != VK_NULL_HANDLE) {
            auto* smm = from_h<SmShaderModule>(cis[i].stage.module);
            comp_bda_mode = smm->bda_write_mode;
            comp_wr_img = smm->writes_storage_img;
            if (comp_bda_mode != 0u) dev->any_app_cs_uses_bda.store(true, std::memory_order_relaxed);
            if (!smm->spirv.empty()) {
                sm_spirv_extract_local_size(smm->spirv.data(), smm->spirv.size(), cis[i].stage.pSpecializationInfo, comp_ls);
                std::vector<uint32_t> patched = smm->spirv;
                bool p_mod = sm_promote_ubo_array_to_ssbo(patched);
                if (sm_lower_wave_a4_spirv(patched, dev->a4_lower_mask)) { p_mod = true; spv_sanitized = true; }
                if (sm_lower_ray_query_spirv(patched, 0u)) { p_mod = true; spv_sanitized = true; }
                if (sm_lower_msaa_image_to_1x(patched)) { p_mod = true; }
                if (sm_sanitize_divergent_workgroup_barrier(patched)) { p_mod = true; spv_sanitized = true; }
                if (p_mod) {
                    VkShaderModuleCreateInfo pci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                                 patched.size() * 4, patched.data()};
                    if (dev->fn.CreateShaderModule(dev->real_dev, &pci, nullptr, &tmp_sm) == VK_SUCCESS) {
                        m.stage.module = tmp_sm;
                    } else {
                        m.stage.module = smm->real_mod;
                    }
                } else {
                    m.stage.module = smm->real_mod;
                }
            } else {
                m.stage.module = smm->real_mod;
            }
        } else {
            // VK_KHR_maintenance5 inline VkShaderModuleCreateInfo in stage.pNext (preserve required subgroup size!)
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(cis[i].stage.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                    const auto* sci = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
                    comp_bda_mode = std::max(comp_bda_mode, sm_spirv_bda_write_mode(sci->pCode, sci->codeSize));
                    comp_wr_img = sm_spirv_writes_storage_image(sci->pCode, sci->codeSize);
                    if (sci->pCode && sci->codeSize >= 20 && (sci->codeSize % 4) == 0) {
                        sm_spirv_extract_local_size(sci->pCode, sci->codeSize / 4, cis[i].stage.pSpecializationInfo, comp_ls);
                        std::vector<uint32_t> patched(sci->pCode, sci->pCode + (sci->codeSize / 4));
                        bool p_mod = sm_promote_ubo_array_to_ssbo(patched);
                        if (sm_lower_wave_a4_spirv(patched, dev->a4_lower_mask)) { p_mod = true; spv_sanitized = true; }
                        if (sm_lower_ray_query_spirv(patched, 0u)) { p_mod = true; spv_sanitized = true; }
                        if (sm_lower_msaa_image_to_1x(patched)) { p_mod = true; }
                        if (sm_sanitize_divergent_workgroup_barrier(patched)) { p_mod = true; spv_sanitized = true; }
                        if (p_mod) {
                            VkShaderModuleCreateInfo pci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, sci->flags,
                                                         patched.size() * 4, patched.data()};
                            dev->fn.CreateShaderModule(dev->real_dev, &pci, nullptr, &tmp_sm);
                        } else {
                            dev->fn.CreateShaderModule(dev->real_dev, sci, nullptr, &tmp_sm);
                        }
                    } else {
                        dev->fn.CreateShaderModule(dev->real_dev, sci, nullptr, &tmp_sm);
                    }
                    m.stage.module = tmp_sm;
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
                    req_sg = *reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(n);
                    req_sg.pNext = nullptr;
                    has_req_sg = true;
                }
            }
            m.stage.pNext = has_req_sg ? (const void*)&req_sg : nullptr;
        }
        if (m.stage.module == VK_NULL_HANDLE) {
            if (tmp_sm) dev->fn.DestroyShaderModule(dev->real_dev, tmp_sm, nullptr);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        m.layout = from_h<SmPipelineLayout>(cis[i].layout)->real_layout;
        if (m.basePipelineHandle != VK_NULL_HANDLE) {
            m.basePipelineHandle = from_h<SmPipeline>(m.basePipelineHandle)->real_compute_pipe;
        }
        VkPipeline rp = VK_NULL_HANDLE;
        VkPipelineCache use_cache = (spv_sanitized || cache == VK_NULL_HANDLE) ? dev->internal_pipe_cache : cache;
        VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, use_cache, 1, &m, nullptr, &rp);
        if (r == VK_SUCCESS && use_cache == dev->internal_pipe_cache) sm_note_pcache_dirty(dev);
        if (tmp_sm) dev->fn.DestroyShaderModule(dev->real_dev, tmp_sm, nullptr);
        if (r != VK_SUCCESS) return r;
        auto* sp = new (std::nothrow) SmPipeline();
        if (!sp) {
            dev->fn.DestroyPipeline(dev->real_dev, rp, nullptr);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        sp->is_compute = true;
        sp->comp_local_size[0] = comp_ls[0];
        sp->comp_local_size[1] = comp_ls[1];
        sp->comp_local_size[2] = comp_ls[2];
        sp->bda_write_mode = comp_bda_mode;
        sp->writes_storage_img = comp_wr_img;
        sp->seq_id = g_sm_comp_pipe_seq.fetch_add(1, std::memory_order_relaxed);
        sp->real_compute_pipe = rp;
        sp->layout = from_h<SmPipelineLayout>(cis[i].layout);
        if (sp->layout) sp->layout->ref_cnt.fetch_add(1, std::memory_order_relaxed);
        outs[i] = to_h<VkPipeline>(sp);
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_comp_pipe(outs[i], &cis[i]);
    }
    return VK_SUCCESS;
}

std::atomic<bool> g_sm_process_exiting{false};
static std::once_flag g_sm_atexit_once;

static constexpr size_t SM_NV_PCACHE_MAX_BYTES = 512u * 1024u * 1024u;

static std::string sm_get_nv_pcache_path() {
    if (!sm_config().shader_cache_dir.empty()) return sm_config().shader_cache_dir + "/smrast_v13l_nv_pcache.bin";
    return "/tmp/smrast_v13l_nv_pcache.bin";
}

void sm_load_internal_pipe_cache(SmDevice* dev) {
    if (!dev || !dev->fn.CreatePipelineCache) return;
    const std::string pcache_path = sm_get_nv_pcache_path();
    std::vector<uint8_t> init_data;
    if (FILE* f = fopen(pcache_path.c_str(), "rb")) {
        if (fseek(f, 0, SEEK_END) == 0) {
            long sz = ftell(f);
            if (sz > 0 && (size_t)sz <= SM_NV_PCACHE_MAX_BYTES && fseek(f, 0, SEEK_SET) == 0) {
                init_data.resize((size_t)sz);
                if (fread(init_data.data(), 1, (size_t)sz, f) != (size_t)sz)
                    init_data.clear();
            } else if (sz > 0 && (size_t)sz > SM_NV_PCACHE_MAX_BYTES) {
                // Rotate oversized stale cache instead of permanently failing to save new pipelines.
                fclose(f);
                remove(pcache_path.c_str());
                f = nullptr;
            }
        }
        if (f) fclose(f);
    }
    VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
                                  init_data.size(), init_data.empty() ? nullptr : init_data.data()};
    if (dev->fn.CreatePipelineCache(dev->real_dev, &pci, nullptr, &dev->internal_pipe_cache) != VK_SUCCESS) {
        pci.initialDataSize = 0;
        pci.pInitialData = nullptr;
        dev->fn.CreatePipelineCache(dev->real_dev, &pci, nullptr, &dev->internal_pipe_cache);
    }
}

void sm_save_internal_pipe_cache(SmDevice* dev) {
    if (!dev || !dev->internal_pipe_cache || !dev->fn.GetPipelineCacheData) return;
    if (dev->pcache_dirty_cnt.load(std::memory_order_relaxed) == dev->pcache_saved_cnt.load(std::memory_order_relaxed))
        return;
    std::lock_guard<std::mutex> slk(dev->pcache_save_mtx);
    uint32_t cur_dirty = dev->pcache_dirty_cnt.load(std::memory_order_relaxed);
    if (cur_dirty == dev->pcache_saved_cnt.load(std::memory_order_relaxed)) return;
    size_t sz = 0;
    if (dev->fn.GetPipelineCacheData(dev->real_dev, dev->internal_pipe_cache, &sz, nullptr) != VK_SUCCESS || sz == 0 || sz > SM_NV_PCACHE_MAX_BYTES)
        return;
    std::vector<uint8_t> blob(sz);
    if (dev->fn.GetPipelineCacheData(dev->real_dev, dev->internal_pipe_cache, &sz, blob.data()) != VK_SUCCESS || sz == 0)
        return;
    const std::string pcache_path = sm_get_nv_pcache_path();
    const std::string tmp_path = pcache_path + ".tmp." + std::to_string((int)getpid());
    if (FILE* f = fopen(tmp_path.c_str(), "wb")) {
        bool ok = (fwrite(blob.data(), 1, sz, f) == sz);
        fclose(f);
        if (ok && rename(tmp_path.c_str(), pcache_path.c_str()) == 0) {
            dev->pcache_saved_cnt.store(cur_dirty, std::memory_order_relaxed);
        } else {
            remove(tmp_path.c_str());
        }
    }
}

void sm_note_pcache_dirty(SmDevice* dev) {
    if (dev) dev->pcache_dirty_cnt.fetch_add(1u, std::memory_order_relaxed);
}

static void sm_release_pipeline(SmDevice* dev, SmPipeline* sp);


uint32_t sm_m4_var_mask(bool eff_stest, bool has_stn_buf, bool eff_dwrite, bool eff_dtest, bool eff_db, bool has_dep, uint32_t extra_cfg) {
    static const bool kNoM4Spec = (sm_config().no_m4_spec);
    if (kNoM4Spec) return 31u;
    uint32_t msaa_m = 0u;
    if (extra_cfg & 0x01000000u) {
        if (extra_cfg & 0x04000000u)
            msaa_m = ((extra_cfg & 0x12000000u) == 0x10000000u) ? 2u : 3u;
        else
            msaa_m = 1u;
    }
    uint32_t m = (msaa_m << 3u);
    if (!has_dep) return m;
    return m | ((eff_stest && has_stn_buf) ? 1u : 0u) | (eff_dwrite ? 2u : 0u) | ((eff_dtest || eff_db) ? 4u : 0u);
}

static void sm_enqueue_async_compile(SmDevice* dev, SmPipeline* sp, uint8_t kind) {
    if (!dev || !sp || kind >= 8u) return;
    if (sp->destroyed.load(std::memory_order_acquire) || g_sm_process_exiting.load(std::memory_order_acquire)) return;
    if (dev->async_workers.empty()) return;
    uint8_t bit = (uint8_t)(1u << kind);
    if ((sp->async_enq_mask.fetch_or(bit, std::memory_order_acq_rel) & bit) != 0u) return;
    std::lock_guard<std::mutex> lk(dev->async_mtx);
    if (dev->async_stop || sp->destroyed.load(std::memory_order_acquire)) return;
    sp->ref_cnt.fetch_add(1u, std::memory_order_relaxed);
    dev->async_q.push_back({sp, kind});
    dev->async_cv.notify_one();
}

std::mutex g_sm_live_devs_mtx;
std::vector<SmDevice*> g_sm_live_devs;

static void sm_stop_all_async_compilers_at_exit() {
    g_sm_process_exiting.store(true, std::memory_order_release);
    std::vector<SmDevice*> devs;
    {
        std::lock_guard<std::mutex> lk(g_sm_live_devs_mtx);
        devs.swap(g_sm_live_devs);
    }
    for (SmDevice* dev : devs) {
        if (!dev) continue;
        {
            std::lock_guard<std::mutex> lk(dev->async_mtx);
            dev->async_stop = true;
        }
        dev->async_cv.notify_all();
        for (auto& th : dev->async_workers) {
            if (th.joinable()) th.join();
        }
        dev->async_workers.clear();
    }
}

__attribute__((destructor))
static void sm_icd_dso_destructor() {
    sm_stop_all_async_compilers_at_exit();
}

void sm_start_async_compiler(SmDevice* dev) {
    if (!dev) return;
    static const bool kNoAsync = (sm_config().no_async_compile);
    if (kNoAsync) return;
    std::call_once(g_sm_atexit_once, []() {
        std::atexit(sm_stop_all_async_compilers_at_exit);
    });
    {
        std::lock_guard<std::mutex> lk(g_sm_live_devs_mtx);
        if (std::find(g_sm_live_devs.begin(), g_sm_live_devs.end(), dev) == g_sm_live_devs.end())
            g_sm_live_devs.push_back(dev);
    }
    const uint32_t n_workers = 4u;
    dev->async_stop = false;
    dev->async_workers.reserve(n_workers);
    for (uint32_t i = 0; i < n_workers; ++i) {
        dev->async_workers.emplace_back([dev]() {
            for (;;) {
                SmDevice::SmAsyncCompileJob job{};
                {
                    std::unique_lock<std::mutex> lk(dev->async_mtx);
                    dev->async_cv.wait(lk, [dev]() { return dev->async_stop || !dev->async_q.empty(); });
                    if (dev->async_stop) return;
                    job = dev->async_q.front();
                    dev->async_q.pop_front();
                }
                SmPipeline* sp = job.sp;
                if (sp && !sp->destroyed.load(std::memory_order_acquire) && !g_sm_process_exiting.load(std::memory_order_acquire)) {
                    if (job.kind == 0u) {
                        sm_ensure_gfx_pipe_compiled(dev, sp);
                        if (!sp->destroyed.load(std::memory_order_acquire) && !g_sm_process_exiting.load(std::memory_order_acquire) &&
                            sp->fs_comp_pipe != VK_NULL_HANDLE && sp->fs_comp_mod != VK_NULL_HANDLE) {
                            sm_get_fs_mode_pipe(dev, sp, 1u, false);
                            if ((sp->fs_fused_blend_ok || sp->fs_fused_depth_ok) && !sp->destroyed.load(std::memory_order_acquire)) {
                                sm_get_fs_m4_pipe(dev, sp, 4u, false);
                            }
                            if (sp->fs_mode5_atest_ok && !sp->destroyed.load(std::memory_order_acquire)) {
                                sm_get_fs_mode_pipe(dev, sp, 5u, false);
                            }
                        }
                    } else if (job.kind >= 1u && job.kind <= 4u) {
                        sm_get_fs_mode_pipe(dev, sp, job.kind, false);
                    } else if (job.kind == 5u) {
                        sm_get_vs_quad_fuse_pipe(dev, sp, false);
                    } else if (job.kind == 6u) {
                        sm_get_vsfs_quad_pipe(dev, sp, false);
                    } else if (job.kind == 7u) {
                        sm_get_fs_mode_pipe(dev, sp, 5u, false);
                    }
                    uint32_t d = dev->pcache_dirty_cnt.load(std::memory_order_relaxed);
                    uint32_t s = dev->pcache_saved_cnt.load(std::memory_order_relaxed);
                    bool q_empty = false;
                    {
                        std::lock_guard<std::mutex> qlk(dev->async_mtx);
                        q_empty = dev->async_q.empty();
                    }
                    if ((d >= s + 16u || (q_empty && d > s)) && !g_sm_process_exiting.load(std::memory_order_acquire)) {
                        sm_save_internal_pipe_cache(dev);
                    }
                }
                if (sp) sm_release_pipeline(dev, sp);
            }
        });
    }
}

void sm_stop_async_compiler(SmDevice* dev) {
    if (!dev) return;
    {
        std::lock_guard<std::mutex> lk(g_sm_live_devs_mtx);
        g_sm_live_devs.erase(std::remove(g_sm_live_devs.begin(), g_sm_live_devs.end(), dev), g_sm_live_devs.end());
    }
    {
        std::lock_guard<std::mutex> lk(dev->async_mtx);
        dev->async_stop = true;
    }
    dev->async_cv.notify_all();
    for (auto& th : dev->async_workers) {
        if (th.joinable()) th.join();
    }
    dev->async_workers.clear();
    std::deque<SmDevice::SmAsyncCompileJob> rem;
    {
        std::lock_guard<std::mutex> lk(dev->async_mtx);
        rem.swap(dev->async_q);
    }
    for (auto& job : rem) {
        if (job.sp) sm_release_pipeline(dev, job.sp);
    }
}

// v1.5 Specialization-Constant FS Mode Helper (0=Non-Persistent Tile/VisBuf, 1=Persistent WS, 2=Dedicated Fused-Quad)
static void sm_dump_pipe_stats(SmDevice* dev, VkPipeline pipe, const char* tag, uint32_t seq_id, uint32_t mode) {
    static const bool kPipeStatsEn = (sm_config().pipe_stats);
    if (!kPipeStatsEn || !dev || !pipe) return;
    static PFN_vkGetPipelineExecutablePropertiesKHR pfnProps = nullptr;
    static PFN_vkGetPipelineExecutableStatisticsKHR pfnStats = nullptr;
    static std::atomic<bool> inited{false};
    if (!inited.load(std::memory_order_acquire)) {
        pfnProps = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
            dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetPipelineExecutablePropertiesKHR"));
        pfnStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
            dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetPipelineExecutableStatisticsKHR"));
        inited.store(true, std::memory_order_release);
    }
    if (!pfnProps || !pfnStats) return;
    VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
    uint32_t ecnt = 0;
    if (pfnProps(dev->real_dev, &pinfo, &ecnt, nullptr) != VK_SUCCESS || ecnt == 0) return;
    std::vector<VkPipelineExecutablePropertiesKHR> eprops(ecnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (pfnProps(dev->real_dev, &pinfo, &ecnt, eprops.data()) != VK_SUCCESS) return;
    for (uint32_t e = 0; e < ecnt; ++e) {
        VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, e};
        uint32_t scnt = 0;
        if (pfnStats(dev->real_dev, &einfo, &scnt, nullptr) != VK_SUCCESS || scnt == 0) continue;
        std::vector<VkPipelineExecutableStatisticKHR> stats(scnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (pfnStats(dev->real_dev, &einfo, &scnt, stats.data()) != VK_SUCCESS) continue;
        char buf[1024];
        int pos = snprintf(buf, sizeof(buf), "[SmPipeStats] %s #%u m=%u sg=%u |", tag, seq_id, mode, eprops[e].subgroupSize);
        uint64_t regs = 0;
        for (const auto& s : stats) {
            if (pos >= (int)sizeof(buf) - 64) break;
            if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
                uint64_t v = s.value.u64;
                if (strcmp(s.name, "Register Count") == 0) regs = v;
                if (strcmp(s.name, "Local Memory Size") == 0) v &= 0xFFFFFFFFull;
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%llu", s.name, (unsigned long long)v);
            } else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%lld", s.name, (long long)s.value.i64);
            } else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) {
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%.2f", s.name, s.value.f64);
            } else {
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%u", s.name, s.value.b32);
            }
        }
        if (regs > 0 && pos < (int)sizeof(buf) - 48) {
            // Hopper sm_90 (65536 regs / 4 partitions, 256-thread CTA = 8 warps/CTA, max 64 warps/SM)
            uint64_t r_al = ((regs + 7u) / 8u) * 8u;
            uint64_t w_max = (65536u / (r_al * 32u));
            uint64_t ctas = std::min<uint64_t>(8u, w_max / 8u);
            pos += snprintf(buf + pos, sizeof(buf) - pos, " MaxOcc=%.0f%%(%lluW)", (double)(ctas * 8u) * 100.0 / 64.0, (unsigned long long)(ctas * 8u));
        }
        fprintf(stderr, "%s\n", buf);
    }
}

static std::mutex g_pipe_stats_create_mtx;

static VkResult sm_create_fs_mode_pipe(SmDevice* dev, VkShaderModule mod, VkPipelineLayout layout,
                                       const VkSpecializationInfo* user_spec, uint32_t mode, VkPipeline* out_pipe,
                                       uint32_t seq_id = 0u) {
    static const bool kPipeStatsEn = (sm_config().pipe_stats);
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    if (user_spec && user_spec->mapEntryCount > 0 && user_spec->pMapEntries)
        entries.assign(user_spec->pMapEntries, user_spec->pMapEntries + user_spec->mapEntryCount);
    if (user_spec && user_spec->dataSize > 0 && user_spec->pData) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(user_spec->pData);
        data.assign(p, p + user_spec->dataSize);
    }
    while (data.size() & 3u) data.push_back(0u);
    uint32_t off = (uint32_t)data.size();
    data.resize(off + sizeof(uint32_t));
    memcpy(data.data() + off, &mode, sizeof(uint32_t));
    entries.push_back({SM_FS_MODE_SPEC_ID, off, sizeof(uint32_t)});
    VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), data.size(), data.data()};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr,
        kPipeStatsEn ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", &si},
        layout, VK_NULL_HANDLE, -1};
    VkResult r;
    if (kPipeStatsEn) {
        std::lock_guard<std::mutex> pslk(g_pipe_stats_create_mtx);
        r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, out_pipe);
    } else {
        r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, out_pipe);
    }
    if (r == VK_SUCCESS) {
        sm_note_pcache_dirty(dev);
        if (kPipeStatsEn) sm_dump_pipe_stats(dev, *out_pipe, "FS", seq_id, mode);
    }
    return r;
}

static VkResult sm_create_m4_var_pipe(SmDevice* dev, VkShaderModule mod, VkPipelineLayout layout,
                                      const VkSpecializationInfo* user_spec, uint32_t var_mask, VkPipeline* out_pipe,
                                      uint32_t seq_id = 0u) {
    static const bool kPipeStatsEn = (sm_config().pipe_stats);
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    if (user_spec && user_spec->mapEntryCount > 0 && user_spec->pMapEntries)
        entries.assign(user_spec->pMapEntries, user_spec->pMapEntries + user_spec->mapEntryCount);
    if (user_spec && user_spec->dataSize > 0 && user_spec->pData) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(user_spec->pData);
        data.assign(p, p + user_spec->dataSize);
    }
    while (data.size() & 3u) data.push_back(0u);
    const uint32_t off = (uint32_t)data.size();
    const uint32_t msaa_m_v = (var_mask >> 3u) & 3u;
    const uint32_t vals[5] = {
        (var_mask & 1u) ? VK_TRUE : VK_FALSE,
        (var_mask & 2u) ? VK_TRUE : VK_FALSE,
        (var_mask & 4u) ? VK_TRUE : VK_FALSE,
        msaa_m_v,
        (msaa_m_v == 2u) ? 64u : 256u,
    };
    data.resize(off + sizeof(vals));
    memcpy(data.data() + off, vals, sizeof(vals));
    entries.push_back({SM_M4_STENCIL_SPEC_ID, off + 0u, sizeof(VkBool32)});
    entries.push_back({SM_M4_DWRITE_SPEC_ID,  off + 4u, sizeof(VkBool32)});
    entries.push_back({SM_M4_DTEST_SPEC_ID,   off + 8u, sizeof(VkBool32)});
    entries.push_back({SM_M4_MSAA_SPEC_ID,    off + 12u, sizeof(uint32_t)});
    entries.push_back({SM_M4_WG_SIZE_SPEC_ID, off + 16u, sizeof(uint32_t)});
    VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), data.size(), data.data()};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr,
        kPipeStatsEn ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", &si},
        layout, VK_NULL_HANDLE, -1};
    VkResult r;
    if (kPipeStatsEn) {
        std::lock_guard<std::mutex> pslk(g_pipe_stats_create_mtx);
        r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, out_pipe);
    } else {
        r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, out_pipe);
    }
    if (r == VK_SUCCESS) {
        sm_note_pcache_dirty(dev);
        if (kPipeStatsEn) sm_dump_pipe_stats(dev, *out_pipe, "FS_M4", seq_id, var_mask);
    }
    return r;
}

VkPipeline sm_get_fs_m4_pipe(SmDevice* dev, SmPipeline* sp, uint32_t var_mask, bool allow_async_fallback) {
    if (!sp) return VK_NULL_HANDLE;
    if (sp->fs_comp_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    if (!(sp->fs_fused_blend_ok || sp->fs_fused_depth_ok))
        return sm_get_fs_mode_pipe(dev, sp, 4u, allow_async_fallback);
    static const bool kNoM4Spec = (sm_config().no_m4_spec);
    const uint32_t vm = kNoM4Spec ? 31u : (var_mask & 31u);
    VkPipeline p = __atomic_load_n(&sp->fs_m4_vars[vm], __ATOMIC_ACQUIRE);
    if (p != VK_NULL_HANDLE) return p;

    auto build_m4_mod = [&]() -> VkShaderModule {
        if (sp->fs_orig_spv.empty() || !sp->layout) return VK_NULL_HANDLE;
        SmDynUboDesc pinned_du{sp->fs_dyn_ubo_set, sp->fs_dyn_ubo_binding, sp->fs_batched_dyn_ubo_ok ? sp->fs_dyn_ubo_slot : 0xFFFFFFFFu};
        std::vector<uint32_t> md_spv;
        std::string md_err;
        if (!sm_lower_fragment_spirv_mode4(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
                                           sp->layout->sm_set_index, sp->fs_hints_copy,
                                           md_spv, md_err, &sp->pipe_dyn_ubos_copy,
                                           sp->fs_bindless_ok,
                                           sp->fs_bindless_ok ? &sp->fs_bindless_slots : nullptr,
                                           sp->fs_batched_push_ok,
                                           sp->fs_batched_dyn_ubo_ok ? &pinned_du : nullptr)) {
            static const bool kPerfDiagMD = (sm_config().perf_diag);
            if (g_sm_diag_en || kPerfDiagMD) fprintf(stderr, "[SmRast] Mode4-only lower failed pipe #%u: %s\n", sp->seq_id, md_err.c_str());
            return VK_NULL_HANDLE;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      md_spv.size() * 4u, md_spv.data()};
        VkShaderModule md_mod = VK_NULL_HANDLE;
        if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &md_mod) != VK_SUCCESS)
            return VK_NULL_HANDLE;
        return md_mod;
    };

    if (sp->fs_pipe_cached && sp->fs_comp_pipe != VK_NULL_HANDLE) {
        VkPipelineLayout clay = VK_NULL_HANDLE;
        SmDevice::SmFsCachedPipe* cp_ptr = nullptr;
        {
            std::lock_guard<std::mutex> dlk(dev->mtx);
            auto it = dev->fs_cached_by_pipe.find(sp->fs_comp_pipe);
            if (it != dev->fs_cached_by_pipe.end() && it->second) {
                cp_ptr = it->second;
                if (cp_ptr->m4_vars[vm] != VK_NULL_HANDLE) {
                    __atomic_store_n(&sp->fs_m4_vars[vm], cp_ptr->m4_vars[vm], __ATOMIC_RELEASE);
                    return cp_ptr->m4_vars[vm];
                }
                clay = cp_ptr->layout;
            }
        }
        if (allow_async_fallback && !dev->async_workers.empty()) {
            sm_enqueue_async_compile(dev, sp, 4u);
            return VK_NULL_HANDLE;
        }
        if (cp_ptr && clay != VK_NULL_HANDLE) {
            std::lock_guard<std::mutex> clk(cp_ptr->compile_mtx);
            VkShaderModule c_m4_mod = VK_NULL_HANDLE;
            {
                std::lock_guard<std::mutex> dlk(dev->mtx);
                if (cp_ptr->m4_vars[vm] != VK_NULL_HANDLE) {
                    __atomic_store_n(&sp->fs_m4_vars[vm], cp_ptr->m4_vars[vm], __ATOMIC_RELEASE);
                    return cp_ptr->m4_vars[vm];
                }
                c_m4_mod = cp_ptr->m4_mod;
            }
            if (c_m4_mod == VK_NULL_HANDLE) {
                VkShaderModule built_mod = build_m4_mod();
                if (built_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
                {
                    std::lock_guard<std::mutex> dlk(dev->mtx);
                    if (cp_ptr->m4_mod == VK_NULL_HANDLE) {
                        cp_ptr->m4_mod = built_mod;
                        c_m4_mod = built_mod;
                    } else {
                        c_m4_mod = cp_ptr->m4_mod;
                    }
                }
                if (c_m4_mod != built_mod) dev->fn.DestroyShaderModule(dev->real_dev, built_mod, nullptr);
            }
            VkPipeline built = VK_NULL_HANDLE;
            if (sm_create_m4_var_pipe(dev, c_m4_mod, clay, sp->fs_spec_copy.ptr(), vm, &built, sp->seq_id) == VK_SUCCESS &&
                built != VK_NULL_HANDLE) {
                VkPipeline final_p = built;
                {
                    std::lock_guard<std::mutex> dlk(dev->mtx);
                    if (cp_ptr->m4_vars[vm] == VK_NULL_HANDLE) {
                        cp_ptr->m4_vars[vm] = built;
                    } else {
                        final_p = cp_ptr->m4_vars[vm];
                    }
                }
                if (final_p != built) dev->fn.DestroyPipeline(dev->real_dev, built, nullptr);
                __atomic_store_n(&sp->fs_m4_vars[vm], final_p, __ATOMIC_RELEASE);
                return final_p;
            }
        }
        return sp->fs_comp_pipe;
    }
    if (allow_async_fallback && !dev->async_workers.empty()) {
        sm_enqueue_async_compile(dev, sp, 4u);
        return VK_NULL_HANDLE;
    }
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    p = sp->fs_m4_vars[vm];
    if (p != VK_NULL_HANDLE) return p;
    if (sp->fs_m4_mod == VK_NULL_HANDLE) {
        sp->fs_m4_mod = build_m4_mod();
        if (sp->fs_m4_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    }
    VkPipelineLayout fpl = sp->fs_canon_layout ? sp->fs_canon_layout : sp->layout->sm_fs_layout;
    VkPipeline built = VK_NULL_HANDLE;
    if (sm_create_m4_var_pipe(dev, sp->fs_m4_mod, fpl, sp->fs_spec_copy.ptr(), vm, &built, sp->seq_id) == VK_SUCCESS &&
        built != VK_NULL_HANDLE) {
        __atomic_store_n(&sp->fs_m4_vars[vm], built, __ATOMIC_RELEASE);
        return built;
    }
    return sp->fs_comp_pipe;
}

VkPipeline sm_get_fs_mode_pipe(SmDevice* dev, SmPipeline* sp, uint32_t mode, bool allow_async_fallback) {
    if (!sp) return VK_NULL_HANDLE;
    if (mode == 4u && (sp->fs_fused_blend_ok || sp->fs_fused_depth_ok))
        return sm_get_fs_m4_pipe(dev, sp, 31u, allow_async_fallback);
    if (mode == 0u || mode > 5u || sp->fs_comp_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    if (mode == 5u && !sp->fs_mode5_atest_ok) return sp->fs_comp_pipe;
    VkPipeline* slot = (mode == 5u) ? &sp->fs_mode5_atest_pipe
                     : ((mode == 4u) ? &sp->fs_fused_blend_pipe
                     : ((mode == 3u) ? &sp->fs_quad_inline_pipe
                     : ((mode == 2u) ? &sp->fs_quad_pipe : &sp->fs_pers_pipe)));
    const uint8_t async_kind = (mode == 5u) ? 7u : (uint8_t)mode;
    VkPipeline p = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (p != VK_NULL_HANDLE) return p;

    auto build_mode_dedicated = [&](uint32_t ded_mode, VkPipelineLayout target_lay, VkPipeline* out_p) -> bool {
        if (sp->fs_orig_spv.empty() || !sp->layout || target_lay == VK_NULL_HANDLE) return false;
        SmDynUboDesc pinned_du{sp->fs_dyn_ubo_set, sp->fs_dyn_ubo_binding, sp->fs_batched_dyn_ubo_ok ? sp->fs_dyn_ubo_slot : 0xFFFFFFFFu};
        std::vector<uint32_t> md_spv;
        std::string md_err;
        bool lowered = (ded_mode == 5u)
            ? sm_lower_fragment_spirv_mode5(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
                                            sp->layout->sm_set_index, sp->fs_hints_copy,
                                            md_spv, md_err, &sp->pipe_dyn_ubos_copy,
                                            sp->fs_bindless_ok,
                                            sp->fs_bindless_ok ? &sp->fs_bindless_slots : nullptr,
                                            sp->fs_batched_push_ok,
                                            sp->fs_batched_dyn_ubo_ok ? &pinned_du : nullptr)
            : sm_lower_fragment_spirv_mode4(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
                                            sp->layout->sm_set_index, sp->fs_hints_copy,
                                            md_spv, md_err, &sp->pipe_dyn_ubos_copy,
                                            sp->fs_bindless_ok,
                                            sp->fs_bindless_ok ? &sp->fs_bindless_slots : nullptr,
                                            sp->fs_batched_push_ok,
                                            sp->fs_batched_dyn_ubo_ok ? &pinned_du : nullptr);
        if (!lowered) {
            static const bool kPerfDiagMD = (sm_config().perf_diag);
            if (g_sm_diag_en || kPerfDiagMD) fprintf(stderr, "[SmRast] Mode%u-only lower failed pipe #%u: %s\n", ded_mode, sp->seq_id, md_err.c_str());
            return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      md_spv.size() * 4u, md_spv.data()};
        VkShaderModule md_mod = VK_NULL_HANDLE;
        if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &md_mod) != VK_SUCCESS || md_mod == VK_NULL_HANDLE)
            return false;
        static const bool kPipeStatsEnMD = (sm_config().pipe_stats);
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr,
            kPipeStatsEnMD ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, md_mod, "main", sp->fs_spec_copy.ptr()},
            target_lay, VK_NULL_HANDLE, -1};
        VkResult r;
        if (kPipeStatsEnMD) {
            std::lock_guard<std::mutex> pslk(g_pipe_stats_create_mtx);
            r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, out_p);
        } else {
            r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, out_p);
        }
        dev->fn.DestroyShaderModule(dev->real_dev, md_mod, nullptr);
        if (r == VK_SUCCESS && *out_p != VK_NULL_HANDLE) {
            sm_note_pcache_dirty(dev);
            if (kPipeStatsEnMD) sm_dump_pipe_stats(dev, *out_p, (ded_mode == 5u) ? "FS_M5" : "FS_M4", sp->seq_id, ded_mode);
            return true;
        }
        return false;
    };

    if (sp->fs_pipe_cached && sp->fs_comp_pipe != VK_NULL_HANDLE) {
        VkShaderModule cmod = VK_NULL_HANDLE;
        VkPipelineLayout clay = VK_NULL_HANDLE;
        SmDevice::SmFsCachedPipe* cp_ptr = nullptr;
        {
            std::lock_guard<std::mutex> dlk(dev->mtx);
            auto it = dev->fs_cached_by_pipe.find(sp->fs_comp_pipe);
            if (it != dev->fs_cached_by_pipe.end() && it->second) {
                cp_ptr = it->second;
                if (cp_ptr->pipe[mode] != VK_NULL_HANDLE) {
                    __atomic_store_n(slot, cp_ptr->pipe[mode], __ATOMIC_RELEASE);
                    return cp_ptr->pipe[mode];
                }
                cmod = cp_ptr->mod;
                clay = cp_ptr->layout;
            }
        }
        if (allow_async_fallback && !dev->async_workers.empty()) {
            sm_enqueue_async_compile(dev, sp, async_kind);
            return VK_NULL_HANDLE;
        }
        if (cp_ptr && ((mode == 5u) ? (clay != VK_NULL_HANDLE) : (cmod != VK_NULL_HANDLE))) {
            std::lock_guard<std::mutex> clk(cp_ptr->compile_mtx);
            {
                std::lock_guard<std::mutex> dlk(dev->mtx);
                if (cp_ptr->pipe[mode] != VK_NULL_HANDLE) {
                    __atomic_store_n(slot, cp_ptr->pipe[mode], __ATOMIC_RELEASE);
                    return cp_ptr->pipe[mode];
                }
            }
            VkPipeline built = VK_NULL_HANDLE;
            bool ok_b = (mode == 5u)
                ? build_mode_dedicated(mode, clay, &built)
                : (sm_create_fs_mode_pipe(dev, cmod, clay, sp->fs_spec_copy.ptr(), mode, &built, sp->seq_id) == VK_SUCCESS && built != VK_NULL_HANDLE);
            if (ok_b) {
                VkPipeline final_p = built;
                {
                    std::lock_guard<std::mutex> dlk(dev->mtx);
                    if (cp_ptr->pipe[mode] == VK_NULL_HANDLE) {
                        cp_ptr->pipe[mode] = built;
                    } else {
                        final_p = cp_ptr->pipe[mode];
                    }
                }
                if (final_p != built) dev->fn.DestroyPipeline(dev->real_dev, built, nullptr);
                __atomic_store_n(slot, final_p, __ATOMIC_RELEASE);
                return final_p;
            }
        }
        return sp->fs_comp_pipe;
    }
    if (allow_async_fallback && !dev->async_workers.empty()) {
        sm_enqueue_async_compile(dev, sp, async_kind);
        return VK_NULL_HANDLE;
    }
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    p = *slot;
    if (p != VK_NULL_HANDLE) return p;
    if (sp->fs_comp_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    VkPipeline built = VK_NULL_HANDLE;
    VkPipelineLayout fpl = sp->fs_canon_layout ? sp->fs_canon_layout : sp->layout->sm_fs_layout;
    bool ok_b = (mode == 5u)
        ? build_mode_dedicated(mode, fpl, &built)
        : (sm_create_fs_mode_pipe(dev, sp->fs_comp_mod, fpl, sp->fs_spec_copy.ptr(), mode, &built, sp->seq_id) == VK_SUCCESS && built != VK_NULL_HANDLE);
    if (ok_b) {
        __atomic_store_n(slot, built, __ATOMIC_RELEASE);
        return built;
    }
    return sp->fs_comp_pipe;
}

// v1.7 Lazy Specialization-Constant Zero-Bin VS-Fused Quad Pipeline (SM_VS_QUAD_FUSE=1)
VkPipeline sm_get_vs_quad_fuse_pipe(SmDevice* dev, SmPipeline* sp, bool allow_async_fallback) {
    if (!sp || !sp->vs_comp_pipe) return VK_NULL_HANDLE;
    VkPipeline p = __atomic_load_n(&sp->vs_quad_fuse_pipe, __ATOMIC_ACQUIRE);
    if (p != VK_NULL_HANDLE) return p;
    if (sp->vs_pipe_cached) {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        auto it = dev->vs_quad_pipe_cache.find(sp->vs_comp_pipe);
        if (it != dev->vs_quad_pipe_cache.end() && it->second != VK_NULL_HANDLE) {
            sp->vs_quad_fuse_cached = true;
            __atomic_store_n(&sp->vs_quad_fuse_pipe, it->second, __ATOMIC_RELEASE);
            return it->second;
        }
    }
    if (allow_async_fallback && !dev->async_workers.empty()) {
        sm_enqueue_async_compile(dev, sp, 5u);
        return VK_NULL_HANDLE;
    }
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    p = sp->vs_quad_fuse_pipe;
    if (p != VK_NULL_HANDLE) return p;
    if (sp->vs_pipe_cached) {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        auto it = dev->vs_quad_pipe_cache.find(sp->vs_comp_pipe);
        if (it != dev->vs_quad_pipe_cache.end() && it->second != VK_NULL_HANDLE) {
            sp->vs_quad_fuse_cached = true;
            __atomic_store_n(&sp->vs_quad_fuse_pipe, it->second, __ATOMIC_RELEASE);
            sp->vs_comp_spv.clear(); sp->vs_comp_spv.shrink_to_fit();
            return it->second;
        }
    }
    if (sp->vs_comp_spv.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  sp->vs_comp_spv.size() * 4u, sp->vs_comp_spv.data()};
    VkShaderModule csm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) != VK_SUCCESS || csm == VK_NULL_HANDLE)
        return VK_NULL_HANDLE;
    const VkSpecializationInfo* user_spec = sp->vs_spec_copy.ptr();
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    if (user_spec && user_spec->mapEntryCount > 0 && user_spec->pMapEntries)
        entries.assign(user_spec->pMapEntries, user_spec->pMapEntries + user_spec->mapEntryCount);
    if (user_spec && user_spec->dataSize > 0 && user_spec->pData) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(user_spec->pData);
        data.assign(ptr, ptr + user_spec->dataSize);
    }
    while (data.size() & 3u) data.push_back(0u);
    uint32_t off = (uint32_t)data.size();
    uint32_t one = 1u;
    data.resize(off + sizeof(uint32_t));
    memcpy(data.data() + off, &one, sizeof(uint32_t));
    entries.push_back({SM_VS_QUAD_FUSE_SPEC_ID, off, sizeof(uint32_t)});
    VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), data.size(), data.data()};
    VkPipelineLayout use_pl = sp->vs_canon_layout ? sp->vs_canon_layout : sp->layout->sm_vs_layout;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", &si},
        use_pl, VK_NULL_HANDLE, -1};
    VkPipeline built = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &built);
    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
    if (r != VK_SUCCESS || built == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    sm_note_pcache_dirty(dev);
    if (sp->vs_pipe_cached) {
        std::lock_guard<std::mutex> dlk(dev->mtx);
        auto [it, ins] = dev->vs_quad_pipe_cache.emplace(sp->vs_comp_pipe, built);
        if (!ins) {
            dev->fn.DestroyPipeline(dev->real_dev, built, nullptr);
            built = it->second;
        }
        sp->vs_quad_fuse_cached = true;
    }
    __atomic_store_n(&sp->vs_quad_fuse_pipe, built, __ATOMIC_RELEASE);
    sp->vs_comp_spv.clear(); sp->vs_comp_spv.shrink_to_fit();
    return built;
}

// v1.8 Lazy True 1-Dispatch Fused VS+FS Quad Pipeline (Zero VS Dispatch, Zero VS->FS Barrier, Zero HBM3 ClipVerts!)
VkPipeline sm_get_vsfs_quad_pipe(SmDevice* dev, SmPipeline* sp, bool allow_async_fallback) {
    if (!sp || !sp->vs_comp_pipe || !sp->fs_comp_pipe) return VK_NULL_HANDLE;
    static const VkPipeline kUnfusible = reinterpret_cast<VkPipeline>((uintptr_t)1);
    VkPipeline p = __atomic_load_n(&sp->vsfs_quad_pipe, __ATOMIC_ACQUIRE);
    if (p == kUnfusible) return VK_NULL_HANDLE;
    if (p != VK_NULL_HANDLE) return p;
    if (allow_async_fallback && !dev->async_workers.empty()) {
        sm_enqueue_async_compile(dev, sp, 6u);
        return VK_NULL_HANDLE;
    }
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    p = sp->vsfs_quad_pipe;
    if (p == kUnfusible) return VK_NULL_HANDLE;
    if (p != VK_NULL_HANDLE) return p;
    auto reject = [&]() -> VkPipeline {
        if (!sp->fs_bindless_ok && !sp->vs_bindless_ok && !sp->fs_mode5_atest_ok && !sp->fs_fused_blend_ok && !sp->fs_fused_depth_ok) {
            sp->vs_orig_spv.clear(); sp->vs_orig_spv.shrink_to_fit();
            sp->fs_orig_spv.clear(); sp->fs_orig_spv.shrink_to_fit();
        }
        __atomic_store_n(&sp->vsfs_quad_pipe, kUnfusible, __ATOMIC_RELEASE);
        return VK_NULL_HANDLE;
    };
    if (sp->vs_orig_spv.empty() || sp->fs_orig_spv.empty() || !sp->layout || !sp->layout->sm_fs_layout)
        return reject();
    // Merge VS & FS specialization constants if present (reject on constantID collision)
    std::vector<VkSpecializationMapEntry> merged_entries;
    std::vector<uint8_t> merged_data;
    VkSpecializationInfo merged_si{};
    const VkSpecializationInfo* spec_ptr = nullptr;
    const VkSpecializationInfo* vsp = sp->vs_spec_copy.ptr();
    const VkSpecializationInfo* fsp = sp->fs_spec_copy.ptr();
    if (vsp && fsp) {
        for (uint32_t i = 0; i < vsp->mapEntryCount; ++i)
            for (uint32_t j = 0; j < fsp->mapEntryCount; ++j)
                if (vsp->pMapEntries[i].constantID == fsp->pMapEntries[j].constantID)
                    return reject();
        if (vsp->mapEntryCount > 0 && vsp->pMapEntries)
            merged_entries.assign(vsp->pMapEntries, vsp->pMapEntries + vsp->mapEntryCount);
        if (vsp->dataSize > 0 && vsp->pData) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(vsp->pData);
            merged_data.assign(ptr, ptr + vsp->dataSize);
        }
        while (merged_data.size() & 3u) merged_data.push_back(0u);
        uint32_t fbase = (uint32_t)merged_data.size();
        if (fsp->mapEntryCount > 0 && fsp->pMapEntries) {
            for (uint32_t j = 0; j < fsp->mapEntryCount; ++j) {
                VkSpecializationMapEntry e = fsp->pMapEntries[j];
                e.offset += fbase;
                merged_entries.push_back(e);
            }
        }
        if (fsp->dataSize > 0 && fsp->pData) {
            const uint8_t* ptr = reinterpret_cast<const uint8_t*>(fsp->pData);
            merged_data.insert(merged_data.end(), ptr, ptr + fsp->dataSize);
        }
        merged_si = {(uint32_t)merged_entries.size(), merged_entries.data(), merged_data.size(), merged_data.data()};
        spec_ptr = &merged_si;
    } else if (vsp) {
        spec_ptr = vsp;
    } else if (fsp) {
        spec_ptr = fsp;
    }
    std::vector<uint32_t> comp_spv;
    std::string err;
    SmFusedVsQuadMeta fmeta{};
    if (!sm_lower_fused_vsfs_quad_spirv(sp->vs_orig_spv, sp->fs_orig_spv, sp->vtx_input,
                                        sp->layout->sm_set_index, sp->fs_hints_copy,
                                        comp_spv, err, &fmeta, dev->has_storage_write_no_fmt)) {
        return reject();
    }
    if (fmeta.vb_count > 0u && !dev->has_bda) return reject();
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  comp_spv.size() * 4u, comp_spv.data()};
    VkShaderModule csm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) != VK_SUCCESS || csm == VK_NULL_HANDLE)
        return reject();
    static const bool kPipeStatsEnQ = (sm_config().pipe_stats);
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr,
        kPipeStatsEnQ ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", spec_ptr},
        sp->layout->sm_fs_layout, VK_NULL_HANDLE, -1};
    VkPipeline built = VK_NULL_HANDLE;
    VkResult r;
    if (kPipeStatsEnQ) {
        std::lock_guard<std::mutex> pslk(g_pipe_stats_create_mtx);
        r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &built);
    } else {
        r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &built);
    }
    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
    if (r != VK_SUCCESS || built == VK_NULL_HANDLE) return reject();
    sm_note_pcache_dirty(dev);
    if (kPipeStatsEnQ) sm_dump_pipe_stats(dev, built, "VSFS_Q", sp->seq_id, 2u);
    sp->vsfs_vb_count = fmeta.vb_count;
    sp->vsfs_vb_binds[0] = fmeta.vb_binds[0];
    sp->vsfs_vb_binds[1] = fmeta.vb_binds[1];
    sp->vsfs_vb_min_elem_bytes[0] = fmeta.vb_min_elem_bytes[0];
    sp->vsfs_vb_min_elem_bytes[1] = fmeta.vb_min_elem_bytes[1];
    sp->vsfs_stride_vec4 = fmeta.stride_vec4;
    if (!sp->fs_bindless_ok && !sp->vs_bindless_ok && !sp->fs_mode5_atest_ok && !sp->fs_fused_blend_ok && !sp->fs_fused_depth_ok) {
        sp->vs_orig_spv.clear(); sp->vs_orig_spv.shrink_to_fit();
        sp->fs_orig_spv.clear(); sp->fs_orig_spv.shrink_to_fit();
    }
    __atomic_store_n(&sp->vsfs_quad_pipe, built, __ATOMIC_RELEASE);
    return built;
}

uint32_t sm_encode_blend_op(VkBlendOp op) {
    switch (op) {
        case VK_BLEND_OP_ADD:                    return 0u;
        case VK_BLEND_OP_SUBTRACT:               return 1u;
        case VK_BLEND_OP_REVERSE_SUBTRACT:       return 2u;
        case VK_BLEND_OP_MIN:                    return 3u;
        case VK_BLEND_OP_MAX:                    return 4u;
        case VK_BLEND_OP_ZERO_EXT:               return 16u + 0u;
        case VK_BLEND_OP_SRC_EXT:                return 16u + 1u;
        case VK_BLEND_OP_DST_EXT:                return 16u + 2u;
        case VK_BLEND_OP_SRC_OVER_EXT:           return 16u + 3u;
        case VK_BLEND_OP_DST_OVER_EXT:           return 16u + 4u;
        case VK_BLEND_OP_SRC_IN_EXT:             return 16u + 5u;
        case VK_BLEND_OP_DST_IN_EXT:             return 16u + 6u;
        case VK_BLEND_OP_SRC_OUT_EXT:            return 16u + 7u;
        case VK_BLEND_OP_DST_OUT_EXT:            return 16u + 8u;
        case VK_BLEND_OP_SRC_ATOP_EXT:           return 16u + 9u;
        case VK_BLEND_OP_DST_ATOP_EXT:           return 16u + 10u;
        case VK_BLEND_OP_XOR_EXT:                return 16u + 11u;
        case VK_BLEND_OP_MULTIPLY_EXT:           return 16u + 12u;
        case VK_BLEND_OP_SCREEN_EXT:             return 16u + 13u;
        case VK_BLEND_OP_OVERLAY_EXT:            return 16u + 14u;
        case VK_BLEND_OP_DARKEN_EXT:             return 16u + 15u;
        case VK_BLEND_OP_LIGHTEN_EXT:            return 16u + 16u;
        case VK_BLEND_OP_COLORDODGE_EXT:         return 16u + 17u;
        case VK_BLEND_OP_COLORBURN_EXT:          return 16u + 18u;
        case VK_BLEND_OP_HARDLIGHT_EXT:          return 16u + 19u;
        case VK_BLEND_OP_SOFTLIGHT_EXT:          return 16u + 20u;
        case VK_BLEND_OP_DIFFERENCE_EXT:         return 16u + 21u;
        case VK_BLEND_OP_EXCLUSION_EXT:          return 16u + 22u;
        case VK_BLEND_OP_INVERT_EXT:             return 16u + 23u;
        case VK_BLEND_OP_INVERT_RGB_EXT:         return 16u + 24u;
        case VK_BLEND_OP_LINEARDODGE_EXT:        return 16u + 25u;
        case VK_BLEND_OP_LINEARBURN_EXT:         return 16u + 26u;
        case VK_BLEND_OP_VIVIDLIGHT_EXT:         return 16u + 27u;
        case VK_BLEND_OP_LINEARLIGHT_EXT:        return 16u + 28u;
        case VK_BLEND_OP_PINLIGHT_EXT:           return 16u + 29u;
        case VK_BLEND_OP_HARDMIX_EXT:            return 16u + 30u;
        case VK_BLEND_OP_HSL_HUE_EXT:            return 16u + 31u;
        case VK_BLEND_OP_HSL_SATURATION_EXT:     return 16u + 32u;
        case VK_BLEND_OP_HSL_COLOR_EXT:          return 16u + 33u;
        case VK_BLEND_OP_HSL_LUMINOSITY_EXT:     return 16u + 34u;
        case VK_BLEND_OP_PLUS_EXT:               return 16u + 35u;
        case VK_BLEND_OP_PLUS_CLAMPED_EXT:       return 16u + 36u;
        case VK_BLEND_OP_PLUS_CLAMPED_ALPHA_EXT: return 16u + 37u;
        case VK_BLEND_OP_PLUS_DARKER_EXT:        return 16u + 38u;
        case VK_BLEND_OP_MINUS_EXT:              return 16u + 39u;
        case VK_BLEND_OP_MINUS_CLAMPED_EXT:      return 16u + 40u;
        case VK_BLEND_OP_CONTRAST_EXT:           return 16u + 41u;
        case VK_BLEND_OP_INVERT_OVG_EXT:         return 16u + 42u;
        case VK_BLEND_OP_RED_EXT:                return 16u + 43u;
        case VK_BLEND_OP_GREEN_EXT:              return 16u + 44u;
        case VK_BLEND_OP_BLUE_EXT:               return 16u + 45u;
        default:                                 return (uint32_t)op;
    }
}

void sm_ensure_gfx_pipe_compiled(SmDevice* dev, SmPipeline* sp) {
    if (!sp || sp->is_compute || sp->gfx_compiled.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> clk(sp->compile_mtx);
    if (sp->gfx_compiled.load(std::memory_order_relaxed) || !sp->pending) return;
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    struct CancelRestore { int st; ~CancelRestore() { pthread_setcancelstate(st, nullptr); } } _cr{old_cancel};

    SmPendingGfxCompile& P = *sp->pending;
    if (!sp->layout) {
        sp->pending.reset();
        sp->gfx_compiled.store(true, std::memory_order_release);
        return;
    }
    const std::vector<uint32_t>* vs_spv_ptr   = P.vs_spv.empty()   ? nullptr : &P.vs_spv;
    const std::vector<uint32_t>* tcs_spv_ptr  = P.tcs_spv.empty()  ? nullptr : &P.tcs_spv;
    const std::vector<uint32_t>* tes_spv_ptr  = P.tes_spv.empty()  ? nullptr : &P.tes_spv;
    const std::vector<uint32_t>* gs_spv_ptr   = P.gs_spv.empty()   ? nullptr : &P.gs_spv;
    const std::vector<uint32_t>* task_spv_ptr = P.task_spv.empty() ? nullptr : &P.task_spv;
    const std::vector<uint32_t>* mesh_spv_ptr = P.mesh_spv.empty() ? nullptr : &P.mesh_spv;
    const std::vector<uint32_t>* fs_spv_ptr   = P.fs_spv.empty()   ? nullptr : &P.fs_spv;
    const VkSpecializationInfo* vs_spec   = P.vs_spec.ptr();
    const VkSpecializationInfo* tcs_spec  = P.tcs_spec.ptr();
    const VkSpecializationInfo* tes_spec  = P.tes_spec.ptr();
    const VkSpecializationInfo* gs_spec   = P.gs_spec.ptr();
    const VkSpecializationInfo* task_spec = P.task_spec.ptr();
    const VkSpecializationInfo* mesh_spec = P.mesh_spec.ptr();
    const VkSpecializationInfo* fs_spec   = P.fs_spec.ptr();

    bool ok = true;
    SmVsLowerMeta vs_meta{};
    SmTessCtrlLowerMeta tcs_meta{};
    SmTessEvalLowerMeta tes_meta{};
    SmGsLowerMeta gs_meta{};
    SmTaskLowerMeta task_meta{};
    SmMeshLowerMeta mesh_meta{};
    uint32_t fs_stride = 2u;
    if (vs_spv_ptr) {
        std::vector<uint32_t> vs_comp_spv;
        std::string err;
        static const bool kNoVsBda = (sm_config().no_vs_bda);
        static const bool kNoVsTbuf = (sm_config().no_vs_tbuf);
        bool enable_vs_bda = !kNoVsBda && dev->has_bda && dev->rast.has_bindless &&
                             (sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE);
        bool enable_vs_tbuf = !kNoVsTbuf && enable_vs_bda && dev->rast.has_bindless_tbuf;
        if (!sm_lower_vertex_spirv(*vs_spv_ptr, sp->vtx_input, vs_spec, sp->layout->sm_set_index, vs_comp_spv, err, &vs_meta,
                                   P.pipe_dyn_ubos.empty() ? nullptr : &P.pipe_dyn_ubos, enable_vs_bda, enable_vs_tbuf)) {
            fprintf(stderr, "[SmRast] VS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->vs_writes_point_size   = vs_meta.writes_point_size;
            sp->vs_writes_prim_vrs     = vs_meta.writes_prim_vrs;
            sp->vs_writes_clip_dist    = vs_meta.writes_clip_dist;
            sp->vs_writes_cull_dist    = vs_meta.writes_cull_dist;
            sp->vs_clip_count          = vs_meta.clip_count;
            sp->vs_cull_count          = vs_meta.cull_count;
            sp->vs_stage_clip_count    = vs_meta.writes_clip_dist ? vs_meta.clip_count : 0u;
            sp->vs_out_stride_vec4     = vs_meta.stride_vec4;
            sp->vs_uses_push_constants = vs_meta.uses_push_constants;
            sp->vs_batched_push_ok     = vs_meta.batched_push_ok;
            sp->vs_batched_dyn_ubo_ok  = vs_meta.batched_dyn_ubo_ok;
            sp->vs_dyn_ubo_set         = vs_meta.dyn_ubo_set;
            sp->vs_dyn_ubo_binding     = vs_meta.dyn_ubo_binding;
            sp->vs_dyn_ubo_slot        = vs_meta.dyn_ubo_slot;
            sp->vs_used_set_mask       = vs_meta.used_set_mask;
            sp->vs_bindless_ok         = vs_meta.vs_bindless_ok;
            sp->vs_uses_bindless_heap  = vs_meta.vs_uses_bindless_heap;
            sp->vs_reads_img           = vs_meta.vs_reads_img;
            sp->vs_has_side_effects    = vs_meta.vs_has_side_effects;
            sp->vs_bindless_set_mask   = vs_meta.vs_bindless_set_mask;
            sp->vs_bindless_slots      = std::move(vs_meta.vs_bindless_slots);
            // v1.6 Cross-Pipeline Canonical VS Layout + VS Pipeline Cache (collapses 64 material VS pipes -> 1 Mega-VS run!)
            VkPipelineLayout use_vs_layout = sp->layout->sm_vs_layout;
            SmVsPipeKey vp_key{};
            bool can_dedup_vs = (dev->empty_dsl != VK_NULL_HANDLE);
            if (can_dedup_vs) {
                SmVsLayoutKey lk_key{};
                lk_key.sm_set_index = sp->layout->sm_set_index;
                lk_key.uses_bindless_heap = (vs_meta.vs_uses_bindless_heap && dev->rast.has_bindless && dev->rast.bindless_dsl != VK_NULL_HANDLE && sp->layout->sm_set_index < 15u);
                if (vs_meta.uses_push_constants && !sp->layout->push_ranges.empty()) {
                    lk_key.push_off  = sp->layout->push_ranges[0].offset;
                    lk_key.push_size = sp->layout->push_ranges[0].size;
                }
                lk_key.dsl_ids.resize(sp->layout->app_dsls.size(), 0ULL);
                std::vector<VkDescriptorSetLayout> canon_dsls(sp->layout->app_dsls.size() + 1u);
                {
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    for (size_t s = 0; s < sp->layout->app_dsls.size(); ++s) {
                        bool used = (s < 32u) && ((vs_meta.used_set_mask & (1u << s)) != 0u);
                        if (used && sp->layout->app_dsls[s] != VK_NULL_HANDLE) {
                            auto it = dev->dsl_id_map.find(sp->layout->app_dsls[s]);
                            lk_key.dsl_ids[s] = (it != dev->dsl_id_map.end()) ? it->second : ((uint64_t)(uintptr_t)sp->layout->app_dsls[s] | (1ULL << 63u));
                            canon_dsls[s] = sp->layout->app_dsls[s];
                        } else {
                            lk_key.dsl_ids[s] = 0ULL;
                            canon_dsls[s] = dev->empty_dsl;
                        }
                    }
                    canon_dsls[sp->layout->app_dsls.size()] = dev->rast.vs_int_dsl;
                    if (lk_key.uses_bindless_heap) canon_dsls.push_back(dev->rast.bindless_dsl);
                    auto lit = dev->vs_layout_cache.find(lk_key);
                    if (lit != dev->vs_layout_cache.end()) {
                        use_vs_layout = lit->second;
                    } else {
                        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, lk_key.push_off, lk_key.push_size};
                        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                            (uint32_t)canon_dsls.size(), canon_dsls.data(),
                            lk_key.push_size > 0 ? 1u : 0u, lk_key.push_size > 0 ? &pr : nullptr};
                        VkPipelineLayout new_pl = VK_NULL_HANDLE;
                        if (dev->fn.CreatePipelineLayout(dev->real_dev, &lci, nullptr, &new_pl) == VK_SUCCESS && new_pl != VK_NULL_HANDLE) {
                            dev->vs_layout_cache.emplace(std::move(lk_key), new_pl);
                            use_vs_layout = new_pl;
                        } else {
                            can_dedup_vs = false;
                        }
                    }
                }
                if (can_dedup_vs) {
                    sp->vs_canon_layout = use_vs_layout;
                    vp_key.layout = use_vs_layout;
                    vp_key.spv = vs_comp_spv;
                    if (vs_spec && vs_spec->mapEntryCount > 0 && vs_spec->pMapEntries) {
                        size_t mb = vs_spec->mapEntryCount * sizeof(VkSpecializationMapEntry);
                        vp_key.spec_blob.resize(mb + vs_spec->dataSize);
                        memcpy(vp_key.spec_blob.data(), vs_spec->pMapEntries, mb);
                        if (vs_spec->dataSize > 0 && vs_spec->pData)
                            memcpy(vp_key.spec_blob.data() + mb, vs_spec->pData, vs_spec->dataSize);
                    }
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    auto pit = dev->vs_pipe_cache.find(vp_key);
                    if (pit != dev->vs_pipe_cache.end()) {
                        sp->vs_comp_pipe = pit->second;
                        sp->vs_pipe_cached = true;
                        dev->vs_pipe_cache_hits++;
                    }
                }
            }
            if (!sp->vs_comp_pipe) {
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_comp_spv.size()*4, vs_comp_spv.data()};
                VkShaderModule csm = VK_NULL_HANDLE;
                dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", vs_spec},
                    use_vs_layout, VK_NULL_HANDLE, -1};
                VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->vs_comp_pipe);
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
                if (r == VK_SUCCESS) sm_note_pcache_dirty(dev);
                if (r != VK_SUCCESS) {
                    fprintf(stderr, "[SmRast] VS CreateComputePipelines failed: %d\n", r);
                    ok = false;
                } else if (can_dedup_vs && sp->vs_comp_pipe) {
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    auto [it, inserted] = dev->vs_pipe_cache.emplace(std::move(vp_key), sp->vs_comp_pipe);
                    if (!inserted) {
                        dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
                        sp->vs_comp_pipe = it->second;
                        dev->vs_pipe_cache_hits++;
                    }
                    sp->vs_pipe_cached = true;
                }
            }
            if (ok && sp->vs_comp_pipe) {
                sp->vs_comp_spv = std::move(vs_comp_spv);
                sp->vs_spec_copy.assign(vs_spec);
            }
        }
    }
    if (ok && tcs_spv_ptr) {
        std::vector<uint32_t> tcs_comp_spv;
        std::string err;
        if (!sm_lower_tess_ctrl_spirv(*tcs_spv_ptr, tcs_spec, sp->layout->sm_set_index, tcs_comp_spv, err, &tcs_meta)) {
            fprintf(stderr, "[SmRast] TCS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_tcs               = true;
            sp->tcs_out_cp            = tcs_meta.out_cp;
            sp->tcs_vert_stride_vec4  = tcs_meta.out_stride_vec4;
            sp->tcs_patch_stride_vec4 = tcs_meta.patch_stride_vec4;
            sp->tcs_clip_count        = tcs_meta.writes_clip_dist ? tcs_meta.clip_count : 0u;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, tcs_comp_spv.size()*4, tcs_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", tcs_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->tcs_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r == VK_SUCCESS) sm_note_pcache_dirty(dev);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] TCS CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    if (ok && tes_spv_ptr) {
        std::vector<uint32_t> tes_comp_spv;
        std::string err;
        if (!sm_lower_tess_eval_spirv(*tes_spv_ptr, tes_spec, sp->layout->sm_set_index, tes_comp_spv, err, &tes_meta)) {
            fprintf(stderr, "[SmRast] TES lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_tess             = true;
            sp->tes_domain           = tes_meta.domain;
            sp->tes_spacing          = tes_meta.spacing;
            sp->tes_ccw              = tes_meta.ccw;
            sp->tes_point_mode       = tes_meta.point_mode;
            sp->tes_out_topo         = tes_meta.out_topo;
            sp->tes_out_stride_vec4  = tes_meta.out_stride_vec4;
            sp->tes_writes_clip_dist = tes_meta.writes_clip_dist;
            sp->tes_clip_count       = tes_meta.clip_count;
            sp->vs_writes_point_size = tes_meta.writes_point_size;
            sp->vs_writes_clip_dist  = tes_meta.writes_clip_dist;
            sp->vs_writes_cull_dist  = tes_meta.writes_cull_dist;
            sp->vs_clip_count        = tes_meta.clip_count;
            sp->vs_cull_count        = tes_meta.cull_count;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, tes_comp_spv.size()*4, tes_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", tes_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->tes_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r == VK_SUCCESS) sm_note_pcache_dirty(dev);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] TES CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    if (ok && gs_spv_ptr) {
        std::vector<uint32_t> gs_comp_spv;
        std::string err;
        if (!sm_lower_geometry_spirv(*gs_spv_ptr, gs_spec, sp->layout->sm_set_index, gs_comp_spv, err, &gs_meta)) {
            fprintf(stderr, "[SmRast] GS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_gs               = true;
            sp->gs_in_verts          = gs_meta.in_verts;
            sp->gs_out_topo          = gs_meta.out_topo;
            sp->gs_invocations       = gs_meta.invocations;
            sp->gs_max_verts         = gs_meta.max_verts;
            sp->gs_writes_prim_id    = gs_meta.writes_prim_id;
            sp->gs_writes_layer      = gs_meta.writes_layer;
            sp->vs_writes_point_size = gs_meta.writes_point_size;
            sp->vs_writes_clip_dist  = gs_meta.writes_clip_dist;
            sp->vs_writes_cull_dist  = gs_meta.writes_cull_dist;
            sp->vs_clip_count        = gs_meta.clip_count;
            sp->vs_cull_count        = gs_meta.cull_count;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, gs_comp_spv.size()*4, gs_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", gs_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->gs_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r == VK_SUCCESS) sm_note_pcache_dirty(dev);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] GS CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    if (ok && task_spv_ptr) {
        std::vector<uint32_t> task_comp_spv;
        std::string err;
        if (!sm_lower_task_spirv(*task_spv_ptr, task_spec, sp->layout->sm_set_index, task_comp_spv, err, &task_meta)) {
            fprintf(stderr, "[SmRast] Task lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_task = true;
            sp->task_local_size[0] = task_meta.local_x;
            sp->task_local_size[1] = task_meta.local_y;
            sp->task_local_size[2] = task_meta.local_z;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, task_comp_spv.size()*4, task_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", task_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->task_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r == VK_SUCCESS) sm_note_pcache_dirty(dev);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] Task CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    if (ok && mesh_spv_ptr) {
        std::vector<uint32_t> mesh_comp_spv;
        std::string err;
        if (!sm_lower_mesh_spirv(*mesh_spv_ptr, mesh_spec, sp->layout->sm_set_index, sp->has_task, mesh_comp_spv, err, &mesh_meta)) {
            fprintf(stderr, "[SmRast] Mesh lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->has_mesh               = true;
            sp->mesh_out_topo          = mesh_meta.out_topo;
            sp->mesh_max_verts         = mesh_meta.max_verts;
            sp->mesh_max_prims         = mesh_meta.max_prims;
            sp->mesh_local_size[0]     = mesh_meta.local_x;
            sp->mesh_local_size[1]     = mesh_meta.local_y;
            sp->mesh_local_size[2]     = mesh_meta.local_z;
            sp->mesh_writes_prim_id    = mesh_meta.writes_prim_id;
            sp->mesh_writes_layer      = mesh_meta.writes_layer;
            sp->mesh_writes_vrs        = mesh_meta.writes_vrs;
            sp->gs_writes_prim_id     |= mesh_meta.writes_prim_id;
            sp->gs_writes_layer       |= mesh_meta.writes_layer;
            sp->vs_writes_prim_vrs    |= mesh_meta.writes_vrs;
            sp->vs_writes_point_size   = mesh_meta.writes_point_size;
            sp->vs_writes_clip_dist    = mesh_meta.writes_clip_dist;
            sp->vs_writes_cull_dist    = mesh_meta.writes_cull_dist;
            sp->vs_clip_count          = mesh_meta.clip_count;
            sp->vs_cull_count          = mesh_meta.cull_count;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, mesh_comp_spv.size()*4, mesh_comp_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", mesh_spec},
                sp->layout->sm_gs_layout, VK_NULL_HANDLE, -1};
            VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->mesh_comp_pipe);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            if (r == VK_SUCCESS) sm_note_pcache_dirty(dev);
            if (r != VK_SUCCESS) { fprintf(stderr, "[SmRast] Mesh CreateComputePipelines failed: %d\n", r); ok = false; }
        }
    }
    const std::vector<uint32_t>* xfb_spv = gs_spv_ptr ? gs_spv_ptr : (tes_spv_ptr ? tes_spv_ptr : vs_spv_ptr);
    if (ok && xfb_spv) {
        sp->has_xfb = sm_reflect_xfb_spirv(*xfb_spv, sp->xfb_attrs, sp->xfb_strides);
    }
    if (ok && fs_spv_ptr) {
        sp->fs_sem = sm_analyze_fragment_spirv(*fs_spv_ptr);
        SmDynUboDesc batched_du{0, 0, 0xFFFFFFFFu};
        SmFsBindlessMeta bl_meta{};
        bool want_bindless = (dev->rast.has_bindless && dev->has_bda && dev->pd->profile.enable_bindless &&
                              sp->layout->sm_set_index < 15u && !sp->fs_sem.has_side_effects());
        P.fs_hints.enable_tbuf = (want_bindless && dev->rast.has_bindless_tbuf && !sm_config().no_vs_tbuf);
        static const bool kNoOptV4 = (sm_config().no_opt_v4);
        if (sp->vs_writes_prim_vrs) {
            P.fs_hints.has_vrs = true;
            P.fs_hints.has_wave_a2_m4 = true;
        }
        if (sp->fs_sem.has_fragment_interlock || sp->fs_sem.has_post_depth_coverage) {
            P.fs_hints.has_wave_a2_m4 = true;
        }
        P.fs_hints.enable_fused_blend = (dev->has_bda && !sp->fs_sem.has_side_effects() && !P.fs_hints.logic_op_en);
        P.fs_hints.enable_direct_storage = (!kNoOptV4 && dev->has_storage_write_no_fmt &&
                                            dev->rast.dummy_storage_view != VK_NULL_HANDLE && !P.fs_hints.logic_op_en);
        P.fs_hints.subgroup_size = dev->pd->caps.subgroup_size;
        std::vector<uint32_t> fs_comp_spv;
        std::string err;
        if (!sm_lower_fragment_spirv(*fs_spv_ptr, fs_spec, sp->layout->sm_set_index, P.fs_hints, fs_comp_spv, err,
                                     &sp->fs_uses_push_constants, &sp->fs_has_discard, &sp->fs_writes_depth,
                                     P.pipe_dyn_ubos.empty() ? nullptr : &P.pipe_dyn_ubos,
                                     &sp->fs_batched_push_ok, &batched_du, &fs_stride,
                                     want_bindless, &bl_meta, &sp->fs_uses_flat_or_primid)) {
            fprintf(stderr, "[SmRast] FS lowering failed: %s\n", err.c_str());
            ok = false;
        } else {
            sp->fs_has_discard          = sp->fs_has_discard || sp->fs_sem.has_discard;
            sp->fs_writes_depth         = sp->fs_writes_depth || sp->fs_sem.writes_depth;
            sp->fs_sem.has_discard      = sp->fs_has_discard;
            sp->fs_sem.writes_depth     = sp->fs_writes_depth;
            sp->fs_has_discard_or_depth = sp->fs_has_discard || sp->fs_writes_depth;
            sp->fs_fused_blend_ok       = bl_meta.fused_blend_ok;
            sp->fs_fused_depth_ok       = bl_meta.fused_depth_ok;
            sp->fs_mode5_atest_ok       = bl_meta.mode5_atest_ok;
            sp->fs_bindless_ok          = bl_meta.bindless_ok;
            sp->fs_used_set_mask        = bl_meta.used_set_mask;
            sp->fs_bindless_set_mask    = bl_meta.bindless_set_mask;
            sp->fs_used_bindings        = std::move(bl_meta.used_bindings);
            sp->fs_has_used_bindings    = bl_meta.has_used_bindings;
            sp->fs_bindless_slots       = std::move(bl_meta.slots);
            if (batched_du.dyn_slot != 0xFFFFFFFFu) {
                sp->fs_batched_dyn_ubo_ok = true;
                sp->fs_dyn_ubo_set     = batched_du.set;
                sp->fs_dyn_ubo_binding = batched_du.binding;
                sp->fs_dyn_ubo_slot    = batched_du.dyn_slot;
            }
            // v2.0 Cross-Pipeline Canonical FS Layout + FS Pipeline Cache (collapses identical-FS pipelines across distinct VS/cull/state!)
            VkPipelineLayout use_fs_layout = sp->layout->sm_fs_layout;
            SmVsPipeKey fp_key{};
            static const bool kNoFsPipeCache = (sm_config().no_fs_pipe_cache);
            bool can_dedup_fs = (!kNoFsPipeCache && dev->empty_dsl != VK_NULL_HANDLE);
            if (can_dedup_fs) {
                SmVsLayoutKey flk{};
                flk.sm_set_index = sp->layout->sm_set_index;
                flk.uses_bindless_heap = (sp->fs_bindless_ok && dev->rast.has_bindless && dev->rast.bindless_dsl != VK_NULL_HANDLE && sp->layout->sm_set_index < 15u);
                if (sp->fs_uses_push_constants && !sp->fs_batched_push_ok && !sp->layout->push_ranges.empty()) {
                    uint32_t min_off = UINT32_MAX, max_end = 0u;
                    for (const auto& pr : sp->layout->push_ranges) {
                        min_off = std::min(min_off, pr.offset);
                        max_end = std::max(max_end, pr.offset + pr.size);
                    }
                    if (max_end > min_off) {
                        flk.push_off  = min_off;
                        flk.push_size = max_end - min_off;
                    }
                }
                const uint32_t non_bl_used = sp->fs_used_set_mask & ~sp->fs_bindless_set_mask;
                flk.dsl_ids.resize(sp->layout->app_dsls.size(), 0ULL);
                std::vector<VkDescriptorSetLayout> canon_dsls(sp->layout->app_dsls.size() + 1u);
                {
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    for (size_t s = 0; s < sp->layout->app_dsls.size(); ++s) {
                        bool used = (s < 32u) && ((non_bl_used & (1u << s)) != 0u);
                        if (used && sp->layout->app_dsls[s] != VK_NULL_HANDLE) {
                            auto it = dev->dsl_id_map.find(sp->layout->app_dsls[s]);
                            flk.dsl_ids[s] = (it != dev->dsl_id_map.end()) ? it->second : ((uint64_t)(uintptr_t)sp->layout->app_dsls[s] | (1ULL << 63u));
                            canon_dsls[s] = sp->layout->app_dsls[s];
                        } else {
                            flk.dsl_ids[s] = 0ULL;
                            canon_dsls[s] = dev->empty_dsl;
                        }
                    }
                    canon_dsls[sp->layout->app_dsls.size()] = dev->rast.fs_int_dsl;
                    if (flk.uses_bindless_heap) canon_dsls.push_back(dev->rast.bindless_dsl);
                    auto lit = dev->fs_layout_cache.find(flk);
                    if (lit != dev->fs_layout_cache.end()) {
                        use_fs_layout = lit->second;
                    } else {
                        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, flk.push_off, flk.push_size};
                        VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                            (uint32_t)canon_dsls.size(), canon_dsls.data(),
                            flk.push_size > 0 ? 1u : 0u, flk.push_size > 0 ? &pr : nullptr};
                        VkPipelineLayout new_pl = VK_NULL_HANDLE;
                        if (dev->fn.CreatePipelineLayout(dev->real_dev, &lci, nullptr, &new_pl) == VK_SUCCESS && new_pl != VK_NULL_HANDLE) {
                            dev->fs_layout_cache.emplace(std::move(flk), new_pl);
                            use_fs_layout = new_pl;
                        } else {
                            can_dedup_fs = false;
                        }
                    }
                }
                if (can_dedup_fs) {
                    sp->fs_canon_layout = use_fs_layout;
                    fp_key.layout = use_fs_layout;
                    fp_key.spv = fs_comp_spv;
                    if (fs_spec && fs_spec->mapEntryCount > 0 && fs_spec->pMapEntries) {
                        size_t mb = fs_spec->mapEntryCount * sizeof(VkSpecializationMapEntry);
                        fp_key.spec_blob.resize(mb + fs_spec->dataSize);
                        memcpy(fp_key.spec_blob.data(), fs_spec->pMapEntries, mb);
                        if (fs_spec->dataSize > 0 && fs_spec->pData)
                            memcpy(fp_key.spec_blob.data() + mb, fs_spec->pData, fs_spec->dataSize);
                    }
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    auto pit = dev->fs_pipe_cache.find(fp_key);
                    if (pit != dev->fs_pipe_cache.end() && pit->second) {
                        sp->fs_comp_pipe   = pit->second->pipe[0];
                        sp->fs_comp_mod    = pit->second->mod;
                        sp->fs_pipe_cached = true;
                        sp->fs_spec_copy.assign(fs_spec);
                        dev->fs_pipe_cache_hits++;
                    }
                }
            }
            if (!sp->fs_comp_pipe) {
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_comp_spv.size()*4, fs_comp_spv.data()};
                VkShaderModule csm = VK_NULL_HANDLE;
                dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
                VkResult r = sm_create_fs_mode_pipe(dev, csm, use_fs_layout, fs_spec, 0u, &sp->fs_comp_pipe, sp->seq_id);
                if (r != VK_SUCCESS) {
                    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
                    fprintf(stderr, "[SmRast] FS CreateComputePipelines failed: %d\n", r);
                    ok = false;
                } else {
                    sp->fs_comp_mod = csm;
                    sp->fs_spec_copy.assign(fs_spec);
                    if (can_dedup_fs && sp->fs_comp_pipe) {
                        auto* entry = new SmDevice::SmFsCachedPipe{};
                        entry->mod = csm;
                        entry->layout = use_fs_layout;
                        entry->pipe[0] = sp->fs_comp_pipe;
                        std::lock_guard<std::mutex> lk(dev->mtx);
                        auto [it, inserted] = dev->fs_pipe_cache.emplace(std::move(fp_key), entry);
                        if (!inserted) {
                            dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);
                            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
                            delete entry;
                            sp->fs_comp_pipe = it->second->pipe[0];
                            sp->fs_comp_mod  = it->second->mod;
                            dev->fs_pipe_cache_hits++;
                        } else {
                            dev->fs_cached_by_pipe.emplace(entry->pipe[0], entry);
                        }
                        sp->fs_pipe_cached = true;
                    }
                }
            }
        }
    } else if (ok && !fs_spv_ptr && (sp->stencil_test || P.has_dyn_stencil)) {
        std::vector<uint32_t> stn_spv;
        std::string err;
        if (sm_build_null_fs_stencil_spv(sp->layout->sm_set_index, stn_spv, err)) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, stn_spv.size()*4, stn_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", nullptr},
                sp->layout->sm_fs_layout, VK_NULL_HANDLE, -1};
            if (dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->fs_comp_pipe) == VK_SUCCESS)
                sm_note_pcache_dirty(dev);
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            sp->is_null_fs_stencil = true;
        }
    }
    if (ok) {
        uint32_t pre_fs_stride = sp->has_mesh ? mesh_meta.out_stride_vec4 : (sp->has_gs ? gs_meta.out_stride_vec4 : (sp->has_tess ? tes_meta.out_stride_vec4 : vs_meta.stride_vec4));
        bool force_full = (sp->vs_writes_point_size || sp->vs_writes_prim_vrs || sp->vs_writes_clip_dist || sp->vs_writes_cull_dist ||
                           sp->line_stipple_enable || sp->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT);
        sp->vert_stride_vec4 = force_full
                               ? SM_VERT_STRIDE_VEC4
                               : std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, std::max(pre_fs_stride, fs_stride)));
        if (!sp->has_gs && !sp->has_tess && !sp->has_mesh) sp->vs_out_stride_vec4 = sp->vert_stride_vec4;
        if ((vs_spv_ptr && fs_spv_ptr && !sp->has_gs && !sp->has_tess && !sp->has_mesh && !sp->fs_sem.has_side_effects() && !sp->is_null_fs_stencil) ||
            sp->fs_bindless_ok || sp->vs_bindless_ok || sp->fs_mode5_atest_ok || sp->fs_fused_blend_ok || sp->fs_fused_depth_ok) {
            if (vs_spv_ptr) sp->vs_orig_spv = std::move(P.vs_spv);
            if (fs_spv_ptr) sp->fs_orig_spv = std::move(P.fs_spv);
            sp->fs_hints_copy      = P.fs_hints;
            sp->pipe_dyn_ubos_copy = std::move(P.pipe_dyn_ubos);
        }
        uint32_t abm = (sp->fs_bindless_ok ? sp->fs_bindless_set_mask : 0u) |
                       (sp->vs_bindless_ok ? sp->vs_bindless_set_mask : 0u);
        if (sp->fs_bindless_ok) for (const auto& sl : sp->fs_bindless_slots) if (sl.set < 32u) abm |= (1u << sl.set);
        if (sp->vs_bindless_ok) for (const auto& sl : sp->vs_bindless_slots) if (sl.set < 32u) abm |= (1u << sl.set);
        sp->all_bindless_set_mask = abm;
    }
    if (!ok) {
        if (sp->vs_comp_pipe && !sp->vs_pipe_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
        sp->vs_comp_pipe = VK_NULL_HANDLE;
        sp->vs_pipe_cached = false;
        if (sp->vs_quad_fuse_pipe && !sp->vs_quad_fuse_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_quad_fuse_pipe, nullptr);
        sp->vs_quad_fuse_pipe = VK_NULL_HANDLE;
        sp->vs_quad_fuse_cached = false;
        sp->vs_comp_spv.clear();
        if (sp->vsfs_quad_pipe && sp->vsfs_quad_pipe != reinterpret_cast<VkPipeline>((uintptr_t)1))
            dev->fn.DestroyPipeline(dev->real_dev, sp->vsfs_quad_pipe, nullptr);
        sp->vsfs_quad_pipe = VK_NULL_HANDLE;
        sp->vs_orig_spv.clear();
        sp->fs_orig_spv.clear();
        if (sp->tcs_comp_pipe)  { dev->fn.DestroyPipeline(dev->real_dev, sp->tcs_comp_pipe, nullptr);  sp->tcs_comp_pipe = VK_NULL_HANDLE; }
        if (sp->tes_comp_pipe)  { dev->fn.DestroyPipeline(dev->real_dev, sp->tes_comp_pipe, nullptr);  sp->tes_comp_pipe = VK_NULL_HANDLE; }
        if (sp->gs_comp_pipe)   { dev->fn.DestroyPipeline(dev->real_dev, sp->gs_comp_pipe, nullptr);   sp->gs_comp_pipe = VK_NULL_HANDLE; }
        if (sp->task_comp_pipe) { dev->fn.DestroyPipeline(dev->real_dev, sp->task_comp_pipe, nullptr); sp->task_comp_pipe = VK_NULL_HANDLE; }
        if (sp->mesh_comp_pipe) { dev->fn.DestroyPipeline(dev->real_dev, sp->mesh_comp_pipe, nullptr); sp->mesh_comp_pipe = VK_NULL_HANDLE; }
        if (!sp->fs_pipe_cached) {
            if (sp->fs_comp_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);
            if (sp->fs_pers_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_pers_pipe, nullptr);
            if (sp->fs_quad_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_pipe, nullptr);
            if (sp->fs_quad_inline_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_inline_pipe, nullptr);
            if (sp->fs_fused_blend_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_fused_blend_pipe, nullptr);
            for (int v = 0; v < 32; ++v)
                if (sp->fs_m4_vars[v])   dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_vars[v], nullptr);
            if (sp->fs_m4_mod)           dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_mod, nullptr);
            if (sp->fs_mode5_atest_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_mode5_atest_pipe, nullptr);
            if (sp->fs_comp_mod)         dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_comp_mod, nullptr);
        }
        sp->fs_comp_pipe = VK_NULL_HANDLE; sp->fs_pers_pipe = VK_NULL_HANDLE;
        sp->fs_quad_pipe = VK_NULL_HANDLE; sp->fs_quad_inline_pipe = VK_NULL_HANDLE;
        sp->fs_fused_blend_pipe = VK_NULL_HANDLE; sp->fs_mode5_atest_pipe = VK_NULL_HANDLE;
        for (int v = 0; v < 32; ++v) sp->fs_m4_vars[v] = VK_NULL_HANDLE;
        sp->fs_m4_mod = VK_NULL_HANDLE;
        sp->fs_comp_mod = VK_NULL_HANDLE;  sp->fs_pipe_cached = false;
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->failed_gfx_pipes++;
    } else {
        uint32_t seq = 0;
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
            seq = dev->compiled_gfx_pipes++;
        }
        sp->seq_id = seq;
        if (seq < 15 || (seq % 10) == 0 || sp->has_gs || sp->has_tess || sp->has_mesh) {
            fprintf(stderr, "[SmRast] Compiled Graphics Pipeline #%u -> H20 Compute %s%s%s+Bin+Fine+%s OK!\n",
                    seq, sp->has_mesh ? (sp->has_task ? "Task+Mesh" : "Mesh") : "VS",
                    sp->has_tess ? (sp->has_tcs ? "+TCS+TES" : "+TES") : "", sp->has_gs ? "+GS" : "",
                    fs_spv_ptr ? "QuadFS" : "DepthOnly");
        }
    }
    sp->pending.reset();
    sp->gfx_compiled.store(true, std::memory_order_release);
}

// Fail-closed lazy non-bindless direct-descriptor pipeline compiler:
// Invoked ONLY when sm_pack_bindless_mat_entry fails (e.g. bindless table full, cross-type/unsupported view,
// or VS 16-bit TBUF index overflow), guaranteeing zero silent dummy-slot reads!
bool sm_ensure_nobind_pipes(SmDevice* dev, SmPipeline* sp) {
    if (!dev || !sp || !sp->layout) return false;
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    if (sp->nobind_fallback_tried) {
        return (!sp->fs_bindless_ok || sp->fs_nobind_pipe != VK_NULL_HANDLE) &&
               (!sp->vs_bindless_ok || sp->vs_nobind_pipe != VK_NULL_HANDLE);
    }
    sp->nobind_fallback_tried = true;
    const auto* dyn_ubos = sp->pipe_dyn_ubos_copy.empty() ? nullptr : &sp->pipe_dyn_ubos_copy;
    if (sp->vs_bindless_ok && !sp->vs_orig_spv.empty() && sp->layout->sm_vs_layout != VK_NULL_HANDLE) {
        std::vector<uint32_t> vs_spv;
        std::string err;
        SmVsLowerMeta vm{};
        if (sm_lower_vertex_spirv(sp->vs_orig_spv, sp->vtx_input, sp->vs_spec_copy.ptr(),
                                  sp->layout->sm_set_index, vs_spv, err, &vm, dyn_ubos, false, false)) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_spv.size() * 4u, vs_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) == VK_SUCCESS && csm != VK_NULL_HANDLE) {
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", sp->vs_spec_copy.ptr()},
                    sp->layout->sm_vs_layout, VK_NULL_HANDLE, -1};
                if (dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &sp->vs_nobind_pipe) == VK_SUCCESS)
                    sm_note_pcache_dirty(dev);
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            }
        }
    }
    if (sp->fs_bindless_ok && !sp->fs_orig_spv.empty() && sp->layout->sm_fs_layout != VK_NULL_HANDLE) {
        std::vector<uint32_t> fs_spv;
        std::string err;
        auto hints = sp->fs_hints_copy;
        hints.enable_tbuf = false;
        hints.enable_fused_blend = false;
        bool u_pc = false, u_disc = false, u_wdep = false, u_bp = false, u_flat = false;
        SmDynUboDesc bdu{0, 0, 0xFFFFFFFFu};
        uint32_t fs_st = 2u;
        SmFsBindlessMeta blm{};
        if (sm_lower_fragment_spirv(sp->fs_orig_spv, sp->fs_spec_copy.ptr(), sp->layout->sm_set_index, hints,
                                    fs_spv, err, &u_pc, &u_disc, &u_wdep, dyn_ubos, &u_bp, &bdu, &fs_st, false, &blm, &u_flat)) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_spv.size() * 4u, fs_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) == VK_SUCCESS && csm != VK_NULL_HANDLE) {
                if (sm_create_fs_mode_pipe(dev, csm, sp->layout->sm_fs_layout, sp->fs_spec_copy.ptr(), 0u, &sp->fs_nobind_pipe, sp->seq_id) == VK_SUCCESS)
                    sm_note_pcache_dirty(dev);
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            }
        }
    }
    bool ok = (!sp->fs_bindless_ok || sp->fs_nobind_pipe != VK_NULL_HANDLE) &&
              (!sp->vs_bindless_ok || sp->vs_nobind_pipe != VK_NULL_HANDLE);
    fprintf(stderr, "[SmRast] Fail-closed bindless fallback -> direct descriptor pipeline #%u (ok=%d vs=%p fs=%p)\n",
            sp->seq_id, (int)ok, (void*)sp->vs_nobind_pipe, (void*)sp->fs_nobind_pipe);
    return ok;
}

const SmPipeline::SmDynVsEntry* sm_get_dyn_vs_pipe(
        SmDevice* dev, SmPipeline* sp, const SmVertexInputState& vin, uint64_t hash) {
    if (!dev || !sp || !sp->layout || sp->vs_dyn_orig_spv.empty()) return nullptr;
    std::lock_guard<std::mutex> clk(sp->compile_mtx);
    auto it = sp->dyn_vs_cache.find(hash);
    if (it != sp->dyn_vs_cache.end()) return &it->second;
    std::vector<uint32_t> comp_spv;
    std::string err;
    SmVsLowerMeta meta{};
    if (!sm_lower_vertex_spirv(sp->vs_dyn_orig_spv, vin, sp->vs_spec_copy.ptr(),
                               sp->layout->sm_set_index, comp_spv, err, &meta,
                               nullptr, false, false)) {
        fprintf(stderr, "[SmRast] Dynamic VertexInput VS lowering failed: %s\n", err.c_str());
        return nullptr;
    }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  comp_spv.size() * 4, comp_spv.data()};
    VkShaderModule csm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) != VK_SUCCESS) return nullptr;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", sp->vs_spec_copy.ptr()},
        sp->layout->sm_vs_layout, VK_NULL_HANDLE, -1};
    VkPipeline vp = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateComputePipelines(dev->real_dev, dev->internal_pipe_cache, 1, &cpci, nullptr, &vp);
    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
    if (r != VK_SUCCESS || vp == VK_NULL_HANDLE) return nullptr;
    sm_note_pcache_dirty(dev);
    SmPipeline::SmDynVsEntry entry{};
    entry.pipe = vp;
    for (const auto& bd : vin.bindings) {
        if (bd.binding < SM_MAX_VTX_BINDINGS) {
            entry.strides[bd.binding] = bd.stride;
            entry.used_vb_mask |= (1u << bd.binding);
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
                entry.inst_mask |= (1u << bd.binding);
        }
    }
    auto [ins_it, _] = sp->dyn_vs_cache.emplace(hash, entry);
    return &ins_it->second;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateGraphicsPipelines(
        VkDevice d, VkPipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo* cis,
        const VkAllocationCallbacks*, VkPipeline* outs) {
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    struct CancelRestore { int st; ~CancelRestore() { pthread_setcancelstate(st, nullptr); } } _cr{old_cancel};
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev->device_lost.load(std::memory_order_acquire)) {
        for (uint32_t i = 0; i < count; ++i) outs[i] = VK_NULL_HANDLE;
        return VK_ERROR_DEVICE_LOST;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto& gci = cis[i];
        auto* sp = new SmPipeline();
        sp->is_compute = false;
        sp->layout = from_h<SmPipelineLayout>(gci.layout);
        if (sp->layout) sp->layout->ref_cnt.fetch_add(1, std::memory_order_relaxed);

        bool has_dyn_stencil = false;
        uint32_t dyn_mask = 0u;
        uint32_t dyn_mask2 = 0u;
        if (gci.pDynamicState && gci.pDynamicState->pDynamicStates) {
            for (uint32_t ds_i = 0; ds_i < gci.pDynamicState->dynamicStateCount; ++ds_i) {
                switch (gci.pDynamicState->pDynamicStates[ds_i]) {
                    case VK_DYNAMIC_STATE_VIEWPORT:
                    case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:             dyn_mask |= (1u << 0u);  break;
                    case VK_DYNAMIC_STATE_SCISSOR:
                    case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:              dyn_mask |= (1u << 1u);  break;
                    case VK_DYNAMIC_STATE_LINE_WIDTH:                      dyn_mask |= (1u << 2u);  break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS:                      dyn_mask |= (1u << 3u);  break;
                    case VK_DYNAMIC_STATE_BLEND_CONSTANTS:                 dyn_mask |= (1u << 4u);  break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS:                    dyn_mask |= (1u << 5u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:            dyn_mask |= (1u << 6u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:              dyn_mask |= (1u << 7u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_REFERENCE:               dyn_mask |= (1u << 8u);  break;
                    case VK_DYNAMIC_STATE_CULL_MODE:                       dyn_mask |= (1u << 9u);  break;
                    case VK_DYNAMIC_STATE_FRONT_FACE:                      dyn_mask |= (1u << 10u); break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:              dyn_mask |= (1u << 11u); break;
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:     dyn_mask |= (1u << 12u); break;
                    case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:               dyn_mask |= (1u << 13u); break;
                    case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:              dyn_mask |= (1u << 14u); break;
                    case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:                dyn_mask |= (1u << 15u); break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE:        dyn_mask |= (1u << 16u); break;
                    case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:             dyn_mask |= (1u << 17u); has_dyn_stencil = true; break;
                    case VK_DYNAMIC_STATE_STENCIL_OP:                      dyn_mask |= (1u << 18u); has_dyn_stencil = true; break;
                    case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:       dyn_mask |= (1u << 19u); break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:               dyn_mask |= (1u << 20u); break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:        dyn_mask |= (1u << 21u); break;
                    case VK_DYNAMIC_STATE_LINE_STIPPLE_EXT:                dyn_mask |= (1u << 22u); break;
                    case VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT:          dyn_mask2 |= (1u << 0u); break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT:           dyn_mask2 |= (1u << 1u); break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT:    dyn_mask2 |= (1u << 2u); break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT:      dyn_mask2 |= (1u << 3u); break;
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT:                dyn_mask2 |= (1u << 4u); sp->has_dyn_vtx_input = true; break;
                    case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT:            dyn_mask2 |= (1u << 5u); break;
                    case VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR:       dyn_mask2 |= (1u << 6u); sp->has_vrs_state = true; break;
                    case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT:     dyn_mask2 |= (1u << 9u); break;
                    default: break;
                }
            }
        }
        sp->dyn_state_mask  = dyn_mask;
        sp->dyn_state_mask2 = dyn_mask2;

        if (gci.pVertexInputState && !sp->has_dyn_vtx_input) {
            sp->vtx_input.bindings.assign(gci.pVertexInputState->pVertexBindingDescriptions,
                                          gci.pVertexInputState->pVertexBindingDescriptions + gci.pVertexInputState->vertexBindingDescriptionCount);
            sp->vtx_input.attrs.assign(gci.pVertexInputState->pVertexAttributeDescriptions,
                                       gci.pVertexInputState->pVertexAttributeDescriptions + gci.pVertexInputState->vertexAttributeDescriptionCount);
            for (const auto& bd : sp->vtx_input.bindings) {
                if (bd.binding < SM_MAX_VTX_BINDINGS) {
                    sp->vtx_binding_strides[bd.binding] = bd.stride;
                    sp->used_vb_mask |= (1u << bd.binding);
                    if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
                        sp->vtx_inst_rate_mask |= (1u << bd.binding);
                }
            }
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pVertexInputState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                    const auto* dci = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(n);
                    for (uint32_t di = 0; di < dci->vertexBindingDivisorCount && dci->pVertexBindingDivisors; ++di) {
                        uint32_t b = dci->pVertexBindingDivisors[di].binding;
                        if (b < SM_MAX_VTX_BINDINGS) sp->vtx_input.divisors[b] = dci->pVertexBindingDivisors[di].divisor;
                    }
                }
            }
        }
        if (gci.pInputAssemblyState) {
            sp->topology     = gci.pInputAssemblyState->topology;
            sp->prim_restart = (gci.pInputAssemblyState->primitiveRestartEnable == VK_TRUE);
        }
        if (gci.pTessellationState && gci.pTessellationState->patchControlPoints > 0) {
            sp->patch_control_points = std::clamp(gci.pTessellationState->patchControlPoints, 1u, 32u);
        }
        if (gci.pRasterizationState) {
            sp->polygon_mode       = gci.pRasterizationState->polygonMode;
            sp->cull_mode          = gci.pRasterizationState->cullMode;
            sp->front_face         = gci.pRasterizationState->frontFace;
            sp->line_width         = std::max(1.0f, gci.pRasterizationState->lineWidth);
            sp->depth_clamp        = (gci.pRasterizationState->depthClampEnable == VK_TRUE);
            sp->depth_clip         = !sp->depth_clamp;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pRasterizationState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT) {
                    sp->depth_clip = (reinterpret_cast<const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(n)->depthClipEnable == VK_TRUE);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT) {
                    auto pm = reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(n)->provokingVertexMode;
                    sp->last_provoking_vertex = (pm == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT) {
                    const auto* ls = reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(n);
                    sp->line_rast_mode      = ls->lineRasterizationMode;
                    sp->line_stipple_enable = (ls->stippledLineEnable == VK_TRUE);
                    if (sp->line_stipple_enable) {
                        sp->line_stipple_factor  = std::clamp(ls->lineStippleFactor, 1u, 256u);
                        sp->line_stipple_pattern = ls->lineStipplePattern;
                    } else {
                        sp->line_stipple_factor  = 1u;
                        sp->line_stipple_pattern = 0xFFFFu;
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
                    const auto* dbri = reinterpret_cast<const VkDepthBiasRepresentationInfoEXT*>(n);
                    sp->depth_bias_repr  = dbri->depthBiasRepresentation;
                    sp->depth_bias_exact = (dbri->depthBiasExact == VK_TRUE);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT) {
                    const auto* crci = reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(n);
                    if (crci->conservativeRasterizationMode == VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT) {
                        sp->cons_rast_mode  = 1u;
                        sp->cons_over_extra = std::clamp(crci->extraPrimitiveOverestimationSize, 0.0f, 0.75f);
                    } else if (crci->conservativeRasterizationMode == VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT) {
                        sp->cons_rast_mode  = 2u;
                        sp->cons_over_extra = 0.0f;
                    }
                }
            }
            sp->rasterizer_discard = (gci.pRasterizationState->rasterizerDiscardEnable == VK_TRUE);
            sp->depth_bias_enable  = (gci.pRasterizationState->depthBiasEnable == VK_TRUE);
            sp->depth_bias_const   = gci.pRasterizationState->depthBiasConstantFactor;
            sp->depth_bias_clamp   = gci.pRasterizationState->depthBiasClamp;
            sp->depth_bias_slope   = gci.pRasterizationState->depthBiasSlopeFactor;
        }
        if (gci.pDepthStencilState) {
            sp->depth_test        = (gci.pDepthStencilState->depthTestEnable == VK_TRUE);
            sp->depth_write       = (gci.pDepthStencilState->depthWriteEnable == VK_TRUE);
            sp->depth_op          = gci.pDepthStencilState->depthCompareOp;
            sp->depth_bounds_test = (gci.pDepthStencilState->depthBoundsTestEnable == VK_TRUE);
            sp->min_depth_bounds  = gci.pDepthStencilState->minDepthBounds;
            sp->max_depth_bounds  = gci.pDepthStencilState->maxDepthBounds;
            sp->stencil_test      = (gci.pDepthStencilState->stencilTestEnable == VK_TRUE);
            sp->stencil_front     = gci.pDepthStencilState->front;
            sp->stencil_back      = gci.pDepthStencilState->back;
        }
        if (gci.pNext) {
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT) {
                    const auto* drci = reinterpret_cast<const VkPipelineDiscardRectangleStateCreateInfoEXT*>(n);
                    sp->discard_rect_enable = true;
                    sp->discard_rect_mode   = drci->discardRectangleMode;
                    sp->discard_rect_count  = std::min(drci->discardRectangleCount, 8u);
                    if (drci->pDiscardRectangles) {
                        for (uint32_t k = 0; k < sp->discard_rect_count; ++k)
                            sp->discard_rects[k] = drci->pDiscardRectangles[k];
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR) {
                    const auto* fsr = reinterpret_cast<const VkPipelineFragmentShadingRateStateCreateInfoKHR*>(n);
                    sp->has_vrs_state = true;
                    sp->vrs_w = std::clamp(fsr->fragmentSize.width, 1u, 4u);
                    sp->vrs_h = std::clamp(fsr->fragmentSize.height, 1u, 4u);
                    sp->vrs_comb[0] = fsr->combinerOps[0];
                    sp->vrs_comb[1] = fsr->combinerOps[1];
                } else if (n->sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR) {
                    const auto* rali = reinterpret_cast<const VkRenderingAttachmentLocationInfoKHR*>(n);
                    sp->has_rend_att_locs = true;
                    for (uint32_t k = 0; k < SM_MAX_MRT; ++k) sp->rend_att_locs[k] = k;
                    if (rali->pColorAttachmentLocations) {
                        uint32_t nc = std::min(rali->colorAttachmentCount, SM_MAX_MRT);
                        for (uint32_t k = 0; k < nc; ++k)
                            sp->rend_att_locs[k] = rali->pColorAttachmentLocations[k];
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR) {
                    const auto* riai = reinterpret_cast<const VkRenderingInputAttachmentIndexInfoKHR*>(n);
                    sp->has_rend_in_att_idxs = true;
                    for (uint32_t k = 0; k < SM_MAX_MRT; ++k) sp->rend_in_att_idxs[k] = k;
                    if (riai->pColorAttachmentInputIndices) {
                        uint32_t nc = std::min(riai->colorAttachmentCount, SM_MAX_MRT);
                        for (uint32_t k = 0; k < nc; ++k)
                            sp->rend_in_att_idxs[k] = riai->pColorAttachmentInputIndices[k];
                    }
                }
            }
        }
        if (gci.flags & VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR) {
            sp->has_vrs_state = true;
        }
        sp->dyn_state_mask = dyn_mask;
        for (uint32_t b = 0; b < SM_MAX_MRT; ++b) {
            sp->blend_enable[b]     = false;
            sp->color_write_mask[b] = 0u;
        }
        if (gci.pColorBlendState) {
            sp->logic_op_enable = (gci.pColorBlendState->logicOpEnable == VK_TRUE);
            sp->logic_op        = gci.pColorBlendState->logicOp;
            for (int k = 0; k < 4; ++k) sp->blend_constants[k] = gci.pColorBlendState->blendConstants[k];
            if (gci.pColorBlendState->attachmentCount > 0 && gci.pColorBlendState->pAttachments) {
                uint32_t nb = std::min(gci.pColorBlendState->attachmentCount, SM_MAX_MRT);
                for (uint32_t b = 0; b < nb; ++b) {
                    const auto& cb = gci.pColorBlendState->pAttachments[b];
                    sp->blend_enable[b]     = (cb.blendEnable == VK_TRUE);
                    sp->src_color_blend[b]  = cb.srcColorBlendFactor;
                    sp->dst_color_blend[b]  = cb.dstColorBlendFactor;
                    sp->color_blend_op[b]   = cb.colorBlendOp;
                    sp->src_alpha_blend[b]  = cb.srcAlphaBlendFactor;
                    sp->dst_alpha_blend[b]  = cb.dstAlphaBlendFactor;
                    sp->alpha_blend_op[b]   = cb.alphaBlendOp;
                    sp->color_write_mask[b] = cb.colorWriteMask;
                    if (cb.blendEnable == VK_TRUE &&
                        (sm_encode_blend_op(cb.colorBlendOp) >= 16u || sm_encode_blend_op(cb.alphaBlendOp) >= 16u)) {
                        sp->has_adv_blend = true;
                    }
                }
            }
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pColorBlendState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT) {
                    const auto* cw = reinterpret_cast<const VkPipelineColorWriteCreateInfoEXT*>(n);
                    if (cw->pColorWriteEnables) {
                        uint32_t nb = std::min(cw->attachmentCount, SM_MAX_MRT);
                        for (uint32_t b = 0; b < nb; ++b)
                            sp->color_write_enable[b] = (cw->pColorWriteEnables[b] == VK_TRUE);
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT) {
                    const auto* cba = reinterpret_cast<const VkPipelineColorBlendAdvancedStateCreateInfoEXT*>(n);
                    sp->adv_src_premul = (cba->srcPremultiplied == VK_TRUE);
                    sp->adv_dst_premul = (cba->dstPremultiplied == VK_TRUE);
                    sp->adv_overlap    = cba->blendOverlap;
                }
            }
        }
        if (gci.pViewportState) {
            if (gci.pViewportState->viewportCount > 0 && gci.pViewportState->pViewports) {
                sp->has_static_vp = true; sp->static_vp = gci.pViewportState->pViewports[0];
            }
            if (gci.pViewportState->scissorCount > 0 && gci.pViewportState->pScissors) {
                sp->has_static_scissor = true; sp->static_scissor = gci.pViewportState->pScissors[0];
            }
        }

        // Automatically lower Vertex, Tessellation (TCS/TES), Geometry, Task/Mesh & Fragment SPIR-V -> H20 Compute Shaders!
        SmShaderModule *vs_mod = nullptr, *tcs_mod = nullptr, *tes_mod = nullptr, *gs_mod = nullptr, *task_mod = nullptr, *mesh_mod = nullptr, *fs_mod = nullptr;
        std::vector<uint32_t> vs_inline_spv, tcs_inline_spv, tes_inline_spv, gs_inline_spv, task_inline_spv, mesh_inline_spv, fs_inline_spv;
        const VkSpecializationInfo *vs_spec = nullptr, *tcs_spec = nullptr, *tes_spec = nullptr, *gs_spec = nullptr, *task_spec = nullptr, *mesh_spec = nullptr, *fs_spec = nullptr;
        uint8_t gfx_bda_mode = 0u;
        for (uint32_t s = 0; s < gci.stageCount; ++s) {
            auto extract_inline = [&](const void* pNext, std::vector<uint32_t>& dst) {
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                        const auto* smci = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
                        gfx_bda_mode = std::max(gfx_bda_mode, sm_spirv_bda_write_mode(smci->pCode, smci->codeSize));
                        if (smci->pCode && smci->codeSize >= 4)
                            dst.assign(smci->pCode, smci->pCode + smci->codeSize / 4);
                        return;
                    }
                }
            };
            if (gci.pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) vs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, vs_inline_spv);
                vs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) tcs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, tcs_inline_spv);
                tcs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) tes_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, tes_inline_spv);
                tes_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) gs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, gs_inline_spv);
                gs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TASK_BIT_EXT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) task_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, task_inline_spv);
                task_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_MESH_BIT_EXT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) mesh_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, mesh_inline_spv);
                mesh_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) fs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, fs_inline_spv);
                fs_spec = gci.pStages[s].pSpecializationInfo;
            }
        }
        sp->bda_write_mode = std::max({gfx_bda_mode,
                                       vs_mod   ? vs_mod->bda_write_mode   : (uint8_t)0u,
                                       tcs_mod  ? tcs_mod->bda_write_mode  : (uint8_t)0u,
                                       tes_mod  ? tes_mod->bda_write_mode  : (uint8_t)0u,
                                       gs_mod   ? gs_mod->bda_write_mode   : (uint8_t)0u,
                                       task_mod ? task_mod->bda_write_mode : (uint8_t)0u,
                                       mesh_mod ? mesh_mod->bda_write_mode : (uint8_t)0u,
                                       fs_mod   ? fs_mod->bda_write_mode   : (uint8_t)0u});
        const std::vector<uint32_t>* vs_spv_ptr   = vs_mod   ? &vs_mod->spirv   : (!vs_inline_spv.empty()   ? &vs_inline_spv   : nullptr);
        const std::vector<uint32_t>* tcs_spv_ptr  = tcs_mod  ? &tcs_mod->spirv  : (!tcs_inline_spv.empty()  ? &tcs_inline_spv  : nullptr);
        const std::vector<uint32_t>* tes_spv_ptr  = tes_mod  ? &tes_mod->spirv  : (!tes_inline_spv.empty()  ? &tes_inline_spv  : nullptr);
        const std::vector<uint32_t>* gs_spv_ptr   = gs_mod   ? &gs_mod->spirv   : (!gs_inline_spv.empty()   ? &gs_inline_spv   : nullptr);
        const std::vector<uint32_t>* task_spv_ptr = task_mod ? &task_mod->spirv : (!task_inline_spv.empty() ? &task_inline_spv : nullptr);
        const std::vector<uint32_t>* mesh_spv_ptr = mesh_mod ? &mesh_mod->spirv : (!mesh_inline_spv.empty() ? &mesh_inline_spv : nullptr);
        const std::vector<uint32_t>* fs_spv_ptr   = fs_mod   ? &fs_mod->spirv   : (!fs_inline_spv.empty()   ? &fs_inline_spv   : nullptr);
        if (vs_spv_ptr) sp->vs_spv_hash = sm_tap_hash_spv(vs_spv_ptr->data(), vs_spv_ptr->size());
        if (fs_spv_ptr) sp->fs_spv_hash = sm_tap_hash_spv(fs_spv_ptr->data(), fs_spv_ptr->size());
        if (sp->has_dyn_vtx_input && vs_spv_ptr) sp->vs_dyn_orig_spv = *vs_spv_ptr;
        if (gci.pMultisampleState) {
            if (gci.pMultisampleState->rasterizationSamples != 0)
                sp->rasterization_samples = gci.pMultisampleState->rasterizationSamples;
            sp->alpha_to_one = (gci.pMultisampleState->alphaToOneEnable == VK_TRUE);
            if (gci.pMultisampleState->sampleShadingEnable == VK_TRUE &&
                gci.pMultisampleState->minSampleShading > 0.0f) {
                sp->sample_shading = true;
            }
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pMultisampleState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT) {
                    const auto* slci = reinterpret_cast<const VkPipelineSampleLocationsStateCreateInfoEXT*>(n);
                    sp->sample_locs_en = (slci->sampleLocationsEnable == VK_TRUE);
                    sp->sample_locs_per_px = slci->sampleLocationsInfo.sampleLocationsPerPixel;
                    uint32_t nsl = std::min(slci->sampleLocationsInfo.sampleLocationsCount, 4u);
                    if (slci->sampleLocationsInfo.pSampleLocations) {
                        for (uint32_t k = 0; k < nsl; ++k) {
                            sp->sample_locs[k][0] = slci->sampleLocationsInfo.pSampleLocations[k].x;
                            sp->sample_locs[k][1] = slci->sampleLocationsInfo.pSampleLocations[k].y;
                        }
                    }
                }
            }
        }
        if (!sp->sample_shading && fs_spv_ptr && fs_spv_ptr->size() >= 5 && (*fs_spv_ptr)[0] == 0x07230203u) {
            const auto& fw = *fs_spv_ptr;
            for (size_t p = 5; p < fw.size(); ) {
                uint32_t wc = fw[p] >> 16, op = fw[p] & 0xFFFFu;
                if (wc == 0 || p + wc > fw.size()) break;
                if (op == 17u && wc >= 2u && fw[p + 1] == 35u) { sp->sample_shading = true; break; } // OpCapability SampleRateShading
                if (op == 71u && wc >= 3u && fw[p + 2] == 17u) { sp->sample_shading = true; break; } // OpDecorate Sample
                if (op == 71u && wc >= 4u && fw[p + 2] == 11u && (fw[p + 3] == 18u || fw[p + 3] == 19u)) { sp->sample_shading = true; break; } // BuiltIn SampleId / SamplePosition
                if (op == 54u) break; // OpFunction
                p += wc;
            }
        }

        auto pend = std::make_unique<SmPendingGfxCompile>();
        if (vs_spv_ptr)   pend->vs_spv   = *vs_spv_ptr;
        if (tcs_spv_ptr)  pend->tcs_spv  = *tcs_spv_ptr;
        if (tes_spv_ptr)  pend->tes_spv  = *tes_spv_ptr;
        if (gs_spv_ptr)   pend->gs_spv   = *gs_spv_ptr;
        if (task_spv_ptr) pend->task_spv = *task_spv_ptr;
        if (mesh_spv_ptr) pend->mesh_spv = *mesh_spv_ptr;
        if (fs_spv_ptr)   pend->fs_spv   = *fs_spv_ptr;
        pend->vs_spec.assign(vs_spec);
        pend->tcs_spec.assign(tcs_spec);
        pend->tes_spec.assign(tes_spec);
        pend->gs_spec.assign(gs_spec);
        pend->task_spec.assign(task_spec);
        pend->mesh_spec.assign(mesh_spec);
        pend->fs_spec.assign(fs_spec);
        pend->has_dyn_stencil = has_dyn_stencil;
        if (fs_spv_ptr) {
            pend->fs_hints.stencil_en      = sp->stencil_test || has_dyn_stencil;
            pend->fs_hints.depth_test_en   = sp->depth_test || ((dyn_mask & (1u << 13u)) != 0u);
            pend->fs_hints.depth_write_en  = (sp->depth_write && sp->depth_test) || ((dyn_mask & ((1u << 13u) | (1u << 14u))) != 0u);
            pend->fs_hints.depth_bounds_en = sp->depth_bounds_test || ((dyn_mask & (1u << 16u)) != 0u);
            pend->fs_hints.logic_op_en     = sp->logic_op_enable;
            pend->fs_hints.line_stipple = sp->line_stipple_enable;
            pend->fs_hints.line_smooth  = (sp->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT);
            pend->fs_hints.logic_op    = (uint32_t)sp->logic_op;
            pend->fs_hints.alpha_to_one      = sp->alpha_to_one;
            pend->fs_hints.has_discard_rects = sp->discard_rect_enable || ((dyn_mask2 & (2u | 4u)) != 0u);
            pend->fs_hints.enable_pstats_bda = dev->has_bda;
            bool rp_has_vrs = false;
            if (gci.renderPass != VK_NULL_HANDLE) {
                auto* rp = from_h<SmRenderPass>(gci.renderPass);
                const SmSubpassDesc* spd_sp = (gci.subpass < rp->subpasses.size()) ? &rp->subpasses[gci.subpass] : nullptr;
                if (spd_sp && spd_sp->vrs_attach_idx >= 0) rp_has_vrs = true;
            }
            pend->fs_hints.has_adv_blend = sp->has_adv_blend;
            pend->fs_hints.has_vrs = sp->has_vrs_state || rp_has_vrs || ((dyn_mask2 & (1u << 6u)) != 0u);
            pend->fs_hints.has_wave_a2_m4 = (sp->cons_rast_mode != 0u) || sp->sample_locs_en ||
                                            ((dyn_mask2 & ((1u << 5u) | (1u << 9u))) != 0u) ||
                                            pend->fs_hints.has_vrs || pend->fs_hints.has_adv_blend;
            const bool dyn_lr_flex = (gci.renderPass == VK_NULL_HANDLE) && (dev->has_dyn_rend_local_read || sp->has_rend_att_locs);
            bool any_pipe_blend = false;
            for (uint32_t b = 0; b < SM_MAX_MRT; ++b) if (sp->blend_enable[b]) any_pipe_blend = true;
            for (uint32_t b = 0; b < SM_MAX_MRT; ++b) {
                pend->fs_hints.blend_en[b]   = dyn_lr_flex ? any_pipe_blend : sp->blend_enable[b];
                pend->fs_hints.write_mask[b] = dyn_lr_flex ? 0xFu : sp->color_write_mask[b];
            }
            if (gci.renderPass != VK_NULL_HANDLE) {
                auto* rp = from_h<SmRenderPass>(gci.renderPass);
                const SmSubpassDesc* spd_sp = (gci.subpass < rp->subpasses.size()) ? &rp->subpasses[gci.subpass] : nullptr;
                uint32_t nc = spd_sp ? spd_sp->color_attach_count : rp->color_attach_count;
                for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
                    int idx = (r < nc) ? (spd_sp ? spd_sp->color_attach_idxs[r] : rp->color_attach_idxs[r]) : -1;
                    if (idx >= 0 && idx < (int)rp->attachments.size() && rp->attachments[idx].format != VK_FORMAT_UNDEFINED) {
                        pend->fs_hints.rt_fmt[r] = (int)sm_format_code(rp->attachments[idx].format);
                    } else {
                        pend->fs_hints.write_mask[r] = 0u;
                        pend->fs_hints.blend_en[r]   = false;
                    }
                }
            } else if (gci.pNext && !dyn_lr_flex) {
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                        const auto* prci = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
                        for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
                            if (r < prci->colorAttachmentCount && prci->pColorAttachmentFormats &&
                                prci->pColorAttachmentFormats[r] != VK_FORMAT_UNDEFINED) {
                                pend->fs_hints.rt_fmt[r] = (int)sm_format_code(prci->pColorAttachmentFormats[r]);
                            } else {
                                pend->fs_hints.write_mask[r] = 0u;
                                pend->fs_hints.blend_en[r]   = false;
                            }
                        }
                    }
                }
            }
        }
        // Populate pipe_dyn_ubos UNCONDITIONALLY (including depth-only / shadow-only pipelines with no FS!)
        // from the PipelineLayout's snapshotted app_dsl_dyn_ubos (safe even if app destroyed the DSLs!).
        if (sp->layout) {
            for (uint32_t s = 0; s < sp->layout->app_dsl_dyn_ubos.size(); ++s) {
                for (auto du : sp->layout->app_dsl_dyn_ubos[s]) {
                    du.set = s;
                    pend->pipe_dyn_ubos.push_back(du);
                }
            }
        }
        sp->pending = std::move(pend);
        sp->gfx_compiled.store(false, std::memory_order_release);
        static const bool kEagerPipe = (sm_config().eager_pipe);
        if (kEagerPipe) sm_ensure_gfx_pipe_compiled(dev, sp);
        else            sm_enqueue_async_compile(dev, sp, 0u);
        outs[i] = to_h<VkPipeline>(sp);
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_gfx_pipe(outs[i], &gci);
    }
    return VK_SUCCESS;
}

static void sm_release_pipeline(SmDevice* dev, SmPipeline* sp) {
    if (!sp) return;
    if (sp->ref_cnt.fetch_sub(1u, std::memory_order_acq_rel) != 1u) return;
    if (sp->real_compute_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->real_compute_pipe, nullptr);
    if (sp->vs_comp_pipe && !sp->vs_pipe_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
    if (sp->vs_quad_fuse_pipe && !sp->vs_quad_fuse_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_quad_fuse_pipe, nullptr);
    if (sp->tcs_comp_pipe)     dev->fn.DestroyPipeline(dev->real_dev, sp->tcs_comp_pipe, nullptr);
    if (sp->tes_comp_pipe)     dev->fn.DestroyPipeline(dev->real_dev, sp->tes_comp_pipe, nullptr);
    if (sp->gs_comp_pipe)      dev->fn.DestroyPipeline(dev->real_dev, sp->gs_comp_pipe, nullptr);
    if (sp->task_comp_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->task_comp_pipe, nullptr);
    if (sp->mesh_comp_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->mesh_comp_pipe, nullptr);
    if (sp->rt_comp_layout)    dev->fn.DestroyPipelineLayout(dev->real_dev, sp->rt_comp_layout, nullptr);
    if (!sp->fs_pipe_cached) {
        if (sp->fs_comp_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);
        if (sp->fs_pers_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_pers_pipe, nullptr);
        if (sp->fs_quad_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_pipe, nullptr);
        if (sp->fs_quad_inline_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_inline_pipe, nullptr);
        if (sp->fs_fused_blend_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_fused_blend_pipe, nullptr);
        for (int v = 0; v < 32; ++v)
            if (sp->fs_m4_vars[v])   dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_vars[v], nullptr);
        if (sp->fs_m4_mod)           dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_mod, nullptr);
        if (sp->fs_mode5_atest_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_mode5_atest_pipe, nullptr);
        if (sp->fs_comp_mod)         dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_comp_mod, nullptr);
    }
    if (sp->vsfs_quad_pipe && sp->vsfs_quad_pipe != reinterpret_cast<VkPipeline>((uintptr_t)1))
        dev->fn.DestroyPipeline(dev->real_dev, sp->vsfs_quad_pipe, nullptr);
    if (sp->vs_nobind_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->vs_nobind_pipe, nullptr);
    if (sp->fs_nobind_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->fs_nobind_pipe, nullptr);
    for (auto& kv : sp->dyn_vs_cache) {
        if (kv.second.pipe) dev->fn.DestroyPipeline(dev->real_dev, kv.second.pipe, nullptr);
    }
    sp->dyn_vs_cache.clear();
    if (sp->layout)            sm_release_pipeline_layout(dev, sp->layout);
    delete sp;
}

VKAPI_ATTR void VKAPI_CALL sm_DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks*) {
    if (!p) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_PIPE, (uint64_t)(uintptr_t)p);
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sp = from_h<SmPipeline>(p);
    sp->destroyed.store(true, std::memory_order_release);
    sm_release_pipeline(dev, sp);
}

