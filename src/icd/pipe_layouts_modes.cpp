// pipe_layouts_modes.cpp — Pipeline layouts, RenderPass, Framebuffer, stats, and mode pipeline creation
#include "pipe_local.h"
#include "smrast/common/host_quota.h"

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
            if (dev->dsl_is_desc_buf.count(pl->app_dsls[s])) pl->uses_desc_buf = true;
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
    const bool use_db_dsls = (pl->uses_desc_buf && dev->has_descriptor_buffer && dev->rast.vs_int_db_dsl != VK_NULL_HANDLE);
    auto vs_dsls = pl->app_dsls; vs_dsls.push_back(use_db_dsls ? dev->rast.vs_int_db_dsl : dev->rast.vs_int_dsl);
    if (!use_db_dsls && dev->rast.has_bindless && dev->rast.bindless_dsl && pl->sm_set_index < 15u)
        vs_dsls.push_back(dev->rast.bindless_dsl);
    VkPipelineLayoutCreateInfo vci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)vs_dsls.size(), vs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    r = dev->fn.CreatePipelineLayout(dev->real_dev, &vci, nullptr, &pl->sm_vs_layout);
    if (r != VK_SUCCESS) { sm_release_pipeline_layout(dev, pl); return r; }

    auto gs_dsls = pl->app_dsls; gs_dsls.push_back(use_db_dsls ? dev->rast.gs_int_db_dsl : dev->rast.gs_int_dsl);
    VkPipelineLayoutCreateInfo gci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)gs_dsls.size(), gs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    r = dev->fn.CreatePipelineLayout(dev->real_dev, &gci, nullptr, &pl->sm_gs_layout);
    if (r != VK_SUCCESS) { sm_release_pipeline_layout(dev, pl); return r; }

    auto fs_dsls = pl->app_dsls; fs_dsls.push_back(use_db_dsls ? dev->rast.fs_int_db_dsl : dev->rast.fs_int_dsl);
    if (!use_db_dsls && dev->rast.has_bindless && dev->rast.bindless_dsl && pl->sm_set_index < 15u)
        fs_dsls.push_back(dev->rast.bindless_dsl);
    VkPipelineLayoutCreateInfo fci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)fs_dsls.size(), fs_dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    r = dev->fn.CreatePipelineLayout(dev->real_dev, &fci, nullptr, &pl->sm_fs_layout);
    if (r != VK_SUCCESS) { sm_release_pipeline_layout(dev, pl); return r; }
    if (use_db_dsls) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->db_pipeline_layouts.insert(pl->sm_vs_layout);
        dev->db_pipeline_layouts.insert(pl->sm_gs_layout);
        dev->db_pipeline_layouts.insert(pl->sm_fs_layout);
    }

    *out = to_h<VkPipelineLayout>(pl);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_pipe_layout(*out, ci);
    return VK_SUCCESS;
}
void sm_release_pipeline_layout(SmDevice* dev, SmPipelineLayout* pl) {
    if (!pl) return;
    if (pl->ref_cnt.fetch_sub(1, std::memory_order_acq_rel) != 1u) return;
    if (pl->real_layout)  dev->fn.DestroyPipelineLayout(dev->real_dev, pl->real_layout, nullptr);
    if (pl->uses_desc_buf) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->db_pipeline_layouts.erase(pl->sm_vs_layout);
        dev->db_pipeline_layouts.erase(pl->sm_gs_layout);
        dev->db_pipeline_layouts.erase(pl->sm_fs_layout);
    }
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
        } else if ((op == 16u || op == 331u) && wc >= 6u && words[i + 2] == 38u) { // OpExecutionMode / OpExecutionModeId LocalSizeId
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
                if (sm_outline_3d_image_query_levels(patched)) { p_mod = true; }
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
                        if (sm_outline_3d_image_query_levels(patched)) { p_mod = true; }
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
        if (sm_config().pipe_stats) m.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        VkResult r = sm_create_compute_pipelines_cached(dev, use_cache, 1, &m, &rp);
        if (r == VK_SUCCESS && use_cache == dev->internal_pipe_cache) sm_note_pcache_dirty(dev);
        if (tmp_sm) dev->fn.DestroyShaderModule(dev->real_dev, tmp_sm, nullptr);
        if (r != VK_SUCCESS) return r;
        if (sm_config().pipe_stats) sm_dump_pipe_stats(dev, rp, "APP_CS", i, 0u);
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

static size_t sm_nv_pcache_max_bytes() { return (size_t)sm_config().pcache_max_mb * 1024ull * 1024ull; }

static std::string sm_format_drv_ver(const SmDeviceCapabilities& caps) {
    if (caps.driver_ver.valid) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%u.%u.%u", caps.driver_ver.major, caps.driver_ver.minor, caps.driver_ver.patch);
        return buf;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%x", caps.driver_version);
    return buf;
}

static std::string sm_get_nv_pcache_path(const SmDevice* dev, bool* out_ephemeral = nullptr) {
    const auto root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
    if (out_ephemeral) *out_ephemeral = root.is_ephemeral;
    if (dev && dev->pd) {
        return smrast::common::make_icd_pcache_path(
            root.dir, sm_get_compiler_abi_tag(),
            dev->pd->caps.vendor_id, dev->pd->caps.cc_major, dev->pd->caps.cc_minor,
            sm_format_drv_ver(dev->pd->caps), dev->pd->props.pipelineCacheUUID);
    }
    static const uint8_t kZeroUuid[16]{};
    return smrast::common::make_icd_pcache_path(root.dir, sm_get_compiler_abi_tag(), 0u, 0u, 0u, "0", kZeroUuid);
}

void sm_load_internal_pipe_cache(SmDevice* dev) {
    if (!dev || !dev->fn.CreatePipelineCache) return;
    bool pcache_eph = false;
    const std::string pcache_path = sm_get_nv_pcache_path(dev, &pcache_eph);
    if (pcache_eph && dev->pd && (dev->pd->caps.vendor_id == 0x10deu && dev->pd->caps.driver_ver.valid && dev->pd->caps.driver_ver.major < 550u)) {
        static std::once_flag w_once;
        std::call_once(w_once, [&]() {
            fprintf(stderr, "[SmRast] WARN: using ephemeral shader cache '%s' on slow-JIT driver; set SMRAST_SHADER_CACHE_DIR to a persistent path\n", pcache_path.c_str());
        });
    }
    std::vector<uint8_t> init_data;
    const size_t max_bytes = sm_nv_pcache_max_bytes();
    struct stat init_st{};
    bool oversized = false;
    const bool loaded = smrast::common::read_file_bounded(pcache_path, max_bytes, init_data, &init_st, &oversized);
    if (oversized) {
        fprintf(stderr, "[SmRast] WARN: internal pcache '%s' exceeds %zu MiB cap; starting fresh in-memory cache\n",
                pcache_path.c_str(), max_bytes >> 20);
    }
    VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
                                  init_data.size(), init_data.empty() ? nullptr : init_data.data()};
    if (dev->fn.CreatePipelineCache(dev->real_dev, &pci, nullptr, &dev->internal_pipe_cache) != VK_SUCCESS) {
        pci.initialDataSize = 0;
        pci.pInitialData = nullptr;
        dev->fn.CreatePipelineCache(dev->real_dev, &pci, nullptr, &dev->internal_pipe_cache);
        dev->pcache_last_saved_sz.store(0u, std::memory_order_relaxed);
    } else {
        dev->pcache_last_saved_sz.store(init_data.size(), std::memory_order_relaxed);
        if (loaded) {
            dev->pcache_state.record_stat(init_st);
            dev->pcache_state.last_fp = smrast::common::fingerprint_blob(init_data.data(), init_data.size());
        }
    }
    const uint64_t now_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    dev->pcache_last_save_ns.store(now_ns, std::memory_order_relaxed);
    sm_write_icd_telemetry(dev);
}

VkResult sm_create_compute_pipelines_cached(SmDevice* dev, VkPipelineCache cache, uint32_t count,
                                            const VkComputePipelineCreateInfo* cis, VkPipeline* out) {
    if (!dev || !dev->fn.CreateComputePipelines) return VK_ERROR_INITIALIZATION_FAILED;
#ifdef VK_EXT_descriptor_buffer
    std::vector<VkComputePipelineCreateInfo> patched_cis;
    if (dev->has_descriptor_buffer && cis && count > 0u) {
        bool any_db = false;
        {
            std::lock_guard<std::mutex> dlk(dev->mtx);
            for (uint32_t i = 0; i < count; ++i) {
                if (dev->db_pipeline_layouts.count(cis[i].layout)) { any_db = true; break; }
            }
        }
        if (any_db) {
            patched_cis.assign(cis, cis + count);
            for (uint32_t i = 0; i < count; ++i)
                patched_cis[i].flags |= VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            cis = patched_cis.data();
        }
    }
#endif
    if (cache != VK_NULL_HANDLE && cache == dev->internal_pipe_cache) {
        std::shared_lock<std::shared_mutex> rlk(dev->internal_pcache_rw_mtx);
        return dev->fn.CreateComputePipelines(dev->real_dev, cache, count, cis, nullptr, out);
    }
    return dev->fn.CreateComputePipelines(dev->real_dev, cache, count, cis, nullptr, out);
}

void sm_save_internal_pipe_cache(SmDevice* dev, bool try_lock_only) {
    if (!dev || !dev->internal_pipe_cache || !dev->fn.GetPipelineCacheData) return;
    if (dev->pcache_dirty_cnt.load(std::memory_order_relaxed) == dev->pcache_saved_cnt.load(std::memory_order_relaxed))
        return;
    std::unique_lock<std::mutex> slk(dev->pcache_save_mtx, std::defer_lock);
    if (try_lock_only) { if (!slk.try_lock()) return; }
    else { slk.lock(); }
    uint32_t cur_dirty = dev->pcache_dirty_cnt.load(std::memory_order_relaxed);
    if (cur_dirty == dev->pcache_saved_cnt.load(std::memory_order_relaxed)) return;

    const size_t max_bytes = sm_nv_pcache_max_bytes();
    const std::string pcache_path = sm_get_nv_pcache_path(dev);
    // Fast skip for mid-run opportunistic flushes (try_lock_only=true):
    // query only the cache size (~1 us) instead of copying & fsyncing a 300+ MiB cache every time
    // warm pipelines hit an unchanged VkPipelineCache. Final DestroyDevice/atexit flush (try_lock_only=false)
    // always performs the full atomic merge + save.
    const size_t prev_saved_sz = dev->pcache_last_saved_sz.load(std::memory_order_relaxed);
    if (prev_saved_sz > 0u && dev->pcache_state.has_stat) {
        size_t cur_sz = 0u;
        VkResult qres = VK_ERROR_UNKNOWN;
        {
            std::unique_lock<std::shared_mutex> wlk(dev->internal_pcache_rw_mtx);
            qres = dev->fn.GetPipelineCacheData(dev->real_dev, dev->internal_pipe_cache, &cur_sz, nullptr);
        }
        if (qres == VK_SUCCESS && cur_sz == prev_saved_sz) {
            struct stat cur_st{};
            if (stat(pcache_path.c_str(), &cur_st) == 0 && dev->pcache_state.matches_stat(cur_st)) {
                const uint64_t now_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count();
                dev->pcache_saved_cnt.store(cur_dirty, std::memory_order_relaxed);
                dev->pcache_last_save_ns.store(now_ns, std::memory_order_relaxed);
                return;
            }
        }
    }
    auto load_cur = [&](std::vector<uint8_t>& out, bool& oversized) -> bool {
        std::unique_lock<std::shared_mutex> wlk(dev->internal_pcache_rw_mtx);
        size_t sz = 0;
        if (dev->fn.GetPipelineCacheData(dev->real_dev, dev->internal_pipe_cache, &sz, nullptr) != VK_SUCCESS || sz == 0)
            return false;
        if (sz > max_bytes) { oversized = true; return false; }
        out.resize(sz);
        if (dev->fn.GetPipelineCacheData(dev->real_dev, dev->internal_pipe_cache, &sz, out.data()) != VK_SUCCESS || sz == 0)
            return false;
        out.resize(sz);
        return true;
    };
    auto merge_disk = [&](const uint8_t* data, size_t len) -> bool {
        if (!dev->fn.MergePipelineCaches || !dev->fn.CreatePipelineCache || !dev->fn.DestroyPipelineCache) return false;
        VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, len, data};
        VkPipelineCache disk_cache = VK_NULL_HANDLE;
        if (dev->fn.CreatePipelineCache(dev->real_dev, &pci, nullptr, &disk_cache) != VK_SUCCESS || !disk_cache)
            return false;
        VkResult mr;
        {
            std::unique_lock<std::shared_mutex> wlk(dev->internal_pcache_rw_mtx);
            mr = dev->fn.MergePipelineCaches(dev->real_dev, dev->internal_pipe_cache, 1u, &disk_cache);
        }
        dev->fn.DestroyPipelineCache(dev->real_dev, disk_cache, nullptr);
        return mr == VK_SUCCESS;
    };
    const auto res = smrast::common::save_pcache_atomic_merged(
        pcache_path, max_bytes, dev->pcache_state, load_cur, merge_disk, /*do_fsync=*/true);
    const uint64_t now_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (res.oversized) {
        fprintf(stderr, "[SmRast] WARN: internal pcache exceeded %zu MiB cap; keeping prior file untouched\n", max_bytes >> 20);
        dev->pcache_saved_cnt.store(cur_dirty, std::memory_order_relaxed);
        dev->pcache_last_save_ns.store(now_ns, std::memory_order_relaxed);
    } else if (res.saved || res.unchanged) {
        if (res.saved) dev->pcache_last_saved_sz.store(res.bytes_written, std::memory_order_relaxed);
        dev->pcache_saved_cnt.store(cur_dirty, std::memory_order_relaxed);
        dev->pcache_last_save_ns.store(now_ns, std::memory_order_relaxed);
    }
}

static std::once_flag g_sm_atexit_post_compile_once;
static void sm_stop_all_async_compilers_at_exit();

void sm_note_pcache_dirty(SmDevice* dev) {
    if (!dev) return;
    const uint32_t d = dev->pcache_dirty_cnt.fetch_add(1u, std::memory_order_relaxed) + 1u;
    std::call_once(g_sm_atexit_post_compile_once, []() {
        std::atexit(sm_stop_all_async_compilers_at_exit);
    });
    if (dev->internal_pipe_cache == VK_NULL_HANDLE || g_sm_process_exiting.load(std::memory_order_acquire)) return;
    const uint32_t sv = dev->pcache_saved_cnt.load(std::memory_order_relaxed);
    const uint32_t step = (dev->pcache_last_saved_sz.load(std::memory_order_relaxed) >= (64ull << 20)) ? 256u : 64u;
    bool due = (d >= sv + step);
    if (!due && d > sv) {
        const uint64_t now_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const uint64_t prev_ns = dev->pcache_last_save_ns.load(std::memory_order_relaxed);
        due = (now_ns >= prev_ns + 30000000000ull);
    }
    if (due && dev->async_workers.empty()) sm_save_internal_pipe_cache(dev, /*try_lock_only=*/true);
}



bool sm_pipe_may_use_m4(const SmPipeline* sp) {
    if (!sp) return false;
    if (sp->fs_writes_depth || sp->fs_has_discard || sp->stencil_test || sp->line_stipple_enable || sp->logic_op_enable ||
        sp->fs_hints_copy.has_wave_a2_m4 || sp->fs_hints_copy.has_vrs || sp->fs_hints_copy.has_adv_blend ||
        sp->fs_sem.has_fragment_interlock || sp->fs_sem.has_post_depth_coverage ||
        sp->fs_sem.has_side_effects()) return true;
    if ((sp->dyn_state_mask & (1u << 17u)) != 0u) return true;
    if ((sp->dyn_state_mask & (1u << 22u)) != 0u) return true;
    if ((sp->dyn_state_mask2 & ((1u << 5u) | (1u << 6u) | (1u << 9u))) != 0u) return true;
    for (uint32_t b = 0; b < SM_MAX_MRT; ++b) if (sp->blend_enable[b]) return true;
    return false;
}

uint32_t sm_m4_var_mask(bool eff_stest, bool has_stn_buf, bool eff_dwrite, bool eff_dtest, bool eff_db, bool has_dep, uint32_t extra_cfg, bool pstats_en) {
    static const bool kNoM4Spec = (false);
    const uint32_t pb = pstats_en ? 32u : 0u;
    if (kNoM4Spec) return 31u | pb;
    uint32_t msaa_m = 0u;
    if (extra_cfg & 0x01000000u) {
        if (extra_cfg & 0x04000000u)
            msaa_m = ((extra_cfg & 0x12000000u) == 0x10000000u) ? 2u : 3u;
        else
            msaa_m = 1u;
    }
    uint32_t m = (msaa_m << 3u) | pb;
    if (!has_dep) return m;
    return m | ((eff_stest && has_stn_buf) ? 1u : 0u) | (eff_dwrite ? 2u : 0u) | ((eff_dtest || eff_db) ? 4u : 0u);
}

void sm_enqueue_async_compile(SmDevice* dev, SmPipeline* sp, uint8_t kind) {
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
        if (dev->real_dev && dev->fn.DeviceWaitIdle) {
            dev->fn.DeviceWaitIdle(dev->real_dev);
        }
    }
}

__attribute__((destructor))
static void sm_icd_dso_destructor() {
    sm_stop_all_async_compilers_at_exit();
}

void sm_write_icd_telemetry(const SmDevice* dev) {
    if (!dev) return;
    const char* tp = std::getenv("SMRAST_ICD_TELEMETRY_FILE");
    if (!tp || !tp[0]) return;
    const auto root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
    smrast::common::IcdTelemetry t{};
    t.ptx_jit_ms = dev->hopper.ptx_jit_ms;
    t.ptx_cubin_hits = dev->hopper.ptx_cubin_hits.load(std::memory_order_relaxed);
    t.ptx_cubin_misses = dev->hopper.ptx_cubin_misses.load(std::memory_order_relaxed);
    t.dropped_draws = dev->stat_dropped_draws.load(std::memory_order_relaxed);
    t.tcs_fail_count = dev->stat_tcs_fail.load(std::memory_order_relaxed);
    t.compiler_abi = sm_get_compiler_abi_tag();
    t.shader_cache_dir = root.dir;
    t.shader_cache_ephemeral = root.is_ephemeral;
    smrast::common::write_icd_telemetry_file(tp, t);
}

static void sm_maybe_abort_strict_no_drop(const SmDevice* dev, const char* reason, uint64_t cnt) {
    if (!sm_config().strict_no_drop) return;
    sm_write_icd_telemetry(dev);
    const char* tel = std::getenv("SMRAST_ICD_TELEMETRY_FILE");
    const bool force_abort = (std::getenv("SMRAST_STRICT_NO_DROP_ABORT") != nullptr && std::atoi(std::getenv("SMRAST_STRICT_NO_DROP_ABORT")) != 0);
    if (!tel || !tel[0] || force_abort) {
        fprintf(stderr, "[SmRast FATAL] SMRAST_STRICT_NO_DROP=1 aborting on %s (count=%llu)\n",
                reason ? reason : "unknown", (unsigned long long)cnt);
        fflush(stderr);
        std::_Exit(17);
    }
}

void sm_record_dropped_draw(SmDevice* dev, const char* reason) {
    if (!dev) return;
    const uint64_t n = dev->stat_dropped_draws.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    if (n <= 8ull || (n % 64ull) == 0ull || sm_config().strict_no_drop) sm_write_icd_telemetry(dev);
    sm_maybe_abort_strict_no_drop(dev, reason, n);
}

void sm_record_tcs_fail(SmDevice* dev, const char* reason) {
    if (!dev) return;
    const uint64_t n = dev->stat_tcs_fail.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    if (n <= 8ull || (n % 64ull) == 0ull || sm_config().strict_no_drop) sm_write_icd_telemetry(dev);
    sm_maybe_abort_strict_no_drop(dev, reason, n);
}

void sm_start_async_compiler(SmDevice* dev) {
    if (!dev) return;
    std::call_once(g_sm_atexit_once, []() {
        std::atexit(sm_stop_all_async_compilers_at_exit);
    });
    {
        std::lock_guard<std::mutex> lk(g_sm_live_devs_mtx);
        if (std::find(g_sm_live_devs.begin(), g_sm_live_devs.end(), dev) == g_sm_live_devs.end())
            g_sm_live_devs.push_back(dev);
    }
    static const bool kNoAsync = (sm_config().no_async_compile);
    if (kNoAsync) return;
    const uint32_t n_workers = smrast::common::select_async_compile_workers(
        smrast::common::cached_host_quota().effective_cpus, sm_config().async_compile_workers);
    dev->async_stop = false;
    dev->async_workers.reserve(n_workers);
    for (uint32_t i = 0; i < n_workers; ++i) {
        dev->async_workers.emplace_back([dev]() {
            for (;;) {
                SmDevice::SmAsyncCompileJob job{};
                {
                    std::unique_lock<std::mutex> lk(dev->async_mtx);
                    dev->async_cv.wait(lk, [dev]() { return dev->async_stop || dev->async_drain_on_stop || !dev->async_q.empty(); });
                    if (dev->async_stop) return;
                    if (dev->async_drain_on_stop && dev->async_q.empty()) return;
                    job = dev->async_q.front();
                    dev->async_q.pop_front();
                }
                SmPipeline* sp = job.sp;
                if (sp && !sp->destroyed.load(std::memory_order_acquire) && !g_sm_process_exiting.load(std::memory_order_acquire)) {
                    if (job.kind == 0u) {
                        sm_ensure_gfx_pipe_compiled(dev, sp);
                        if (sm_config().eager_mode_variants &&
                            !sp->destroyed.load(std::memory_order_acquire) && !g_sm_process_exiting.load(std::memory_order_acquire) &&
                            sp->fs_comp_pipe != VK_NULL_HANDLE && sp->fs_comp_mod != VK_NULL_HANDLE) {
                            sm_get_fs_mode_pipe(dev, sp, 1u, false);
                            if (sm_pipe_may_use_m4(sp) && (sp->fs_fused_blend_ok || sp->fs_fused_depth_ok) && !sp->destroyed.load(std::memory_order_acquire)) {
                                sm_get_fs_m4_pipe(dev, sp, 4u, false);
                            }
                            if (sp->fs_mode5_atest_ok && !sp->destroyed.load(std::memory_order_acquire)) {
                                sm_get_fs_mode_pipe(dev, sp, 5u, false);
                            }
                        }
                    } else if (job.kind >= 1u && job.kind <= 4u) {
                        sm_get_fs_mode_pipe(dev, sp, job.kind, false);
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
                    const bool big_pcache = (dev->pcache_last_saved_sz.load(std::memory_order_relaxed) >= (32ull << 20));
                    const uint32_t save_step = big_pcache ? 256u : 128u;
                    bool save_due = (d >= s + save_step);
                    if (!save_due && q_empty && d > s) {
                        const uint64_t now_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                        const uint64_t prev_ns = dev->pcache_last_save_ns.load(std::memory_order_relaxed);
                        const uint64_t idle_ns = big_pcache ? 30000000000ull : 2000000000ull;
                        save_due = (now_ns >= prev_ns + idle_ns);
                    }
                    if (save_due && !g_sm_process_exiting.load(std::memory_order_acquire)) {
                        sm_save_internal_pipe_cache(dev, true);
                    }
                }
                if (sp) sm_release_pipeline(dev, sp);
            }
        });
    }
}

static void sm_stop_async_compiler_impl(SmDevice* dev, bool force_drain) {
    if (!dev) return;
    {
        std::lock_guard<std::mutex> lk(g_sm_live_devs_mtx);
        g_sm_live_devs.erase(std::remove(g_sm_live_devs.begin(), g_sm_live_devs.end(), dev), g_sm_live_devs.end());
    }
    {
        std::lock_guard<std::mutex> lk(dev->async_mtx);
        if ((force_drain || sm_config().eager_mode_variants) && !g_sm_process_exiting.load(std::memory_order_acquire))
            dev->async_drain_on_stop = true;
        else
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

void sm_stop_async_compiler(SmDevice* dev) {
    sm_stop_async_compiler_impl(dev, false);
}

extern "C" __attribute__((visibility("default"))) void smrast_icd_shutdown_async_and_save_pcache(VkDevice device, int drain_queue) {
    auto* dev = reinterpret_cast<SmDevice*>(device);
    if (!dev) return;
    sm_stop_async_compiler_impl(dev, drain_queue != 0);
    sm_save_internal_pipe_cache(dev, /*try_lock_only=*/false);
    sm_write_icd_telemetry(dev);
}

// v1.5 Specialization-Constant FS Mode Helper (0=Non-Persistent Tile/VisBuf, 1=Persistent WS, 2=Dedicated Fused-Quad)
static smrast::ShaderTelemetryCollector& sm_shader_telemetry() {
    static smrast::ShaderTelemetryCollector col;
    static std::once_flag init_once;
    std::call_once(init_once, []() {
        if (!sm_config().shader_stats_json.empty()) {
            col.set_json_path(sm_config().shader_stats_json);
        }
    });
    return col;
}

void sm_print_shader_stats_summary() {
    if (!sm_config().pipe_stats) return;
    auto sum = sm_shader_telemetry().summarize();
    if (sum.total_shaders == 0u) return;
    fprintf(stderr,
            "[SmShaderStats][Summary] total=%zu max_regs=%llu (%s) spilling=%zu total_local_mem=%llu B\n",
            sum.total_shaders, (unsigned long long)sum.max_regs, sum.worst_name.c_str(),
            sum.spilling_shaders, (unsigned long long)sum.total_local_mem);
}

void sm_dump_pipe_stats(SmDevice* dev, VkPipeline pipe, const char* tag, uint32_t seq_id, uint32_t mode, const char* name) {
    static const bool kPipeStatsEn = (sm_config().pipe_stats);
    if (!kPipeStatsEn || !dev || !pipe) return;
    auto pfnProps = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetPipelineExecutablePropertiesKHR"));
    auto pfnStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetPipelineExecutableStatisticsKHR"));
    if (!pfnProps || !pfnStats) return;
    VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipe};
    uint32_t ecnt = 0;
    if (pfnProps(dev->real_dev, &pinfo, &ecnt, nullptr) != VK_SUCCESS || ecnt == 0) return;
    std::vector<VkPipelineExecutablePropertiesKHR> eprops(ecnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (pfnProps(dev->real_dev, &pinfo, &ecnt, eprops.data()) != VK_SUCCESS) return;
    uint64_t max_warps = 48ull;
    if (dev->pd && dev->pd->caps.vendor_id == 0x10DEu && dev->pd->caps.cc_major > 0u) {
        const uint32_t cc = dev->pd->caps.cc_major * 10u + dev->pd->caps.cc_minor;
        if (cc == 75u) max_warps = 32ull;
        else if (cc == 70u || cc == 80u || cc == 90u || cc == 100u) max_warps = 64ull;
        else max_warps = 48ull; // cc 8.6/8.9/12.0 (Ampere RTX, Ada, Blackwell RTX 5090/PRO 5000/6000D)
    }
    for (uint32_t e = 0; e < ecnt; ++e) {
        VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipe, e};
        uint32_t scnt = 0;
        if (pfnStats(dev->real_dev, &einfo, &scnt, nullptr) != VK_SUCCESS || scnt == 0) continue;
        std::vector<VkPipelineExecutableStatisticKHR> stats(scnt, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (pfnStats(dev->real_dev, &einfo, &scnt, stats.data()) != VK_SUCCESS) continue;
        smrast::ShaderExecRecord rec{};
        rec.tag = tag ? tag : "PIPE";
        rec.name = name ? name : "";
        rec.seq_id = seq_id;
        rec.mode = mode;
        rec.subgroup_size = eprops[e].subgroupSize;
        char buf[1024];
        int pos = (name && name[0])
            ? snprintf(buf, sizeof(buf), "[SmShaderStats] %s(%s) #%u m=%u sg=%u |", rec.tag.c_str(), name, seq_id, mode, eprops[e].subgroupSize)
            : snprintf(buf, sizeof(buf), "[SmShaderStats] %s #%u m=%u sg=%u |", rec.tag.c_str(), seq_id, mode, eprops[e].subgroupSize);
        for (const auto& st : stats) {
            if (pos >= (int)sizeof(buf) - 64) break;
            if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
                uint64_t v = st.value.u64;
                if (strcmp(st.name, "Register Count") == 0) rec.register_count = v;
                else if (strcmp(st.name, "Local Memory Size") == 0) { v &= 0xFFFFFFFFull; rec.local_mem_bytes = v; }
                else if (strcmp(st.name, "Shared Memory Size") == 0) rec.shared_mem_bytes = v;
                else if (strcmp(st.name, "Binary Size") == 0) rec.binary_size_bytes = v;
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%llu", st.name, (unsigned long long)v);
            } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%lld", st.name, (long long)st.value.i64);
            } else if (st.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) {
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%.2f", st.name, st.value.f64);
            } else {
                pos += snprintf(buf + pos, sizeof(buf) - pos, " %s=%u", st.name, st.value.b32);
            }
        }
        if (rec.register_count > 0 && pos < (int)sizeof(buf) - 48) {
            const bool is_m4_wg64 = (tag && strcmp(tag, "FS_M4") == 0 && (((mode >> 3u) & 3u) == 2u));
            const uint64_t wg_thr = is_m4_wg64 ? 64ull : 256ull;
            const uint64_t max_smem = (dev->pd && dev->pd->profile.effective_smem_bytes > 0u)
                ? (uint64_t)dev->pd->profile.effective_smem_bytes : 101376ull;
            const uint64_t max_ctas = (max_warps >= 64ull) ? 32ull : 24ull;
            auto occ = smrast::estimate_cta_occupancy(rec.register_count, wg_thr, rec.shared_mem_bytes,
                                                      max_warps, max_smem, max_ctas);
            rec.max_occ_warps = occ.warps;
            rec.max_occ_pct = occ.pct;
            pos += snprintf(buf + pos, sizeof(buf) - pos, " MaxOcc=%.0f%%(%llu/%lluW)",
                            occ.pct, (unsigned long long)occ.warps, (unsigned long long)max_warps);
        }
        sm_shader_telemetry().record(rec);
        fprintf(stderr, "%s\n", buf);
    }
}

static std::mutex g_pipe_stats_create_mtx;

VkResult sm_create_fs_mode_pipe(SmDevice* dev, VkShaderModule mod, VkPipelineLayout layout,
                                       const VkSpecializationInfo* user_spec, uint32_t mode, VkPipeline* out_pipe,
                                       uint32_t seq_id) {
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
        r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_pipe);
    } else {
        r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_pipe);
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
    const uint32_t wg_sz_v  = (msaa_m_v == 2u) ? 64u : 256u;
    const uint32_t wave_sz  = (dev->pd && dev->pd->caps.subgroup_size >= 8u) ? dev->pd->caps.subgroup_size : 32u;
    const uint32_t min_sub  = (msaa_m_v == 2u) ? 2u  : 8u;
    const uint32_t nwarps_v = std::max(min_sub, (wg_sz_v + wave_sz - 1u) / wave_sz);
    const uint32_t vals[9] = {
        (var_mask & 1u)  ? VK_TRUE : VK_FALSE,
        (var_mask & 2u)  ? VK_TRUE : VK_FALSE,
        (var_mask & 4u)  ? VK_TRUE : VK_FALSE,
        msaa_m_v,
        wg_sz_v,
        (var_mask & 32u) ? VK_TRUE : VK_FALSE,
        (msaa_m_v == 2u) ? 512u : 2048u,
        (msaa_m_v == 2u) ? 32u  : 64u,
        nwarps_v,
    };
    data.resize(off + sizeof(vals));
    memcpy(data.data() + off, vals, sizeof(vals));
    entries.push_back({SM_M4_STENCIL_SPEC_ID, off + 0u, sizeof(VkBool32)});
    entries.push_back({SM_M4_DWRITE_SPEC_ID,  off + 4u, sizeof(VkBool32)});
    entries.push_back({SM_M4_DTEST_SPEC_ID,   off + 8u, sizeof(VkBool32)});
    entries.push_back({SM_M4_MSAA_SPEC_ID,    off + 12u, sizeof(uint32_t)});
    entries.push_back({SM_M4_WG_SIZE_SPEC_ID, off + 16u, sizeof(uint32_t)});
    entries.push_back({SM_M4_PSTATS_SPEC_ID,  off + 20u, sizeof(VkBool32)});
    entries.push_back({SM_M4_WIN_SPEC_ID,     off + 24u, sizeof(uint32_t)});
    entries.push_back({SM_M4_CHUNK_SPEC_ID,   off + 28u, sizeof(uint32_t)});
    entries.push_back({SM_M4_NWARPS_SPEC_ID,  off + 32u, sizeof(uint32_t)});
    VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), data.size(), data.data()};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr,
        kPipeStatsEn ? (VkPipelineCreateFlags)VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR : 0u,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", &si},
        layout, VK_NULL_HANDLE, -1};
    VkResult r;
    if (kPipeStatsEn) {
        std::lock_guard<std::mutex> pslk(g_pipe_stats_create_mtx);
        r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_pipe);
    } else {
        r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_pipe);
    }
    if (r == VK_SUCCESS) {
        sm_note_pcache_dirty(dev);
        if (kPipeStatsEn) sm_dump_pipe_stats(dev, *out_pipe, "FS_M4", seq_id, var_mask);
    }
    return r;
}

namespace {
std::mutex g_in_spv_cache_mtx;
std::unordered_map<std::string, std::vector<uint32_t>> g_in_spv_mem_cache;
struct VsfsInCacheEntry {
    SmFusedVsQuadMeta meta{};
    std::vector<uint32_t> spv;
};
std::unordered_map<std::string, VsfsInCacheEntry> g_vsfs_in_mem_cache;

void hash_fs_hints(smrast::common::SmCacheKeyBuilder& kb, const SmFsCompileHints& h) {
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        kb.put_i32(h.rt_fmt[i]);
        kb.put_bool(h.blend_en[i]);
        kb.put_u32(h.write_mask[i]);
        kb.put_u8(static_cast<uint8_t>(h.src_blend[i]));
        kb.put_u8(static_cast<uint8_t>(h.dst_blend[i]));
        kb.put_u8(static_cast<uint8_t>(h.blend_op[i]));
        kb.put_u8(static_cast<uint8_t>(h.src_alpha[i]));
        kb.put_u8(static_cast<uint8_t>(h.dst_alpha[i]));
        kb.put_u8(static_cast<uint8_t>(h.alpha_op[i]));
    }
    kb.put_bool(h.stencil_en);
    kb.put_bool(h.logic_op_en);
    kb.put_u32(h.logic_op);
    kb.put_bool(h.line_stipple);
    kb.put_bool(h.line_smooth);
    kb.put_bool(h.depth_test_en);
    kb.put_bool(h.depth_write_en);
    kb.put_bool(h.depth_bounds_en);
    kb.put_bool(h.enable_tbuf);
    kb.put_bool(h.enable_fused_blend);
    kb.put_u32(h.subgroup_size);
    kb.put_bool(h.enable_direct_storage);
    kb.put_bool(h.alpha_to_one);
    kb.put_bool(h.has_discard_rects);
    kb.put_bool(h.enable_pstats_bda);
    kb.put_bool(h.has_adv_blend);
    kb.put_bool(h.has_wave_a2_m4);
    kb.put_bool(h.has_vrs);
}

void hash_spec_info(smrast::common::SmCacheKeyBuilder& kb, const VkSpecializationInfo* spec) {
    kb.put_bool(spec != nullptr);
    if (!spec) return;
    kb.put_u32(spec->mapEntryCount);
    if (spec->mapEntryCount > 0 && spec->pMapEntries) {
        for (uint32_t i = 0; i < spec->mapEntryCount; ++i) {
            kb.put_u32(spec->pMapEntries[i].constantID);
            kb.put_u32(spec->pMapEntries[i].offset);
            kb.put_u64(static_cast<uint64_t>(spec->pMapEntries[i].size));
        }
    }
    kb.put_bytes(spec->pData, spec->dataSize);
}

std::string build_mode_in_key(const char* tag,
                              const std::vector<uint32_t>& in_spv,
                              const VkSpecializationInfo* spec,
                              uint32_t sm_set_idx,
                              const SmFsCompileHints& hints,
                              const std::vector<SmDynUboDesc>* dyn_ubos,
                              bool enable_bindless,
                              const std::vector<SmBindlessSlot>* pinned_bl_slots,
                              bool pinned_batched_push,
                              const SmDynUboDesc* pinned_dyn_ubo) {
    smrast::common::SmCacheKeyBuilder kb;
    kb.put_str("smrast-in-spv-v1");
    kb.put_str(tag ? tag : "");
    kb.put_str(sm_get_compiler_abi_tag());
    kb.put_u32_vec(in_spv);
    hash_spec_info(kb, spec);
    kb.put_u32(sm_set_idx);
    hash_fs_hints(kb, hints);
    kb.put_bool(dyn_ubos != nullptr);
    if (dyn_ubos) {
        kb.put_u32(static_cast<uint32_t>(dyn_ubos->size()));
        for (const auto& d : *dyn_ubos) { kb.put_u32(d.set); kb.put_u32(d.binding); kb.put_u32(d.dyn_slot); }
    }
    kb.put_bool(enable_bindless);
    kb.put_bool(pinned_bl_slots != nullptr);
    if (pinned_bl_slots) {
        kb.put_u32(static_cast<uint32_t>(pinned_bl_slots->size()));
        for (const auto& s : *pinned_bl_slots) {
            kb.put_u32(static_cast<uint32_t>(s.kind));
            kb.put_u32(s.set); kb.put_u32(s.binding);
            kb.put_u32(s.dyn_slot); kb.put_u32(s.slot_idx); kb.put_u32(s.min_bytes);
        }
    }
    kb.put_bool(pinned_batched_push);
    kb.put_bool(pinned_dyn_ubo != nullptr);
    if (pinned_dyn_ubo) {
        kb.put_u32(pinned_dyn_ubo->set);
        kb.put_u32(pinned_dyn_ubo->binding);
        kb.put_u32(pinned_dyn_ubo->dyn_slot);
    }
    return kb.finish_hex();
}

bool load_cached_in_spv(const char* tag, const std::string& key_hex, std::vector<uint32_t>& out_spv) {
    {
        std::lock_guard<std::mutex> lk(g_in_spv_cache_mtx);
        auto it = g_in_spv_mem_cache.find(key_hex);
        if (it != g_in_spv_mem_cache.end()) {
            out_spv = it->second;
            return true;
        }
    }
    const auto cache_root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
    const std::string path = smrast::common::make_spv_cache_path(cache_root.dir, sm_get_compiler_abi_tag(), tag, key_hex);
    std::vector<uint8_t> raw;
    if (smrast::common::read_file_bounded(path, 64u * 1024u * 1024u, raw) &&
        raw.size() >= 20u && (raw.size() & 3u) == 0u) {
        uint32_t magic = 0u;
        memcpy(&magic, raw.data(), 4u);
        if (magic == 0x07230203u) {
            out_spv.resize(raw.size() / 4u);
            memcpy(out_spv.data(), raw.data(), raw.size());
            std::lock_guard<std::mutex> lk(g_in_spv_cache_mtx);
            g_in_spv_mem_cache[key_hex] = out_spv;
            return true;
        }
    }
    return false;
}

void store_cached_in_spv(const char* tag, const std::string& key_hex, const std::vector<uint32_t>& spv) {
    if (spv.size() < 5u || spv[0] != 0x07230203u) return;
    {
        std::lock_guard<std::mutex> lk(g_in_spv_cache_mtx);
        g_in_spv_mem_cache[key_hex] = spv;
    }
    const auto cache_root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
    const std::string path = smrast::common::make_spv_cache_path(cache_root.dir, sm_get_compiler_abi_tag(), tag, key_hex);
    smrast::common::write_file_atomic(path, spv.data(), spv.size() * sizeof(uint32_t));
}

bool sm_lower_mode4_cached(const std::vector<uint32_t>& in_spv,
                           const VkSpecializationInfo* spec,
                           uint32_t sm_set_idx,
                           const SmFsCompileHints& hints,
                           std::vector<uint32_t>& out_comp_spv,
                           std::string& err,
                           const std::vector<SmDynUboDesc>* dyn_ubos,
                           bool enable_bindless,
                           const std::vector<SmBindlessSlot>* pinned_bl_slots,
                           bool pinned_batched_push,
                           const SmDynUboDesc* pinned_dyn_ubo) {
    const std::string kh = build_mode_in_key("m4in", in_spv, spec, sm_set_idx, hints, dyn_ubos,
                                             enable_bindless, pinned_bl_slots, pinned_batched_push, pinned_dyn_ubo);
    if (load_cached_in_spv("m4in", kh, out_comp_spv)) return true;
    if (!sm_lower_fragment_spirv_mode4(in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
                                       dyn_ubos, enable_bindless, pinned_bl_slots,
                                       pinned_batched_push, pinned_dyn_ubo)) {
        return false;
    }
    store_cached_in_spv("m4in", kh, out_comp_spv);
    return true;
}

bool sm_lower_mode2_cached(const std::vector<uint32_t>& in_spv,
                           const VkSpecializationInfo* spec,
                           uint32_t sm_set_idx,
                           const SmFsCompileHints& hints,
                           std::vector<uint32_t>& out_comp_spv,
                           std::string& err,
                           const std::vector<SmDynUboDesc>* dyn_ubos,
                           bool enable_bindless,
                           const std::vector<SmBindlessSlot>* pinned_bl_slots,
                           bool pinned_batched_push,
                           const SmDynUboDesc* pinned_dyn_ubo) {
    const std::string kh = build_mode_in_key("m2in", in_spv, spec, sm_set_idx, hints, dyn_ubos,
                                             enable_bindless, pinned_bl_slots, pinned_batched_push, pinned_dyn_ubo);
    if (load_cached_in_spv("m2in", kh, out_comp_spv)) return true;
    if (!sm_lower_fragment_spirv_mode2(in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
                                       dyn_ubos, enable_bindless, pinned_bl_slots,
                                       pinned_batched_push, pinned_dyn_ubo)) {
        return false;
    }
    store_cached_in_spv("m2in", kh, out_comp_spv);
    return true;
}

bool sm_lower_mode5_cached(const std::vector<uint32_t>& in_spv,
                           const VkSpecializationInfo* spec,
                           uint32_t sm_set_idx,
                           const SmFsCompileHints& hints,
                           std::vector<uint32_t>& out_comp_spv,
                           std::string& err,
                           const std::vector<SmDynUboDesc>* dyn_ubos,
                           bool enable_bindless,
                           const std::vector<SmBindlessSlot>* pinned_bl_slots,
                           bool pinned_batched_push,
                           const SmDynUboDesc* pinned_dyn_ubo) {
    const std::string kh = build_mode_in_key("m5in", in_spv, spec, sm_set_idx, hints, dyn_ubos,
                                             enable_bindless, pinned_bl_slots, pinned_batched_push, pinned_dyn_ubo);
    if (load_cached_in_spv("m5in", kh, out_comp_spv)) return true;
    if (!sm_lower_fragment_spirv_mode5(in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
                                       dyn_ubos, enable_bindless, pinned_bl_slots,
                                       pinned_batched_push, pinned_dyn_ubo)) {
        return false;
    }
    store_cached_in_spv("m5in", kh, out_comp_spv);
    return true;
}

bool sm_lower_vsfs_quad_cached(const std::vector<uint32_t>& vs_spv,
                               const std::vector<uint32_t>& fs_spv,
                               const SmVertexInputState& vtx_in,
                               uint32_t sm_set_idx,
                               const SmFsCompileHints& hints,
                               std::vector<uint32_t>& out_comp_spv,
                               std::string& err,
                               SmFusedVsQuadMeta* out_meta,
                               bool enable_direct_storage) {
    if (!sm_spirv_vs_fused_quad_safe(vs_spv)) return false;
    smrast::common::SmCacheKeyBuilder kb;
    kb.put_str("smrast-vsfs-in-v1");
    kb.put_str(sm_get_compiler_abi_tag());
    kb.put_u32_vec(vs_spv);
    kb.put_u32_vec(fs_spv);
    kb.put_u32(static_cast<uint32_t>(vtx_in.bindings.size()));
    for (const auto& b : vtx_in.bindings) {
        kb.put_u32(b.binding); kb.put_u32(b.stride); kb.put_u32(static_cast<uint32_t>(b.inputRate));
    }
    kb.put_u32(static_cast<uint32_t>(vtx_in.attrs.size()));
    for (const auto& a : vtx_in.attrs) {
        kb.put_u32(a.location); kb.put_u32(a.binding); kb.put_u32(static_cast<uint32_t>(a.format)); kb.put_u32(a.offset);
    }
    for (uint32_t i = 0; i < SM_MAX_VTX_BINDINGS; ++i) kb.put_u32(vtx_in.divisors[i]);
    kb.put_u32(sm_set_idx);
    hash_fs_hints(kb, hints);
    kb.put_bool(enable_direct_storage);
    const std::string kh = kb.finish_hex();

    {
        std::lock_guard<std::mutex> lk(g_in_spv_cache_mtx);
        auto it = g_vsfs_in_mem_cache.find(kh);
        if (it != g_vsfs_in_mem_cache.end()) {
            out_comp_spv = it->second.spv;
            if (out_meta) *out_meta = it->second.meta;
            return true;
        }
    }
    static constexpr uint32_t kVsfsBlobMagic = 0x534D5651u; // "SMVQ"
    const auto cache_root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
    const std::string path = smrast::common::make_spv_cache_path(cache_root.dir, sm_get_compiler_abi_tag(), "vsfsin", kh);
    std::vector<uint8_t> raw;
    if (smrast::common::read_file_bounded(path, 64u * 1024u * 1024u, raw) &&
        raw.size() >= 9u * 4u + 20u && (raw.size() & 3u) == 0u) {
        uint32_t hdr[7] = {};
        memcpy(hdr, raw.data(), sizeof(hdr));
        uint32_t spv_magic = 0u;
        memcpy(&spv_magic, raw.data() + sizeof(hdr), 4u);
        if (hdr[0] == kVsfsBlobMagic && hdr[1] <= 2u && spv_magic == 0x07230203u) {
            SmFusedVsQuadMeta m{};
            m.vb_count = static_cast<uint8_t>(hdr[1]);
            m.vb_binds[0] = static_cast<uint8_t>(hdr[2]);
            m.vb_binds[1] = static_cast<uint8_t>(hdr[3]);
            m.vb_min_elem_bytes[0] = hdr[4];
            m.vb_min_elem_bytes[1] = hdr[5];
            m.stride_vec4 = hdr[6];
            const size_t spv_bytes = raw.size() - sizeof(hdr);
            out_comp_spv.resize(spv_bytes / 4u);
            memcpy(out_comp_spv.data(), raw.data() + sizeof(hdr), spv_bytes);
            if (out_meta) *out_meta = m;
            std::lock_guard<std::mutex> lk(g_in_spv_cache_mtx);
            g_vsfs_in_mem_cache[kh] = VsfsInCacheEntry{m, out_comp_spv};
            return true;
        }
    }

    SmFusedVsQuadMeta m{};
    if (!sm_lower_fused_vsfs_quad_spirv(vs_spv, fs_spv, vtx_in, sm_set_idx, hints, out_comp_spv, err, &m, enable_direct_storage)) {
        return false;
    }
    if (out_meta) *out_meta = m;
    if (out_comp_spv.size() >= 5u && out_comp_spv[0] == 0x07230203u) {
        {
            std::lock_guard<std::mutex> lk(g_in_spv_cache_mtx);
            g_vsfs_in_mem_cache[kh] = VsfsInCacheEntry{m, out_comp_spv};
        }
        std::vector<uint32_t> blob;
        blob.reserve(7u + out_comp_spv.size());
        blob.push_back(kVsfsBlobMagic);
        blob.push_back(m.vb_count);
        blob.push_back(m.vb_binds[0]);
        blob.push_back(m.vb_binds[1]);
        blob.push_back(m.vb_min_elem_bytes[0]);
        blob.push_back(m.vb_min_elem_bytes[1]);
        blob.push_back(m.stride_vec4);
        blob.insert(blob.end(), out_comp_spv.begin(), out_comp_spv.end());
        smrast::common::write_file_atomic(path, blob.data(), blob.size() * sizeof(uint32_t));
    }
    return true;
}
} // anonymous namespace

VkPipeline sm_get_fs_m4_pipe(SmDevice* dev, SmPipeline* sp, uint32_t var_mask, bool allow_async_fallback, bool force_nobind, bool force_wave_a2) {
    if (!sp) return VK_NULL_HANDLE;
    if (sp->fs_comp_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    if (!(sp->fs_fused_blend_ok || sp->fs_fused_depth_ok)) return VK_NULL_HANDLE;
    static const bool kNoM4Spec = (false);
    uint32_t vm = kNoM4Spec ? (31u | (var_mask & 32u)) : (var_mask & 63u);
    const bool sp_is_wave_a2 = (sp->fs_hints_copy.has_wave_a2_m4 || sp->fs_hints_copy.has_adv_blend ||
                                sp->fs_hints_copy.has_vrs || sp->fs_sem.has_fragment_interlock ||
                                sp->fs_sem.has_post_depth_coverage);
    const bool need_a2_fallback = force_wave_a2 && !sp_is_wave_a2;
    if ((sp_is_wave_a2 || need_a2_fallback) && ((vm >> 3u) & 3u) == 2u) vm = (vm & 39u) | (3u << 3u);
    const bool use_nobind_m4 = (force_nobind && sp->fs_bindless_ok);
    if (need_a2_fallback) {
        VkPipeline* vars_arr = use_nobind_m4 ? sp->fs_m4_a2_nobind_vars : sp->fs_m4_a2_vars;
        VkShaderModule& mod_ref = use_nobind_m4 ? sp->fs_m4_a2_nobind_mod : sp->fs_m4_a2_mod;
        VkPipeline pa2 = __atomic_load_n(&vars_arr[vm], __ATOMIC_ACQUIRE);
        if (pa2 != VK_NULL_HANDLE) return pa2;
        std::lock_guard<std::mutex> lk(sp->compile_mtx);
        pa2 = vars_arr[vm];
        if (pa2 != VK_NULL_HANDLE) return pa2;
        if (mod_ref == VK_NULL_HANDLE) {
            if (sp->fs_orig_spv.empty() || !sp->layout) return VK_NULL_HANDLE;
            SmDynUboDesc pinned_du{sp->fs_dyn_ubo_set, sp->fs_dyn_ubo_binding, sp->fs_batched_dyn_ubo_ok ? sp->fs_dyn_ubo_slot : 0xFFFFFFFFu};
            std::vector<uint32_t> md_spv;
            std::string md_err;
            auto a2_hints = sp->fs_hints_copy;
            a2_hints.has_wave_a2_m4 = true;
            a2_hints.has_vrs = true;
            if (use_nobind_m4) a2_hints.enable_tbuf = false;
            const bool use_bl = (!use_nobind_m4 && sp->fs_bindless_ok);
            if (!sm_lower_mode4_cached(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
                                               sp->layout->sm_set_index, a2_hints,
                                               md_spv, md_err, &sp->pipe_dyn_ubos_copy,
                                               use_bl, use_bl ? &sp->fs_bindless_slots : nullptr,
                                               sp->fs_batched_push_ok,
                                               sp->fs_batched_dyn_ubo_ok ? &pinned_du : nullptr)) {
                fprintf(stderr, "[SmRast ERROR] Mode4-WaveA2 lower failed pipe #%u: %s\n", sp->seq_id, md_err.c_str());
                return VK_NULL_HANDLE;
            }
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                          md_spv.size() * 4u, md_spv.data()};
            if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &mod_ref) != VK_SUCCESS)
                return VK_NULL_HANDLE;
        }
        VkPipelineLayout fpl = use_nobind_m4 ? sp->layout->sm_fs_layout
                                             : (sp->fs_canon_layout ? sp->fs_canon_layout : sp->layout->sm_fs_layout);
        VkPipeline built = VK_NULL_HANDLE;
        if (sm_create_m4_var_pipe(dev, mod_ref, fpl, sp->fs_spec_copy.ptr(), vm, &built, sp->seq_id) == VK_SUCCESS &&
            built != VK_NULL_HANDLE) {
            __atomic_store_n(&vars_arr[vm], built, __ATOMIC_RELEASE);
            return built;
        }
        return VK_NULL_HANDLE;
    }
    if (use_nobind_m4) {
        VkPipeline pnb = __atomic_load_n(&sp->fs_m4_nobind_vars[vm], __ATOMIC_ACQUIRE);
        if (pnb != VK_NULL_HANDLE) return pnb;
        std::lock_guard<std::mutex> lk(sp->compile_mtx);
        pnb = sp->fs_m4_nobind_vars[vm];
        if (pnb != VK_NULL_HANDLE) return pnb;
        if (sp->fs_m4_nobind_mod == VK_NULL_HANDLE) {
            if (sp->fs_orig_spv.empty() || !sp->layout) return VK_NULL_HANDLE;
            SmDynUboDesc pinned_du{sp->fs_dyn_ubo_set, sp->fs_dyn_ubo_binding, sp->fs_batched_dyn_ubo_ok ? sp->fs_dyn_ubo_slot : 0xFFFFFFFFu};
            std::vector<uint32_t> md_spv;
            std::string md_err;
            auto nb_hints = sp->fs_hints_copy;
            nb_hints.enable_tbuf = false;
            if (!sm_lower_mode4_cached(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
                                               sp->layout->sm_set_index, nb_hints,
                                               md_spv, md_err, &sp->pipe_dyn_ubos_copy,
                                               false, nullptr,
                                               sp->fs_batched_push_ok,
                                               sp->fs_batched_dyn_ubo_ok ? &pinned_du : nullptr)) {
                fprintf(stderr, "[SmRast ERROR] Mode4-nobind lower failed pipe #%u: %s\n", sp->seq_id, md_err.c_str());
                return VK_NULL_HANDLE;
            }
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                          md_spv.size() * 4u, md_spv.data()};
            if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &sp->fs_m4_nobind_mod) != VK_SUCCESS)
                return VK_NULL_HANDLE;
        }
        VkPipeline built = VK_NULL_HANDLE;
        if (sm_create_m4_var_pipe(dev, sp->fs_m4_nobind_mod, sp->layout->sm_fs_layout,
                                  sp->fs_spec_copy.ptr(), vm, &built, sp->seq_id) == VK_SUCCESS &&
            built != VK_NULL_HANDLE) {
            __atomic_store_n(&sp->fs_m4_nobind_vars[vm], built, __ATOMIC_RELEASE);
            if (sm_config().pipe_stats)
                fprintf(stderr, "[SmPipeStats] FS_M4_NOBIND pipe #%u vm=%u\n", sp->seq_id, vm);
            return built;
        }
        return VK_NULL_HANDLE;
    }
    VkPipeline p = __atomic_load_n(&sp->fs_m4_vars[vm], __ATOMIC_ACQUIRE);
    if (p != VK_NULL_HANDLE) return p;

    auto build_m4_mod = [&]() -> VkShaderModule {
        if (sp->fs_orig_spv.empty() || !sp->layout) return VK_NULL_HANDLE;
        SmDynUboDesc pinned_du{sp->fs_dyn_ubo_set, sp->fs_dyn_ubo_binding, sp->fs_batched_dyn_ubo_ok ? sp->fs_dyn_ubo_slot : 0xFFFFFFFFu};
        std::vector<uint32_t> md_spv;
        std::string md_err;
        if (!sm_lower_mode4_cached(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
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
                if (built_mod == VK_NULL_HANDLE) return VK_NULL_HANDLE;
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
    if (mode == 4u) return sm_get_fs_m4_pipe(dev, sp, 31u, allow_async_fallback);
    if (mode == 0u || mode == 3u || mode > 5u || sp->fs_comp_mod == VK_NULL_HANDLE) return sp->fs_comp_pipe;
    if (mode == 5u && !sp->fs_mode5_atest_ok) return sp->fs_comp_pipe;
    VkPipeline* slot = (mode == 5u) ? &sp->fs_mode5_atest_pipe
                     : ((mode == 2u) ? &sp->fs_quad_pipe : &sp->fs_pers_pipe);
    const uint8_t async_kind = (mode == 5u) ? 7u : (uint8_t)mode;
    VkPipeline p = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    if (p != VK_NULL_HANDLE) return p;

    auto build_mode2_dedicated = [&](VkPipelineLayout target_lay, VkPipeline* out_p) -> bool {
        if (sp->fs_orig_spv.empty() || !sp->layout || target_lay == VK_NULL_HANDLE) return false;
        SmDynUboDesc pinned_du{sp->fs_dyn_ubo_set, sp->fs_dyn_ubo_binding, sp->fs_batched_dyn_ubo_ok ? sp->fs_dyn_ubo_slot : 0xFFFFFFFFu};
        std::vector<uint32_t> md_spv;
        std::string md_err;
        if (!sm_lower_mode2_cached(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
                                   sp->layout->sm_set_index, sp->fs_hints_copy,
                                   md_spv, md_err, &sp->pipe_dyn_ubos_copy,
                                   sp->fs_bindless_ok,
                                   sp->fs_bindless_ok ? &sp->fs_bindless_slots : nullptr,
                                   sp->fs_batched_push_ok,
                                   sp->fs_batched_dyn_ubo_ok ? &pinned_du : nullptr)) {
            return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, md_spv.size() * 4u, md_spv.data()};
        VkShaderModule md_mod = VK_NULL_HANDLE;
        if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &md_mod) != VK_SUCCESS || md_mod == VK_NULL_HANDLE) {
            return false;
        }
        VkResult r = sm_create_fs_mode_pipe(dev, md_mod, target_lay, sp->fs_spec_copy.ptr(), 2u, out_p, sp->seq_id);
        dev->fn.DestroyShaderModule(dev->real_dev, md_mod, nullptr);
        return (r == VK_SUCCESS && out_p && *out_p != VK_NULL_HANDLE);
    };
    auto build_mode5_dedicated = [&](VkPipelineLayout target_lay, VkPipeline* out_p) -> bool {
        if (sp->fs_orig_spv.empty() || !sp->layout || target_lay == VK_NULL_HANDLE) return false;
        SmDynUboDesc pinned_du{sp->fs_dyn_ubo_set, sp->fs_dyn_ubo_binding, sp->fs_batched_dyn_ubo_ok ? sp->fs_dyn_ubo_slot : 0xFFFFFFFFu};
        std::vector<uint32_t> md_spv;
        std::string md_err;
        if (!sm_lower_mode5_cached(sp->fs_orig_spv, sp->fs_spec_copy.ptr(),
                                           sp->layout->sm_set_index, sp->fs_hints_copy,
                                           md_spv, md_err, &sp->pipe_dyn_ubos_copy,
                                           sp->fs_bindless_ok,
                                           sp->fs_bindless_ok ? &sp->fs_bindless_slots : nullptr,
                                           sp->fs_batched_push_ok,
                                           sp->fs_batched_dyn_ubo_ok ? &pinned_du : nullptr)) {
            static const bool kPerfDiagMD = (sm_config().perf_diag);
            if (g_sm_diag_en || kPerfDiagMD) fprintf(stderr, "[SmRast] Mode5-only lower failed pipe #%u: %s\n", sp->seq_id, md_err.c_str());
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
            r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_p);
        } else {
            r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_p);
        }
        dev->fn.DestroyShaderModule(dev->real_dev, md_mod, nullptr);
        if (r == VK_SUCCESS && *out_p != VK_NULL_HANDLE) {
            sm_note_pcache_dirty(dev);
            if (kPipeStatsEnMD) sm_dump_pipe_stats(dev, *out_p, "FS_M5", sp->seq_id, 5u);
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
        if (cp_ptr && ((mode == 5u || mode == 2u) ? (clay != VK_NULL_HANDLE) : (cmod != VK_NULL_HANDLE))) {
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
                ? build_mode5_dedicated(clay, &built)
                : ((mode == 2u)
                    ? build_mode2_dedicated(clay, &built)
                    : (sm_create_fs_mode_pipe(dev, cmod, clay, sp->fs_spec_copy.ptr(), mode, &built, sp->seq_id) == VK_SUCCESS && built != VK_NULL_HANDLE));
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
        ? build_mode5_dedicated(fpl, &built)
        : ((mode == 2u)
            ? build_mode2_dedicated(fpl, &built)
            : (sm_create_fs_mode_pipe(dev, sp->fs_comp_mod, fpl, sp->fs_spec_copy.ptr(), mode, &built, sp->seq_id) == VK_SUCCESS && built != VK_NULL_HANDLE));
    if (ok_b) {
        __atomic_store_n(slot, built, __ATOMIC_RELEASE);
        return built;
    }
    return sp->fs_comp_pipe;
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
        if (!sp->vs_bindless_ok) {
            sp->vs_orig_spv.clear(); sp->vs_orig_spv.shrink_to_fit();
        }
        if (!sp->fs_bindless_ok && !sp->fs_mode5_atest_ok && !sm_pipe_may_use_m4(sp)) {
            /* keep fs_orig_spv for lazy Mode-2/4/5 compilation */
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
    if (!sm_lower_vsfs_quad_cached(sp->vs_orig_spv, sp->fs_orig_spv, sp->vtx_input,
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
        r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, &built);
    } else {
        r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, &built);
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
    if (!sp->vs_bindless_ok) {
        sp->vs_orig_spv.clear(); sp->vs_orig_spv.shrink_to_fit();
    }
    if (!sp->fs_bindless_ok && !sp->fs_mode5_atest_ok && !sm_pipe_may_use_m4(sp)) {
        /* keep fs_orig_spv for lazy Mode-2/4/5 compilation */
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

bool sm_create_stage_compute_pipe(SmDevice* dev, const std::vector<uint32_t>& spv,
                                         const VkSpecializationInfo* spec, VkPipelineLayout layout,
                                         const char* stage_name, VkPipeline* out_pipe) {
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size() * 4, spv.data()};
    VkShaderModule csm = VK_NULL_HANDLE;
    VkResult mr = dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
    if (mr != VK_SUCCESS || csm == VK_NULL_HANDLE) {
        fprintf(stderr, "[SmRast] %s CreateShaderModule failed: %d\n", stage_name, mr);
        return false;
    }
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", spec},
        layout, VK_NULL_HANDLE, -1};
    VkResult r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, out_pipe);
    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
    if (r == VK_SUCCESS) {
        sm_note_pcache_dirty(dev);
        return true;
    }
    fprintf(stderr, "[SmRast] %s CreateComputePipelines failed: %d\n", stage_name, r);
    return false;
}

bool sm_compile_gfx_vs_stage(SmDevice* dev, SmPipeline* sp, const SmPendingGfxCompile& P,
                                    const std::vector<uint32_t>* vs_spv_ptr, const VkSpecializationInfo* vs_spec,
                                    SmVsLowerMeta& vs_meta) {
    if (!vs_spv_ptr) return true;
    std::vector<uint32_t> vs_comp_spv;
    std::string err;
    static const bool kNoVsBda = (false);
    static const bool kNoVsTbuf = (false);
    bool enable_vs_bda = !kNoVsBda && dev->has_bda && dev->rast.has_bindless && !sp->layout->uses_desc_buf &&
                         (sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE);
    bool enable_vs_tbuf = !kNoVsTbuf && enable_vs_bda && dev->rast.has_bindless_tbuf;
    if (!sm_lower_vertex_spirv(*vs_spv_ptr, sp->vtx_input, vs_spec, sp->layout->sm_set_index, vs_comp_spv, err, &vs_meta,
                               P.pipe_dyn_ubos.empty() ? nullptr : &P.pipe_dyn_ubos, enable_vs_bda, enable_vs_tbuf)) {
        fprintf(stderr, "[SmRast] VS lowering failed: %s\n", err.c_str());
        return false;
    }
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

    VkPipelineLayout use_vs_layout = sp->layout->sm_vs_layout;
    SmVsPipeKey vp_key{};
    bool can_dedup_vs = (dev->empty_dsl != VK_NULL_HANDLE) && !sp->layout->uses_desc_buf;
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
        if (!sm_create_stage_compute_pipe(dev, vs_comp_spv, vs_spec, use_vs_layout, "VS", &sp->vs_comp_pipe))
            return false;
        if (can_dedup_vs && sp->vs_comp_pipe) {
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
    if (sp->vs_comp_pipe) {
        sp->vs_spec_copy.assign(vs_spec);
    }
    return true;
}

