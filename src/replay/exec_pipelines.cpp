// Part of libsmrast_replay (exec_pipelines)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::exec_op_pipelines(uint8_t op, Cursor& c, const std::string& pool_dir, const ZstdDec& zstd) {
    switch (op) {
    case SMCL_OP_SHADER_MODULE: {
        const size_t snap_op_start = c.off;
        uint64_t mid = c.u64(); uint32_t cb_sz = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
        (void)cb_sz;
        std::string pf = find_pool_file(pool_dir, h0, h1, "spv");
        std::vector<uint8_t> spv;
        if (!pf.empty() && zstd.read_file(pf, spv) && spv.size() >= 20) {
            uint64_t skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
            mod_spv_key[mid] = skey;
            if (spv_comp_img_bindings.find(skey) == spv_comp_img_bindings.end()) {
                auto cb = extract_comp_img_bindings(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
                if (!cb.empty()) spv_comp_img_bindings[skey] = std::move(cb);
            }
            uint64_t sh = 0ull;
            if (tap_cfg.enabled) {
                sh = sm_replay_tap_hash_spv(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
                mod_spv_hash[mid] = sh;
                inline_mod_spv_hash[skey] = sh;
            }
            const bool want_fs_spv_id = (!tap_cfg.asset_mrt_enabled && (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled) && inline_mod_spv_words.find(skey) == inline_mod_spv_words.end());
            if (tap_cfg.asset_mrt_enabled || want_fs_spv_id || (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end())) {
                size_t nw = spv.size() / 4u;
                std::vector<uint32_t> words(nw);
                std::memcpy(words.data(), spv.data(), nw * 4u);
                if (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end()) {
                    tap_fs_normal_info[sh] = sm_spirv_detect_fs_normal_mrt(words);
                }
                if ((tap_cfg.asset_mrt_enabled || (want_fs_spv_id && sm_spirv_is_fragment_module(words))) &&
                    inline_mod_spv_words.find(skey) == inline_mod_spv_words.end()) {
                    inline_mod_spv_words[skey] = std::move(words);
                }
            }
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
            VkShaderModule sm = VK_NULL_HANDLE;
            if (CreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS && sm) { mods[mid] = sm; if (__builtin_expect(snapshot_recording && c.ok, 0)) snap_tracker.record_create(SnapObjKind::ShaderModule, mid, op, c.p + snap_op_start, c.off - snap_op_start); }
            else stat_mod_fail++;
        }
        break;
    }
    case SMCL_OP_CREATE_DSL:
    case SMCL_OP_CREATE_DSL_V2: {
        const size_t snap_op_start = c.off;
        uint64_t id = c.u64(); uint32_t flags = c.u32(), cnt = c.u32();
        std::vector<SnapObjRef> snap_dsl_deps;
        std::vector<VkDescriptorSetLayoutBinding> bs(cnt);
        std::vector<std::vector<VkSampler>> immut_samps(cnt);
        DslMeta meta{};
        meta.is_uab = ((flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0u);
        meta.is_host_only = ((flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_HOST_ONLY_POOL_BIT_EXT) != 0u);
        for (uint32_t i = 0; i < cnt; ++i) {
            bs[i].binding = c.u32();
            bs[i].descriptorType = (VkDescriptorType)c.u32();
            bs[i].descriptorCount = c.u32();
            bs[i].stageFlags = (VkShaderStageFlags)c.u32();
            bs[i].pImmutableSamplers = nullptr;
            if (bs[i].descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) meta.has_mutable = true;
            if (static_cast<uint32_t>(bs[i].descriptorType) == 1000138000u) meta.has_inline_uniform = true;
            meta.bindings.push_back({bs[i].descriptorType, bs[i].descriptorCount});
            meta.binding_counts.push_back({bs[i].binding, bs[i].descriptorCount});
            if (op == SMCL_OP_CREATE_DSL_V2) {
                uint8_t has_is = c.u8();
                if (has_is) {
                    immut_samps[i].resize(bs[i].descriptorCount);
                    for (uint32_t k = 0; k < bs[i].descriptorCount; ++k) {
                        uint64_t isid = c.u64();
                        if (__builtin_expect(snapshot_recording && isid != 0ull, 0)) {
                            snap_dsl_deps.push_back({SnapObjKind::Sampler, isid});
                        }
                        VkSampler ls = lookup(samps, isid);
                        immut_samps[i][k] = ls ? ls : dummy_samp;
                    }
                    bs[i].pImmutableSamplers = immut_samps[i].data();
                }
            }
        }
        std::vector<VkDescriptorBindingFlags> bflags;
        VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        std::vector<VkMutableDescriptorTypeListEXT> mls;
        VkMutableDescriptorTypeCreateInfoEXT mci{VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT};
        const void* dsl_pnext = nullptr;
        auto link_dsl = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(dsl_pnext));
            dsl_pnext = s;
        };
        if (op == SMCL_OP_CREATE_DSL_V2) {
            uint32_t bfc = c.u32();
            bflags.resize(bfc);
            bool any_uab_binding = false;
            bool all_uab_have_uwp = true;
            for (uint32_t i = 0; i < bfc; ++i) {
                bflags[i] = (VkDescriptorBindingFlags)c.u32();
                if (bflags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
                    meta.has_var_cnt = true;
                    if (i < cnt) meta.var_binding = static_cast<int32_t>(bs[i].binding);
                }
                if (bflags[i] & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) {
                    meta.is_uab = true;
                    any_uab_binding = true;
                    if ((bflags[i] & VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT) == 0u) {
                        all_uab_have_uwp = false;
                    }
                }
            }
            if (any_uab_binding && all_uab_have_uwp) meta.is_uab_uwp = true;
            if (bfc > 0) {
                bfci.bindingCount = bfc;
                bfci.pBindingFlags = bflags.data();
                link_dsl(&bfci);
            }
            uint32_t mlc = c.u32();
            meta.mut_lists.resize(mlc);
            mls.resize(mlc);
            for (uint32_t i = 0; i < mlc; ++i) {
                uint32_t tc = c.u32();
                meta.mut_lists[i].resize(tc);
                for (uint32_t k = 0; k < tc; ++k) meta.mut_lists[i][k] = (VkDescriptorType)c.u32();
                if (has_mutable_ds && i < cnt && bs[i].descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
                    expand_mutable_cbv_srv_uav_types(meta.mut_lists[i]);
                }
                mls[i].descriptorTypeCount = static_cast<uint32_t>(meta.mut_lists[i].size());
                mls[i].pDescriptorTypes = meta.mut_lists[i].empty() ? nullptr : meta.mut_lists[i].data();
            }
            if (mlc > 0 && has_mutable_ds) {
                mci.mutableDescriptorTypeListCount = mlc;
                mci.pMutableDescriptorTypeLists = mls.data();
                link_dsl(&mci);
            }
        }
        VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, dsl_pnext,
            (VkDescriptorSetLayoutCreateFlags)flags, cnt, cnt ? bs.data() : nullptr};
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkResult dsr = CreateDescriptorSetLayout(dev, &dci, nullptr, &dsl);
        if (dsr == VK_SUCCESS && dsl) {
            dsls[id] = dsl;
            dsl_metas[id] = std::move(meta);
            ds_recycler.on_create_dsl(id);
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_create(SnapObjKind::Dsl, id, op, c.p + snap_op_start, c.off - snap_op_start, snap_dsl_deps);
            }
        } else {
            stat_dsl_fail++;
            if (stat_dsl_fail <= 10)
                fprintf(stderr, "[replay] WARN: CreateDescriptorSetLayout failed r=%d id=0x%llx fl=0x%x cnt=%u mut=%d\n",
                        (int)dsr, (unsigned long long)id, flags, cnt, (int)meta.has_mutable);
        }
        break;
    }
    case SMCL_OP_CREATE_PIPE_LAYOUT: {
        const size_t snap_op_start = c.off;
        uint64_t id = c.u64(); uint32_t sc = c.u32();
        std::vector<VkDescriptorSetLayout> ss(sc);
        std::vector<SnapObjRef> snap_pl_deps;
        if (__builtin_expect(snapshot_recording, 0)) snap_pl_deps.reserve(sc);
        for (uint32_t i = 0; i < sc; ++i) {
            uint64_t did = c.u64();
            if (__builtin_expect(snapshot_recording && did != 0ull, 0)) snap_pl_deps.push_back({SnapObjKind::Dsl, did});
            ss[i] = lookup(dsls, did);
        }
        uint32_t pc = c.u32();
        std::vector<VkPushConstantRange> pcs(pc);
        for (uint32_t i = 0; i < pc; ++i) c.pod(pcs[i]);
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, sc, sc ? ss.data() : nullptr, pc, pc ? pcs.data() : nullptr};
        VkPipelineLayout pl = VK_NULL_HANDLE;
        if (CreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS && pl) { pls[id] = pl; if (__builtin_expect(snapshot_recording && c.ok, 0)) snap_tracker.record_create(SnapObjKind::PipeLayout, id, op, c.p + snap_op_start, c.off - snap_op_start, snap_pl_deps); }
        else stat_pl_fail++;
        break;
    }
    case SMCL_OP_CREATE_RENDER_PASS:
    case SMCL_OP_CREATE_RENDER_PASS_V2: {
        const bool is_v2 = (op == SMCL_OP_CREATE_RENDER_PASS_V2);
        const size_t snap_op_start = c.off;
        uint64_t id = c.u64(); uint32_t ac = c.u32();
        std::vector<VkAttachmentDescription> atts(ac);
        for (uint32_t i = 0; i < ac; ++i) {
            c.pod(atts[i]);
            atts[i].initialLayout = sanitize_replay_img_layout(atts[i].initialLayout);
        }
        uint32_t sc = c.u32();
        std::vector<std::vector<VkAttachmentReference>> cols(sc), ress(sc), inps(sc);
        std::vector<VkAttachmentReference> deps(sc);
        std::vector<VkSubpassDescription> sps(sc);
        for (uint32_t s = 0; s < sc; ++s) {
            sps[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            uint32_t cc = c.u32(); cols[s].resize(cc);
            for (uint32_t k = 0; k < cc; ++k) c.pod(cols[s][k]);
            sps[s].colorAttachmentCount = cc; sps[s].pColorAttachments = cc ? cols[s].data() : nullptr;
            if (is_v2) {
                uint32_t hr = c.u32();
                if (hr) {
                    ress[s].resize(cc);
                    for (uint32_t k = 0; k < cc; ++k) c.pod(ress[s][k]);
                    sps[s].pResolveAttachments = cc ? ress[s].data() : nullptr;
                }
            }
            uint32_t hd = c.u32();
            if (hd) { c.pod(deps[s]); sps[s].pDepthStencilAttachment = &deps[s]; }
            uint32_t ic = c.u32(); inps[s].resize(ic);
            for (uint32_t k = 0; k < ic; ++k) c.pod(inps[s][k]);
            sps[s].inputAttachmentCount = ic; sps[s].pInputAttachments = ic ? inps[s].data() : nullptr;
        }
        std::vector<VkSubpassDependency> rp_deps;
        if (is_v2) {
            uint32_t dc = c.u32();
            rp_deps.resize(dc);
            for (uint32_t d_i = 0; d_i < dc; ++d_i) c.pod(rp_deps[d_i]);
        }
        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0,
            ac, ac ? atts.data() : nullptr,
            sc, sc ? sps.data() : nullptr,
            (uint32_t)rp_deps.size(), rp_deps.empty() ? nullptr : rp_deps.data()};
        VkRenderPass rp = VK_NULL_HANDLE;
        if (CreateRenderPass(dev, &rpci, nullptr, &rp) == VK_SUCCESS && rp) {
            rps[id] = rp;
            {
                auto& fls = rp_final_layouts[id];
                fls.resize(ac);
                for (uint32_t i = 0; i < ac; ++i) fls[i] = sanitize_replay_img_layout(atts[i].finalLayout);
            }
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_create(SnapObjKind::RenderPass, id, op, c.p + snap_op_start, c.off - snap_op_start);
            }
            if (tap_cfg.enabled) {
                RpMeta rm{};
                rm.att_fmts.resize(ac);
                rm.att_final_layouts.resize(ac);
                for (uint32_t i = 0; i < ac; ++i) {
                    rm.att_fmts[i] = atts[i].format;
                    rm.att_final_layouts[i] = atts[i].finalLayout;
                }
                if (sc > 0) {
                    for (const auto& cr : cols[0]) {
                        if (cr.attachment != VK_ATTACHMENT_UNUSED) rm.col_idxs.push_back((int32_t)cr.attachment);
                    }
                    if (sps[0].pDepthStencilAttachment && sps[0].pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED) {
                        rm.dep_idx = (int32_t)sps[0].pDepthStencilAttachment->attachment;
                    }
                }
                rp_metas[id] = std::move(rm);
            }
        }
        break;
    }
    case SMCL_OP_CREATE_FRAMEBUFFER: {
        const size_t snap_op_start = c.off;
        uint64_t id = c.u64(), rpid = c.u64();
        uint32_t w = c.u32(), h = c.u32(), lay = c.u32(), ac = c.u32();
        std::vector<VkImageView> av(ac);
        std::vector<uint64_t> av_ids(ac);
        for (uint32_t i = 0; i < ac; ++i) { av_ids[i] = c.u64(); av[i] = lookup(views, av_ids[i]); }
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, lookup(rps, rpid), ac, ac ? av.data() : nullptr, w, h, lay};
        VkFramebuffer fb = VK_NULL_HANDLE;
        if (fbci.renderPass && CreateFramebuffer(dev, &fbci, nullptr, &fb) == VK_SUCCESS && fb) {
            fbs[id] = fb;
            fb_att_views[id] = av_ids;
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                std::vector<SnapObjRef> deps;
                deps.reserve(1u + av_ids.size());
                if (rpid) deps.push_back({SnapObjKind::RenderPass, rpid});
                for (uint64_t vid : av_ids) if (vid) deps.push_back({SnapObjKind::ImageView, vid});
                snap_tracker.record_create(SnapObjKind::Framebuffer, id, op, c.p + snap_op_start, c.off - snap_op_start, deps);
            }
            if (tap_cfg.enabled) fb_metas[id] = {w, h, std::move(av_ids)};
        }
        break;
    }
    case SMCL_OP_CREATE_GFX_PIPE:
    case SMCL_OP_CREATE_GFX_PIPE_V2: {
        size_t start_off = c.off;
        uint64_t id = c.u64(), plid = c.u64(), rpid = c.u64();
        (void)c.u32(); // subpass
        uint32_t stc = c.u32();
        LazyPipeRec rec{};
        rec.op = op;
        rec.pl = lookup(pls, plid);
        rec.rp = lookup(rps, rpid);
        rec.stage_mods.resize(stc, VK_NULL_HANDLE);
        rec.stage_spv_keys.resize(stc, 0ull);
        std::vector<SnapObjRef> snap_gfx_deps;
        if (__builtin_expect(snapshot_recording, 0)) {
            if (plid) snap_gfx_deps.push_back({SnapObjKind::PipeLayout, plid});
            if (rpid) snap_gfx_deps.push_back({SnapObjKind::RenderPass, rpid});
        }
        for (uint32_t i = 0; i < stc; ++i) {
            (void)c.u32();
            uint64_t smid = c.u64();
            if (__builtin_expect(snapshot_recording && smid != 0ull, 0)) snap_gfx_deps.push_back({SnapObjKind::ShaderModule, smid});
            rec.stage_mods[i] = lookup(mods, smid);
            auto kit = mod_spv_key.find(smid);
            if (kit != mod_spv_key.end()) rec.stage_spv_keys[i] = kit->second;
            (void)c.str();
            uint8_t em_s = c.u8();
            if (em_s & 1u) {
                uint64_t ih0 = c.u64(), ih1 = c.u64();
                rec.stage_spv_keys[i] = ih0 ^ (ih1 * 0x9E3779B97F4A7C15ull);
            } // inline spv hash (resolved on first bind)
            if (em_s & 2u) (void)c.u32(); // stage flags
            if (em_s & 4u) (void)c.u32(); // requiredSubgroupSize
            if (c.u8()) {
                uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
                uint32_t dsz = c.u32(); c.bytes(dsz);
            }
        }
        uint32_t vbc = c.u32(); c.bytes(vbc * sizeof(VkVertexInputBindingDescription));
        uint32_t vac = c.u32(); c.bytes(vac * sizeof(VkVertexInputAttributeDescription));
        c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo));
        c.bytes(sizeof(VkPipelineRasterizationStateCreateInfo));
        if (c.u32()) c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
        uint32_t cbc = c.u32(); c.bytes(cbc * sizeof(VkPipelineColorBlendAttachmentState));
        c.bytes(16 + 8);
        if (c.u32()) c.bytes(sizeof(VkViewport));
        if (c.u32()) c.bytes(sizeof(VkRect2D));
        uint32_t dsc = c.u32(); c.bytes(dsc * sizeof(VkDynamicState));
        if (c.u32()) { uint32_t dc = c.u32(); c.bytes(dc * sizeof(VkFormat) + 8); }
        if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
            uint32_t em = c.u32();
            if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
            if (em & (1u << 1)) (void)c.u32();
            if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes(vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
            if (em & (1u << 3)) (void)c.u32();
            if (em & (1u << 4)) (void)c.u32();
            if (em & (1u << 5)) (void)c.u32();
            if (em & (1u << 6)) c.bytes(12);
            if (em & (1u << 7)) c.bytes(16);
            if (em & (1u << 8)) c.bytes(8);
            if (em & (1u << 9)) c.bytes(16);
            if (em & (1u << 10)) c.bytes(8);
        }
        if (c.ok && c.off > start_off) {
            rec.payload.assign(c.p + start_off, c.p + c.off);
            auto pit = pipes.find(id);
            if (pit != pipes.end()) {
                if (DestroyPipeline && pit->second) DestroyPipeline(dev, pit->second, nullptr);
                pipes.erase(pit);
            }
            if (__builtin_expect(snapshot_recording, 0)) {
                snap_tracker.record_create(SnapObjKind::Pipeline, id, op, c.p + start_off, c.off - start_off, snap_gfx_deps);
            }
            lazy_pipes[id] = std::move(rec);
            stat_pipes_deferred++;
        }
        break;
    }
    case SMCL_OP_CREATE_COMP_PIPE: {
        size_t start_off = c.off;
        uint64_t id = c.u64(), plid = c.u64(), mid = c.u64();
        (void)c.str();
        uint64_t comp_skey = 0ull;
        auto kit = mod_spv_key.find(mid);
        if (kit != mod_spv_key.end()) comp_skey = kit->second;
        uint8_t em_c = c.u8();
        if (em_c & 1u) {
            uint64_t ih0 = c.u64(), ih1 = c.u64();
            comp_skey = ih0 ^ (ih1 * 0x9E3779B97F4A7C15ull);
        }
        if (em_c & 2u) (void)c.u32();
        if (em_c & 4u) (void)c.u32();
        if (c.u8()) {
            uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
            uint32_t dsz = c.u32(); c.bytes(dsz);
        }
        if (c.ok && c.off > start_off) {
            LazyPipeRec rec{};
            rec.op = op;
            rec.pl = lookup(pls, plid);
            rec.stage_mods.push_back(lookup(mods, mid));
            rec.stage_spv_keys.push_back(comp_skey);
            rec.payload.assign(c.p + start_off, c.p + c.off);
            auto pit = pipes.find(id);
            if (pit != pipes.end()) {
                if (DestroyPipeline && pit->second) DestroyPipeline(dev, pit->second, nullptr);
                pipes.erase(pit);
            }
            if (__builtin_expect(snapshot_recording, 0)) {
                std::vector<SnapObjRef> deps;
                if (plid) deps.push_back({SnapObjKind::PipeLayout, plid});
                if (mid) deps.push_back({SnapObjKind::ShaderModule, mid});
                snap_tracker.record_create(SnapObjKind::Pipeline, id, op, c.p + start_off, c.off - start_off, deps);
            }
            if (comp_skey != 0ull) comp_pipe_spv_key[id] = comp_skey;
            lazy_pipes[id] = std::move(rec);
            stat_pipes_deferred++;
        }
        break;
    }
    case SMCL_OP_CREATE_QUERY_POOL: {
        const size_t snap_op_start = c.off;
        uint64_t qid = c.u64();
        VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        ci.flags = (VkQueryPoolCreateFlags)c.u32();
        ci.queryType = (VkQueryType)c.u32();
        ci.queryCount = c.u32();
        ci.pipelineStatistics = (VkQueryPipelineStatisticFlags)c.u32();
        if (CreateQueryPool) {
            VkQueryPool qp = VK_NULL_HANDLE;
            if (CreateQueryPool(dev, &ci, nullptr, &qp) == VK_SUCCESS && qp) {
                qpools[qid] = qp;
                qpool_metas[qid] = QueryPoolMeta{ci.queryType, ci.queryCount, ci.pipelineStatistics};
                clear_snap_qpool_slots(qid, 0u, UINT32_MAX);
                snap_qpool_deferred_reset.erase(qid);
                if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                    snap_tracker.record_create(SnapObjKind::QueryPool, qid, op, c.p + snap_op_start, c.off - snap_op_start);
                }
                qpool_dirty.on_create(qid, ci.queryCount);
                if (ci.queryCount > 0u) {
                    if (has_host_qreset && ResetQueryPool) ResetQueryPool(dev, qp, 0u, ci.queryCount);
                    else pending_qresets.push_back({qp, 0u, ci.queryCount});
                }
            }
        }
        break;
    }
    case SMCL_OP_HOST_RESET_QPOOL: {
        uint64_t qid = c.u64(); uint32_t fq = c.u32(), qc = c.u32();
        VkQueryPool qp = lookup(qpools, qid);
        if (qp) {
            clear_snap_qpool_slots(qid, fq, qc);
            if (!sync_mode && CmdResetQueryPool && has_gpu_work_inflight()) {
                // Defer to in-CB coalesced CmdResetQueryPool at the entry of the CB that next
                // reuses these queries (satisfies VVL record-time + submit-time checks even when
                // submits are coalesced, and avoids extra preamble CBs / upload-queue switches).
                // Mark the range dirty so even a query written by an earlier unsubmitted CB or
                // skipped trimmed frame is guaranteed to be reset in-CB before next use.
                for (uint32_t qi = 0; qi < qc; ++qi) qpool_dirty.mark_dirty(qid, fq + qi);
                if (__builtin_expect(snapshot_recording, 0)) {
                    auto& ds = snap_qpool_deferred_reset[qid];
                    for (uint32_t qi = 0; qi < qc; ++qi) ds.insert(fq + qi);
                }
                stat_qpool_ops++;
            } else if (ResetQueryPool && has_host_qreset) {
                ResetQueryPool(dev, qp, fq, qc);
                qpool_dirty.mark_clean(qid, fq, qc);
                if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(qid, fq, qc);
                stat_qpool_ops++;
            }
        }
        break;
    }
    case SMCL_OP_CREATE_AS: {
        const size_t snap_op_start = c.off;
        uint64_t as_id = c.u64();
        uint32_t fl = c.u32();
        uint64_t bid = c.u64(), off = c.u64(), sz = c.u64();
        uint32_t ty = c.u32();
        uint64_t da = c.u64();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        if (has_as && CreateAccelerationStructureKHR) {
            if (!has_as_cr && rt_scratch_bda == 0) ensure_rt_scratch(64ull * 1024ull * 1024ull);
            VkBuffer b = lookup(bufs, bid);
            if (b) {
                VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                ci.createFlags = (VkAccelerationStructureCreateFlagsKHR)fl;
                if (!has_as_cr) { ci.createFlags &= ~VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR; da = 0; }
                else if (da != 0ULL) ci.createFlags |= VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
                ci.buffer = b; ci.offset = off; ci.size = sz;
                ci.type = (VkAccelerationStructureTypeKHR)ty;
                ci.deviceAddress = da;
                VkAccelerationStructureKHR las = VK_NULL_HANDLE;
                VkResult r = CreateAccelerationStructureKHR(dev, &ci, nullptr, &las);
                if (r != VK_SUCCESS && (da != 0ULL || (ci.createFlags & VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR))) {
                    ci.createFlags &= ~VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
                    ci.deviceAddress = 0ULL;
                    r = CreateAccelerationStructureKHR(dev, &ci, nullptr, &las);
                }
                if (r == VK_SUCCESS && las) {
                    asses[as_id] = las;
                    as_sizes[as_id] = sz;
                    as_types[as_id] = ty;
                    as_buf_ids[as_id] = bid;
                    as_buf_offs[as_id] = off;
                    snap_as_built_ids.erase(as_id);
                    snap_as_build_seq.erase(as_id);
                    VkDeviceAddress live_da_rec = 0ull;
                    if (GetAccelerationStructureDeviceAddressKHR) {
                        VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, las};
                        live_da_rec = GetAccelerationStructureDeviceAddressKHR(dev, &ai);
                    }
                    if (da != 0ULL && live_da_rec) {
                        if (live_da_rec == da) stat_bda_exact++;
                        else { stat_bda_reloc++; register_bda(da, sz, live_da_rec); }
                    }
                    if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                        snap_tracker.record_create(SnapObjKind::AccelStruct, as_id, op, c.p + snap_op_start, c.off - snap_op_start, {{SnapObjKind::Buffer, bid}});
                        if (live_da_rec != 0ull) snap_as_bda_recs[as_id] = {1u, as_id, da, live_da_rec, sz};
                    }
                }
            }
        }
#else
        (void)as_id; (void)fl; (void)bid; (void)off; (void)sz; (void)ty; (void)da;
#endif
        break;
    }
    case SMCL_OP_GET_AS_BDA: {
        const size_t snap_op_start = c.off;
        uint64_t as_id = c.u64(), rec_bda = c.u64(), sz = c.u64();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        VkAccelerationStructureKHR las = lookup(asses, as_id);
        if (las && rec_bda && GetAccelerationStructureDeviceAddressKHR) {
            VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, las};
            VkDeviceAddress live_bda = GetAccelerationStructureDeviceAddressKHR(dev, &ai);
            auto sit = as_sizes.find(as_id);
            if (sit != as_sizes.end() && sit->second > sz) sz = sit->second;
            if (live_bda == rec_bda) stat_bda_exact++;
            else if (live_bda) { stat_bda_reloc++; register_bda(rec_bda, sz, live_bda); }
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_attach(SnapObjKind::AccelStruct, as_id, op, c.p + snap_op_start, c.off - snap_op_start);
                snap_as_bda_recs[as_id] = {1u, as_id, rec_bda, live_bda, sz};
            }
        }
#else
        (void)as_id; (void)rec_bda; (void)sz;
#endif
        break;
    }
    case SMCL_OP_CREATE_RT_PIPE:
    case SMCL_OP_CREATE_RT_PIPE_V2: {
        const size_t snap_op_start = c.off;
        uint64_t pid = c.u64();
        std::vector<SnapObjRef> snap_rt_deps;
        uint32_t fl = c.u32();
        uint64_t plid = c.u64();
        uint32_t max_depth = c.u32();
        uint32_t stc = c.u32();
        std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
        std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
        std::vector<std::string> names(stc);
        std::vector<VkSpecializationInfo> specs(stc);
        std::vector<std::vector<VkSpecializationMapEntry>> smaps(stc);
        std::vector<std::vector<uint8_t>> sdata(stc);
        bool stages_ok = true;
        for (uint32_t i = 0; i < stc; ++i) {
            uint32_t st = c.u32();
            uint64_t mid = c.u64();
            names[i] = c.str();
            uint8_t ext_mask = c.u8();
            VkShaderModule sm = VK_NULL_HANDLE;
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                sm = get_or_create_inline_mod(h0, h1, pool_dir, zstd);
            } else {
                if (__builtin_expect(snapshot_recording && mid != 0ull, 0)) snap_rt_deps.push_back({SnapObjKind::ShaderModule, mid});
                sm = lookup(mods, mid);
            }
            VkPipelineShaderStageCreateFlags st_flags = (ext_mask & 2u) ? (VkPipelineShaderStageCreateFlags)c.u32() : 0u;
            uint32_t req_sg = (ext_mask & 4u) ? c.u32() : 0u;
            if (req_sg) req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg};
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32();
                smaps[i].resize(ec);
                const uint8_t* ep = c.bytes(ec * sizeof(VkSpecializationMapEntry));
                if (ep && ec) std::memcpy(smaps[i].data(), ep, ec * sizeof(VkSpecializationMapEntry));
                uint32_t dsz = c.u32();
                sdata[i].resize(dsz);
                const uint8_t* dp = c.bytes(dsz);
                if (dp && dsz) std::memcpy(sdata[i].data(), dp, dsz);
                specs[i] = {ec, smaps[i].data(), dsz, sdata[i].data()};
            }
            if (!sm) stages_ok = false;
            stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, req_sg ? (const void*)&req_sgs[i] : nullptr, st_flags,
                         (VkShaderStageFlagBits)st, sm, names[i].c_str(), has_spec ? &specs[i] : nullptr};
        }
        uint32_t grc = c.u32();
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups(grc);
        for (uint32_t i = 0; i < grc; ++i) {
            groups[i] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
            groups[i].type = (VkRayTracingShaderGroupTypeKHR)c.u32();
            groups[i].generalShader = c.u32();
            groups[i].closestHitShader = c.u32();
            groups[i].anyHitShader = c.u32();
            groups[i].intersectionShader = c.u32();
        }
#else
        c.bytes(grc * 20u);
#endif
        uint32_t dsc = c.u32();
        std::vector<VkDynamicState> dss_v(dsc);
        if (dsc) {
            const uint8_t* dp = c.bytes(dsc * sizeof(VkDynamicState));
            if (dp) std::memcpy(dss_v.data(), dp, dsc * sizeof(VkDynamicState));
        }
        bool has_lib_iface = false;
        uint32_t lib_max_payload = 128u, lib_max_hit_attr = 32u;
        uint32_t lib_cnt = 0u;
        std::vector<uint64_t> lib_ids;
        if (op == SMCL_OP_CREATE_RT_PIPE_V2) {
            has_lib_iface = (c.u8() != 0u);
            if (has_lib_iface) {
                lib_max_payload = c.u32();
                lib_max_hit_attr = c.u32();
            }
            lib_cnt = c.u32();
            lib_ids.resize(lib_cnt);
            for (uint32_t li = 0; li < lib_cnt && c.ok; ++li) lib_ids[li] = c.u64();
        }
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        std::vector<VkPipeline> lib_pipes(lib_cnt, VK_NULL_HANDLE);
        bool libs_ok = true;
        for (uint32_t li = 0; li < lib_cnt; ++li) {
            lib_pipes[li] = lookup(pipes, lib_ids[li]);
            if (!lib_pipes[li]) libs_ok = false;
        }
        if (has_rt_pipe && CreateRayTracingPipelinesKHR && stages_ok && libs_ok && (stc > 0u || lib_cnt > 0u)) {
            VkPipelineLayout pl = lookup(pls, plid);
            VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, dsc, dsc ? dss_v.data() : nullptr};
            VkRayTracingPipelineCreateInfoKHR rci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
            rci.flags = (VkPipelineCreateFlags)fl;
            bool has_raygen_stage = false;
            for (uint32_t si = 0; si < stc; ++si) {
                if (stages[si].stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) { has_raygen_stage = true; break; }
            }
            VkRayTracingPipelineInterfaceCreateInfoKHR lib_iface{
                VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR, nullptr, lib_max_payload, lib_max_hit_attr};
            if (!has_raygen_stage && lib_cnt == 0u && (rci.flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) == 0u) {
                rci.flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
            }
            if (has_lib_iface || (rci.flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) != 0u) {
                rci.pLibraryInterface = &lib_iface;
            }
            VkPipelineLibraryCreateInfoKHR lib_ci{
                VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, nullptr, lib_cnt, lib_cnt ? lib_pipes.data() : nullptr};
            if (lib_cnt > 0u) {
                rci.pLibraryInfo = &lib_ci;
            }
            rci.stageCount = stc; rci.pStages = stc ? stages.data() : nullptr;
            rci.groupCount = grc; rci.pGroups = grc ? groups.data() : nullptr;
            rci.maxPipelineRayRecursionDepth = max_depth;
            rci.pDynamicState = dsc ? &dsi : nullptr;
            rci.layout = pl;
            VkPipeline lp = VK_NULL_HANDLE;
            if (pl && CreateRayTracingPipelinesKHR(dev, VK_NULL_HANDLE, pcache, 1, &rci, nullptr, &lp) == VK_SUCCESS && lp) {
                pipes[pid] = lp;
                stat_pipes_compiled++;
                if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                    if (plid) snap_rt_deps.push_back({SnapObjKind::PipeLayout, plid});
                    for (uint64_t lid : lib_ids) if (lid) snap_rt_deps.push_back({SnapObjKind::Pipeline, lid});
                    snap_tracker.record_create(SnapObjKind::Pipeline, pid, op, c.p + snap_op_start, c.off - snap_op_start, snap_rt_deps);
                }
            } else {
                stat_pipe_fail++;
            }
        }
#else
        (void)pid; (void)fl; (void)plid; (void)max_depth; (void)stages_ok;
        (void)has_lib_iface; (void)lib_max_payload; (void)lib_max_hit_attr; (void)lib_cnt;
#endif
        break;
    }
    case SMCL_OP_RT_GROUP_HANDLES: {
        const size_t snap_op_start = c.off;
        uint64_t pid = c.u64();
        uint32_t fg = c.u32(), gc = c.u32(), hsz = c.u32();
        const uint8_t* rec_bytes = c.bytes((size_t)gc * (size_t)hsz);
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        if (has_rt_pipe && GetRayTracingShaderGroupHandlesKHR && rec_bytes && gc > 0 && hsz > 0) {
            VkPipeline lp = lookup(pipes, pid);
            if (lp) {
                std::vector<uint8_t> live_bytes((size_t)gc * (size_t)hsz, 0u);
                if (GetRayTracingShaderGroupHandlesKHR(dev, lp, fg, gc, live_bytes.size(), live_bytes.data()) == VK_SUCCESS) {
                    bda_reloc.set_sbt_handle_size(hsz);
                    for (uint32_t g = 0; g < gc; ++g) {
                        const uint8_t* rh = rec_bytes + (size_t)g * hsz;
                        const uint8_t* lh = live_bytes.data() + (size_t)g * hsz;
                        if (std::memcmp(rh, lh, hsz) != 0) {
                            bda_reloc.register_sbt_remap(
                                std::string(reinterpret_cast<const char*>(rh), hsz),
                                std::vector<uint8_t>(lh, lh + hsz));
                        }
                    }
                    if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                        snap_tracker.record_attach(SnapObjKind::Pipeline, pid, op, c.p + snap_op_start, c.off - snap_op_start);
                    }
                }
            }
        }
#else
        (void)pid; (void)fg; (void)rec_bytes;
#endif
        break;
    }
    case SMCL_OP_CREATE_MICROMAP: {
        const size_t snap_op_start = c.off;
        uint64_t mm_id = c.u64();
        uint32_t fl = c.u32();
        uint64_t bid = c.u64(), off = c.u64(), sz = c.u64();
        uint32_t ty = c.u32();
        uint64_t da = c.u64();
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        if (has_omm && CreateMicromapEXT) {
            VkBuffer b = lookup(bufs, bid);
            if (b) {
                VkMicromapCreateInfoEXT ci{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
                ci.createFlags = (VkMicromapCreateFlagsEXT)fl;
                ci.buffer = b; ci.offset = off; ci.size = sz;
                ci.type = (VkMicromapTypeEXT)ty; ci.deviceAddress = da;
                VkMicromapEXT lmm = VK_NULL_HANDLE;
                if (CreateMicromapEXT(dev, &ci, nullptr, &lmm) == VK_SUCCESS && lmm) { micromaps[mm_id] = lmm; if (__builtin_expect(snapshot_recording && c.ok, 0)) snap_tracker.record_create(SnapObjKind::Micromap, mm_id, op, c.p + snap_op_start, c.off - snap_op_start, {{SnapObjKind::Buffer, bid}}); }
            }
        }
#else
        (void)mm_id; (void)fl; (void)bid; (void)off; (void)sz; (void)ty; (void)da;
#endif
        break;
    }
        default: return false;
    }
    return true;
}

} // namespace smrast::replay
