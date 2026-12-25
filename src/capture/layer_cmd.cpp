// Part of VkLayer_SMRAST_calllog (layer_cmd)
#include "layer_internal.h"

#pragma GCC visibility push(hidden)
namespace smrast::capture::layer {

#define REC_BEGIN(cb) DevData* dd = get_dev(cb); if (g_sm_calllog_enabled) { if (CbRec* rec = get_cb(dd, cb)) {
#define REC_END() } }

VKAPI_ATTR void VKAPI_CALL hk_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BIND_PIPE; c.u[0] = (uint32_t)bp; c.h[0] = (uint64_t)(uintptr_t)p;
    rec->cmds.push_back(std::move(c));
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS &&
        __builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
        rec->sr_bound_gfx_keep_reason = smrast::capture::skip_render().pipeline_keep_reason(dd->device, p);
    }
    REC_END()
    dd->CmdBindPipeline(cb, bp, p);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBindDescriptorSets(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t first,
    uint32_t cnt, const VkDescriptorSet* sets, uint32_t dcnt, const uint32_t* doffs) {
    REC_BEGIN(cb)
    if (cnt && sets) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_DS;
        c.u[0] = (uint32_t)bp; c.u[1] = first; c.u[2] = cnt; c.h[0] = (uint64_t)(uintptr_t)pl;
        c.blob.resize(cnt * 8u);
        uint64_t* dst = reinterpret_cast<uint64_t*>(c.blob.data());
        for (uint32_t k = 0; k < cnt; ++k) dst[k] = (uint64_t)(uintptr_t)sets[k];
        if (dcnt && doffs) c.dyn_offs.assign(doffs, doffs + dcnt);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBindDescriptorSets(cb, bp, pl, first, cnt, sets, dcnt, doffs);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdPushConstants(
    VkCommandBuffer cb, VkPipelineLayout pl, VkShaderStageFlags st, uint32_t off, uint32_t sz, const void* vals) {
    REC_BEGIN(cb)
    if (sz && vals) {
        SmSecCmd c{}; c.type = SmSecCmd::PUSH_CONST;
        c.h[0] = (uint64_t)(uintptr_t)pl; c.u[0] = (uint32_t)st; c.u[1] = off; c.u[2] = sz;
        c.blob.resize(sz); std::memcpy(c.blob.data(), vals, sz);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdPushConstants(cb, pl, st, off, sz, vals);
}
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
static VkPipelineBindPoint stage_flags_to_bind_point(VkShaderStageFlags st) {
    if ((st & VK_SHADER_STAGE_COMPUTE_BIT) && !(st & VK_SHADER_STAGE_ALL_GRAPHICS))
        return VK_PIPELINE_BIND_POINT_COMPUTE;
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    if ((st & (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
               VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
               VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)) &&
        !(st & VK_SHADER_STAGE_ALL_GRAPHICS))
        return VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
#endif
    return VK_PIPELINE_BIND_POINT_GRAPHICS;
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBindDescriptorSets2KHR(
    VkCommandBuffer cb, const VkBindDescriptorSetsInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->descriptorSetCount && info->pDescriptorSets) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_DS;
        c.u[0] = (uint32_t)stage_flags_to_bind_point(info->stageFlags);
        c.u[1] = info->firstSet; c.u[2] = info->descriptorSetCount;
        c.h[0] = (uint64_t)(uintptr_t)info->layout;
        c.blob.resize(info->descriptorSetCount * 8u);
        uint64_t* dst = reinterpret_cast<uint64_t*>(c.blob.data());
        for (uint32_t k = 0; k < info->descriptorSetCount; ++k) dst[k] = (uint64_t)(uintptr_t)info->pDescriptorSets[k];
        if (info->dynamicOffsetCount && info->pDynamicOffsets)
            c.dyn_offs.assign(info->pDynamicOffsets, info->pDynamicOffsets + info->dynamicOffsetCount);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBindDescriptorSets2KHR(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdPushConstants2KHR(
    VkCommandBuffer cb, const VkPushConstantsInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->size && info->pValues) {
        SmSecCmd c{}; c.type = SmSecCmd::PUSH_CONST;
        c.h[0] = (uint64_t)(uintptr_t)info->layout;
        c.u[0] = (uint32_t)info->stageFlags; c.u[1] = info->offset; c.u[2] = info->size;
        c.blob.resize(info->size); std::memcpy(c.blob.data(), info->pValues, info->size);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdPushConstants2KHR(cb, info);
}
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkViewport* vps) {
    REC_BEGIN(cb)
    if (cnt && vps) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = first; c.u[1] = cnt; c.u[2] = 0u;
        append_bytes(c.blob, vps, cnt * sizeof(VkViewport));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetViewport(cb, first, cnt, vps);
}
static void do_SetVpWithCount(PFN_vkCmdSetViewportWithCount fn, VkCommandBuffer cb, uint32_t cnt, const VkViewport* vps) {
    REC_BEGIN(cb)
    if (cnt && vps) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = 0u; c.u[1] = cnt; c.u[2] = 1u;
        append_bytes(c.blob, vps, cnt * sizeof(VkViewport));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, cnt, vps);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t c, const VkViewport* v) { do_SetVpWithCount(get_dev(cb)->CmdSetViewportWithCount, cb, c, v); }
VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewportWithCountEXT(VkCommandBuffer cb, uint32_t c, const VkViewport* v) { do_SetVpWithCount(get_dev(cb)->CmdSetViewportWithCountEXT, cb, c, v); }

VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkRect2D* scs) {
    REC_BEGIN(cb)
    if (cnt && scs) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = first; c.u[1] = cnt; c.u[2] = 0u;
        append_bytes(c.blob, scs, cnt * sizeof(VkRect2D));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetScissor(cb, first, cnt, scs);
}
static void do_SetScWithCount(PFN_vkCmdSetScissorWithCount fn, VkCommandBuffer cb, uint32_t cnt, const VkRect2D* scs) {
    REC_BEGIN(cb)
    if (cnt && scs) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = 0u; c.u[1] = cnt; c.u[2] = 1u;
        append_bytes(c.blob, scs, cnt * sizeof(VkRect2D));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, cnt, scs);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissorWithCount(VkCommandBuffer cb, uint32_t c, const VkRect2D* s) { do_SetScWithCount(get_dev(cb)->CmdSetScissorWithCount, cb, c, s); }
VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissorWithCountEXT(VkCommandBuffer cb, uint32_t c, const VkRect2D* s) { do_SetScWithCount(get_dev(cb)->CmdSetScissorWithCountEXT, cb, c, s); }

#define DEF_CMD_U1(Name, Ext, Enum, ArgT) \
VKAPI_ATTR void VKAPI_CALL hk_Cmd##Name##Ext(VkCommandBuffer cb, ArgT v) { \
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::Enum; c.u[0] = (uint32_t)v; rec->cmds.push_back(std::move(c)); REC_END() \
    dd->Cmd##Name##Ext(cb, v); \
}
DEF_CMD_U1(SetCullMode, , SET_CULL, VkCullModeFlags)
DEF_CMD_U1(SetCullMode, EXT, SET_CULL, VkCullModeFlags)
DEF_CMD_U1(SetFrontFace, , SET_FF, VkFrontFace)
DEF_CMD_U1(SetFrontFace, EXT, SET_FF, VkFrontFace)
DEF_CMD_U1(SetPrimitiveTopology, , SET_TOPO, VkPrimitiveTopology)
DEF_CMD_U1(SetPrimitiveTopology, EXT, SET_TOPO, VkPrimitiveTopology)
DEF_CMD_U1(SetDepthTestEnable, , SET_DTEST, VkBool32)
DEF_CMD_U1(SetDepthTestEnable, EXT, SET_DTEST, VkBool32)
DEF_CMD_U1(SetDepthWriteEnable, , SET_DWRITE, VkBool32)
DEF_CMD_U1(SetDepthWriteEnable, EXT, SET_DWRITE, VkBool32)
DEF_CMD_U1(SetDepthCompareOp, , SET_DOP, VkCompareOp)
DEF_CMD_U1(SetDepthCompareOp, EXT, SET_DOP, VkCompareOp)
DEF_CMD_U1(SetDepthBoundsTestEnable, , SET_DB_EN, VkBool32)
DEF_CMD_U1(SetDepthBoundsTestEnable, EXT, SET_DB_EN, VkBool32)
DEF_CMD_U1(SetStencilTestEnable, , SET_STEST, VkBool32)
DEF_CMD_U1(SetStencilTestEnable, EXT, SET_STEST, VkBool32)
DEF_CMD_U1(SetDepthBiasEnable, , SET_DBIAS_EN, VkBool32)
DEF_CMD_U1(SetDepthBiasEnable, EXT, SET_DBIAS_EN, VkBool32)
DEF_CMD_U1(SetRasterizerDiscardEnable, , SET_RDISC, VkBool32)
DEF_CMD_U1(SetRasterizerDiscardEnable, EXT, SET_RDISC, VkBool32)
DEF_CMD_U1(SetPrimitiveRestartEnable, , SET_PREST, VkBool32)
DEF_CMD_U1(SetPrimitiveRestartEnable, EXT, SET_PREST, VkBool32)
#undef DEF_CMD_U1

VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBounds(VkCommandBuffer cb, float mn, float mx) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DB; c.f[0] = mn; c.f[1] = mx; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDepthBounds(cb, mn, mx);
}
static void do_SetStencilOp(PFN_vkCmdSetStencilOp fn, VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp fop, VkStencilOp pop, VkStencilOp dfop, VkCompareOp cop) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SOP; c.u[0] = fm; c.u[1] = fop; c.u[2] = pop; c.u[3] = dfop; c.u[4] = cop; rec->cmds.push_back(std::move(c)); REC_END()
    fn(cb, fm, fop, pop, dfop, cop);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp a, VkStencilOp b, VkStencilOp c, VkCompareOp d) { do_SetStencilOp(get_dev(cb)->CmdSetStencilOp, cb, fm, a, b, c, d); }
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilOpEXT(VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp a, VkStencilOp b, VkStencilOp c, VkCompareOp d) { do_SetStencilOp(get_dev(cb)->CmdSetStencilOpEXT, cb, fm, a, b, c, d); }

VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SREF; c.u[0] = fm; c.u[1] = v; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetStencilReference(cb, fm, v);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SCMASK; c.u[0] = fm; c.u[1] = v; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetStencilCompareMask(cb, fm, v);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SWMASK; c.u[0] = fm; c.u[1] = v; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetStencilWriteMask(cb, fm, v);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBias(VkCommandBuffer cb, float cf, float cl, float sf) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DBIAS; c.f[0] = cf; c.f[1] = cl; c.f[2] = sf; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDepthBias(cb, cf, cl, sf);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBias2EXT(VkCommandBuffer cb, const VkDepthBiasInfoEXT* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_DBIAS2;
        c.f[0] = info->depthBiasConstantFactor; c.f[1] = info->depthBiasClamp; c.f[2] = info->depthBiasSlopeFactor;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(info->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
                auto* ri = (const VkDepthBiasRepresentationInfoEXT*)n;
                c.u[0] = (uint32_t)ri->depthBiasRepresentation; c.u[1] = ri->depthBiasExact ? 1u : 0u;
                break;
            }
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetDepthBias2EXT(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetLineWidth(VkCommandBuffer cb, float lw) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_LW; c.f[0] = lw; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetLineWidth(cb, lw);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetLineStippleEXT(VkCommandBuffer cb, uint32_t fac, uint16_t pat) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_LSTIP; c.u[0] = fac; c.u[1] = pat; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetLineStippleEXT(cb, fac, pat);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetBlendConstants(VkCommandBuffer cb, const float bc[4]) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_BCONST; std::memcpy(c.f, bc, 16); rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetBlendConstants(cb, bc);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetColorWriteEnableEXT(VkCommandBuffer cb, uint32_t cnt, const VkBool32* en) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::SET_CWE; c.u[0] = cnt;
    uint32_t mask = 0; for (uint32_t k = 0; k < std::min(cnt, 16u); ++k) if (en && en[k]) mask |= (1u << k);
    c.u[1] = mask; rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdSetColorWriteEnableEXT(cb, cnt, en);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleEXT(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkRect2D* r) {
    REC_BEGIN(cb)
    if (cnt && r) { SmSecCmd c{}; c.type = SmSecCmd::SET_DRECT; c.u[0] = first; c.u[1] = cnt; append_bytes(c.blob, r, cnt * sizeof(VkRect2D)); rec->cmds.push_back(std::move(c)); }
    REC_END()
    dd->CmdSetDiscardRectangleEXT(cb, first, cnt, r);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleEnableEXT(VkCommandBuffer cb, VkBool32 en) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DRECT_EN; c.u[0] = en ? 1u : 0u; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDiscardRectangleEnableEXT(cb, en);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleModeEXT(VkCommandBuffer cb, VkDiscardRectangleModeEXT m) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DRECT_MODE; c.u[0] = (uint32_t)m; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDiscardRectangleModeEXT(cb, m);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetVertexInputEXT(
    VkCommandBuffer cb, uint32_t bc, const VkVertexInputBindingDescription2EXT* bs,
    uint32_t ac, const VkVertexInputAttributeDescription2EXT* as) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::SET_VTX_IN; c.u[0] = bc; c.u[1] = ac;
    if (bc && bs) append_bytes(c.blob, bs, bc * sizeof(VkVertexInputBindingDescription2EXT));
    if (ac && as) append_bytes(c.blob, as, ac * sizeof(VkVertexInputAttributeDescription2EXT));
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdSetVertexInputEXT(cb, bc, bs, ac, as);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetSampleLocationsEXT(VkCommandBuffer cb, const VkSampleLocationsInfoEXT* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SAMPLE_LOCS;
        c.u[0] = info->sampleLocationsCount; c.u[1] = (uint32_t)info->sampleLocationsPerPixel;
        if (info->sampleLocationsCount && info->pSampleLocations)
            append_bytes(c.blob, info->pSampleLocations, info->sampleLocationsCount * sizeof(VkSampleLocationEXT));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetSampleLocationsEXT(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetSampleLocationsEnableEXT(VkCommandBuffer cb, VkBool32 en) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SAMPLE_LOCS; c.u[0] = 0xFFFFFFFFu; c.u[1] = en ? 1u : 0u; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetSampleLocationsEnableEXT(cb, en);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetPatchControlPointsEXT(VkCommandBuffer cb, uint32_t cp) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_PATCH_CP; c.u[0] = cp; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetPatchControlPointsEXT(cb, cp);
}
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRasterizationSamplesEXT(VkCommandBuffer cb, VkSampleCountFlagBits samples) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_RAST_SAMPLES; c.u[0] = (uint32_t)samples; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetRasterizationSamplesEXT(cb, samples);
}
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdSetFragmentShadingRateKHR(VkCommandBuffer cb, const VkExtent2D* fs, const VkFragmentShadingRateCombinerOpKHR ops[2]) {
    REC_BEGIN(cb)
    if (fs && ops) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VRS;
        c.u[0] = fs->width; c.u[1] = fs->height; c.u[2] = (uint32_t)ops[0]; c.u[3] = (uint32_t)ops[1];
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetFragmentShadingRateKHR(cb, fs, ops);
}
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRenderingAttachmentLocationsKHR(VkCommandBuffer cb, const VkRenderingAttachmentLocationInfoKHR* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_REND_ATT_LOCS;
        c.u[0] = info->colorAttachmentCount; c.u[1] = info->pColorAttachmentLocations ? 1u : 0u;
        if (info->colorAttachmentCount && info->pColorAttachmentLocations)
            append_bytes(c.blob, info->pColorAttachmentLocations, info->colorAttachmentCount * sizeof(uint32_t));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetRenderingAttachmentLocationsKHR(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRenderingInputAttachmentIndicesKHR(VkCommandBuffer cb, const VkRenderingInputAttachmentIndexInfoKHR* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_REND_IN_ATT_IDXS;
        c.u[0] = info->colorAttachmentCount; c.u[1] = info->pColorAttachmentInputIndices ? 1u : 0u;
        if (info->colorAttachmentCount && info->pColorAttachmentInputIndices)
            append_bytes(c.blob, info->pColorAttachmentInputIndices, info->colorAttachmentCount * sizeof(uint32_t));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetRenderingInputAttachmentIndicesKHR(cb, info);
}
#endif

static void rec_bind_vb(CbRec* rec, uint32_t first, uint32_t cnt, const VkBuffer* bs, const VkDeviceSize* offs) {
    if (!cnt || !bs || !offs) return;
    SmSecCmd c{}; c.type = SmSecCmd::BIND_VB; c.u[0] = first; c.u[1] = cnt;
    c.blob.resize(cnt * 16u);
    uint64_t* dst_b = reinterpret_cast<uint64_t*>(c.blob.data());
    VkDeviceSize* dst_o = reinterpret_cast<VkDeviceSize*>(c.blob.data() + cnt * 8u);
    for (uint32_t k = 0; k < cnt; ++k) { dst_b[k] = (uint64_t)(uintptr_t)bs[k]; dst_o[k] = offs[k]; }
    rec->cmds.push_back(std::move(c));
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkBuffer* bs, const VkDeviceSize* offs) {
    REC_BEGIN(cb) rec_bind_vb(rec, first, cnt, bs, offs); REC_END()
    dd->CmdBindVertexBuffers(cb, first, cnt, bs, offs);
}
static void do_BindVB2(PFN_vkCmdBindVertexBuffers2 fn, VkCommandBuffer cb, uint32_t first, uint32_t cnt,
                       const VkBuffer* bs, const VkDeviceSize* offs, const VkDeviceSize* sizes, const VkDeviceSize* strides) {
    REC_BEGIN(cb)
    rec_bind_vb(rec, first, cnt, bs, offs);
    if (cnt && (strides || sizes)) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_VB2_STRIDE;
        c.u[0] = first; c.u[1] = cnt; c.u[2] = strides ? 1u : 0u; c.u[3] = sizes ? 1u : 0u;
        if (strides) append_bytes(c.blob, strides, cnt * sizeof(VkDeviceSize));
        if (sizes) append_bytes(c.blob, sizes, cnt * sizeof(VkDeviceSize));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, first, cnt, bs, offs, sizes, strides);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers2(VkCommandBuffer cb, uint32_t f, uint32_t c, const VkBuffer* b, const VkDeviceSize* o, const VkDeviceSize* sz, const VkDeviceSize* st) { do_BindVB2(get_dev(cb)->CmdBindVertexBuffers2, cb, f, c, b, o, sz, st); }
VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers2EXT(VkCommandBuffer cb, uint32_t f, uint32_t c, const VkBuffer* b, const VkDeviceSize* o, const VkDeviceSize* sz, const VkDeviceSize* st) { do_BindVB2(get_dev(cb)->CmdBindVertexBuffers2EXT, cb, f, c, b, o, sz, st); }

VKAPI_ATTR void VKAPI_CALL hk_CmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkIndexType it) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::BIND_IB; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = (uint32_t)it; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdBindIndexBuffer(cb, b, off, it);
}
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdBindIndexBuffer2KHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, VkIndexType it) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::BIND_IB; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = (uint32_t)it; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdBindIndexBuffer2KHR(cb, b, off, sz, it);
}
#endif

static inline bool sr_should_drop_draw_for_cb(const CbRec* rec) {
    auto& sr = smrast::capture::skip_render();
    if (__builtin_expect(!sr.is_active(), 1)) return false;
    return sr.should_drop_draw(rec->sr_is_reusable, rec->sr_bound_gfx_keep_reason, rec->sr_active_occ_queries, rec->sr_rp_keep_live);
}

static inline void count_cb_draw(CbRec* rec) noexcept {
    ++rec->total_draws;
    if (rec->active_depth.img != VK_NULL_HANDLE) ++rec->active_depth_draws;
}

struct MidZSnapEmit {
    bool should_emit = false;
    VkImage img = VK_NULL_HANDLE;
    VkBuffer dst_buf = VK_NULL_HANDLE;
    uint32_t w = 0u;
    uint32_t h = 0u;
    VkImageLayout end_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageAspectFlags barrier_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
};

static void prepare_mid_frame_zsnap(DevData* dd, CbRec* rec, MidZSnapEmit& out) {
    out = {};
    if (!dd || !rec || !dd->zsnap_mid_active.load(std::memory_order_relaxed)) return;
    if (rec->is_secondary || rec->sr_is_reusable) return;
    const auto& ad = rec->active_depth;
    if (!ad.can_mid_capture || ad.img == VK_NULL_HANDLE || rec->active_depth_suspending) return;
    if (rec->active_depth_draws == 0u) return;
    if (rec->active_depth_area_w > 0u && rec->active_depth_area_h > 0u) {
        if (static_cast<uint64_t>(rec->active_depth_area_w) * 100ull < static_cast<uint64_t>(ad.w) * 40ull ||
            static_cast<uint64_t>(rec->active_depth_area_h) * 100ull < static_cast<uint64_t>(ad.h) * 40ull) {
            return;
        }
    }
    const uint32_t dbpp = smrast::capture::depth_format_bytes_per_pixel(ad.fmt);
    if (dbpp == 0u) return;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(ad.w) * static_cast<VkDeviceSize>(ad.h) * dbpp;
    if (bytes == 0ull || bytes > DevData::kZsnapMidBufSize) return;

    VkBuffer mid_buf = VK_NULL_HANDLE;
    bool exact_match = false;
    bool qualified = false;
    {
        std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
        if (dd->zsnap_mid_buf == VK_NULL_HANDLE) return;
        mid_buf = dd->zsnap_mid_buf;
        for (uint32_t i = 0u; i < dd->zsnap_recent_target_cnt; ++i) {
            if (dd->zsnap_recent_targets[i] == ad.img) {
                exact_match = true;
                break;
            }
        }
        const uint32_t min_draws = (dd->zsnap_target_prev_draws >= 5u)
            ? 5u
            : std::max<uint32_t>(1u, dd->zsnap_target_prev_draws);
        if (exact_match) {
            qualified = (rec->active_depth_draws >= min_draws);
        } else if (!rec->wrote_zsnap_mid_exact &&
                   ad.w == dd->zsnap_target_w && ad.h == dd->zsnap_target_h && ad.fmt == dd->zsnap_target_fmt) {
            const uint32_t shape_min = std::max<uint32_t>(min_draws, dd->zsnap_target_prev_draws / 3u);
            qualified = (rec->active_depth_draws >= shape_min);
        }
    }
    if (!qualified || mid_buf == VK_NULL_HANDLE) return;

    const bool same_shape = rec->wrote_zsnap_mid &&
        rec->zsnap_mid_w == ad.w && rec->zsnap_mid_h == ad.h && rec->zsnap_mid_fmt == ad.fmt;
    rec->wrote_zsnap_mid = true;
    if (exact_match) rec->wrote_zsnap_mid_exact = true;
    rec->zsnap_mid_w = ad.w;
    rec->zsnap_mid_h = ad.h;
    rec->zsnap_mid_fmt = ad.fmt;
    if (ad.has_clear || !same_shape) {
        rec->zsnap_mid_clear_z = ad.clear_z;
        rec->zsnap_mid_has_clear = ad.has_clear;
    }

    out.should_emit = true;
    out.img = ad.img;
    out.dst_buf = mid_buf;
    out.w = ad.w;
    out.h = ad.h;
    out.end_layout = ad.end_layout;
    out.barrier_aspect = ad.barrier_aspect;
}

static void emit_mid_frame_zsnap(DevData* dd, VkCommandBuffer cb, const MidZSnapEmit& e) {
    if (!dd || !e.should_emit || !e.img || !e.dst_buf || !dd->CmdPipelineBarrier || !dd->CmdCopyImageToBuffer) return;
    VkBufferMemoryBarrier pre_buf{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        e.dst_buf, 0u, VK_WHOLE_SIZE
    };
    VkImageMemoryBarrier pre_img{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        e.end_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        e.img, {e.barrier_aspect, 0u, 1u, 0u, 1u}
    };
    dd->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, 1, &pre_buf, 1, &pre_img);

    VkBufferImageCopy dreg{};
    dreg.bufferOffset = 0u;
    dreg.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 0u, 1u};
    dreg.imageExtent = {e.w, e.h, 1u};
    dd->CmdCopyImageToBuffer(cb, e.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, e.dst_buf, 1u, &dreg);

    VkBufferMemoryBarrier post_buf{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        e.dst_buf, 0u, VK_WHOLE_SIZE
    };
    VkImageMemoryBarrier post_img{
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, e.end_layout,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        e.img, {e.barrier_aspect, 0u, 1u, 0u, 1u}
    };
    dd->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0, 0, nullptr, 1, &post_buf, 1, &post_img);
}

static inline void flush_active_depth_pass(CbRec* rec) {
    if (rec->active_depth.img != VK_NULL_HANDLE && rec->active_depth_draws > 0u) {
        rec->depth_passes.push_back(smrast::capture::DepthPassHit{
            rec->active_depth.img, rec->active_depth_draws,
            rec->active_depth.clear_z, rec->active_depth.has_clear,
            rec->active_depth_area_w, rec->active_depth_area_h});
    }
    rec->active_depth = {};
    rec->active_depth_draws = 0u;
    rec->active_depth_area_w = 0u;
    rec->active_depth_area_h = 0u;
    rec->active_depth_suspending = false;
}

VKAPI_ATTR void VKAPI_CALL hk_CmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW; c.u[0] = vc; c.u[1] = ic; c.u[2] = fv; c.u[3] = fi; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) dd->CmdDraw(cb, vc, ic, fv, fi);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexed(VkCommandBuffer cb, uint32_t ic, uint32_t inst, uint32_t fi, int32_t vo, uint32_t finst) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX; c.u[0] = ic; c.u[1] = inst; c.u[2] = fi; c.i[0] = vo; c.u[3] = finst; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) dd->CmdDrawIndexed(cb, ic, inst, fi, vo, finst);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = dc; c.u[1] = st; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) dd->CmdDrawIndirect(cb, b, off, dc, st);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = dc; c.u[1] = st; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) dd->CmdDrawIndexedIndirect(cb, b, off, dc, st);
}
static void do_DrawIndCnt(PFN_vkCmdDrawIndirectCount fn, SmSecCmd::Type t, VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkBuffer cntb, VkDeviceSize cntoff, uint32_t mdc, uint32_t st) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = t; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.h[1] = (uint64_t)(uintptr_t)cntb; c.off[1] = cntoff; c.u[0] = mdc; c.u[1] = st; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) fn(cb, b, off, cntb, cntoff, mdc, st);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndirectCount, SmSecCmd::DRAW_IND_CNT, cb, b, o, c, co, m, s); }
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirectCountKHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndirectCountKHR, SmSecCmd::DRAW_IND_CNT, cb, b, o, c, co, m, s); }
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndexedIndirectCount, SmSecCmd::DRAW_IDX_IND_CNT, cb, b, o, c, co, m, s); }
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirectCountKHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndexedIndirectCountKHR, SmSecCmd::DRAW_IDX_IND_CNT, cb, b, o, c, co, m, s); }

VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksEXT(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS; c.u[0] = x; c.u[1] = y; c.u[2] = z; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) dd->CmdDrawMeshTasksEXT(cb, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksIndirectEXT(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = dc; c.u[1] = st; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) dd->CmdDrawMeshTasksIndirectEXT(cb, b, off, dc, st);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksIndirectCountEXT(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cntb, VkDeviceSize co, uint32_t m, uint32_t st) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS_IND_CNT; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o; c.h[1] = (uint64_t)(uintptr_t)cntb; c.off[1] = co; c.u[0] = m; c.u[1] = st; rec->cmds.push_back(std::move(c)); count_cb_draw(rec); drop = sr_should_drop_draw_for_cb(rec); REC_END()
    if (!drop) dd->CmdDrawMeshTasksIndirectCountEXT(cb, b, o, cntb, co, m, st);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginConditionalRenderingEXT(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info) {
    REC_BEGIN(cb) if (info) { SmSecCmd c{}; c.type = SmSecCmd::BEGIN_COND_REND; c.h[0] = (uint64_t)(uintptr_t)info->buffer; c.off[0] = info->offset; c.u[0] = (uint32_t)info->flags; rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdBeginConditionalRenderingEXT(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndConditionalRenderingEXT(VkCommandBuffer cb) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_COND_REND; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndConditionalRenderingEXT(cb);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DISPATCH; c.u[0] = x; c.u[1] = y; c.u[2] = z; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDispatch(cb, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DISPATCH_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDispatchIndirect(cb, b, off);
}

static void rec_begin_rp(DevData* dd, CbRec* rec, const VkRenderPassBeginInfo* rbi) {
    if (!rbi) return;
    SmSecCmd c{}; c.type = SmSecCmd::BEGIN_RP;
    c.h[0] = (uint64_t)(uintptr_t)rbi->renderPass; c.h[1] = (uint64_t)(uintptr_t)rbi->framebuffer;
    c.i[0] = rbi->renderArea.offset.x; c.i[1] = rbi->renderArea.offset.y;
    c.u[0] = rbi->renderArea.extent.width; c.u[1] = rbi->renderArea.extent.height;
    c.u[2] = rbi->clearValueCount;
    if (rbi->clearValueCount && rbi->pClearValues)
        append_bytes(c.blob, rbi->pClearValues, rbi->clearValueCount * sizeof(VkClearValue));
    rec->cmds.push_back(std::move(c));
    if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
        rec->sr_rp_keep_live = smrast::capture::skip_render().render_pass_targets_readback_rt(dd->device, rbi);
    }
    if (sm_calllog_is_snapshot_mode()) {
        CbRec::ActiveRp arp{};
        arp.rp = rbi->renderPass;
        arp.fb = rbi->framebuffer;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(rbi->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
                const auto* abi = reinterpret_cast<const VkRenderPassAttachmentBeginInfo*>(n);
                if (abi->attachmentCount && abi->pAttachments) {
                    arp.imageless_views.assign(abi->pAttachments, abi->pAttachments + abi->attachmentCount);
                }
                break;
            }
        }
        rec->active_depth = {};
        rec->active_depth_draws = 0u;
        rec->active_depth_area_w = rbi->renderArea.extent.width;
        rec->active_depth_area_h = rbi->renderArea.extent.height;
        rec->active_depth_suspending = false;
        (void)smrast::capture::mid_session_tracker().resolve_rp_depth_att_ex(
            arp.rp, arp.fb,
            arp.imageless_views.empty() ? nullptr : arp.imageless_views.data(),
            (uint32_t)arp.imageless_views.size(),
            rbi->clearValueCount, rbi->pClearValues,
            rec->active_depth);
        rec->active_rps.push_back(std::move(arp));
    }
}
static void rec_end_rp(DevData* dd, CbRec* rec, MidZSnapEmit& emit_out) {
    SmSecCmd c{}; c.type = SmSecCmd::END_RP; rec->cmds.push_back(std::move(c));
    rec->sr_rp_keep_live = false;
    prepare_mid_frame_zsnap(dd, rec, emit_out);
    flush_active_depth_pass(rec);
    if (sm_calllog_is_snapshot_mode() && !rec->active_rps.empty()) {
        CbRec::ActiveRp arp = std::move(rec->active_rps.back());
        rec->active_rps.pop_back();
        smrast::capture::mid_session_tracker().resolve_render_pass_end_ops(
            arp.rp, arp.fb,
            arp.imageless_views.empty() ? nullptr : arp.imageless_views.data(),
            (uint32_t)arp.imageless_views.size(),
            rec->snap_ops);
    }
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, VkSubpassContents sc) {
    REC_BEGIN(cb) rec_begin_rp(dd, rec, rbi); REC_END()
    dd->CmdBeginRenderPass(cb, rbi, sc);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, const VkSubpassBeginInfo* sbi) {
    REC_BEGIN(cb) rec_begin_rp(dd, rec, rbi); REC_END()
    dd->CmdBeginRenderPass2(cb, rbi, sbi);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass2KHR(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, const VkSubpassBeginInfo* sbi) {
    REC_BEGIN(cb) rec_begin_rp(dd, rec, rbi); REC_END()
    dd->CmdBeginRenderPass2KHR(cb, rbi, sbi);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass(VkCommandBuffer cb) {
    MidZSnapEmit zemit{};
    REC_BEGIN(cb) rec_end_rp(dd, rec, zemit); REC_END()
    dd->CmdEndRenderPass(cb);
    if (zemit.should_emit) emit_mid_frame_zsnap(dd, cb, zemit);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo* ei) {
    MidZSnapEmit zemit{};
    REC_BEGIN(cb) rec_end_rp(dd, rec, zemit); REC_END()
    dd->CmdEndRenderPass2(cb, ei);
    if (zemit.should_emit) emit_mid_frame_zsnap(dd, cb, zemit);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass2KHR(VkCommandBuffer cb, const VkSubpassEndInfo* ei) {
    MidZSnapEmit zemit{};
    REC_BEGIN(cb) rec_end_rp(dd, rec, zemit); REC_END()
    dd->CmdEndRenderPass2KHR(cb, ei);
    if (zemit.should_emit) emit_mid_frame_zsnap(dd, cb, zemit);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdNextSubpass(VkCommandBuffer cb, VkSubpassContents sc) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::NEXT_SUBPASS; c.u[0] = (uint32_t)sc; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdNextSubpass(cb, sc);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdNextSubpass2(VkCommandBuffer cb, const VkSubpassBeginInfo* sbi, const VkSubpassEndInfo* sei) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::NEXT_SUBPASS; c.u[0] = sbi ? (uint32_t)sbi->contents : 0u; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdNextSubpass2(cb, sbi, sei);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdNextSubpass2KHR(VkCommandBuffer cb, const VkSubpassBeginInfo* sbi, const VkSubpassEndInfo* sei) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::NEXT_SUBPASS; c.u[0] = sbi ? (uint32_t)sbi->contents : 0u; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdNextSubpass2KHR(cb, sbi, sei);
}

static void do_BeginRendering(PFN_vkCmdBeginRendering fn, VkCommandBuffer cb, const VkRenderingInfo* ri) {
    REC_BEGIN(cb)
    if (ri) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_REND;
        uint32_t nc = (ri->pColorAttachments) ? ri->colorAttachmentCount : 0u;
        uint32_t hd = ri->pDepthAttachment ? 1u : 0u;
        uint32_t hs = ri->pStencilAttachment ? 1u : 0u;
        const VkRenderingFragmentShadingRateAttachmentInfoKHR* fsr_att = nullptr;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ri->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR) {
                fsr_att = reinterpret_cast<const VkRenderingFragmentShadingRateAttachmentInfoKHR*>(n);
                break;
            }
        }
        uint32_t hfsr = (fsr_att && fsr_att->imageView != VK_NULL_HANDLE) ? 1u : 0u;
        c.u[0] = nc; c.u[1] = hd; c.u[2] = hs; c.u[3] = hfsr;
        VkRenderingInfo r_pod = *ri; r_pod.pNext = nullptr;
        append_bytes(c.blob, &r_pod, sizeof(r_pod));
        for (uint32_t k = 0; k < nc; ++k) {
            VkRenderingAttachmentInfo a = ri->pColorAttachments[k]; a.pNext = nullptr;
            append_bytes(c.blob, &a, sizeof(a));
        }
        if (hd) { VkRenderingAttachmentInfo a = *ri->pDepthAttachment; a.pNext = nullptr; append_bytes(c.blob, &a, sizeof(a)); }
        if (hs) { VkRenderingAttachmentInfo a = *ri->pStencilAttachment; a.pNext = nullptr; append_bytes(c.blob, &a, sizeof(a)); }
        if (hfsr) {
            VkRenderingFragmentShadingRateAttachmentInfoKHR f = *fsr_att; f.pNext = nullptr;
            append_bytes(c.blob, &f, sizeof(f));
        }
        rec->cmds.push_back(std::move(c));
        if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
            rec->sr_rp_keep_live = smrast::capture::skip_render().rendering_targets_readback_rt(dd->device, ri);
        }
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().resolve_rendering_use_ops(ri, rec->snap_ops);
            rec->active_depth = {};
            rec->active_depth_draws = 0u;
            rec->active_depth_area_w = ri->renderArea.extent.width;
            rec->active_depth_area_h = ri->renderArea.extent.height;
            rec->active_depth_suspending = ((ri->flags & VK_RENDERING_SUSPENDING_BIT) != 0u);
            if (ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE) {
                const bool has_s_att = (ri->pStencilAttachment != nullptr &&
                                        ri->pStencilAttachment->imageView != VK_NULL_HANDLE);
                const VkImageLayout s_lay = has_s_att ? ri->pStencilAttachment->imageLayout : VK_IMAGE_LAYOUT_UNDEFINED;
                const bool store_dc = (ri->pDepthAttachment->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE);
                if (smrast::capture::mid_session_tracker().resolve_iview_depth_info(
                        ri->pDepthAttachment->imageView,
                        ri->pDepthAttachment->imageLayout,
                        has_s_att, s_lay, store_dc, rec->active_depth)) {
                    rec->active_depth.has_clear = (ri->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
                    rec->active_depth.clear_z = ri->pDepthAttachment->clearValue.depthStencil.depth;
                }
            }
        }
    }
    REC_END()
    fn(cb, ri);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo* ri) { do_BeginRendering(get_dev(cb)->CmdBeginRendering, cb, ri); }
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderingKHR(VkCommandBuffer cb, const VkRenderingInfo* ri) { do_BeginRendering(get_dev(cb)->CmdBeginRenderingKHR, cb, ri); }
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRendering(VkCommandBuffer cb) {
    MidZSnapEmit zemit{};
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_REND; rec->cmds.push_back(std::move(c)); rec->sr_rp_keep_live = false; prepare_mid_frame_zsnap(dd, rec, zemit); flush_active_depth_pass(rec); REC_END()
    dd->CmdEndRendering(cb);
    if (zemit.should_emit) emit_mid_frame_zsnap(dd, cb, zemit);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderingKHR(VkCommandBuffer cb) {
    MidZSnapEmit zemit{};
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_REND; rec->cmds.push_back(std::move(c)); rec->sr_rp_keep_live = false; prepare_mid_frame_zsnap(dd, rec, zemit); flush_active_depth_pass(rec); REC_END()
    dd->CmdEndRenderingKHR(cb);
    if (zemit.should_emit) emit_mid_frame_zsnap(dd, cb, zemit);
}

static inline void rec_snap_img_use(CbRec* rec, VkImage im) {
    if (im && sm_calllog_is_snapshot_mode()) {
        smrast::capture::CbSnapOp op{};
        op.kind = smrast::capture::CbSnapOp::Kind::ImageUse;
        op.image = im;
        rec->snap_ops.push_back(op);
    }
}

// Transfers & Clears
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t rc, const VkBufferCopy* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = rc; append_bytes(c.blob, r, rc * sizeof(VkBufferCopy)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdCopyBuffer(cb, s, d, rc, r);
}
static void do_CopyBuf2(PFN_vkCmdCopyBuffer2 fn, VkCommandBuffer cb, const VkCopyBufferInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF;
        c.h[0] = (uint64_t)(uintptr_t)info->srcBuffer; c.h[1] = (uint64_t)(uintptr_t)info->dstBuffer; c.u[0] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            VkBufferCopy bc{info->pRegions[k].srcOffset, info->pRegions[k].dstOffset, info->pRegions[k].size};
            append_bytes(c.blob, &bc, sizeof(bc));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* i) { do_CopyBuf2(get_dev(cb)->CmdCopyBuffer2, cb, i); }
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer2KHR(VkCommandBuffer cb, const VkCopyBufferInfo2* i) { do_CopyBuf2(get_dev(cb)->CmdCopyBuffer2KHR, cb, i); }

VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t rc, const VkBufferImageCopy* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF_TO_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)dl; c.u[1] = rc; append_bytes(c.blob, r, rc * sizeof(VkBufferImageCopy)); rec->cmds.push_back(std::move(c)); rec_snap_img_use(rec, d); } REC_END()
    dd->CmdCopyBufferToImage(cb, s, d, dl, rc, r);
}
static void do_CopyB2I2(PFN_vkCmdCopyBufferToImage2 fn, VkCommandBuffer cb, const VkCopyBufferToImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF_TO_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcBuffer; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->dstImageLayout; c.u[1] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkBufferImageCopy r{x.bufferOffset, x.bufferRowLength, x.bufferImageHeight, x.imageSubresource, x.imageOffset, x.imageExtent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
        rec_snap_img_use(rec, info->dstImage);
    }
    REC_END()
    fn(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage2(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* i) { do_CopyB2I2(get_dev(cb)->CmdCopyBufferToImage2, cb, i); }
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage2KHR(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* i) { do_CopyB2I2(get_dev(cb)->CmdCopyBufferToImage2KHR, cb, i); }

VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t rc, const VkBufferImageCopy* r) {
    REC_BEGIN(cb)
    if (rc && r) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG_TO_BUF; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = rc;
        append_bytes(c.blob, r, rc * sizeof(VkBufferImageCopy));
        rec->cmds.push_back(std::move(c));
        rec_snap_img_use(rec, s);
    }
    if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
        smrast::capture::skip_render().on_copy_image_to_buffer(dd->device, s, d);
    }
    REC_END()
    dd->CmdCopyImageToBuffer(cb, s, sl, d, rc, r);
}
static void do_CopyI2B2(PFN_vkCmdCopyImageToBuffer2 fn, VkCommandBuffer cb, const VkCopyImageToBufferInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG_TO_BUF;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstBuffer;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkBufferImageCopy r{x.bufferOffset, x.bufferRowLength, x.bufferImageHeight, x.imageSubresource, x.imageOffset, x.imageExtent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
        rec_snap_img_use(rec, info->srcImage);
    }
    if (info && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
        smrast::capture::skip_render().on_copy_image_to_buffer(dd->device, info->srcImage, info->dstBuffer);
    }
    REC_END()
    fn(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer2(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* i) { do_CopyI2B2(get_dev(cb)->CmdCopyImageToBuffer2, cb, i); }
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer2KHR(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* i) { do_CopyI2B2(get_dev(cb)->CmdCopyImageToBuffer2KHR, cb, i); }

VKAPI_ATTR void VKAPI_CALL hk_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, uint32_t d) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::FILL_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.off[1] = sz; c.u[0] = d; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdFillBuffer(cb, b, off, sz, d);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, const void* d) {
    REC_BEGIN(cb) if (sz && d) { SmSecCmd c{}; c.type = SmSecCmd::UPD_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.off[1] = sz; append_bytes(c.blob, d, (size_t)sz); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdUpdateBuffer(cb, b, off, sz, d);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdClearAttachments(VkCommandBuffer cb, uint32_t ac, const VkClearAttachment* atts, uint32_t rc, const VkClearRect* rects) {
    REC_BEGIN(cb) if (ac && rc && atts && rects) { SmSecCmd c{}; c.type = SmSecCmd::CLEAR_ATT; c.u[0] = ac; c.u[1] = rc; append_bytes(c.blob, atts, ac * sizeof(VkClearAttachment)); append_bytes(c.blob, rects, rc * sizeof(VkClearRect)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdClearAttachments(cb, ac, atts, rc, rects);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdClearColorImage(VkCommandBuffer cb, VkImage im, VkImageLayout l, const VkClearColorValue* col, uint32_t rc, const VkImageSubresourceRange* rgs) {
    REC_BEGIN(cb) if (col && rc && rgs) { SmSecCmd c{}; c.type = SmSecCmd::CLR_COL; c.h[0] = (uint64_t)(uintptr_t)im; c.u[0] = (uint32_t)l; c.u[1] = rc; append_bytes(c.blob, col, sizeof(*col)); append_bytes(c.blob, rgs, rc * sizeof(VkImageSubresourceRange)); rec->cmds.push_back(std::move(c)); rec_snap_img_use(rec, im); } REC_END()
    dd->CmdClearColorImage(cb, im, l, col, rc, rgs);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage im, VkImageLayout l, const VkClearDepthStencilValue* ds, uint32_t rc, const VkImageSubresourceRange* rgs) {
    REC_BEGIN(cb) if (ds && rc && rgs) { SmSecCmd c{}; c.type = SmSecCmd::CLR_DEP; c.h[0] = (uint64_t)(uintptr_t)im; c.u[0] = (uint32_t)l; c.u[1] = rc; append_bytes(c.blob, ds, sizeof(*ds)); append_bytes(c.blob, rgs, rc * sizeof(VkImageSubresourceRange)); rec->cmds.push_back(std::move(c)); rec_snap_img_use(rec, im); } REC_END()
    dd->CmdClearDepthStencilImage(cb, im, l, ds, rc, rgs);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageBlit* r, VkFilter flt) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::BLIT_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = rc; c.u[3] = (uint32_t)flt; append_bytes(c.blob, r, rc * sizeof(VkImageBlit)); rec->cmds.push_back(std::move(c)); rec_snap_img_use(rec, s); rec_snap_img_use(rec, d); } REC_END()
    dd->CmdBlitImage(cb, s, sl, d, dl, rc, r, flt);
}
static void do_Blit2(PFN_vkCmdBlitImage2 fn, VkCommandBuffer cb, const VkBlitImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::BLIT_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = (uint32_t)info->dstImageLayout;
        c.u[2] = info->regionCount; c.u[3] = (uint32_t)info->filter;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkImageBlit r{x.srcSubresource, {x.srcOffsets[0], x.srcOffsets[1]}, x.dstSubresource, {x.dstOffsets[0], x.dstOffsets[1]}};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
        rec_snap_img_use(rec, info->srcImage);
        rec_snap_img_use(rec, info->dstImage);
    }
    REC_END()
    fn(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage2(VkCommandBuffer cb, const VkBlitImageInfo2* i) { do_Blit2(get_dev(cb)->CmdBlitImage2, cb, i); }
VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage2KHR(VkCommandBuffer cb, const VkBlitImageInfo2* i) { do_Blit2(get_dev(cb)->CmdBlitImage2KHR, cb, i); }

VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageCopy* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = rc; append_bytes(c.blob, r, rc * sizeof(VkImageCopy)); rec->cmds.push_back(std::move(c)); rec_snap_img_use(rec, s); rec_snap_img_use(rec, d); } REC_END()
    dd->CmdCopyImage(cb, s, sl, d, dl, rc, r);
}
static void do_CopyImg2(PFN_vkCmdCopyImage2 fn, VkCommandBuffer cb, const VkCopyImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = (uint32_t)info->dstImageLayout; c.u[2] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkImageCopy r{x.srcSubresource, x.srcOffset, x.dstSubresource, x.dstOffset, x.extent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
        rec_snap_img_use(rec, info->srcImage);
        rec_snap_img_use(rec, info->dstImage);
    }
    REC_END()
    fn(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage2(VkCommandBuffer cb, const VkCopyImageInfo2* i) { do_CopyImg2(get_dev(cb)->CmdCopyImage2, cb, i); }
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage2KHR(VkCommandBuffer cb, const VkCopyImageInfo2* i) { do_CopyImg2(get_dev(cb)->CmdCopyImage2KHR, cb, i); }

VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageResolve* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::RESOLVE_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = rc; append_bytes(c.blob, r, rc * sizeof(VkImageResolve)); rec->cmds.push_back(std::move(c)); rec_snap_img_use(rec, s); rec_snap_img_use(rec, d); } REC_END()
    dd->CmdResolveImage(cb, s, sl, d, dl, rc, r);
}
static void do_ResolveImg2(PFN_vkCmdResolveImage2 fn, VkCommandBuffer cb, const VkResolveImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::RESOLVE_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = (uint32_t)info->dstImageLayout; c.u[2] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkImageResolve r{x.srcSubresource, x.srcOffset, x.dstSubresource, x.dstOffset, x.extent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
        rec_snap_img_use(rec, info->srcImage);
        rec_snap_img_use(rec, info->dstImage);
    }
    REC_END()
    fn(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage2(VkCommandBuffer cb, const VkResolveImageInfo2* i) { do_ResolveImg2(get_dev(cb)->CmdResolveImage2, cb, i); }
VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage2KHR(VkCommandBuffer cb, const VkResolveImageInfo2* i) { do_ResolveImg2(get_dev(cb)->CmdResolveImage2KHR, cb, i); }

VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier(
    VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags dep,
    uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
    uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
    uint32_t m = mbs ? mbc : 0u, b = bbs ? bbc : 0u, im = ibs ? ibc : 0u;
    c.u[0] = (uint32_t)ss; c.u[1] = (uint32_t)ds; c.u[2] = (uint32_t)dep;
    c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 1u;
    for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier x = mbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier x = bbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier x = ibs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    rec->cmds.push_back(std::move(c));
    if (sm_calllog_is_snapshot_mode()) {
        for (uint32_t k = 0; k < im; ++k) {
            if (ibs[k].image) {
                smrast::capture::CbSnapOp op{};
                op.kind = smrast::capture::CbSnapOp::Kind::ImageBarrier;
                op.image = ibs[k].image;
                op.range = ibs[k].subresourceRange;
                op.new_layout = ibs[k].newLayout;
                rec->snap_ops.push_back(op);
            }
        }
    }
    REC_END()
    dd->CmdPipelineBarrier(cb, ss, ds, dep, mbc, mbs, bbc, bbs, ibc, ibs);
}
static void do_Barrier2(PFN_vkCmdPipelineBarrier2 fn, VkCommandBuffer cb, const VkDependencyInfo* di) {
    REC_BEGIN(cb)
    if (di) {
        SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
        uint32_t m = di->pMemoryBarriers ? di->memoryBarrierCount : 0u;
        uint32_t b = di->pBufferMemoryBarriers ? di->bufferMemoryBarrierCount : 0u;
        uint32_t im = di->pImageMemoryBarriers ? di->imageMemoryBarrierCount : 0u;
        c.u[2] = (uint32_t)di->dependencyFlags; c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 2u;
        for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier2 x = di->pMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
        for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier2 x = di->pBufferMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
        for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier2 x = di->pImageMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
        rec->cmds.push_back(std::move(c));
        if (sm_calllog_is_snapshot_mode()) {
            for (uint32_t k = 0; k < im; ++k) {
                if (di->pImageMemoryBarriers[k].image) {
                    smrast::capture::CbSnapOp op{};
                    op.kind = smrast::capture::CbSnapOp::Kind::ImageBarrier;
                    op.image = di->pImageMemoryBarriers[k].image;
                    op.range = di->pImageMemoryBarriers[k].subresourceRange;
                    op.new_layout = di->pImageMemoryBarriers[k].newLayout;
                    rec->snap_ops.push_back(op);
                }
            }
        }
    }
    REC_END()
    fn(cb, di);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di) { do_Barrier2(get_dev(cb)->CmdPipelineBarrier2, cb, di); }
VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier2KHR(VkCommandBuffer cb, const VkDependencyInfo* di) { do_Barrier2(get_dev(cb)->CmdPipelineBarrier2KHR, cb, di); }

// DX12 Split Barriers (BEGIN_ONLY / END_ONLY) translate to vkCmdSetEvent2 + vkCmdWaitEvents2 in vkd3d-proton!
// Recording the exact VkDependencyInfo / image layout transitions & cache flushes from WaitEvents[2] as BARRIER
// preserves 100% of split-barrier memory visibility and hardware DCC/ROP decompression flushes on replay.
VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents(
    VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
    uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
    uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
    uint32_t m = mbs ? mbc : 0u, b = bbs ? bbc : 0u, im = ibs ? ibc : 0u;
    c.u[0] = (uint32_t)ss; c.u[1] = (uint32_t)ds; c.u[2] = 0u;
    c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 1u;
    for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier x = mbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier x = bbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier x = ibs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    rec->cmds.push_back(std::move(c));
    if (sm_calllog_is_snapshot_mode()) {
        for (uint32_t k = 0; k < im; ++k) {
            if (ibs[k].image) {
                smrast::capture::CbSnapOp op{};
                op.kind = smrast::capture::CbSnapOp::Kind::ImageBarrier;
                op.image = ibs[k].image;
                op.range = ibs[k].subresourceRange;
                op.new_layout = ibs[k].newLayout;
                rec->snap_ops.push_back(op);
            }
        }
    }
    REC_END()
    dd->CmdWaitEvents(cb, ec, evs, ss, ds, mbc, mbs, bbc, bbs, ibc, ibs);
}
static void do_WaitEvents2(PFN_vkCmdWaitEvents2 fn, VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis) {
    REC_BEGIN(cb)
    if (ec && dis) {
        for (uint32_t e = 0; e < ec; ++e) {
            const VkDependencyInfo& di = dis[e];
            SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
            uint32_t m = di.pMemoryBarriers ? di.memoryBarrierCount : 0u;
            uint32_t b = di.pBufferMemoryBarriers ? di.bufferMemoryBarrierCount : 0u;
            uint32_t im = di.pImageMemoryBarriers ? di.imageMemoryBarrierCount : 0u;
            c.u[2] = (uint32_t)di.dependencyFlags; c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 2u;
            for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier2 x = di.pMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
            for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier2 x = di.pBufferMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
            for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier2 x = di.pImageMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
            rec->cmds.push_back(std::move(c));
            if (sm_calllog_is_snapshot_mode()) {
                for (uint32_t k = 0; k < im; ++k) {
                    if (di.pImageMemoryBarriers[k].image) {
                        smrast::capture::CbSnapOp op{};
                        op.kind = smrast::capture::CbSnapOp::Kind::ImageBarrier;
                        op.image = di.pImageMemoryBarriers[k].image;
                        op.range = di.pImageMemoryBarriers[k].subresourceRange;
                        op.new_layout = di.pImageMemoryBarriers[k].newLayout;
                        rec->snap_ops.push_back(op);
                    }
                }
            }
        }
    }
    REC_END()
    fn(cb, ec, evs, dis);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents2(VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis) { do_WaitEvents2(get_dev(cb)->CmdWaitEvents2, cb, ec, evs, dis); }
VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents2KHR(VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis) { do_WaitEvents2(get_dev(cb)->CmdWaitEvents2KHR, cb, ec, evs, dis); }

static void record_push_desc_writes(CbRec* rec, VkPipelineBindPoint bp, VkPipelineLayout pl,
                                    uint32_t set, uint32_t wc, const VkWriteDescriptorSet* ws) {
    if (!wc || !ws) return;
    SmSecCmd c{}; c.type = SmSecCmd::PUSH_DESC;
    c.h[0] = (uint64_t)(uintptr_t)pl; c.u[0] = (uint32_t)bp; c.u[1] = set; c.u[2] = wc;
    for (uint32_t k = 0; k < wc; ++k) {
        VkWriteDescriptorSet w = ws[k];
        w.pNext = nullptr;
        // Mark AS descriptor writes via sentinel in pNext so replay knows to read VkAccelerationStructureKHR[dc]
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        if (w.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            w.pImageInfo = nullptr; w.pBufferInfo = nullptr; w.pTexelBufferView = nullptr;
            w.pNext = (const void*)(uintptr_t)1u;
        }
#endif
        append_bytes(c.blob, &w, sizeof(w));
    }
    for (uint32_t k = 0; k < wc; ++k) {
        const auto& w = ws[k];
        uint32_t dc = w.descriptorCount;
        if (w.pImageInfo && dc) append_bytes(c.blob, w.pImageInfo, dc * sizeof(VkDescriptorImageInfo));
        else if (w.pBufferInfo && dc) append_bytes(c.blob, w.pBufferInfo, dc * sizeof(VkDescriptorBufferInfo));
        else if (w.pTexelBufferView && dc) append_bytes(c.blob, w.pTexelBufferView, dc * sizeof(VkBufferView));
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        else if (w.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR && dc) {
            const VkWriteDescriptorSetAccelerationStructureKHR* asw = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(w.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
                    asw = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(n);
                    break;
                }
            }
            for (uint32_t j = 0; j < dc; ++j) {
                uint64_t ash = (asw && asw->pAccelerationStructures && j < asw->accelerationStructureCount)
                    ? (uint64_t)(uintptr_t)asw->pAccelerationStructures[j] : 0ULL;
                append_u64(c.blob, ash);
            }
        }
#endif
    }
    rec->cmds.push_back(std::move(c));
}

VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetKHR(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t set, uint32_t wc, const VkWriteDescriptorSet* ws) {
    REC_BEGIN(cb)
    record_push_desc_writes(rec, bp, pl, set, wc, ws);
    REC_END()
    dd->CmdPushDescriptorSetKHR(cb, bp, pl, set, wc, ws);
}

VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer cb, VkDescriptorUpdateTemplate tpl, VkPipelineLayout pl, uint32_t set, const void* pData) {
    REC_BEGIN(cb)
    if (tpl && pData) {
        std::shared_ptr<const DevData::DescTemplateRec> tpl_rec;
        {
            std::shared_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
            auto it = dd->desc_templates.find((uint64_t)(uintptr_t)tpl);
            if (it != dd->desc_templates.end()) tpl_rec = it->second;
        }
        if (tpl_rec) {
            static thread_local ExpandedDescWrites exp;
            expand_desc_template(*tpl_rec, VK_NULL_HANDLE, pData, exp);
            record_push_desc_writes(rec, tpl_rec->bind_point, pl, set,
                                    (uint32_t)exp.writes.size(), exp.writes.data());
        }
    }
    REC_END()
    dd->CmdPushDescriptorSetWithTemplateKHR(cb, tpl, pl, set, pData);
}
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSet2KHR(
    VkCommandBuffer cb, const VkPushDescriptorSetInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->descriptorWriteCount && info->pDescriptorWrites) {
        record_push_desc_writes(rec, stage_flags_to_bind_point(info->stageFlags),
                                info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
    }
    REC_END()
    dd->CmdPushDescriptorSet2KHR(cb, info);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetWithTemplate2KHR(
    VkCommandBuffer cb, const VkPushDescriptorSetWithTemplateInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->descriptorUpdateTemplate && info->pData) {
        std::shared_ptr<const DevData::DescTemplateRec> tpl_rec;
        {
            std::shared_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
            auto it = dd->desc_templates.find((uint64_t)(uintptr_t)info->descriptorUpdateTemplate);
            if (it != dd->desc_templates.end()) tpl_rec = it->second;
        }
        if (tpl_rec) {
            static thread_local ExpandedDescWrites exp;
            expand_desc_template(*tpl_rec, VK_NULL_HANDLE, info->pData, exp);
            record_push_desc_writes(rec, tpl_rec->bind_point, info->layout, info->set,
                                    (uint32_t)exp.writes.size(), exp.writes.data());
        }
    }
    REC_END()
    dd->CmdPushDescriptorSetWithTemplate2KHR(cb, info);
}
#endif

VKAPI_ATTR void VKAPI_CALL hk_CmdExecuteCommands(VkCommandBuffer cb, uint32_t cnt, const VkCommandBuffer* scbs) {
    REC_BEGIN(cb)
    if (cnt && scbs) {
        SmSecCmd c{}; c.type = SmSecCmd::EXEC_CMDS; c.u[0] = cnt;
        for (uint32_t k = 0; k < cnt; ++k) append_u64(c.blob, (uint64_t)(uintptr_t)scbs[k]);
        rec->has_exec_cmds = true;
        rec->cmds.push_back(std::move(c));
        if (sm_calllog_is_snapshot_mode()) {
            for (uint32_t k = 0; k < cnt; ++k) {
                if (scbs[k]) {
                    smrast::capture::CbSnapOp op{};
                    op.kind = smrast::capture::CbSnapOp::Kind::ExecSecondary;
                    op.obj_id = (uint64_t)(uintptr_t)scbs[k];
                    rec->snap_ops.push_back(op);
                    if (rec->active_depth.img != VK_NULL_HANDLE) {
                        CbRec* srec = get_cb(dd, scbs[k]);
                        rec->active_depth_draws += (srec && srec->total_draws > 0u) ? srec->total_draws : 1u;
                    }
                }
            }
        }
    }
    REC_END()
    dd->CmdExecuteCommands(cb, cnt, scbs);
}

// Query Commands
VKAPI_ATTR void VKAPI_CALL hk_CmdResetQueryPool(VkCommandBuffer cb, VkQueryPool qp, uint32_t fq, uint32_t qc) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::RESET_QPOOL; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = fq; c.u[1] = qc; rec->cmds.push_back(std::move(c));
    if (sm_calllog_is_snapshot_mode() && qp && qc > 0u) {
        smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::QueryReset;
        op.obj_id = (uint64_t)(uintptr_t)qp; op.u0 = fq; op.u1 = qc;
        rec->snap_ops.push_back(op);
    }
    if (qp && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
        smrast::capture::skip_render().on_reset_query_pool(dd->device, qp);
    }
    REC_END()
    dd->CmdResetQueryPool(cb, qp, fq, qc);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, VkQueryControlFlags fl) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; c.u[1] = (uint32_t)fl; rec->cmds.push_back(std::move(c));
    if (sm_calllog_is_snapshot_mode() && qp) {
        smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::QueryWrite;
        op.obj_id = (uint64_t)(uintptr_t)qp; op.u0 = q; op.u1 = 1u;
        rec->snap_ops.push_back(op);
    }
    if (qp && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0) &&
        smrast::capture::skip_render().is_occlusion_query_pool(dd->device, qp)) {
        ++rec->sr_active_occ_queries;
        smrast::capture::skip_render().on_begin_occlusion_query(dd->device, qp);
    }
    REC_END()
    dd->CmdBeginQuery(cb, qp, q, fl);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t q) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::END_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; rec->cmds.push_back(std::move(c));
    if (qp && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0) &&
        smrast::capture::skip_render().is_occlusion_query_pool(dd->device, qp) &&
        rec->sr_active_occ_queries > 0u) {
        --rec->sr_active_occ_queries;
    }
    REC_END()
    dd->CmdEndQuery(cb, qp, q);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, VkQueryControlFlags fl, uint32_t idx) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; c.u[1] = (uint32_t)fl; c.u[2] = idx; rec->cmds.push_back(std::move(c));
    if (sm_calllog_is_snapshot_mode() && qp) {
        smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::QueryWrite;
        op.obj_id = (uint64_t)(uintptr_t)qp; op.u0 = q; op.u1 = 1u;
        rec->snap_ops.push_back(op);
    }
    if (qp && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0) &&
        smrast::capture::skip_render().is_occlusion_query_pool(dd->device, qp)) {
        ++rec->sr_active_occ_queries;
        smrast::capture::skip_render().on_begin_occlusion_query(dd->device, qp);
    }
    REC_END()
    dd->CmdBeginQueryIndexedEXT(cb, qp, q, fl, idx);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdEndQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, uint32_t idx) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::END_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; c.u[1] = idx; rec->cmds.push_back(std::move(c));
    if (qp && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0) &&
        smrast::capture::skip_render().is_occlusion_query_pool(dd->device, qp) &&
        rec->sr_active_occ_queries > 0u) {
        --rec->sr_active_occ_queries;
    }
    REC_END()
    dd->CmdEndQueryIndexedEXT(cb, qp, q, idx);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyQueryPoolResults(
    VkCommandBuffer cb, VkQueryPool qp, uint32_t fq, uint32_t qc, VkBuffer dst, VkDeviceSize doff, VkDeviceSize stride, VkQueryResultFlags fl) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::COPY_QPOOL_RES;
    c.h[0] = (uint64_t)(uintptr_t)qp; c.h[1] = (uint64_t)(uintptr_t)dst;
    c.off[0] = doff; c.off[1] = stride; c.u[0] = fq; c.u[1] = qc; c.u[2] = (uint32_t)fl;
    rec->cmds.push_back(std::move(c));
    REC_END()
    auto& sr = smrast::capture::skip_render();
    if (__builtin_expect(sr.is_enabled(), 0) && sr.should_spoof_occlusion_pool(dd->device, qp)) {
        if (smrast::capture::skip_render_cmd_spoof_occlusion_copy(
                dd->CmdUpdateBuffer, cb, qc, dst, doff, stride, fl)) {
            sr.record_occ_spoofed(qc);
            return;
        }
    }
    dd->CmdCopyQueryPoolResults(cb, qp, fq, qc, dst, doff, stride, fl);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits st, VkQueryPool qp, uint32_t q) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::WRITE_TS; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = (uint32_t)st; c.u[1] = q; rec->cmds.push_back(std::move(c));
    if (sm_calllog_is_snapshot_mode() && qp) {
        smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::QueryWrite;
        op.obj_id = (uint64_t)(uintptr_t)qp; op.u0 = q; op.u1 = 1u;
        rec->snap_ops.push_back(op);
    }
    REC_END()
    dd->CmdWriteTimestamp(cb, st, qp, q);
}
static void do_WriteTS2(PFN_vkCmdWriteTimestamp2 fn, VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::WRITE_TS2; c.h[0] = (uint64_t)(uintptr_t)qp; c.off[0] = (uint64_t)st; c.u[0] = q; rec->cmds.push_back(std::move(c));
    if (sm_calllog_is_snapshot_mode() && qp) {
        smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::QueryWrite;
        op.obj_id = (uint64_t)(uintptr_t)qp; op.u0 = q; op.u1 = 1u;
        rec->snap_ops.push_back(op);
    }
    REC_END()
    fn(cb, st, qp, q);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q) { do_WriteTS2(get_dev(cb)->CmdWriteTimestamp2, cb, st, qp, q); }
VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp2KHR(VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q) { do_WriteTS2(get_dev(cb)->CmdWriteTimestamp2KHR, cb, st, qp, q); }

// Ray Tracing & Micromap Commands
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
static void serialize_as_build_geom(std::vector<uint8_t>& blob, const VkAccelerationStructureBuildGeometryInfoKHR& bi) {
    append_u32(blob, (uint32_t)bi.type);
    append_u32(blob, (uint32_t)bi.flags);
    append_u32(blob, (uint32_t)bi.mode);
    append_u64(blob, (uint64_t)(uintptr_t)bi.srcAccelerationStructure);
    append_u64(blob, (uint64_t)(uintptr_t)bi.dstAccelerationStructure);
    append_u64(blob, bi.scratchData.deviceAddress);
    append_u32(blob, bi.geometryCount);
    for (uint32_t g = 0; g < bi.geometryCount; ++g) {
        const VkAccelerationStructureGeometryKHR& gm = bi.pGeometries ? bi.pGeometries[g] : *bi.ppGeometries[g];
        append_u32(blob, (uint32_t)gm.geometryType);
        append_u32(blob, (uint32_t)gm.flags);
        if (gm.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
            const auto& t = gm.geometry.triangles;
            append_u32(blob, (uint32_t)t.vertexFormat);
            append_u64(blob, t.vertexData.deviceAddress);
            append_u64(blob, t.vertexStride);
            append_u32(blob, t.maxVertex);
            append_u32(blob, (uint32_t)t.indexType);
            append_u64(blob, t.indexData.deviceAddress);
            append_u64(blob, t.transformData.deviceAddress);
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
            const VkAccelerationStructureTrianglesOpacityMicromapEXT* omm = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(t.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT) {
                    omm = reinterpret_cast<const VkAccelerationStructureTrianglesOpacityMicromapEXT*>(n);
                    break;
                }
            }
            if (omm) {
                append_u8(blob, 1u);
                append_u64(blob, (uint64_t)(uintptr_t)omm->micromap);
                append_u32(blob, (uint32_t)omm->indexType);
                append_u64(blob, omm->indexBuffer.deviceAddress);
                append_u64(blob, omm->indexStride);
                append_u32(blob, omm->baseTriangle);
            } else {
                append_u8(blob, 0u);
            }
#else
            append_u8(blob, 0u);
#endif
        } else if (gm.geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {
            const auto& a = gm.geometry.aabbs;
            append_u64(blob, a.data.deviceAddress);
            append_u64(blob, a.stride);
        } else if (gm.geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
            const auto& in = gm.geometry.instances;
            append_u32(blob, in.arrayOfPointers ? 1u : 0u);
            append_u64(blob, in.data.deviceAddress);
        }
    }
}

VKAPI_ATTR void VKAPI_CALL hk_CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer cb, uint32_t infoCount, const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkAccelerationStructureBuildRangeInfoKHR* const* ppBuildRangeInfos) {
    REC_BEGIN(cb)
    if (infoCount && pInfos && ppBuildRangeInfos) {
        SmSecCmd c{}; c.type = SmSecCmd::BUILD_AS; c.u[0] = infoCount;
        for (uint32_t i = 0; i < infoCount; ++i) {
            serialize_as_build_geom(c.blob, pInfos[i]);
            if (pInfos[i].geometryCount && ppBuildRangeInfos[i])
                append_bytes(c.blob, ppBuildRangeInfos[i], pInfos[i].geometryCount * sizeof(VkAccelerationStructureBuildRangeInfoKHR));
        }
        rec->cmds.push_back(std::move(c));
        if (sm_calllog_is_snapshot_mode()) {
            for (uint32_t i = 0; i < infoCount; ++i) {
                if (pInfos[i].dstAccelerationStructure) {
                    smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::AsBuild;
                    op.obj_id = (uint64_t)(uintptr_t)pInfos[i].dstAccelerationStructure;
                    rec->snap_ops.push_back(op);
                }
            }
        }
    }
    REC_END()
    dd->CmdBuildAccelerationStructuresKHR(cb, infoCount, pInfos, ppBuildRangeInfos);
}

VKAPI_ATTR void VKAPI_CALL hk_CmdBuildAccelerationStructuresIndirectKHR(
    VkCommandBuffer cb, uint32_t infoCount, const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkDeviceAddress* pIndAddrs, const uint32_t* pIndStrides, const uint32_t* const* ppMaxPrims) {
    REC_BEGIN(cb)
    if (infoCount && pInfos && pIndAddrs && pIndStrides && ppMaxPrims) {
        SmSecCmd c{}; c.type = SmSecCmd::BUILD_AS_IND; c.u[0] = infoCount;
        for (uint32_t i = 0; i < infoCount; ++i) {
            serialize_as_build_geom(c.blob, pInfos[i]);
            append_u64(c.blob, pIndAddrs[i]);
            append_u32(c.blob, pIndStrides[i]);
            if (pInfos[i].geometryCount && ppMaxPrims[i])
                append_bytes(c.blob, ppMaxPrims[i], pInfos[i].geometryCount * sizeof(uint32_t));
        }
        rec->cmds.push_back(std::move(c));
        if (sm_calllog_is_snapshot_mode()) {
            for (uint32_t i = 0; i < infoCount; ++i) {
                if (pInfos[i].dstAccelerationStructure) {
                    smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::AsBuild;
                    op.obj_id = (uint64_t)(uintptr_t)pInfos[i].dstAccelerationStructure;
                    rec->snap_ops.push_back(op);
                }
            }
        }
    }
    REC_END()
    dd->CmdBuildAccelerationStructuresIndirectKHR(cb, infoCount, pInfos, pIndAddrs, pIndStrides, ppMaxPrims);
}

VKAPI_ATTR void VKAPI_CALL hk_CmdCopyAccelerationStructureKHR(VkCommandBuffer cb, const VkCopyAccelerationStructureInfoKHR* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_AS;
        c.h[0] = (uint64_t)(uintptr_t)info->src; c.h[1] = (uint64_t)(uintptr_t)info->dst; c.u[0] = (uint32_t)info->mode;
        rec->cmds.push_back(std::move(c));
        if (sm_calllog_is_snapshot_mode() && info->dst) {
            smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::AsBuild;
            op.obj_id = (uint64_t)(uintptr_t)info->dst;
            rec->snap_ops.push_back(op);
        }
    }
    REC_END()
    dd->CmdCopyAccelerationStructureKHR(cb, info);
}

VKAPI_ATTR void VKAPI_CALL hk_CmdWriteAccelerationStructuresPropertiesKHR(
    VkCommandBuffer cb, uint32_t cnt, const VkAccelerationStructureKHR* pAS, VkQueryType qt, VkQueryPool qp, uint32_t fq) {
    REC_BEGIN(cb)
    if (cnt && pAS) {
        SmSecCmd c{}; c.type = SmSecCmd::WRITE_AS_PROPS;
        c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = cnt; c.u[1] = (uint32_t)qt; c.u[2] = fq;
        for (uint32_t i = 0; i < cnt; ++i) append_u64(c.blob, (uint64_t)(uintptr_t)pAS[i]);
        rec->cmds.push_back(std::move(c));
        if (sm_calllog_is_snapshot_mode() && qp) {
            smrast::capture::CbSnapOp op{}; op.kind = smrast::capture::CbSnapOp::Kind::QueryWrite;
            op.obj_id = (uint64_t)(uintptr_t)qp; op.u0 = fq; op.u1 = cnt;
            rec->snap_ops.push_back(op);
        }
    }
    REC_END()
    dd->CmdWriteAccelerationStructuresPropertiesKHR(cb, cnt, pAS, qt, qp, fq);
}
#endif

#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
static inline bool sr_should_drop_rt_for_cb(const CbRec* rec) {
    auto& sr = smrast::capture::skip_render();
    if (__builtin_expect(!sr.is_active(), 1)) return false;
    return sr.should_drop_raytrace(rec->sr_is_reusable);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysKHR(
    VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR* rgen, const VkStridedDeviceAddressRegionKHR* miss,
    const VkStridedDeviceAddressRegionKHR* hit, const VkStridedDeviceAddressRegionKHR* call, uint32_t w, uint32_t h, uint32_t d) {
    bool drop = false;
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::TRACE_RAYS; c.u[0] = w; c.u[1] = h; c.u[2] = d;
    VkStridedDeviceAddressRegionKHR zero{};
    append_bytes(c.blob, rgen ? rgen : &zero, sizeof(zero));
    append_bytes(c.blob, miss ? miss : &zero, sizeof(zero));
    append_bytes(c.blob, hit  ? hit  : &zero, sizeof(zero));
    append_bytes(c.blob, call ? call : &zero, sizeof(zero));
    rec->cmds.push_back(std::move(c));
    drop = sr_should_drop_rt_for_cb(rec);
    REC_END()
    if (!drop) dd->CmdTraceRaysKHR(cb, rgen, miss, hit, call, w, h, d);
}
VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysIndirectKHR(
    VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR* rgen, const VkStridedDeviceAddressRegionKHR* miss,
    const VkStridedDeviceAddressRegionKHR* hit, const VkStridedDeviceAddressRegionKHR* call, VkDeviceAddress ind) {
    bool drop = false;
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::TRACE_RAYS_IND; c.off[0] = ind;
    VkStridedDeviceAddressRegionKHR zero{};
    append_bytes(c.blob, rgen ? rgen : &zero, sizeof(zero));
    append_bytes(c.blob, miss ? miss : &zero, sizeof(zero));
    append_bytes(c.blob, hit  ? hit  : &zero, sizeof(zero));
    append_bytes(c.blob, call ? call : &zero, sizeof(zero));
    rec->cmds.push_back(std::move(c));
    drop = sr_should_drop_rt_for_cb(rec);
    REC_END()
    if (!drop) dd->CmdTraceRaysIndirectKHR(cb, rgen, miss, hit, call, ind);
}
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysIndirect2KHR(VkCommandBuffer cb, VkDeviceAddress ind) {
    bool drop = false;
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::TRACE_RAYS_IND2; c.off[0] = ind; rec->cmds.push_back(std::move(c)); drop = sr_should_drop_rt_for_cb(rec); REC_END()
    if (!drop) dd->CmdTraceRaysIndirect2KHR(cb, ind);
}
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer cb, uint32_t sz) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_RT_STACK_SIZE; c.u[0] = sz; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetRayTracingPipelineStackSizeKHR(cb, sz);
}
#endif

#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdBuildMicromapsEXT(VkCommandBuffer cb, uint32_t cnt, const VkMicromapBuildInfoEXT* infos) {
    REC_BEGIN(cb)
    if (cnt && infos) {
        SmSecCmd c{}; c.type = SmSecCmd::BUILD_MICROMAP; c.u[0] = cnt;
        for (uint32_t i = 0; i < cnt; ++i) {
            const auto& m = infos[i];
            append_u32(c.blob, (uint32_t)m.type);
            append_u32(c.blob, (uint32_t)m.flags);
            append_u32(c.blob, (uint32_t)m.mode);
            append_u64(c.blob, (uint64_t)(uintptr_t)m.dstMicromap);
            append_u32(c.blob, m.usageCountsCount);
            if (m.usageCountsCount && m.pUsageCounts)
                append_bytes(c.blob, m.pUsageCounts, m.usageCountsCount * sizeof(VkMicromapUsageEXT));
            append_u64(c.blob, m.data.deviceAddress);
            append_u64(c.blob, m.scratchData.deviceAddress);
            append_u64(c.blob, m.triangleArray.deviceAddress);
            append_u64(c.blob, m.triangleArrayStride);
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBuildMicromapsEXT(cb, cnt, infos);
}
#endif

#undef REC_BEGIN
#undef REC_END

// =============================================================================
// Device & Instance Creation / Destruction
// =============================================================================

} // namespace smrast::capture::layer
#pragma GCC visibility pop
