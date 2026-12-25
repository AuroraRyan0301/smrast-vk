// skip_render.cpp — Tier-3 Pure-Simulation / Selective Log-Then-Drop Capture Mode
#include "skip_render.h"
#include "smrast_spirv_defs.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <vector>

namespace smrast::capture {

namespace {

constexpr uint32_t kSpvExecutionModelVertex            = 0u;
constexpr uint32_t kSpvExecutionModelTessControl       = 1u;
constexpr uint32_t kSpvExecutionModelTessEval          = 2u;
constexpr uint32_t kSpvExecutionModelGeometry          = 3u;
constexpr uint32_t kSpvExecutionModelFragment          = 4u;
constexpr uint32_t kSpvExecutionModelTaskNV            = 5267u;
constexpr uint32_t kSpvExecutionModelMeshNV            = 5268u;
constexpr uint32_t kSpvExecutionModelTaskEXT           = 5364u;
constexpr uint32_t kSpvExecutionModelMeshEXT           = 5365u;
constexpr uint32_t kSpvCapabilityTransformFeedback     = 53u;
constexpr uint32_t kSpvStorageClassCrossWorkgroup      = 5u;
constexpr uint32_t kSpvStorageClassGeneric             = 8u;
constexpr uint32_t kSpvStorageClassImage               = 11u;
constexpr uint32_t kSpvStorageClassTaskPayloadWorkgroupEXT = 5402u;
constexpr uint32_t kSpvStorageClassUnknown             = 0xFFFFFFFFu;

static bool is_graphics_execution_model(uint32_t em) noexcept {
    switch (em) {
        case kSpvExecutionModelVertex:
        case kSpvExecutionModelTessControl:
        case kSpvExecutionModelTessEval:
        case kSpvExecutionModelGeometry:
        case kSpvExecutionModelFragment:
        case kSpvExecutionModelTaskNV:
        case kSpvExecutionModelMeshNV:
        case kSpvExecutionModelTaskEXT:
        case kSpvExecutionModelMeshEXT:
            return true;
        default:
            return false;
    }
}

constexpr uint32_t kSpvOpCompositeExtract              = 81u;
constexpr uint32_t kSpvOpCopyObject                    = 83u;
constexpr uint32_t kSpvOpPtrCastToGeneric              = 121u;
constexpr uint32_t kSpvOpGenericCastToPtr              = 122u;
constexpr uint32_t kSpvOpGenericCastToPtrExplicit      = 123u;
constexpr uint32_t kSpvOpPhi                           = 245u;
constexpr uint32_t kSpvOpSelect                        = 169u;
constexpr uint32_t kSpvOpAtomicFlagTestAndSet          = 318u;
constexpr uint32_t kSpvOpAtomicFlagClear               = 319u;
constexpr uint32_t kSpvOpTypeUntypedPointerKHR         = 4417u;
constexpr uint32_t kSpvOpUntypedVariableKHR            = 4418u;
constexpr uint32_t kSpvOpUntypedAccessChainKHR         = 4419u;
constexpr uint32_t kSpvOpUntypedInBoundsAccessChainKHR = 4420u;
constexpr uint32_t kSpvOpUntypedPtrAccessChainKHR      = 4423u;
constexpr uint32_t kSpvOpUntypedInBoundsPtrAccessChainKHR = 4424u;

constexpr uint32_t kMaxSpvBound = (1u << 24);

static bool is_side_effect_storage_class(uint32_t sc) noexcept {
    switch (sc) {
        case sm_spv::StorageClassUniform:
        case kSpvStorageClassCrossWorkgroup:
        case kSpvStorageClassGeneric:
        case kSpvStorageClassImage:
        case sm_spv::StorageClassStorageBuffer:
        case sm_spv::StorageClassPhysicalStorageBuffer:
            return true;
        case sm_spv::StorageClassOutput:
        case sm_spv::StorageClassWorkgroup:
        case sm_spv::StorageClassPrivate:
        case sm_spv::StorageClassFunction:
        case kSpvStorageClassTaskPayloadWorkgroupEXT:
            return false;
        default:
            // Fail-closed for any unknown or unrecognized storage class.
            return true;
    }
}

static bool is_pointer_producing_result_type_op(uint32_t op) noexcept {
    switch (op) {
        case sm_spv::OpUndef:
        case sm_spv::OpConstantNull:
        case sm_spv::OpFunctionParameter:
        case sm_spv::OpFunctionCall:
        case sm_spv::OpVariable:
        case sm_spv::OpImageTexelPointer:
        case sm_spv::OpLoad:
        case sm_spv::OpAccessChain:
        case sm_spv::OpInBoundsAccessChain:
        case sm_spv::OpPtrAccessChain:
        case sm_spv::OpInBoundsPtrAccessChain:
        case kSpvOpCompositeExtract:
        case kSpvOpCopyObject:
        case sm_spv::OpConvertUToPtr:
        case kSpvOpPtrCastToGeneric:
        case kSpvOpGenericCastToPtr:
        case kSpvOpGenericCastToPtrExplicit:
        case sm_spv::OpBitcast:
        case kSpvOpSelect:
        case kSpvOpPhi:
        case kSpvOpUntypedVariableKHR:
        case kSpvOpUntypedAccessChainKHR:
        case kSpvOpUntypedInBoundsAccessChainKHR:
        case kSpvOpUntypedPtrAccessChainKHR:
        case kSpvOpUntypedInBoundsPtrAccessChainKHR:
            return true;
        default:
            return false;
    }
}

static bool is_mutating_atomic_with_result(uint32_t op) noexcept {
    // Excludes OpAtomicLoad (227) and result-less OpAtomicStore (228) / OpAtomicFlagClear (319).
    return (op >= sm_spv::OpAtomicExchange && op <= sm_spv::OpAtomicXor) ||
           op == kSpvOpAtomicFlagTestAndSet ||
           op == sm_spv::OpAtomicFMinEXT ||
           op == sm_spv::OpAtomicFMaxEXT ||
           op == sm_spv::OpAtomicFAddEXT;
}

static bool parse_bool_str(const char* v, bool default_val) {
    if (!v || !*v) return default_val;
    return std::atoi(v) != 0;
}

} // namespace

SkipRenderConfig parse_skip_render_config_from_env() {
    SkipRenderConfig cfg{};
    cfg.enabled = parse_bool_str(std::getenv("SMRAST_CALLLOG_SKIP_RENDER"), false);
    if (const char* w = std::getenv("SMRAST_CALLLOG_SKIP_RENDER_WARMUP"); w && *w) {
        char* end = nullptr;
        unsigned long long val = std::strtoull(w, &end, 10);
        if (end && end != w && w[0] != '-') {
            cfg.warmup_frames = static_cast<uint64_t>(val);
        }
    }
    cfg.spoof_occlusion = parse_bool_str(std::getenv("SMRAST_CALLLOG_SPOOF_OCCLUSION"), cfg.enabled);
    cfg.skip_raytrace   = parse_bool_str(std::getenv("SMRAST_CALLLOG_SKIP_RAYTRACE"), cfg.enabled);
    cfg.keep_depth_only = parse_bool_str(std::getenv("SMRAST_CALLLOG_SKIP_RENDER_KEEP_DEPTH"), cfg.enabled);
    cfg.log_stats       = parse_bool_str(std::getenv("SMRAST_CALLLOG_SKIP_RENDER_STATS"), cfg.enabled);
    return cfg;
}

bool skip_render_pipeline_is_depth_only(const VkGraphicsPipelineCreateInfo* ci) noexcept {
    if (!ci) return false;

    bool dyn_depth_write = false;
    bool dyn_raster_discard = false;
    bool dyn_color_write = false;
    if (ci->pDynamicState && ci->pDynamicState->pDynamicStates) {
        for (uint32_t i = 0u; i < ci->pDynamicState->dynamicStateCount; ++i) {
            const VkDynamicState ds = ci->pDynamicState->pDynamicStates[i];
#ifdef VK_EXT_extended_dynamic_state
            if (ds == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT) dyn_depth_write = true;
#endif
#ifdef VK_VERSION_1_3
            if (ds == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE) dyn_depth_write = true;
            if (ds == VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE) dyn_raster_discard = true;
#endif
#ifdef VK_EXT_extended_dynamic_state2
            if (ds == VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE_EXT) dyn_raster_discard = true;
#endif
#ifdef VK_EXT_color_write_enable
            if (ds == VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT) dyn_color_write = true;
#endif
#ifdef VK_EXT_extended_dynamic_state3
            if (ds == VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT) dyn_color_write = true;
#endif
        }
    }

    if (!dyn_raster_discard && ci->pRasterizationState &&
        ci->pRasterizationState->rasterizerDiscardEnable == VK_TRUE) {
        return false;
    }

    const bool writes_depth =
        (ci->pDepthStencilState != nullptr && ci->pDepthStencilState->depthWriteEnable == VK_TRUE) ||
        dyn_depth_write;
    if (!writes_depth) return false;

    // 1. Dynamic rendering (VK_KHR_dynamic_rendering / Vulkan 1.3)
    const VkPipelineRenderingCreateInfo* ren_ci = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext);
         n != nullptr; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            ren_ci = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
            break;
        }
    }
    if (ren_ci && ci->renderPass == VK_NULL_HANDLE) {
        if (ren_ci->colorAttachmentCount == 0u) return true;
        // If colorAttachmentCount > 0, still allow depth-only when all colorWriteMasks == 0.
    }

    // 2. Classic render pass (or dynamic rendering with color attachments masked off)
    if (ci->pColorBlendState == nullptr) {
        // Per Vulkan spec, pColorBlendState may be NULL for a classic render pass subpass
        // with zero color attachments (or rasterizerDiscardEnable, already ruled out above).
        return (ci->renderPass != VK_NULL_HANDLE);
    }
    if (ci->pColorBlendState->attachmentCount == 0u) {
        return true;
    }
    if (!dyn_color_write && ci->pColorBlendState->pAttachments != nullptr) {
        bool all_zero_mask = true;
        for (uint32_t i = 0u; i < ci->pColorBlendState->attachmentCount; ++i) {
            if (ci->pColorBlendState->pAttachments[i].colorWriteMask != 0u) {
                all_zero_mask = false;
                break;
            }
        }
        if (all_zero_mask) return true;
    }
    return false;
}

bool spirv_module_has_gfx_side_effects(const uint32_t* code, size_t code_bytes) {
    // Fail-closed on null, unaligned, truncated, or invalid header.
    if (!code || code_bytes < 20u || (code_bytes & 3u) != 0u) return true;
    const size_t word_count = code_bytes / 4u;
    if (code[0] != sm_spv::kMagicNumber) return true;
    const uint32_t bound = code[3];
    if (bound == 0u || bound > kMaxSpvBound) return true;

    std::vector<uint32_t> type_ptr_sc(bound, kSpvStorageClassUnknown);
    std::vector<uint32_t> id_type(bound, 0u);
    std::vector<uint32_t> gfx_entry_fns;
    std::vector<uint8_t> fn_has_xfb(bound, 0u);
    bool cap_transform_feedback = false;
    uint32_t total_entry_points = 0u;

    // Pass 1: Validate instruction framing, collect Graphics EntryPoints, Xfb modes/caps,
    // pointer types, and value ResultTypes.
    size_t pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = code[pos];
        const uint32_t wc  = hdr >> 16;
        const uint32_t op  = hdr & 0xFFFFu;
        if (wc == 0u || pos + wc > word_count) return true; // Malformed SPIR-V -> fail-closed.

        if (op == sm_spv::OpCapability) {
            if (wc < 2u) return true;
            if (code[pos + 1u] == kSpvCapabilityTransformFeedback) {
                cap_transform_feedback = true;
            }
        } else if (op == sm_spv::OpExecutionMode) {
            if (wc < 3u) return true;
            const uint32_t fn_id = code[pos + 1u];
            const uint32_t mode  = code[pos + 2u];
            if (fn_id == 0u || fn_id >= bound) return true;
            if (mode == sm_spv::ExecutionModeXfb) {
                fn_has_xfb[fn_id] = 1u;
            }
        } else if (op == sm_spv::OpEntryPoint) {
            if (wc < 4u) return true;
            const uint32_t exec_model = code[pos + 1u];
            const uint32_t fn_id = code[pos + 2u];
            if (fn_id == 0u || fn_id >= bound) return true;
            ++total_entry_points;
            if (is_graphics_execution_model(exec_model)) {
                gfx_entry_fns.push_back(fn_id);
            }
        } else if (op == sm_spv::OpTypePointer) {
            if (wc < 4u) return true;
            const uint32_t res_id = code[pos + 1u];
            const uint32_t sc     = code[pos + 2u];
            if (res_id >= bound) return true;
            type_ptr_sc[res_id] = sc;
        } else if (op == sm_spv::OpTypeForwardPointer) {
            if (wc < 3u) return true;
            const uint32_t ptr_ty = code[pos + 1u];
            const uint32_t sc     = code[pos + 2u];
            if (ptr_ty >= bound) return true;
            type_ptr_sc[ptr_ty] = sc;
        } else if (op == kSpvOpTypeUntypedPointerKHR) {
            if (wc < 3u) return true;
            const uint32_t res_id = code[pos + 1u];
            const uint32_t sc     = code[pos + 2u];
            if (res_id >= bound) return true;
            type_ptr_sc[res_id] = sc;
        } else if (is_pointer_producing_result_type_op(op)) {
            if (wc < 3u) return true;
            const uint32_t res_ty = code[pos + 1u];
            const uint32_t res_id = code[pos + 2u];
            if (res_ty >= bound || res_id >= bound) return true;
            id_type[res_id] = res_ty;
        }

        pos += wc;
    }

    if (total_entry_points == 0u) return true;   // Missing OpEntryPoint -> malformed -> fail-closed.
    if (gfx_entry_fns.empty())    return false;  // Valid non-graphics module (e.g. Compute/RT only).
    if (cap_transform_feedback)   return true;   // Graphics module with TransformFeedback writes memory.

    // Pass 2: Inspect every function body for memory writes & call edges.
    std::vector<uint8_t> fn_defined(bound, 0u);
    std::vector<uint8_t> fn_has_se(bound, 0u);
    std::unordered_map<uint32_t, std::vector<uint32_t>> fn_callees;

    auto ptr_write_is_side_effect = [&](uint32_t ptr_id) -> bool {
        if (ptr_id == 0u || ptr_id >= bound) return true; // Fail-closed.
        const uint32_t ty = id_type[ptr_id];
        if (ty == 0u || ty >= bound) return true; // Untracked pointer producer -> fail-closed.
        const uint32_t sc = type_ptr_sc[ty];
        return is_side_effect_storage_class(sc);
    };

    uint32_t cur_fn = 0u;
    pos = 5u;
    while (pos < word_count) {
        const uint32_t hdr = code[pos];
        const uint32_t wc  = hdr >> 16;
        const uint32_t op  = hdr & 0xFFFFu;

        if (op == sm_spv::OpFunction) {
            if (wc < 5u) return true;
            cur_fn = code[pos + 2u];
            if (cur_fn == 0u || cur_fn >= bound) return true;
            fn_defined[cur_fn] = 1u;
        } else if (op == sm_spv::OpFunctionEnd) {
            cur_fn = 0u;
        } else if (cur_fn != 0u) {
            if (op == sm_spv::OpFunctionCall) {
                if (wc < 4u) return true;
                const uint32_t callee = code[pos + 3u];
                if (callee == 0u || callee >= bound) return true;
                fn_callees[cur_fn].push_back(callee);
            } else if (op == sm_spv::OpImageWrite) {
                fn_has_se[cur_fn] = 1u;
            } else if (op == sm_spv::OpStore ||
                       op == sm_spv::OpCopyMemory ||
                       op == sm_spv::OpCopyMemorySized ||
                       op == sm_spv::OpAtomicStore ||
                       op == kSpvOpAtomicFlagClear) {
                if (wc < 3u) return true;
                const uint32_t ptr_id = code[pos + 1u];
                if (ptr_write_is_side_effect(ptr_id)) {
                    fn_has_se[cur_fn] = 1u;
                }
            } else if (is_mutating_atomic_with_result(op)) {
                if (wc < 4u) return true;
                const uint32_t ptr_id = code[pos + 3u];
                if (ptr_write_is_side_effect(ptr_id)) {
                    fn_has_se[cur_fn] = 1u;
                }
            }
        }

        pos += wc;
    }

    // Reachability BFS from all Graphics entry points (Vertex/Tess/Geom/Frag/Task/Mesh).
    std::vector<uint8_t> visited(bound, 0u);
    std::queue<uint32_t> q;
    for (uint32_t fn : gfx_entry_fns) {
        if (!fn_defined[fn]) return true; // Entry point function missing -> fail-closed.
        if (fn_has_xfb[fn])  return true; // Entry point uses TransformFeedback (Xfb).
        if (!visited[fn]) {
            visited[fn] = 1u;
            q.push(fn);
        }
    }
    while (!q.empty()) {
        const uint32_t fn = q.front();
        q.pop();
        if (fn_has_se[fn]) return true;
        auto it = fn_callees.find(fn);
        if (it != fn_callees.end()) {
            for (uint32_t callee : it->second) {
                if (!fn_defined[callee]) return true; // Unresolved callee -> fail-closed.
                if (!visited[callee]) {
                    visited[callee] = 1u;
                    q.push(callee);
                }
            }
        }
    }
    return false;
}

bool skip_render_fill_spoofed_occlusion_results(
    uint32_t query_count, size_t data_size, void* pData,
    VkDeviceSize stride, VkQueryResultFlags flags) {
    if (query_count == 0u) return true;
    if (!pData) return false;

    const bool is64 = (flags & VK_QUERY_RESULT_64_BIT) != 0u;
    const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0u;
    const size_t elem_sz = is64 ? 8u : 4u;
    const size_t entry_sz = elem_sz * (with_avail ? 2u : 1u);
    const VkDeviceSize eff_stride = (query_count == 1u && stride == 0u)
                                        ? static_cast<VkDeviceSize>(entry_sz)
                                        : stride;
    if (eff_stride < entry_sz) return false;

    // Validate bounds before writing anything (fail-safe).
    if (eff_stride > 0u && static_cast<uint64_t>(query_count - 1u) > (UINT64_MAX / static_cast<uint64_t>(eff_stride))) {
        return false;
    }
    const uint64_t last_off = static_cast<uint64_t>(query_count - 1u) * static_cast<uint64_t>(eff_stride);
    if (last_off > static_cast<uint64_t>(data_size) ||
        static_cast<uint64_t>(data_size) - last_off < entry_sz) {
        return false;
    }

    auto* dst = static_cast<uint8_t*>(pData);
    for (uint32_t i = 0u; i < query_count; ++i) {
        uint8_t* p = dst + static_cast<size_t>(i) * static_cast<size_t>(eff_stride);
        if (is64) {
            const uint64_t one = 1ull;
            std::memcpy(p, &one, sizeof(one));
            if (with_avail) std::memcpy(p + 8u, &one, sizeof(one));
        } else {
            const uint32_t one = 1u;
            std::memcpy(p, &one, sizeof(one));
            if (with_avail) std::memcpy(p + 4u, &one, sizeof(one));
        }
    }
    return true;
}

bool skip_render_cmd_spoof_occlusion_copy(
    PFN_vkCmdUpdateBuffer fn_cmd_update_buffer,
    VkCommandBuffer cb, uint32_t query_count,
    VkBuffer dst_buffer, VkDeviceSize dst_offset,
    VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!fn_cmd_update_buffer || query_count == 0u || dst_buffer == VK_NULL_HANDLE) return false;

    const bool is64 = (flags & VK_QUERY_RESULT_64_BIT) != 0u;
    const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0u;
    const size_t elem_sz = is64 ? 8u : 4u;
    const size_t entry_sz = elem_sz * (with_avail ? 2u : 1u);
    const VkDeviceSize eff_stride = (query_count == 1u && stride == 0u)
                                        ? static_cast<VkDeviceSize>(entry_sz)
                                        : stride;
    if (eff_stride < entry_sz) return false;
    if ((dst_offset & 3u) != 0u || (eff_stride & 3u) != 0u) return false;

    uint8_t one_entry[16]{};
    if (is64) {
        const uint64_t one = 1ull;
        std::memcpy(one_entry, &one, 8u);
        if (with_avail) std::memcpy(one_entry + 8u, &one, 8u);
    } else {
        const uint32_t one = 1u;
        std::memcpy(one_entry, &one, 4u);
        if (with_avail) std::memcpy(one_entry + 4u, &one, 4u);
    }

    if (eff_stride == entry_sz) {
        // Packed layout: chunk into <= 65536-byte vkCmdUpdateBuffer calls.
        const uint32_t max_entries_per_chunk = static_cast<uint32_t>(65536u / entry_sz);
        const uint32_t buf_entries = (query_count < max_entries_per_chunk) ? query_count : max_entries_per_chunk;
        std::vector<uint8_t> chunk(static_cast<size_t>(buf_entries) * entry_sz);
        for (uint32_t i = 0u; i < buf_entries; ++i) {
            std::memcpy(chunk.data() + static_cast<size_t>(i) * entry_sz, one_entry, entry_sz);
        }
        uint32_t done = 0u;
        while (done < query_count) {
            const uint32_t n = ((query_count - done) < buf_entries) ? (query_count - done) : buf_entries;
            fn_cmd_update_buffer(cb, dst_buffer,
                                 dst_offset + static_cast<VkDeviceSize>(done) * static_cast<VkDeviceSize>(entry_sz),
                                 static_cast<VkDeviceSize>(n) * static_cast<VkDeviceSize>(entry_sz),
                                 chunk.data());
            done += n;
        }
        return true;
    }

    // Strided layout: update only each query's [0, entry_sz) bytes so adjacent struct fields stay intact.
    for (uint32_t i = 0u; i < query_count; ++i) {
        fn_cmd_update_buffer(cb, dst_buffer,
                             dst_offset + static_cast<VkDeviceSize>(i) * eff_stride,
                             static_cast<VkDeviceSize>(entry_sz),
                             one_entry);
    }
    return true;
}

void SkipRenderController::init_from_env() {
    const SkipRenderConfig cfg = parse_skip_render_config_from_env();
    configure(cfg);
    if (cfg.enabled) {
        fprintf(stderr,
                "[SmCallLog-SkipRender] Configured: enabled=1 warmup=%llu spoof_occlusion=%d skip_raytrace=%d keep_depth=%d stats=%d\n",
                (unsigned long long)cfg.warmup_frames,
                (int)cfg.spoof_occlusion, (int)cfg.skip_raytrace, (int)cfg.keep_depth_only, (int)cfg.log_stats);
    }
}

void SkipRenderController::configure(const SkipRenderConfig& cfg) {
    std::unique_lock<std::shared_mutex> lk(state_mtx_);
    cfg_ = cfg;
    enabled_.store(cfg.enabled, std::memory_order_release);
    spoof_occlusion_.store(cfg.spoof_occlusion, std::memory_order_release);
    skip_raytrace_.store(cfg.skip_raytrace, std::memory_order_release);
    keep_depth_only_.store(cfg.keep_depth_only, std::memory_order_release);
    log_stats_.store(cfg.log_stats, std::memory_order_release);
    recompute_active_locked();
}

SkipRenderConfig SkipRenderController::config() const {
    std::shared_lock<std::shared_mutex> lk(state_mtx_);
    return cfg_;
}

void SkipRenderController::recompute_active_locked() {
    const bool act = cfg_.enabled && recording_ && !snapshot_in_progress_ &&
                     (recorded_frames_ >= cfg_.warmup_frames);
    active_.store(act, std::memory_order_release);
}

void SkipRenderController::on_recording_start() {
    reset_stats();
    std::unique_lock<std::shared_mutex> lk(state_mtx_);
    recording_ = true;
    recorded_frames_ = 0u;
    recompute_active_locked();
}

void SkipRenderController::on_recording_stop(uint64_t frame_id) {
    bool should_log = false;
    {
        std::unique_lock<std::shared_mutex> lk(state_mtx_);
        should_log = cfg_.enabled && cfg_.log_stats && recording_;
        recording_ = false;
        recompute_active_locked();
    }
    if (should_log) {
        log_stats_summary("ClipStop", frame_id);
    }
}

void SkipRenderController::on_frame_presented(uint64_t clip_frame_id) {
    bool should_log = false;
    {
        std::unique_lock<std::shared_mutex> lk(state_mtx_);
        if (recording_) {
            ++recorded_frames_;
            recompute_active_locked();
            should_log = cfg_.enabled && cfg_.log_stats &&
                         (clip_frame_id > 0u) && ((clip_frame_id % 300u) == 0u);
        }
    }
    if (should_log) {
        log_stats_summary("Periodic", clip_frame_id);
    }
}

void SkipRenderController::set_snapshot_in_progress(bool in_progress) {
    std::unique_lock<std::shared_mutex> lk(state_mtx_);
    snapshot_in_progress_ = in_progress;
    recompute_active_locked();
}

void SkipRenderController::on_destroy_device(VkDevice dev) {
    const uint64_t dk = reinterpret_cast<uint64_t>(dev);
    {
        std::unique_lock<std::shared_mutex> lk(obj_mtx_);
        for (auto it = module_gfx_side_effects_.begin(); it != module_gfx_side_effects_.end(); ) {
            if (it->first.dev == dk) it = module_gfx_side_effects_.erase(it);
            else ++it;
        }
        for (auto it = pipeline_keep_live_.begin(); it != pipeline_keep_live_.end(); ) {
            if (it->first.dev == dk) it = pipeline_keep_live_.erase(it);
            else ++it;
        }
    }
    {
        std::unique_lock<std::shared_mutex> lk(qp_mtx_);
        for (auto it = query_pools_.begin(); it != query_pools_.end(); ) {
            if (it->first.dev == dk) it = query_pools_.erase(it);
            else ++it;
        }
    }
}

void SkipRenderController::on_create_shader_module(
    VkDevice dev, VkShaderModule mod, const uint32_t* code, size_t code_bytes) {
    if (mod == VK_NULL_HANDLE) return;
    const bool has_se = spirv_module_has_gfx_side_effects(code, code_bytes);
    std::unique_lock<std::shared_mutex> lk(obj_mtx_);
    module_gfx_side_effects_[make_key(dev, reinterpret_cast<uint64_t>(mod))] = has_se;
}

void SkipRenderController::on_destroy_shader_module(VkDevice dev, VkShaderModule mod) {
    if (mod == VK_NULL_HANDLE) return;
    std::unique_lock<std::shared_mutex> lk(obj_mtx_);
    module_gfx_side_effects_.erase(make_key(dev, reinterpret_cast<uint64_t>(mod)));
}

bool SkipRenderController::module_has_gfx_side_effects(VkDevice dev, VkShaderModule mod) const {
    if (mod == VK_NULL_HANDLE) return true; // Fail-closed.
    std::shared_lock<std::shared_mutex> lk(obj_mtx_);
    auto it = module_gfx_side_effects_.find(make_key(dev, reinterpret_cast<uint64_t>(mod)));
    if (it == module_gfx_side_effects_.end()) return true; // Unknown module -> fail-closed.
    return it->second;
}

void SkipRenderController::on_create_graphics_pipeline(
    VkDevice dev, VkPipeline pipe, const VkGraphicsPipelineCreateInfo* ci) {
    if (pipe == VK_NULL_HANDLE) return;
    PipelineKeepReason reason = PipelineKeepReason::Drop;
    if (!ci) {
        reason = PipelineKeepReason::ShaderSideEffect; // Fail-closed.
    } else {
        std::shared_lock<std::shared_mutex> rlk(obj_mtx_);
        if (ci->stageCount > 0u && !ci->pStages) {
            reason = PipelineKeepReason::ShaderSideEffect; // Malformed -> fail-closed.
        } else if (ci->pStages) {
            // Inspect ALL graphics shader stages (Vertex, Tess, Geom, Frag, Task, Mesh)!
            for (uint32_t i = 0u; i < ci->stageCount && reason == PipelineKeepReason::Drop; ++i) {
                const auto& st = ci->pStages[i];
                if (st.module != VK_NULL_HANDLE) {
                    auto it = module_gfx_side_effects_.find(
                        make_key(dev, reinterpret_cast<uint64_t>(st.module)));
                    if (it == module_gfx_side_effects_.end() || it->second) {
                        reason = PipelineKeepReason::ShaderSideEffect;
                    }
                } else {
                    // Check VK_KHR_maintenance5 inline VkShaderModuleCreateInfo in pNext.
                    const VkShaderModuleCreateInfo* inline_sm = nullptr;
                    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(st.pNext);
                         n != nullptr; n = n->pNext) {
                        if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                            inline_sm = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
                            break;
                        }
                    }
                    if (!inline_sm || spirv_module_has_gfx_side_effects(inline_sm->pCode, inline_sm->codeSize)) {
                        reason = PipelineKeepReason::ShaderSideEffect;
                    }
                }
            }
        }
#ifdef VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME
        // Propagate keep_live from linked graphics pipeline libraries (VK_EXT_graphics_pipeline_library).
        if (reason == PipelineKeepReason::Drop) {
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext);
                 n != nullptr; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
                    const auto* lib = reinterpret_cast<const VkPipelineLibraryCreateInfoKHR*>(n);
                    if (lib->libraryCount > 0u && !lib->pLibraries) {
                        reason = PipelineKeepReason::ShaderSideEffect;
                    } else if (lib->pLibraries) {
                        for (uint32_t li = 0u; li < lib->libraryCount; ++li) {
                            if (lib->pLibraries[li] == VK_NULL_HANDLE) continue;
                            auto lit = pipeline_keep_live_.find(
                                make_key(dev, reinterpret_cast<uint64_t>(lib->pLibraries[li])));
                            if (lit == pipeline_keep_live_.end()) {
                                reason = PipelineKeepReason::ShaderSideEffect;
                                break;
                            }
                            if (lit->second == PipelineKeepReason::ShaderSideEffect) {
                                reason = PipelineKeepReason::ShaderSideEffect;
                                break;
                            }
                            if (lit->second == PipelineKeepReason::DepthPrepass) {
                                reason = PipelineKeepReason::DepthPrepass;
                            }
                        }
                    }
                }
            }
        }
#endif
        if (reason == PipelineKeepReason::Drop && ci->stageCount == 0u &&
            (ci->flags & VK_PIPELINE_CREATE_DERIVATIVE_BIT) != 0u &&
            ci->basePipelineHandle != VK_NULL_HANDLE) {
            auto bit = pipeline_keep_live_.find(
                make_key(dev, reinterpret_cast<uint64_t>(ci->basePipelineHandle)));
            if (bit == pipeline_keep_live_.end()) {
                reason = PipelineKeepReason::ShaderSideEffect;
            } else if (bit->second != PipelineKeepReason::Drop) {
                reason = bit->second;
            }
        }
        if (reason == PipelineKeepReason::Drop &&
            keep_depth_only_.load(std::memory_order_relaxed) &&
            skip_render_pipeline_is_depth_only(ci)) {
            reason = PipelineKeepReason::DepthPrepass;
        }
    }

    std::unique_lock<std::shared_mutex> wlk(obj_mtx_);
    pipeline_keep_live_[make_key(dev, reinterpret_cast<uint64_t>(pipe))] = reason;
}

void SkipRenderController::on_destroy_pipeline(VkDevice dev, VkPipeline pipe) {
    if (pipe == VK_NULL_HANDLE) return;
    std::unique_lock<std::shared_mutex> lk(obj_mtx_);
    pipeline_keep_live_.erase(make_key(dev, reinterpret_cast<uint64_t>(pipe)));
}

PipelineKeepReason SkipRenderController::pipeline_keep_reason(VkDevice dev, VkPipeline pipe) const {
    if (pipe == VK_NULL_HANDLE) return PipelineKeepReason::ShaderSideEffect; // Fail-closed.
    std::shared_lock<std::shared_mutex> lk(obj_mtx_);
    auto it = pipeline_keep_live_.find(make_key(dev, reinterpret_cast<uint64_t>(pipe)));
    if (it == pipeline_keep_live_.end()) return PipelineKeepReason::ShaderSideEffect; // Unknown -> fail-closed.
    return it->second;
}

bool SkipRenderController::pipeline_keep_live(VkDevice dev, VkPipeline pipe) const {
    return pipeline_keep_reason(dev, pipe) != PipelineKeepReason::Drop;
}

void SkipRenderController::on_create_query_pool(VkDevice dev, VkQueryPool qp, VkQueryType query_type) {
    if (qp == VK_NULL_HANDLE) return;
    std::unique_lock<std::shared_mutex> lk(qp_mtx_);
    query_pools_[make_key(dev, reinterpret_cast<uint64_t>(qp))] = QueryPoolInfo{query_type, false};
}

void SkipRenderController::on_destroy_query_pool(VkDevice dev, VkQueryPool qp) {
    if (qp == VK_NULL_HANDLE) return;
    std::unique_lock<std::shared_mutex> lk(qp_mtx_);
    query_pools_.erase(make_key(dev, reinterpret_cast<uint64_t>(qp)));
}

bool SkipRenderController::is_occlusion_query_pool(VkDevice dev, VkQueryPool qp) const {
    if (qp == VK_NULL_HANDLE) return false;
    std::shared_lock<std::shared_mutex> lk(qp_mtx_);
    auto it = query_pools_.find(make_key(dev, reinterpret_cast<uint64_t>(qp)));
    return it != query_pools_.end() && it->second.type == VK_QUERY_TYPE_OCCLUSION;
}

void SkipRenderController::on_begin_occlusion_query(VkDevice dev, VkQueryPool qp) {
    if (qp == VK_NULL_HANDLE) return;
    if (!is_active() || !spoof_occlusion_enabled()) return;
    std::unique_lock<std::shared_mutex> lk(qp_mtx_);
    auto it = query_pools_.find(make_key(dev, reinterpret_cast<uint64_t>(qp)));
    if (it != query_pools_.end() && it->second.type == VK_QUERY_TYPE_OCCLUSION) {
        it->second.touched_while_skipping = true;
    }
}

void SkipRenderController::on_reset_query_pool(VkDevice dev, VkQueryPool qp) {
    if (qp == VK_NULL_HANDLE) return;
    if (is_active()) return; // Stay marked if reset happens while skipping is active.
    std::unique_lock<std::shared_mutex> lk(qp_mtx_);
    auto it = query_pools_.find(make_key(dev, reinterpret_cast<uint64_t>(qp)));
    if (it != query_pools_.end() && it->second.touched_while_skipping) {
        it->second.touched_while_skipping = false;
    }
}

bool SkipRenderController::should_spoof_occlusion_pool(VkDevice dev, VkQueryPool qp) const {
    if (qp == VK_NULL_HANDLE || !is_enabled() || !spoof_occlusion_enabled()) return false;
    std::shared_lock<std::shared_mutex> lk(qp_mtx_);
    auto it = query_pools_.find(make_key(dev, reinterpret_cast<uint64_t>(qp)));
    if (it == query_pools_.end() || it->second.type != VK_QUERY_TYPE_OCCLUSION) return false;
    return is_active() || it->second.touched_while_skipping;
}

bool SkipRenderController::should_drop_draw(
    bool is_reusable, PipelineKeepReason bound_gfx_keep_reason, uint32_t active_occ_queries) {
    if (!is_active()) return false;
    draws_logged_.fetch_add(1u, std::memory_order_relaxed);
    if (is_reusable) {
        draws_kept_reusable_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    if (bound_gfx_keep_reason == PipelineKeepReason::ShaderSideEffect) {
        draws_kept_fs_sidefx_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    if (bound_gfx_keep_reason == PipelineKeepReason::DepthPrepass) {
        draws_kept_depth_prepass_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    if (active_occ_queries > 0u && !spoof_occlusion_enabled()) {
        draws_kept_occlusion_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    draws_dropped_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

bool SkipRenderController::should_drop_draw(
    bool is_reusable, bool bound_gfx_keep_live, uint32_t active_occ_queries) {
    return should_drop_draw(
        is_reusable,
        bound_gfx_keep_live ? PipelineKeepReason::ShaderSideEffect : PipelineKeepReason::Drop,
        active_occ_queries);
}

bool SkipRenderController::should_drop_raytrace(bool is_reusable) {
    if (!is_active() || !skip_raytrace_enabled()) return false;
    rt_logged_.fetch_add(1u, std::memory_order_relaxed);
    if (is_reusable) return false;
    rt_dropped_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

void SkipRenderController::record_occ_spoofed(uint64_t count) {
    occ_queries_spoofed_.fetch_add(count, std::memory_order_relaxed);
}

SkipRenderStats SkipRenderController::stats() const {
    SkipRenderStats s{};
    s.draws_logged         = draws_logged_.load(std::memory_order_relaxed);
    s.draws_dropped        = draws_dropped_.load(std::memory_order_relaxed);
    s.draws_kept_fs_sidefx     = draws_kept_fs_sidefx_.load(std::memory_order_relaxed);
    s.draws_kept_depth_prepass = draws_kept_depth_prepass_.load(std::memory_order_relaxed);
    s.draws_kept_occlusion     = draws_kept_occlusion_.load(std::memory_order_relaxed);
    s.draws_kept_reusable  = draws_kept_reusable_.load(std::memory_order_relaxed);
    s.rt_logged            = rt_logged_.load(std::memory_order_relaxed);
    s.rt_dropped           = rt_dropped_.load(std::memory_order_relaxed);
    s.occ_queries_spoofed  = occ_queries_spoofed_.load(std::memory_order_relaxed);
    return s;
}

void SkipRenderController::reset_stats() {
    draws_logged_.store(0u, std::memory_order_relaxed);
    draws_dropped_.store(0u, std::memory_order_relaxed);
    draws_kept_fs_sidefx_.store(0u, std::memory_order_relaxed);
    draws_kept_depth_prepass_.store(0u, std::memory_order_relaxed);
    draws_kept_occlusion_.store(0u, std::memory_order_relaxed);
    draws_kept_reusable_.store(0u, std::memory_order_relaxed);
    rt_logged_.store(0u, std::memory_order_relaxed);
    rt_dropped_.store(0u, std::memory_order_relaxed);
    occ_queries_spoofed_.store(0u, std::memory_order_relaxed);
}

void SkipRenderController::log_stats_summary(const char* tag, uint64_t frame_id) const {
    const SkipRenderStats s = stats();
    const double pct = (s.draws_logged > 0u)
                           ? (100.0 * static_cast<double>(s.draws_dropped) / static_cast<double>(s.draws_logged))
                           : 0.0;
    fprintf(stderr,
            "[SmCallLog-SkipRender] %s(f=%llu): draws_logged=%llu draws_dropped=%llu (%.1f%%) "
            "draws_kept_fs_sidefx=%llu draws_kept_depth_prepass=%llu draws_kept_occlusion=%llu draws_kept_reusable=%llu "
            "rt_dropped=%llu/%llu occ_spoofed=%llu\n",
            tag ? tag : "Stats",
            (unsigned long long)frame_id,
            (unsigned long long)s.draws_logged,
            (unsigned long long)s.draws_dropped,
            pct,
            (unsigned long long)s.draws_kept_fs_sidefx,
            (unsigned long long)s.draws_kept_depth_prepass,
            (unsigned long long)s.draws_kept_occlusion,
            (unsigned long long)s.draws_kept_reusable,
            (unsigned long long)s.rt_dropped,
            (unsigned long long)s.rt_logged,
            (unsigned long long)s.occ_queries_spoofed);
}

SkipRenderController& skip_render() {
    static SkipRenderController inst;
    return inst;
}

} // namespace smrast::capture
