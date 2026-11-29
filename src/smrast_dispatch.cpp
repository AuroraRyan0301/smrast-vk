// smrast_dispatch.cpp — SPIR-V Shader Semantic Analysis & Correctness-First Dual-Pipeline Dispatch
#include "smrast_dispatch.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// SPIR-V standard opcodes & constants (Khronos SPIR-V specification)
constexpr uint32_t kSpvMagic = 0x07230203u;
constexpr uint16_t kOpExecutionMode = 16;
constexpr uint16_t kOpTypeArray = 28;
constexpr uint16_t kOpTypeRuntimeArray = 29;
constexpr uint16_t kOpTypeStruct = 30;
constexpr uint16_t kOpTypePointer = 32;
constexpr uint16_t kOpTypeForwardPointer = 39;
constexpr uint16_t kOpFunction = 54;
constexpr uint16_t kOpFunctionParameter = 55;
constexpr uint16_t kOpFunctionEnd = 56;
constexpr uint16_t kOpFunctionCall = 57;
constexpr uint16_t kOpVariable = 59;
constexpr uint16_t kOpLoad = 61;
constexpr uint16_t kOpStore = 62;
constexpr uint16_t kOpCopyMemory = 63;
constexpr uint16_t kOpCopyMemorySized = 64;
constexpr uint16_t kOpAccessChain = 65;
constexpr uint16_t kOpInBoundsAccessChain = 66;
constexpr uint16_t kOpPtrAccessChain = 67;
constexpr uint16_t kOpInBoundsPtrAccessChain = 70;
constexpr uint16_t kOpDecorate = 71;
constexpr uint16_t kOpMemberDecorate = 72;
constexpr uint16_t kOpCompositeExtract = 81;
constexpr uint16_t kOpCopyObject = 83;
constexpr uint16_t kOpImageWrite = 99;
constexpr uint16_t kOpConvertUToPtr = 120;
constexpr uint16_t kOpPtrCastToGeneric = 121;
constexpr uint16_t kOpGenericCastToPtr = 122;
constexpr uint16_t kOpGenericCastToPtrExplicit = 123;
constexpr uint16_t kOpBitcast = 124;
constexpr uint16_t kOpSelect = 169;
constexpr uint16_t kOpPhi = 245;
constexpr uint16_t kOpKill = 252;
constexpr uint16_t kOpReturnValue = 254;
constexpr uint16_t kOpTerminateInvocation = 4416;
constexpr uint16_t kOpDemoteToHelperInvocation = 5338;
constexpr uint16_t kOpBeginInvocationInterlockEXT = 5364;

// Atomic opcodes (Core + EXT_shader_atomic_float)
constexpr uint16_t kOpAtomicStore = 228;
constexpr uint16_t kOpAtomicExchange = 229;
constexpr uint16_t kOpAtomicCompareExchange = 230;
constexpr uint16_t kOpAtomicCompareExchangeWeak = 231;
constexpr uint16_t kOpAtomicIIncrement = 232;
constexpr uint16_t kOpAtomicIDecrement = 233;
constexpr uint16_t kOpAtomicIAdd = 234;
constexpr uint16_t kOpAtomicISub = 235;
constexpr uint16_t kOpAtomicSMin = 236;
constexpr uint16_t kOpAtomicUMin = 237;
constexpr uint16_t kOpAtomicSMax = 238;
constexpr uint16_t kOpAtomicUMax = 239;
constexpr uint16_t kOpAtomicAnd = 240;
constexpr uint16_t kOpAtomicOr = 241;
constexpr uint16_t kOpAtomicXor = 242;
constexpr uint16_t kOpAtomicFlagTestAndSet = 318;
constexpr uint16_t kOpAtomicFlagClear = 319;
constexpr uint16_t kOpAtomicFAddEXT = 6035;
constexpr uint16_t kOpAtomicFMinEXT = 5614;
constexpr uint16_t kOpAtomicFMaxEXT = 5615;

// Storage Classes
constexpr uint32_t kStorageUniformConstant = 0;
constexpr uint32_t kStorageInput = 1;
constexpr uint32_t kStorageUniform = 2; // legacy SSBO (BufferBlock)
constexpr uint32_t kStorageOutput = 3;
constexpr uint32_t kStoragePrivate = 6;
constexpr uint32_t kStorageFunction = 7;
constexpr uint32_t kStoragePushConstant = 9;
constexpr uint32_t kStorageStorageBuffer = 12;
constexpr uint32_t kStoragePhysicalStorageBuffer = 5349;

// Decorations & BuiltIns
constexpr uint32_t kDecorationBufferBlock = 3;
constexpr uint32_t kDecorationBuiltIn = 11;
constexpr uint32_t kBuiltInSampleMask = 20;
constexpr uint32_t kBuiltInFragDepth = 22;

// Execution Modes
constexpr uint32_t kExecModeEarlyFragmentTests = 9;
constexpr uint32_t kExecModePixelInterlockOrderedEXT = 5366;
constexpr uint32_t kExecModePixelInterlockUnorderedEXT = 5367;
constexpr uint32_t kExecModeSampleInterlockOrderedEXT = 5368;
constexpr uint32_t kExecModeSampleInterlockUnorderedEXT = 5369;
constexpr uint32_t kExecModeShadingRateInterlockOrderedEXT = 5370;
constexpr uint32_t kExecModeShadingRateInterlockUnorderedEXT = 5371;

static bool is_atomic_write_op(uint16_t op) {
    if (op >= kOpAtomicStore && op <= kOpAtomicXor) return true;
    return op == kOpAtomicFlagTestAndSet || op == kOpAtomicFlagClear ||
           op == kOpAtomicFAddEXT || op == kOpAtomicFMinEXT || op == kOpAtomicFMaxEXT;
}

static bool is_safe_local_storage_class(uint32_t sc) {
    return sc == kStorageFunction || sc == kStoragePrivate || sc == kStorageOutput ||
           sc == kStorageInput || sc == kStorageUniformConstant || sc == kStoragePushConstant;
}

} // namespace

SmShaderSemantics sm_analyze_fragment_spirv(const std::vector<uint32_t>& spv) {
    SmShaderSemantics sem{};
    if (spv.size() < 5 || spv[0] != kSpvMagic) return sem;

    std::unordered_set<uint32_t> buffer_block_types;
    std::unordered_map<uint32_t, uint32_t> ptr_type_storage; // ptr_type_id -> storage_class
    std::unordered_map<uint32_t, uint32_t> ptr_type_pointee; // ptr_type_id -> pointee_type_id
    std::unordered_map<uint32_t, uint32_t> array_elem_type;  // array/runtime_array type -> elem type
    std::unordered_map<uint32_t, std::vector<uint32_t>> struct_member_types;

    // Function signature & return tracking for interprocedural pointer propagation
    std::unordered_map<uint32_t, std::vector<uint32_t>> func_params;  // func_id -> [param_id0, ...]
    std::unordered_map<uint32_t, std::vector<uint32_t>> func_returns; // func_id -> [ret_val_id, ...]
    struct CallSite {
        uint32_t res_ty;
        uint32_t res_id;
        uint32_t callee_id;
        std::vector<uint32_t> args;
    };
    std::vector<CallSite> call_sites;
    struct InstRef {
        size_t offset;
        uint16_t wc;
        uint16_t op;
    };
    std::vector<InstRef> ptr_prop_insts;
    std::vector<InstRef> write_insts;

    // Pass 1: Collect decorations, execution modes, types, functions, call sites, and memory ops
    uint32_t cur_func = 0;
    size_t i = 5;
    while (i < spv.size()) {
        uint32_t hdr = spv[i];
        uint16_t wc = (uint16_t)(hdr >> 16);
        uint16_t op = (uint16_t)(hdr & 0xFFFFu);
        if (wc == 0 || i + wc > spv.size()) break;

        if (op == kOpExecutionMode && wc >= 3) {
            uint32_t mode = spv[i + 2];
            if (mode == kExecModeEarlyFragmentTests) {
                sem.has_early_fragment_tests = true;
            } else if (mode >= kExecModePixelInterlockOrderedEXT &&
                       mode <= kExecModeShadingRateInterlockUnorderedEXT) {
                sem.has_fragment_interlock = true;
            }
        } else if (op == kOpDecorate && wc >= 3) {
            uint32_t target = spv[i + 1];
            uint32_t dec = spv[i + 2];
            if (dec == kDecorationBuiltIn && wc >= 4) {
                if (spv[i + 3] == kBuiltInFragDepth) sem.writes_depth = true;
                else if (spv[i + 3] == kBuiltInSampleMask) sem.writes_sample_mask = true;
            } else if (dec == kDecorationBufferBlock) {
                buffer_block_types.insert(target);
            }
        } else if (op == kOpMemberDecorate && wc >= 4) {
            uint32_t dec = spv[i + 3];
            if (dec == kDecorationBuiltIn && wc >= 5) {
                if (spv[i + 4] == kBuiltInFragDepth) sem.writes_depth = true;
                else if (spv[i + 4] == kBuiltInSampleMask) sem.writes_sample_mask = true;
            }
        } else if (op == kOpTypePointer && wc >= 4) {
            ptr_type_storage[spv[i + 1]] = spv[i + 2];
            ptr_type_pointee[spv[i + 1]] = spv[i + 3];
        } else if (op == kOpTypeForwardPointer && wc >= 3) {
            ptr_type_storage[spv[i + 1]] = spv[i + 2];
        } else if ((op == kOpTypeArray || op == kOpTypeRuntimeArray) && wc >= 3) {
            array_elem_type[spv[i + 1]] = spv[i + 2];
        } else if (op == kOpTypeStruct && wc >= 2) {
            auto& members = struct_member_types[spv[i + 1]];
            for (uint16_t k = 2; k < wc; ++k) members.push_back(spv[i + k]);
        } else if (op == kOpFunction && wc >= 5) {
            cur_func = spv[i + 2];
        } else if (op == kOpFunctionParameter && wc >= 3) {
            if (cur_func != 0) func_params[cur_func].push_back(spv[i + 2]);
            ptr_prop_insts.push_back({i, wc, op});
        } else if (op == kOpFunctionEnd) {
            cur_func = 0;
        } else if (op == kOpReturnValue && wc >= 2) {
            if (cur_func != 0) func_returns[cur_func].push_back(spv[i + 1]);
        } else if (op == kOpFunctionCall && wc >= 4) {
            CallSite cs{spv[i + 1], spv[i + 2], spv[i + 3], {}};
            for (uint16_t k = 4; k < wc; ++k) cs.args.push_back(spv[i + k]);
            call_sites.push_back(std::move(cs));
        } else if (op == kOpVariable || op == kOpAccessChain || op == kOpInBoundsAccessChain ||
                   op == kOpPtrAccessChain || op == kOpInBoundsPtrAccessChain ||
                   op == kOpCopyObject || op == kOpConvertUToPtr ||
                   op == kOpPtrCastToGeneric || op == kOpGenericCastToPtr ||
                   op == kOpGenericCastToPtrExplicit || op == kOpBitcast ||
                   op == kOpSelect || op == kOpPhi || op == kOpLoad || op == kOpCompositeExtract) {
            ptr_prop_insts.push_back({i, wc, op});
        } else if (op == kOpStore || op == kOpCopyMemory || op == kOpCopyMemorySized) {
            write_insts.push_back({i, wc, op});
        } else if (op == kOpImageWrite) {
            sem.has_storage_image_write = true;
        } else if (is_atomic_write_op(op)) {
            sem.has_atomic_ops = true;
        } else if (op == kOpKill || op == kOpTerminateInvocation) {
            sem.has_discard = true;
        } else if (op == kOpDemoteToHelperInvocation) {
            sem.has_demote = true;
            sem.has_discard = true;
        } else if (op == kOpBeginInvocationInterlockEXT) {
            sem.has_fragment_interlock = true;
        }
        i += wc;
    }

    auto type_contains_buffer_block = [&](uint32_t root_ty) -> bool {
        std::vector<uint32_t> stack{root_ty};
        std::unordered_set<uint32_t> seen;
        while (!stack.empty()) {
            uint32_t ty = stack.back();
            stack.pop_back();
            if (!seen.insert(ty).second) continue;
            if (buffer_block_types.count(ty)) return true;
            auto ait = array_elem_type.find(ty);
            if (ait != array_elem_type.end()) stack.push_back(ait->second);
            auto sit = struct_member_types.find(ty);
            if (sit != struct_member_types.end()) {
                for (uint32_t m : sit->second) stack.push_back(m);
            }
        }
        return false;
    };

    auto is_ssbo_ptr_type = [&](uint32_t type_id) -> bool {
        auto it = ptr_type_storage.find(type_id);
        if (it == ptr_type_storage.end()) return false;
        uint32_t sc = it->second;
        if (sc == kStorageStorageBuffer || sc == kStoragePhysicalStorageBuffer) return true;
        if (sc == kStorageUniform) {
            auto pit = ptr_type_pointee.find(type_id);
            if (pit != ptr_type_pointee.end() && type_contains_buffer_block(pit->second)) return true;
        }
        return false;
    };

    auto is_safe_local_ptr_type = [&](uint32_t type_id) -> bool {
        auto it = ptr_type_storage.find(type_id);
        if (it == ptr_type_storage.end()) return false;
        return is_safe_local_storage_class(it->second);
    };

    // Pass 2: Fixed-point pointer provenance propagation (handles OpPhi cycles, OpSelect,
    //         OpCopyObject, OpFunctionParameter, OpFunctionCall, OpConvertUToPtr, OpBitcast,
    //         OpLoad/OpCompositeExtract of PhysicalStorageBuffer pointers, generic casts, etc.)
    std::unordered_set<uint32_t> ssbo_ptr_ids;
    std::unordered_set<uint32_t> safe_local_ptr_ids;

    // Seed direct origins:
    //   - ssbo_ptr_ids: Least Fixed Point (may-alias SSBO/BDA/external storage)
    //   - safe_local_ptr_ids: Greatest Fixed Point (must-alias Function/Private/Output)
    //     Optimistically seed pure storage-class-preserving pointer ops whose result type is
    //     Function/Private/Output, then iteratively evict any ID whose operand is not provably safe.
    //     This handles arbitrary cyclic OpPhi loops without false positives while remaining 100% sound!
    for (const auto& ref : ptr_prop_insts) {
        size_t off = ref.offset;
        uint16_t wc = ref.wc;
        uint16_t op = ref.op;
        if (op == kOpVariable && wc >= 4) {
            uint32_t res_ty = spv[off + 1];
            uint32_t res_id = spv[off + 2];
            uint32_t sc = spv[off + 3];
            if (sc == kStorageStorageBuffer || sc == kStoragePhysicalStorageBuffer || is_ssbo_ptr_type(res_ty)) {
                ssbo_ptr_ids.insert(res_id);
            } else if (is_safe_local_storage_class(sc)) {
                safe_local_ptr_ids.insert(res_id);
            }
        } else if (op == kOpFunctionParameter && wc >= 3) {
            uint32_t res_ty = spv[off + 1];
            uint32_t res_id = spv[off + 2];
            if (is_ssbo_ptr_type(res_ty)) {
                ssbo_ptr_ids.insert(res_id);
            } else if (is_safe_local_ptr_type(res_ty)) {
                safe_local_ptr_ids.insert(res_id);
            }
        } else if (op == kOpConvertUToPtr && wc >= 4) {
            // Arbitrary integer-to-pointer (BDA) is always conservatively treated as external storage
            ssbo_ptr_ids.insert(spv[off + 2]);
        } else if ((op == kOpLoad || op == kOpCompositeExtract) && wc >= 4) {
            uint32_t res_ty = spv[off + 1];
            uint32_t res_id = spv[off + 2];
            if (is_ssbo_ptr_type(res_ty)) {
                ssbo_ptr_ids.insert(res_id);
            }
        } else if ((op == kOpAccessChain || op == kOpInBoundsAccessChain ||
                    op == kOpPtrAccessChain || op == kOpInBoundsPtrAccessChain ||
                    op == kOpCopyObject || op == kOpSelect || op == kOpPhi) && wc >= 4) {
            uint32_t res_ty = spv[off + 1];
            uint32_t res_id = spv[off + 2];
            if (is_ssbo_ptr_type(res_ty)) {
                ssbo_ptr_ids.insert(res_id);
            } else if (is_safe_local_ptr_type(res_ty)) {
                safe_local_ptr_ids.insert(res_id);
            }
        }
    }
    for (const auto& cs : call_sites) {
        if (is_ssbo_ptr_type(cs.res_ty)) {
            ssbo_ptr_ids.insert(cs.res_id);
        } else if (is_safe_local_ptr_type(cs.res_ty)) {
            safe_local_ptr_ids.insert(cs.res_id);
        }
    }

    // Iterate to fixed point (bounded to prevent pathological loops on malformed SPIR-V)
    const size_t max_iters = std::min<size_t>(ptr_prop_insts.size() + call_sites.size() + 8u, 128u);
    for (size_t iter = 0; iter < max_iters; ++iter) {
        bool changed = false;
        auto mark_ssbo = [&](uint32_t id) {
            if (safe_local_ptr_ids.erase(id) > 0) changed = true;
            if (ssbo_ptr_ids.insert(id).second) changed = true;
        };
        auto evict_safe = [&](uint32_t id) {
            if (safe_local_ptr_ids.erase(id) > 0) changed = true;
        };
        auto mark_safe = [&](uint32_t id) {
            if (!ssbo_ptr_ids.count(id) && safe_local_ptr_ids.insert(id).second) changed = true;
        };

        for (const auto& ref : ptr_prop_insts) {
            size_t off = ref.offset;
            uint16_t wc = ref.wc;
            uint16_t op = ref.op;
            if (wc < 4) continue;
            uint32_t res_ty = spv[off + 1];
            uint32_t res_id = spv[off + 2];

            if (op == kOpAccessChain || op == kOpInBoundsAccessChain ||
                op == kOpPtrAccessChain || op == kOpInBoundsPtrAccessChain ||
                op == kOpCopyObject) {
                uint32_t base_id = spv[off + 3];
                if (ssbo_ptr_ids.count(base_id) || is_ssbo_ptr_type(res_ty)) {
                    mark_ssbo(res_id);
                } else if (!safe_local_ptr_ids.count(base_id) || !is_safe_local_ptr_type(res_ty)) {
                    evict_safe(res_id);
                }
            } else if (op == kOpBitcast ||
                       op == kOpPtrCastToGeneric || op == kOpGenericCastToPtr ||
                       op == kOpGenericCastToPtrExplicit) {
                uint32_t base_id = spv[off + 3];
                if (ssbo_ptr_ids.count(base_id) || is_ssbo_ptr_type(res_ty)) {
                    mark_ssbo(res_id);
                } else if (safe_local_ptr_ids.count(base_id) && is_safe_local_ptr_type(res_ty)) {
                    mark_safe(res_id);
                } else {
                    evict_safe(res_id);
                }
            } else if (op == kOpSelect && wc >= 6) {
                uint32_t obj1 = spv[off + 4];
                uint32_t obj2 = spv[off + 5];
                if (ssbo_ptr_ids.count(obj1) || ssbo_ptr_ids.count(obj2) || is_ssbo_ptr_type(res_ty)) {
                    mark_ssbo(res_id);
                } else if (!safe_local_ptr_ids.count(obj1) || !safe_local_ptr_ids.count(obj2) ||
                           !is_safe_local_ptr_type(res_ty)) {
                    evict_safe(res_id);
                }
            } else if (op == kOpPhi && wc >= 5) {
                bool any_ssbo = is_ssbo_ptr_type(res_ty);
                bool all_safe = is_safe_local_ptr_type(res_ty);
                for (uint16_t k = 3; k + 1 < wc; k += 2) {
                    uint32_t inc_val = spv[off + k];
                    if (ssbo_ptr_ids.count(inc_val)) any_ssbo = true;
                    if (!safe_local_ptr_ids.count(inc_val)) all_safe = false;
                }
                if (any_ssbo) mark_ssbo(res_id);
                else if (!all_safe) evict_safe(res_id);
            }
        }

        // Interprocedural call-site <-> callee parameter & return pointer propagation
        for (const auto& cs : call_sites) {
            if (is_ssbo_ptr_type(cs.res_ty)) mark_ssbo(cs.res_id);
            auto pit = func_params.find(cs.callee_id);
            if (pit != func_params.end()) {
                size_t n = std::min(cs.args.size(), pit->second.size());
                for (size_t k = 0; k < n; ++k) {
                    if (ssbo_ptr_ids.count(cs.args[k])) {
                        mark_ssbo(pit->second[k]);
                    } else if (!safe_local_ptr_ids.count(cs.args[k])) {
                        evict_safe(pit->second[k]);
                    }
                }
            }
            auto rit = func_returns.find(cs.callee_id);
            if (rit != func_returns.end()) {
                bool any_ret_ssbo = false;
                bool all_ret_safe = !rit->second.empty() && is_safe_local_ptr_type(cs.res_ty);
                for (uint32_t rv : rit->second) {
                    if (ssbo_ptr_ids.count(rv)) any_ret_ssbo = true;
                    if (!safe_local_ptr_ids.count(rv)) all_ret_safe = false;
                }
                if (any_ret_ssbo) mark_ssbo(cs.res_id);
                else if (!all_ret_safe) evict_safe(cs.res_id);
            } else {
                evict_safe(cs.res_id);
            }
        }

        if (!changed) break;
    }

    // Pass 3: Check every memory write (OpStore, OpCopyMemory, OpCopyMemorySized).
    // Fail-safe: any store/copy to a pointer that is tainted as SSBO OR cannot be proven
    // strictly thread-local/output (Function/Private/Output) is treated as a storage write!
    for (const auto& ref : write_insts) {
        size_t off = ref.offset;
        uint16_t wc = ref.wc;
        uint16_t op = ref.op;
        if ((op == kOpStore || op == kOpCopyMemory || op == kOpCopyMemorySized) && wc >= 3) {
            uint32_t dst_ptr = spv[off + 1];
            if (ssbo_ptr_ids.count(dst_ptr) || !safe_local_ptr_ids.count(dst_ptr)) {
                sem.has_storage_buffer_write = true;
            }
        }
    }

    return sem;
}

SmRasterPathMode sm_get_raster_path_mode() {
    static const SmRasterPathMode kMode = []() -> SmRasterPathMode {
        const char* s = getenv("SMRAST_RASTER_PATH");
        if (!s || !s[0]) return SmRasterPathMode::AUTO;
        std::string low(s);
        for (char& c : low) c = (char)std::tolower((unsigned char)c);
        if (low == "reference" || low == "ref" || low == "safe") return SmRasterPathMode::REFERENCE;
        if (low == "optimized" || low == "opt" || low == "fast") return SmRasterPathMode::OPTIMIZED;
        return SmRasterPathMode::AUTO;
    }();
    return kMode;
}

const char* sm_raster_path_mode_name(SmRasterPathMode mode) {
    switch (mode) {
        case SmRasterPathMode::REFERENCE: return "reference";
        case SmRasterPathMode::OPTIMIZED: return "optimized";
        default:                          return "auto";
    }
}

const char* sm_fallback_reason_name(SmDispatchFallbackReason reason) {
    switch (reason) {
        case SmDispatchFallbackReason::NONE:                  return "none";
        case SmDispatchFallbackReason::FORCED_REFERENCE:      return "forced-reference";
        case SmDispatchFallbackReason::FRAGMENT_SIDE_EFFECTS: return "fragment-side-effects";
        case SmDispatchFallbackReason::FRAGMENT_INTERLOCK:    return "fragment-interlock";
        case SmDispatchFallbackReason::ALPHA_BLENDING:        return "alpha-blending";
        case SmDispatchFallbackReason::COMPLEX_STENCIL:       return "complex-stencil";
        case SmDispatchFallbackReason::LOGIC_OP:              return "logic-op";
        case SmDispatchFallbackReason::FRAG_DEPTH_WRITE:      return "frag-depth-write";
        case SmDispatchFallbackReason::DEPTH_UNORDERED:       return "depth-unordered";
        case SmDispatchFallbackReason::NON_FILL_OR_GEOM:      return "non-fill-or-geom";
        default:                                              return "other-state";
    }
}

SmDispatchDecision sm_evaluate_draw_dispatch(const SmDrawDispatchInput& in,
                                             SmRasterPathMode mode) {
    SmDispatchDecision d{};

    // 1. Explicit Reference Path mode (for debugging & differential testing)
    if (mode == SmRasterPathMode::REFERENCE) {
        d.use_reference_path   = true;
        d.allow_mega_batch     = false;
        d.allow_hiz_cull       = false;
        d.allow_blend_peel     = true;  // keep ordered back-to-front blend peeling for multi-tri transparent draws
        d.allow_sp_bpeel       = false; // differential-check multi-pass Reference peel vs Optimized single-pass Top-K peel
        d.allow_fused_quad     = false;
        d.allow_small_tri_coop = false;
        d.allow_persistent_ws  = false;
        d.reason               = SmDispatchFallbackReason::FORCED_REFERENCE;
        return d;
    }

    // 2. Fragment Side Effects / Interlock (Correctness-First guard in AUTO mode):
    //    Reordering via Mega-Batching, multi-pass peeling, or Hi-Z skipping can violate
    //    fragment SSBO/image/atomic semantics (lost or duplicated side effects).
    if (mode == SmRasterPathMode::AUTO && in.has_fs && in.fs_sem.has_side_effects()) {
        d.use_reference_path   = true;
        d.allow_mega_batch     = false;
        d.allow_hiz_cull       = false;
        d.allow_blend_peel     = false; // Never re-execute FS side effects across peel passes!
        d.allow_sp_bpeel       = false;
        d.allow_fused_quad     = false;
        d.allow_small_tri_coop = false;
        d.allow_persistent_ws  = false;
        d.reason               = in.fs_sem.has_fragment_interlock
                                 ? SmDispatchFallbackReason::FRAGMENT_INTERLOCK
                                 : SmDispatchFallbackReason::FRAGMENT_SIDE_EFFECTS;
        return d;
    }

    // 3. Classify whether this draw qualifies for the Optimized Mega-Batch path (including
    //    Z-prepass EQUAL and Strict-Order Multi-FS BlendPeel) or falls back to single-draw
    //    ordered execution.
    bool batch_safe = in.batchable_blend ||
                      (in.topo_code <= 2u && !in.use_emit && !in.poly_non_fill &&
                       !in.any_blend && !in.logic_op_enable &&
                       in.stencil_batch_ok && !in.needs_stencil_dfail &&
                       (in.depth_ordered_op || in.equal_prepass_op) && !in.do_xfb && !in.rast_discard &&
                       !in.fs_sem.writes_depth && !in.occ_active && !in.cond_render_active &&
                       (in.is_indirect || in.total_tris < in.max_batch_tris) &&
                       in.dyn_off_fit && !in.has_push_desc);

    d.allow_mega_batch     = batch_safe;
    d.allow_hiz_cull       = true;
    d.allow_blend_peel     = true;
    d.allow_sp_bpeel       = true;
    d.allow_fused_quad     = true;
    d.allow_small_tri_coop = true;
    d.allow_persistent_ws  = true;

    if (!batch_safe) {
        d.use_reference_path = true;
        if (in.any_blend)                  d.reason = SmDispatchFallbackReason::ALPHA_BLENDING;
        else if (in.logic_op_enable)       d.reason = SmDispatchFallbackReason::LOGIC_OP;
        else if (!in.stencil_batch_ok || in.needs_stencil_dfail)
                                           d.reason = SmDispatchFallbackReason::COMPLEX_STENCIL;
        else if (in.fs_sem.writes_depth)   d.reason = SmDispatchFallbackReason::FRAG_DEPTH_WRITE;
        else if (!(in.depth_ordered_op || in.equal_prepass_op))
                                           d.reason = SmDispatchFallbackReason::DEPTH_UNORDERED;
        else if (in.use_emit || in.poly_non_fill || in.topo_code > 2u)
                                           d.reason = SmDispatchFallbackReason::NON_FILL_OR_GEOM;
        else                               d.reason = SmDispatchFallbackReason::OTHER_STATE;
    }

    return d;
}
