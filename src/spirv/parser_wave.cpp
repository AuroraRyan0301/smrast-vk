// Part of libsmrast_spirv (parser_wave: OpCopyLogical, Wave A4 lowering, builtins & XFB reflection)
// smrast_spirv_ir.cpp — Pure SPIR-V Binary IR Passes & Analyzers
// Zero Vulkan, zero SPIRV-Cross, zero shaderc dependencies.

#include "smrast_spirv_ir.h"
#include "smrast_spirv_defs.h"
#include "smrast_config.h"
#include "smrast_dispatch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstring>
#include <string>
#include <unordered_map>
#include <cstdlib>
#include <cstdio>
#include <unordered_set>
#include <functional>
#include <vector>


// =============================================================================
// Wave A4: 1:1 Spec-Compliant SPIR-V Binary Lowering for SM 6.6-6.8 / VK 1.4
//   - SPV_KHR_compute_shader_derivatives -> SPV_NV_compute_shader_derivatives
//   - SPV_KHR_quad_control (QuadAll/QuadAny) -> active-lane SubgroupBallot quad mask
//   - SPV_KHR_maximal_reconvergence -> Hopper native structured-CFG reconvergence
//   - SPV_KHR_float_controls2 -> strict NoContraction + IEEE-754 refinement
//   - SPV_KHR_subgroup_rotate (unclustered & clustered) -> OpGroupNonUniformShuffle
//   - SPV_KHR_expect_assume -> OpCopyObject / drop AssumeTrue hint
//   - SPV_KHR_cooperative_matrix -> SPV_NV_cooperative_matrix (Hopper Tensor Cores!)
// =============================================================================

static bool sm_spv_op_has_type_and_result(uint32_t op) {
    // Opcodes WITHOUT (type_id, result_id) pair at words [1,2]:
    // annotations, debug, header, types, declarations without type, control flow, stores, barriers.
    switch (op) {
        case 0u:   // OpNop
        case 2u:   // OpSourceContinued
        case 3u:   // OpSource
        case 4u:   // OpSourceExtension
        case 5u:   // OpName
        case 6u:   // OpMemberName
        case 7u:   // OpString (res only)
        case 8u:   // OpLine
        case 10u:  // OpExtension
        case 11u:  // OpExtInstImport (res only)
        case 14u:  // OpMemoryModel
        case 15u:  // OpEntryPoint
        case 16u:  // OpExecutionMode
        case 17u:  // OpCapability
        case 19u:  // OpTypeVoid
        case 20u:  // OpTypeBool
        case 21u:  // OpTypeInt
        case 22u:  // OpTypeFloat
        case 23u:  // OpTypeVector
        case 24u:  // OpTypeMatrix
        case 25u:  // OpTypeImage
        case 26u:  // OpTypeSampler
        case 27u:  // OpTypeSampledImage
        case 28u:  // OpTypeArray
        case 29u:  // OpTypeRuntimeArray
        case 30u:  // OpTypeStruct
        case 31u:  // OpTypeOpaque
        case 32u:  // OpTypePointer
        case 33u:  // OpTypeFunction
        case 34u:  // OpTypeEvent
        case 35u:  // OpTypeDeviceEvent
        case 36u:  // OpTypeReserveId
        case 37u:  // OpTypeQueue
        case 38u:  // OpTypePipe
        case 39u:  // OpTypeForwardPointer
        case 56u:  // OpFunctionEnd
        case 62u:  // OpStore
        case 63u:  // OpCopyMemory
        case 64u:  // OpCopyMemorySized
        case 71u:  // OpDecorate
        case 72u:  // OpMemberDecorate
        case 73u:  // OpDecorationGroup
        case 74u:  // OpGroupDecorate
        case 75u:  // OpGroupMemberDecorate
        case 99u:  // OpImageWrite
        case 224u: // OpControlBarrier
        case 225u: // OpMemoryBarrier
        case 228u: // OpAtomicStore
        case 246u: // OpLoopMerge
        case 247u: // OpSelectionMerge
        case 248u: // OpLabel
        case 249u: // OpBranch
        case 250u: // OpBranchConditional
        case 251u: // OpSwitch
        case 252u: // OpKill
        case 253u: // OpReturn
        case 254u: // OpReturnValue
        case 255u: // OpUnreachable
        case 256u: // OpLifetimeStart
        case 257u: // OpLifetimeStop
        case 317u: // OpNoLine
        case 330u: // OpModuleProcessed
        case 331u: // OpExecutionModeId
        case 332u: // OpDecorateId
        case 401u: // OpPtrEqual (has type+res - not here)
            return op == 401u;
        case 4416u: // OpDemoteToHelperInvocation
        case 4418u: // OpTerminateInvocation
        case 5632u: // OpDecorateString
        case 5633u: // OpMemberDecorateString
            return false;
        default:
            return true;
    }
}

bool sm_lower_op_copy_logical_spirv(std::vector<uint32_t>& spv,
                                    bool* out_failed,
                                    std::string* out_err,
                                    uint32_t max_leaves_per_op) {
    if (out_failed) *out_failed = false;
    if (out_err) out_err->clear();
    if (!sm_spirv_validate_stream(spv)) return false;

    bool has_cl = false;
    for (size_t p = 5u; p < spv.size(); p += (spv[p] >> 16u)) {
        if ((spv[p] & 0xFFFFu) == sm_spv::OpCopyLogical) { has_cl = true; break; }
    }
    if (!has_cl) return false;

    auto fail = [&](const std::string& msg) -> bool {
        if (out_failed) *out_failed = true;
        if (out_err) *out_err = msg;
        return false;
    };

    std::unordered_map<uint32_t, std::vector<uint32_t>> struct_members;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> array_info; // elem_ty, len_id
    std::unordered_map<uint32_t, uint32_t> int_width;
    std::unordered_map<uint32_t, uint64_t> const_u64;
    std::unordered_map<uint32_t, uint32_t> val_type;
    std::unordered_set<uint32_t> defined_types;

    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u;
        const uint32_t op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpTypeInt && wc == 4u) {
            int_width[spv[p + 1u]] = spv[p + 2u];
            defined_types.insert(spv[p + 1u]);
        } else if (op == sm_spv::OpTypeStruct && wc >= 2u) {
            std::vector<uint32_t> ms;
            ms.reserve(wc - 2u);
            for (uint32_t k = 2u; k < wc; ++k) ms.push_back(spv[p + k]);
            struct_members[spv[p + 1u]] = std::move(ms);
            defined_types.insert(spv[p + 1u]);
        } else if (op == sm_spv::OpTypeArray && wc == 4u) {
            array_info[spv[p + 1u]] = {spv[p + 2u], spv[p + 3u]};
            defined_types.insert(spv[p + 1u]);
        } else if (op >= 19u && op <= 38u && wc >= 2u) {
            defined_types.insert(spv[p + 1u]);
        } else if (op == sm_spv::OpConstant && wc >= 4u) {
            auto wit = int_width.find(spv[p + 1u]);
            if (wit != int_width.end()) {
                uint64_t v = spv[p + 3u];
                if (wit->second == 64u && wc >= 5u) v |= (uint64_t(spv[p + 4u]) << 32u);
                const_u64[spv[p + 2u]] = v;
            }
            val_type[spv[p + 2u]] = spv[p + 1u];
        } else if (op == sm_spv::OpConstantNull && wc == 3u) {
            if (int_width.count(spv[p + 1u])) const_u64[spv[p + 2u]] = 0ull;
            val_type[spv[p + 2u]] = spv[p + 1u];
        } else if (wc >= 3u && sm_spv_op_has_type_and_result(op)) {
            if (defined_types.count(spv[p + 1u])) {
                val_type[spv[p + 2u]] = spv[p + 1u];
            }
        }
        p += wc;
    }

    uint32_t next_id = spv[3u];
    std::vector<uint32_t> out;
    out.reserve(spv.size() + 128u);
    for (size_t i = 0; i < 5u; ++i) out.push_back(spv[i]);

    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u;
        const uint32_t op = spv[p] & 0xFFFFu;
        if (op != sm_spv::OpCopyLogical) {
            out.insert(out.end(), spv.begin() + (ptrdiff_t)p, spv.begin() + (ptrdiff_t)(p + wc));
            p += wc;
            continue;
        }
        if (wc != 4u) return fail("OpCopyLogical invalid word count");
        const uint32_t dst_ty = spv[p + 1u];
        const uint32_t res_id = spv[p + 2u];
        const uint32_t src_id = spv[p + 3u];
        auto sit = val_type.find(src_id);
        if (sit == val_type.end()) {
            return fail("OpCopyLogical operand %" + std::to_string(src_id) + " has unknown type");
        }
        const uint32_t src_ty = sit->second;
        uint32_t leaves = 0u;
        std::string rec_err;

        std::function<uint32_t(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)> emit_copy =
            [&](uint32_t dty, uint32_t sid, uint32_t sty, uint32_t want_id, uint32_t depth) -> uint32_t {
                if (depth > 64u) { rec_err = "OpCopyLogical nesting exceeds 64"; return 0u; }
                if (dty == sty) {
                    if (want_id != 0u) {
                        out.push_back(sm_spv::make_op(4u, sm_spv::OpCopyObject));
                        out.push_back(dty); out.push_back(want_id); out.push_back(sid);
                        return want_id;
                    }
                    return sid;
                }
                auto dsm = struct_members.find(dty);
                auto ssm = struct_members.find(sty);
                if (dsm != struct_members.end() && ssm != struct_members.end()) {
                    const auto& dm = dsm->second;
                    const auto& sm = ssm->second;
                    if (dm.size() != sm.size()) {
                        rec_err = "OpCopyLogical struct member count mismatch";
                        return 0u;
                    }
                    std::vector<uint32_t> elems;
                    elems.reserve(dm.size());
                    for (uint32_t k = 0u; k < (uint32_t)dm.size(); ++k) {
                        if (++leaves > max_leaves_per_op) {
                            rec_err = "OpCopyLogical expansion exceeds limit (" + std::to_string(max_leaves_per_op) + ")";
                            return 0u;
                        }
                        if (next_id >= 0x3FFFFF00u) { rec_err = "OpCopyLogical ID bound overflow"; return 0u; }
                        const uint32_t ext = next_id++;
                        out.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeExtract));
                        out.push_back(sm[k]); out.push_back(ext); out.push_back(sid); out.push_back(k);
                        const uint32_t cv = emit_copy(dm[k], ext, sm[k], 0u, depth + 1u);
                        if (cv == 0u) return 0u;
                        elems.push_back(cv);
                    }
                    const uint32_t oid = want_id ? want_id : next_id++;
                    out.push_back(sm_spv::make_op((uint32_t)(3u + elems.size()), sm_spv::OpCompositeConstruct));
                    out.push_back(dty); out.push_back(oid);
                    for (uint32_t cv : elems) out.push_back(cv);
                    return oid;
                }
                auto dai = array_info.find(dty);
                auto sai = array_info.find(sty);
                if (dai != array_info.end() && sai != array_info.end()) {
                    auto dl = const_u64.find(dai->second.second);
                    auto sl = const_u64.find(sai->second.second);
                    if (dl == const_u64.end() || sl == const_u64.end() || dl->second != sl->second) {
                        rec_err = "OpCopyLogical array length non-constant or mismatch";
                        return 0u;
                    }
                    const uint64_t n = dl->second;
                    if (n > max_leaves_per_op || leaves + n > max_leaves_per_op) {
                        rec_err = "OpCopyLogical array expansion exceeds limit (" + std::to_string(max_leaves_per_op) + ")";
                        return 0u;
                    }
                    std::vector<uint32_t> elems;
                    elems.reserve((size_t)n);
                    for (uint32_t k = 0u; k < (uint32_t)n; ++k) {
                        ++leaves;
                        if (next_id >= 0x3FFFFF00u) { rec_err = "OpCopyLogical ID bound overflow"; return 0u; }
                        const uint32_t ext = next_id++;
                        out.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeExtract));
                        out.push_back(sai->second.first); out.push_back(ext); out.push_back(sid); out.push_back(k);
                        const uint32_t cv = emit_copy(dai->second.first, ext, sai->second.first, 0u, depth + 1u);
                        if (cv == 0u) return 0u;
                        elems.push_back(cv);
                    }
                    const uint32_t oid = want_id ? want_id : next_id++;
                    out.push_back(sm_spv::make_op((uint32_t)(3u + elems.size()), sm_spv::OpCompositeConstruct));
                    out.push_back(dty); out.push_back(oid);
                    for (uint32_t cv : elems) out.push_back(cv);
                    return oid;
                }
                rec_err = "OpCopyLogical unsupported composite type pair (%" +
                          std::to_string(dty) + " <- %" + std::to_string(sty) + ")";
                return 0u;
            };

        if (emit_copy(dst_ty, src_id, src_ty, res_id, 0u) == 0u) {
            return fail(rec_err.empty() ? "OpCopyLogical lowering failed" : rec_err);
        }
        p += wc;
    }
    out[3u] = next_id;
    spv.swap(out);
    return true;
}

bool sm_lower_wave_a4_spirv(std::vector<uint32_t>& spv, uint32_t lower_mask) {
    if (lower_mask == 0u || spv.size() < 5u || spv[0] != sm_spv::kMagicNumber) return false;

    auto read_spv_str = [](const uint32_t* p, uint32_t nw) -> std::string {
        std::string s;
        for (uint32_t w = 0; w < nw; ++w) {
            uint32_t v = p[w];
            for (int b = 0; b < 4; ++b) {
                char c = (char)((v >> (b * 8)) & 0xFFu);
                if (c == 0) return s;
                s.push_back(c);
            }
        }
        return s;
    };
    auto push_op = [](std::vector<uint32_t>& o, uint32_t op, std::initializer_list<uint32_t> args) {
        o.push_back(sm_spv::make_op((uint32_t)args.size() + 1u, op));
        for (uint32_t a : args) o.push_back(a);
    };
    auto push_str_op = [](std::vector<uint32_t>& o, uint32_t op, const char* str) {
        size_t len = strlen(str) + 1u;
        uint32_t nw = (uint32_t)((len + 3u) / 4u);
        o.push_back(sm_spv::make_op(nw + 1u, op));
        for (uint32_t w = 0; w < nw; ++w) {
            uint32_t word = 0u;
            for (uint32_t b = 0; b < 4u; ++b) {
                size_t idx = (size_t)w * 4u + b;
                if (idx < len) word |= ((uint32_t)(uint8_t)str[idx]) << (b * 8u);
            }
            o.push_back(word);
        }
    };

    // Pass 1: Detect active Wave A4 extensions/capabilities/opcodes & gather existing types/constants/builtins
    bool need_cs_deriv = false, need_quad = false, need_max_reconv = false;
    bool need_fc2 = false, need_rot = false, need_expect = false, need_coop = false;
    bool has_quad_ops = false, has_rot_ops = false;
    bool has_cap_gn = false, has_cap_ballot = false, has_cap_shuffle = false;

    uint32_t bool_ty = 0u, u32_ty = 0u, sint32_ty = 0u, uvec4_ty = 0u, ptr_in_u32_ty = 0u;
    uint32_t true_id = 0u, false_id = 0u;
    std::unordered_map<uint32_t, uint32_t> u32_consts;    // val -> id
    std::unordered_map<uint32_t, uint32_t> all_int_consts; // id -> 32-bit literal val
    std::unordered_set<uint32_t> sint32_ids;
    std::unordered_map<uint32_t, uint32_t> builtin_decs;  // var_id -> BuiltIn enum
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptr_types; // pid -> (sc, pointee)
    std::unordered_set<uint32_t> input_vars;

    struct CoopKey {
        uint32_t comp, scope, rows, cols;
        bool operator==(const CoopKey& o) const {
            return comp == o.comp && scope == o.scope && rows == o.rows && cols == o.cols;
        }
    };
    struct CoopKeyHash {
        size_t operator()(const CoopKey& k) const {
            return ((size_t)k.comp * 2654435761u) ^ ((size_t)k.scope * 40503u) ^ ((size_t)k.rows << 8) ^ (size_t)k.cols;
        }
    };
    std::unordered_map<CoopKey, uint32_t, CoopKeyHash> coop_canon;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> coop_dims; // mat_ty -> (rows_id, cols_id)
    std::unordered_map<uint32_t, uint32_t> type_remap; // dup_id -> canon_id
    std::unordered_set<uint32_t> dropped_ids;

    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return false;
        if (op == sm_spv::OpCapability && wc >= 2u) {
            uint32_t cap = spv[p + 1];
            if (cap == sm_spv::CapGroupNonUniform) has_cap_gn = true;
            else if (cap == sm_spv::CapGroupNonUniformBallot) has_cap_ballot = true;
            else if (cap == sm_spv::CapGroupNonUniformShuffle) has_cap_shuffle = true;
            else if (cap == sm_spv::CapQuadControlKHR && (lower_mask & SM_A4_LOWER_QUAD_CTRL)) need_quad = true;
            else if (cap == sm_spv::CapFloatControls2 && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true;
            else if (cap == sm_spv::CapGroupNonUniformRotateKHR && (lower_mask & SM_A4_LOWER_SUBGRP_ROT)) need_rot = true;
            else if (cap == sm_spv::CapExpectAssumeKHR && (lower_mask & SM_A4_LOWER_EXPECT_ASSUME)) need_expect = true;
            else if (cap == sm_spv::CapCooperativeMatrixKHR && (lower_mask & SM_A4_LOWER_COOP_MAT)) need_coop = true;
        } else if (op == sm_spv::OpExtension && wc >= 2u) {
            std::string ext = read_spv_str(&spv[p + 1], wc - 1u);
            if (ext == "SPV_KHR_compute_shader_derivatives" && (lower_mask & SM_A4_LOWER_CS_DERIV)) need_cs_deriv = true;
            else if (ext == "SPV_KHR_quad_control" && (lower_mask & SM_A4_LOWER_QUAD_CTRL)) need_quad = true;
            else if (ext == "SPV_KHR_maximal_reconvergence" && (lower_mask & SM_A4_LOWER_MAX_RECONV)) need_max_reconv = true;
            else if (ext == "SPV_KHR_float_controls2" && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true;
            else if (ext == "SPV_KHR_subgroup_rotate" && (lower_mask & SM_A4_LOWER_SUBGRP_ROT)) need_rot = true;
            else if (ext == "SPV_KHR_expect_assume" && (lower_mask & SM_A4_LOWER_EXPECT_ASSUME)) need_expect = true;
            else if (ext == "SPV_KHR_cooperative_matrix" && (lower_mask & SM_A4_LOWER_COOP_MAT)) need_coop = true;
        } else if (op == sm_spv::OpExecutionMode && wc >= 3u) {
            uint32_t m = spv[p + 2];
            if (m == sm_spv::ExecutionModeMaximallyReconvergesKHR && (lower_mask & SM_A4_LOWER_MAX_RECONV)) need_max_reconv = true;
            else if (m == sm_spv::ExecutionModeFPFastMathDefault && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true;
            else if ((m == sm_spv::ExecutionModeQuadDerivativesKHR || m == sm_spv::ExecutionModeRequireFullQuadsKHR) &&
                     (lower_mask & SM_A4_LOWER_QUAD_CTRL)) need_quad = true;
        } else if (op == sm_spv::OpDecorate && wc >= 3u) {
            if (spv[p + 2] == sm_spv::DecorationBuiltIn && wc >= 4u) builtin_decs[spv[p + 1]] = spv[p + 3];
            if (spv[p + 2] == sm_spv::DecorationFPFastMathMode && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true;
        } else if (op == sm_spv::OpTypeBool && wc == 2u) {
            if (bool_ty == 0u) bool_ty = spv[p + 1];
        } else if (op == sm_spv::OpTypeInt && wc == 4u) {
            if (spv[p + 2] == 32u && spv[p + 3] == 0u && u32_ty == 0u) u32_ty = spv[p + 1];
            else if (spv[p + 2] == 32u && spv[p + 3] == 1u && sint32_ty == 0u) sint32_ty = spv[p + 1];
        } else if (op == sm_spv::OpTypeVector && wc == 4u) {
            if (u32_ty && spv[p + 2] == u32_ty && spv[p + 3] == 4u && uvec4_ty == 0u) uvec4_ty = spv[p + 1];
        } else if (op == sm_spv::OpTypePointer && wc == 4u) {
            ptr_types[spv[p + 1]] = {spv[p + 2], spv[p + 3]};
            if (u32_ty && spv[p + 2] == sm_spv::StorageClassInput && spv[p + 3] == u32_ty && ptr_in_u32_ty == 0u)
                ptr_in_u32_ty = spv[p + 1];
        } else if (op == sm_spv::OpConstantTrue && wc == 3u) {
            if (bool_ty && spv[p + 1] == bool_ty && true_id == 0u) true_id = spv[p + 2];
        } else if (op == sm_spv::OpConstantFalse && wc == 3u) {
            if (bool_ty && spv[p + 1] == bool_ty && false_id == 0u) false_id = spv[p + 2];
        } else if (op == sm_spv::OpConstant && wc == 4u) {
            all_int_consts[spv[p + 2]] = spv[p + 3];
            if (u32_ty && spv[p + 1] == u32_ty && !u32_consts.count(spv[p + 3])) u32_consts[spv[p + 3]] = spv[p + 2];
            if (sint32_ty && spv[p + 1] == sint32_ty) sint32_ids.insert(spv[p + 2]);
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            if (spv[p + 3] == sm_spv::StorageClassInput) input_vars.insert(spv[p + 2]);
        } else if (op == sm_spv::OpTypeCooperativeMatrixKHR && wc >= 7u && (lower_mask & SM_A4_LOWER_COOP_MAT)) {
            need_coop = true;
            uint32_t mid = spv[p + 1];
            CoopKey ck{spv[p + 2], spv[p + 3], spv[p + 4], spv[p + 5]};
            coop_dims[mid] = {spv[p + 4], spv[p + 5]};
            auto it = coop_canon.find(ck);
            if (it == coop_canon.end()) {
                coop_canon[ck] = mid;
            } else {
                type_remap[mid] = it->second;
                dropped_ids.insert(mid);
            }
        } else if ((op == sm_spv::OpCooperativeMatrixLoadKHR || op == sm_spv::OpCooperativeMatrixStoreKHR ||
                    op == sm_spv::OpCooperativeMatrixMulAddKHR || op == sm_spv::OpCooperativeMatrixLengthKHR) &&
                   (lower_mask & SM_A4_LOWER_COOP_MAT)) {
            need_coop = true;
        } else if ((op == sm_spv::OpGroupNonUniformQuadAllKHR || op == sm_spv::OpGroupNonUniformQuadAnyKHR) &&
                   (lower_mask & SM_A4_LOWER_QUAD_CTRL)) {
            need_quad = true;
            has_quad_ops = true;
        } else if (op == sm_spv::OpGroupNonUniformRotateKHR && (lower_mask & SM_A4_LOWER_SUBGRP_ROT)) {
            need_rot = true;
            has_rot_ops = true;
        } else if ((op == sm_spv::OpAssumeTrueKHR || op == sm_spv::OpExpectKHR) && (lower_mask & SM_A4_LOWER_EXPECT_ASSUME)) {
            need_expect = true;
        }
        // Track sint32 SSA results (for OpGroupNonUniformRotateKHR delta/cluster bitcast safety)
        if (sint32_ty && wc >= 3u && spv[p + 1] == sint32_ty &&
            op > sm_spv::OpTypeForwardPointer && !(op >= sm_spv::OpDecorate && op <= sm_spv::OpGroupMemberDecorate) &&
            op != sm_spv::OpStore && op != sm_spv::OpCooperativeMatrixStoreKHR &&
            op != sm_spv::OpCooperativeMatrixStoreNV && op != sm_spv::OpAssumeTrueKHR &&
            !sm_spv::is_block_or_terminator_op(op)) {
            sint32_ids.insert(spv[p + 2]);
        }
        p += wc;
    }

    if (!need_cs_deriv && !need_quad && !need_max_reconv && !need_fc2 && !need_rot && !need_expect && !need_coop)
        return false;

    // Resolve duplicate OpTypePointer pointing to deduplicated OpTypeCooperativeMatrixKHR
    if (need_coop && !type_remap.empty()) {
        std::unordered_map<uint64_t, uint32_t> ptr_canon;
        for (size_t p = 5; p < spv.size(); ) {
            uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
            if (op == sm_spv::OpTypePointer && wc == 4u) {
                uint32_t pid = spv[p + 1], sc = spv[p + 2], pt = spv[p + 3];
                auto rit = type_remap.find(pt);
                uint32_t rpt = (rit != type_remap.end()) ? rit->second : pt;
                uint64_t pk = ((uint64_t)sc << 32) | (uint64_t)rpt;
                auto cit = ptr_canon.find(pk);
                if (cit == ptr_canon.end()) {
                    ptr_canon[pk] = pid;
                } else if (rit != type_remap.end()) {
                    type_remap[pid] = cit->second;
                    dropped_ids.insert(pid);
                }
            }
            p += wc;
        }
    }

    auto remap_ty = [&](uint32_t id) -> uint32_t {
        auto it = type_remap.find(id);
        return (it != type_remap.end()) ? it->second : id;
    };

    // Locate existing BuiltIn Input variables for SubgroupLocalInvocationId and SubgroupSize
    uint32_t var_sli = 0u, var_sgsz = 0u;
    for (uint32_t vid : input_vars) {
        auto it = builtin_decs.find(vid);
        if (it != builtin_decs.end()) {
            if (it->second == sm_spv::BuiltInSubgroupLocalInvocationId) var_sli = vid;
            else if (it->second == sm_spv::BuiltInSubgroupSize) var_sgsz = vid;
        }
    }

    uint32_t next_id = spv[3];
    bool make_bool = false, make_u32 = false, make_uvec4 = false, make_ptr_in_u32 = false;
    bool make_true = false, make_false = false;
    bool make_var_sli = false, make_var_sgsz = false;
    std::vector<std::pair<uint32_t, uint32_t>> new_u32_consts; // (id, val)
    auto ensure_u32_const = [&](uint32_t val) -> uint32_t {
        auto it = u32_consts.find(val);
        if (it != u32_consts.end()) return it->second;
        uint32_t id = next_id++;
        u32_consts[val] = id;
        new_u32_consts.push_back({id, val});
        return id;
    };

    if (has_quad_ops || need_coop) {
        if (bool_ty == 0u) { bool_ty = next_id++; make_bool = true; }
        if (true_id == 0u) { true_id = next_id++; make_true = true; }
    }
    if (need_coop) {
        if (false_id == 0u) { false_id = next_id++; make_false = true; }
    }
    uint32_t c_u0 = 0u, c_u1 = 0u, c_u3 = 0u, c_u5 = 0u, c_u15 = 0u, c_u28 = 0u;
    if (has_quad_ops || has_rot_ops) {
        if (u32_ty == 0u)        { u32_ty = next_id++; make_u32 = true; }
        if (ptr_in_u32_ty == 0u) { ptr_in_u32_ty = next_id++; make_ptr_in_u32 = true; }
        if (var_sli == 0u)       { var_sli = next_id++; make_var_sli = true; }
    }
    if (has_quad_ops) {
        if (uvec4_ty == 0u) { uvec4_ty = next_id++; make_uvec4 = true; }
        c_u0  = ensure_u32_const(0u);
        c_u3  = ensure_u32_const(sm_spv::ScopeSubgroup);
        c_u5  = ensure_u32_const(5u);
        c_u15 = ensure_u32_const(15u);
        c_u28 = ensure_u32_const(28u);
    }
    if (has_rot_ops) {
        if (var_sgsz == 0u) { var_sgsz = next_id++; make_var_sgsz = true; }
        c_u1 = ensure_u32_const(1u);
    }

    bool add_cap_gn      = (has_quad_ops || has_rot_ops) && !has_cap_gn;
    bool add_cap_ballot  = has_quad_ops && !has_cap_ballot;
    bool add_cap_shuffle = has_rot_ops  && !has_cap_shuffle;

    // Pass 2: Rebuild valid SPIR-V stream preserving strict §2.4 section ordering
    std::vector<uint32_t> out;
    out.reserve(spv.size() + 128u);
    for (size_t h = 0; h < 5; ++h) out.push_back(spv[h]);

    bool caps_flushed = false, decs_flushed = false, decls_flushed = false;
    auto flush_caps = [&]() {
        if (caps_flushed) return;
        caps_flushed = true;
        if (add_cap_gn)      push_op(out, sm_spv::OpCapability, {sm_spv::CapGroupNonUniform});
        if (add_cap_ballot)  push_op(out, sm_spv::OpCapability, {sm_spv::CapGroupNonUniformBallot});
        if (add_cap_shuffle) push_op(out, sm_spv::OpCapability, {sm_spv::CapGroupNonUniformShuffle});
    };
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        if (make_var_sli)  push_op(out, sm_spv::OpDecorate, {var_sli,  sm_spv::DecorationBuiltIn, sm_spv::BuiltInSubgroupLocalInvocationId});
        if (make_var_sgsz) push_op(out, sm_spv::OpDecorate, {var_sgsz, sm_spv::DecorationBuiltIn, sm_spv::BuiltInSubgroupSize});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (make_bool)       push_op(out, sm_spv::OpTypeBool,      {bool_ty});
        if (make_u32)        push_op(out, sm_spv::OpTypeInt,       {u32_ty, 32u, 0u});
        if (make_uvec4)      push_op(out, sm_spv::OpTypeVector,    {uvec4_ty, u32_ty, 4u});
        if (make_ptr_in_u32) push_op(out, sm_spv::OpTypePointer,   {ptr_in_u32_ty, sm_spv::StorageClassInput, u32_ty});
        if (make_true)       push_op(out, sm_spv::OpConstantTrue,  {bool_ty, true_id});
        if (make_false)      push_op(out, sm_spv::OpConstantFalse, {bool_ty, false_id});
        for (const auto& kv : new_u32_consts) push_op(out, sm_spv::OpConstant, {u32_ty, kv.first, kv.second});
        if (make_var_sli)    push_op(out, sm_spv::OpVariable,      {ptr_in_u32_ty, var_sli,  sm_spv::StorageClassInput});
        if (make_var_sgsz)   push_op(out, sm_spv::OpVariable,      {ptr_in_u32_ty, var_sgsz, sm_spv::StorageClassInput});
    };

    bool in_func = false;
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) break;

        if (!caps_flushed && op != sm_spv::OpCapability) flush_caps();
        if (!decs_flushed && ((op >= sm_spv::OpTypeVoid && op <= sm_spv::OpVariable) ||
                              op == sm_spv::OpTypeCooperativeMatrixKHR || op == sm_spv::OpTypeCooperativeMatrixNV)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();
        if (op == sm_spv::OpFunction) in_func = true;

        // 1. Capabilities
        if (op == sm_spv::OpCapability && wc >= 2u) {
            uint32_t cap = spv[p + 1];
            if ((cap == sm_spv::CapQuadControlKHR && need_quad) ||
                (cap == sm_spv::CapFloatControls2 && need_fc2) ||
                (cap == sm_spv::CapGroupNonUniformRotateKHR && need_rot) ||
                (cap == sm_spv::CapExpectAssumeKHR && need_expect)) {
                p += wc; continue;
            }
            if (cap == sm_spv::CapCooperativeMatrixKHR && need_coop) {
                push_op(out, sm_spv::OpCapability, {sm_spv::CapCooperativeMatrixNV});
                p += wc; continue;
            }
        }
        // 2. Extensions
        if (op == sm_spv::OpExtension && wc >= 2u) {
            std::string ext = read_spv_str(&spv[p + 1], wc - 1u);
            if (ext == "SPV_KHR_compute_shader_derivatives" && need_cs_deriv) {
                push_str_op(out, sm_spv::OpExtension, "SPV_NV_compute_shader_derivatives");
                p += wc; continue;
            }
            if (ext == "SPV_KHR_cooperative_matrix" && need_coop) {
                push_str_op(out, sm_spv::OpExtension, "SPV_NV_cooperative_matrix");
                p += wc; continue;
            }
            if ((ext == "SPV_KHR_quad_control" && need_quad) ||
                (ext == "SPV_KHR_maximal_reconvergence" && need_max_reconv) ||
                (ext == "SPV_KHR_float_controls2" && need_fc2) ||
                (ext == "SPV_KHR_subgroup_rotate" && need_rot) ||
                (ext == "SPV_KHR_expect_assume" && need_expect)) {
                p += wc; continue;
            }
        }
        // 3. EntryPoints: append newly created BuiltIn Input variables for SPIR-V 1.4+ compliance
        if (op == sm_spv::OpEntryPoint && wc >= 4u && (make_var_sli || make_var_sgsz)) {
            uint32_t k = 3u;
            while (k < wc) {
                uint32_t w = spv[p + k++];
                if ((w & 0xFFu) == 0u || ((w >> 8) & 0xFFu) == 0u ||
                    ((w >> 16) & 0xFFu) == 0u || ((w >> 24) & 0xFFu) == 0u) break;
            }
            bool has_sli = false, has_sgsz = false;
            for (uint32_t j = k; j < wc; ++j) {
                if (spv[p + j] == var_sli) has_sli = true;
                if (spv[p + j] == var_sgsz) has_sgsz = true;
            }
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            if (make_var_sli && !has_sli) ep.push_back(var_sli);
            if (make_var_sgsz && !has_sgsz) ep.push_back(var_sgsz);
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        // 4. ExecutionModes
        if (op == sm_spv::OpExecutionMode && wc >= 3u) {
            uint32_t m = spv[p + 2];
            if ((m == sm_spv::ExecutionModeMaximallyReconvergesKHR && need_max_reconv) ||
                (m == sm_spv::ExecutionModeFPFastMathDefault && need_fc2) ||
                ((m == sm_spv::ExecutionModeQuadDerivativesKHR || m == sm_spv::ExecutionModeRequireFullQuadsKHR) && need_quad)) {
                p += wc; continue;
            }
        }
        // 5. Debug / Annotations on dropped deduplicated CoopMat types or FloatControls2
        if ((op == sm_spv::OpName || op == sm_spv::OpMemberName || op == sm_spv::OpDecorate ||
             op == sm_spv::OpMemberDecorate || op == sm_spv::OpDecorateId || op == sm_spv::OpDecorateString) &&
            wc >= 2u && dropped_ids.count(spv[p + 1])) {
            p += wc; continue;
        }
        if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationFPFastMathMode && need_fc2) {
            if (spv[p + 3] == 0u) {
                push_op(out, sm_spv::OpDecorate, {spv[p + 1], sm_spv::DecorationNoContraction});
            }
            p += wc; continue;
        }
        // 6. Cooperative Matrix KHR -> NV Type / Instruction lowering
        if (op == sm_spv::OpTypeCooperativeMatrixKHR && wc >= 7u && need_coop) {
            if (!dropped_ids.count(spv[p + 1])) {
                push_op(out, sm_spv::OpTypeCooperativeMatrixNV, {spv[p + 1], spv[p + 2], spv[p + 3], spv[p + 4], spv[p + 5]});
            }
            p += wc; continue;
        }
        if (op == sm_spv::OpTypePointer && wc == 4u && need_coop) {
            if (!dropped_ids.count(spv[p + 1])) {
                push_op(out, sm_spv::OpTypePointer, {spv[p + 1], spv[p + 2], remap_ty(spv[p + 3])});
            }
            p += wc; continue;
        }
        if (op == sm_spv::OpCooperativeMatrixLoadKHR && wc >= 5u && need_coop) {
            uint32_t rt = remap_ty(spv[p + 1]), rid = spv[p + 2], ptr = spv[p + 3], lay_id = spv[p + 4];
            uint32_t lay_val = all_int_consts.count(lay_id) ? all_int_consts[lay_id] : 0u;
            uint32_t col_maj = (lay_val != 0u) ? true_id : false_id;
            uint32_t stride = (wc >= 6u) ? spv[p + 5] : (coop_dims.count(spv[p + 1]) ?
                              (lay_val ? coop_dims[spv[p + 1]].first : coop_dims[spv[p + 1]].second) : spv[p + 4]);
            std::vector<uint32_t> ins = {0u, rt, rid, ptr, stride, col_maj};
            for (uint32_t k = 6u; k < wc; ++k) ins.push_back(spv[p + k]);
            ins[0] = sm_spv::make_op((uint32_t)ins.size(), sm_spv::OpCooperativeMatrixLoadNV);
            out.insert(out.end(), ins.begin(), ins.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpCooperativeMatrixStoreKHR && wc >= 4u && need_coop) {
            uint32_t ptr = spv[p + 1], obj = spv[p + 2], lay_id = spv[p + 3];
            uint32_t lay_val = all_int_consts.count(lay_id) ? all_int_consts[lay_id] : 0u;
            uint32_t col_maj = (lay_val != 0u) ? true_id : false_id;
            uint32_t stride = (wc >= 5u) ? spv[p + 4] : lay_id;
            std::vector<uint32_t> ins = {0u, ptr, obj, stride, col_maj};
            for (uint32_t k = 5u; k < wc; ++k) ins.push_back(spv[p + k]);
            ins[0] = sm_spv::make_op((uint32_t)ins.size(), sm_spv::OpCooperativeMatrixStoreNV);
            out.insert(out.end(), ins.begin(), ins.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpCooperativeMatrixMulAddKHR && wc >= 6u && need_coop) {
            push_op(out, sm_spv::OpCooperativeMatrixMulAddNV, {remap_ty(spv[p + 1]), spv[p + 2], spv[p + 3], spv[p + 4], spv[p + 5]});
            p += wc; continue;
        }
        if (op == sm_spv::OpCooperativeMatrixLengthKHR && wc == 4u && need_coop) {
            push_op(out, sm_spv::OpCooperativeMatrixLengthNV, {spv[p + 1], spv[p + 2], remap_ty(spv[p + 3])});
            p += wc; continue;
        }
        // 7. Expect / Assume lowering
        if (op == sm_spv::OpAssumeTrueKHR && need_expect) {
            p += wc; continue;
        }
        if (op == sm_spv::OpExpectKHR && wc == 5u && need_expect) {
            push_op(out, sm_spv::OpCopyObject, {remap_ty(spv[p + 1]), spv[p + 2], spv[p + 3]});
            p += wc; continue;
        }
        // 8. Quad Control (QuadAll / QuadAny) -> active-lane SubgroupBallot quad mask
        if ((op == sm_spv::OpGroupNonUniformQuadAllKHR || op == sm_spv::OpGroupNonUniformQuadAnyKHR) && wc == 4u && need_quad) {
            uint32_t rt = spv[p + 1], rid = spv[p + 2], pred = spv[p + 3];
            uint32_t id_lane = next_id++, id_widx = next_id++, id_base = next_id++, id_qmask = next_id++;
            uint32_t id_pb = next_id++, id_pw = next_id++, id_pq = next_id++;
            push_op(out, sm_spv::OpLoad,                  {u32_ty, id_lane, var_sli});
            push_op(out, sm_spv::OpShiftRightLogical,     {u32_ty, id_widx, id_lane, c_u5});
            push_op(out, sm_spv::OpBitwiseAnd,            {u32_ty, id_base, id_lane, c_u28});
            push_op(out, sm_spv::OpShiftLeftLogical,      {u32_ty, id_qmask, c_u15, id_base});
            push_op(out, sm_spv::OpGroupNonUniformBallot, {uvec4_ty, id_pb, c_u3, pred});
            push_op(out, sm_spv::OpVectorExtractDynamic,  {u32_ty, id_pw, id_pb, id_widx});
            push_op(out, sm_spv::OpBitwiseAnd,            {u32_ty, id_pq, id_pw, id_qmask});
            if (op == sm_spv::OpGroupNonUniformQuadAnyKHR) {
                push_op(out, sm_spv::OpINotEqual, {rt, rid, id_pq, c_u0});
            } else {
                uint32_t id_ab = next_id++, id_aw = next_id++, id_aq = next_id++;
                push_op(out, sm_spv::OpGroupNonUniformBallot, {uvec4_ty, id_ab, c_u3, true_id});
                push_op(out, sm_spv::OpVectorExtractDynamic,  {u32_ty, id_aw, id_ab, id_widx});
                push_op(out, sm_spv::OpBitwiseAnd,            {u32_ty, id_aq, id_aw, id_qmask});
                push_op(out, sm_spv::OpIEqual,                {rt, rid, id_pq, id_aq});
            }
            p += wc; continue;
        }
        // 9. Subgroup Rotate (unclustered & clustered) -> OpGroupNonUniformShuffle
        if (op == sm_spv::OpGroupNonUniformRotateKHR && wc >= 6u && need_rot) {
            uint32_t rt = remap_ty(spv[p + 1]), rid = spv[p + 2], scope = spv[p + 3];
            uint32_t val = spv[p + 4], delta = spv[p + 5];
            uint32_t delta_u = delta;
            if (sint32_ids.count(delta)) {
                delta_u = next_id++;
                push_op(out, sm_spv::OpBitcast, {u32_ty, delta_u, delta});
            }
            uint32_t id_lane = next_id++, id_sum = next_id++, id_src = next_id++;
            push_op(out, sm_spv::OpLoad, {u32_ty, id_lane, var_sli});
            push_op(out, sm_spv::OpIAdd, {u32_ty, id_sum, id_lane, delta_u});
            if (wc >= 7u) {
                uint32_t cl = spv[p + 6];
                uint32_t cl_u = cl;
                if (sint32_ids.count(cl)) {
                    cl_u = next_id++;
                    push_op(out, sm_spv::OpBitcast, {u32_ty, cl_u, cl});
                }
                uint32_t id_mask = next_id++, id_nmask = next_id++, id_base = next_id++, id_off = next_id++;
                push_op(out, sm_spv::OpISub,       {u32_ty, id_mask, cl_u, c_u1});
                push_op(out, sm_spv::OpNot,        {u32_ty, id_nmask, id_mask});
                push_op(out, sm_spv::OpBitwiseAnd, {u32_ty, id_base, id_lane, id_nmask});
                push_op(out, sm_spv::OpBitwiseAnd, {u32_ty, id_off, id_sum, id_mask});
                push_op(out, sm_spv::OpBitwiseOr,  {u32_ty, id_src, id_base, id_off});
            } else {
                uint32_t id_sz = next_id++, id_mask = next_id++;
                push_op(out, sm_spv::OpLoad,       {u32_ty, id_sz, var_sgsz});
                push_op(out, sm_spv::OpISub,       {u32_ty, id_mask, id_sz, c_u1});
                push_op(out, sm_spv::OpBitwiseAnd, {u32_ty, id_src, id_sum, id_mask});
            }
            push_op(out, sm_spv::OpGroupNonUniformShuffle, {rt, rid, scope, val, id_src});
            p += wc; continue;
        }

        // Default: copy instruction, remapping any deduplicated CoopMat / Pointer type IDs
        size_t base = out.size();
        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        if (!type_remap.empty()) {
            if ((op == sm_spv::OpTypeArray || op == sm_spv::OpTypeRuntimeArray) && wc >= 3u) {
                out[base + 2] = remap_ty(out[base + 2]);
            } else if ((op == sm_spv::OpTypeStruct || op == sm_spv::OpTypeFunction) && wc >= 3u) {
                for (uint32_t k = 2u; k < wc; ++k) out[base + k] = remap_ty(out[base + k]);
            } else if (op == sm_spv::OpFunction && wc >= 5u) {
                out[base + 1] = remap_ty(out[base + 1]);
                out[base + 4] = remap_ty(out[base + 4]);
            } else if (in_func && wc >= 3u && op != sm_spv::OpLine && op != sm_spv::OpStore &&
                       op != sm_spv::OpCooperativeMatrixStoreKHR && op != sm_spv::OpCooperativeMatrixStoreNV &&
                       !sm_spv::is_block_or_terminator_op(op)) {
                out[base + 1] = remap_ty(out[base + 1]);
            } else if (!in_func && (op == sm_spv::OpVariable || op == sm_spv::OpConstantComposite ||
                                    op == sm_spv::OpConstantNull || op == sm_spv::OpUndef) && wc >= 3u) {
                out[base + 1] = remap_ty(out[base + 1]);
            }
        }
        p += wc;
    }
    if (!caps_flushed)  flush_caps();
    if (!decs_flushed)  flush_decs();
    if (!decls_flushed) flush_decls();
    out[3] = next_id;
    spv.swap(out);
    return true;
}

bool sm_spirv_vs_fused_quad_safe(const std::vector<uint32_t>& spv) {
    if (spv.size() < 5u || spv.size() > 6144u || spv[0] != SM_SPIRV_MAGIC) return false;
    // Full interprocedural side-effect analysis (SSBO/BDA/image writes, atomics): NEVER duplicate side effects per tile!
    if (sm_analyze_fragment_spirv(spv).has_side_effects()) return false;
    uint32_t img_fetch_ops = 0u;
    size_t p = 5u;
    while (p < spv.size()) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) return false;
        // Allow small numbers of unfiltered read-only texel/buffer fetches (OpImageFetch) and metadata queries
        // (e.g. VKD3D SRV Buffer<T> constant/instance fetches in 3-6 vert quad VS), while rejecting filtered
        // texture sampling (OpImageSample*), storage image reads/writes, and sparse ops.
        if (op == sm_spv::OpImageFetch) {
            if (++img_fetch_ops > 8u) return false;
        } else if (op == sm_spv::OpImageQuerySizeLod || op == sm_spv::OpImageQuerySize ||
                   op == sm_spv::OpImageQuerySamples || op == 106u /* OpImageQueryLevels */ ||
                   op == sm_spv::OpImage) {
            // Cheap metadata/handle extraction only
        } else if ((op >= sm_spv::OpImageSampleImplicitLod && op <= sm_spv::OpImageWrite) ||
                   (op >= sm_spv::OpImageSparseSampleImplicitLod && op <= sm_spv::OpImageSparseRead)) {
            return false;
        }
        p += wc;
    }
    return true;
}

void sm_parse_spv_local_size_raw(const std::vector<uint32_t>& in_spv,
                                 const SmSpirvSpecMapEntry* entries,
                                 uint32_t entry_count,
                                 const void* spec_data,
                                 size_t spec_data_size,
                                 uint32_t& local_x,
                                 uint32_t& local_y,
                                 uint32_t& local_z) {
    if (in_spv.size() < 5u || in_spv[0] != SM_SPIRV_MAGIC) return;
    std::unordered_map<uint32_t, uint32_t> const_u32;
    std::unordered_map<uint32_t, uint32_t> id_to_spec_id;
    uint32_t ls_id_x = 0u, ls_id_y = 0u, ls_id_z = 0u;
    for (size_t p = 5u; p < in_spv.size(); ) {
        uint32_t wc = in_spv[p] >> 16, op = in_spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > in_spv.size()) break;
        if (op == sm_spv::OpExecutionMode && wc >= 6u && in_spv[p + 2] == sm_spv::ExecutionModeLocalSize) {
            local_x = std::max(1u, in_spv[p + 3]);
            local_y = std::max(1u, in_spv[p + 4]);
            local_z = std::max(1u, in_spv[p + 5]);
        } else if (op == sm_spv::OpExecutionModeId && wc >= 6u && in_spv[p + 2] == sm_spv::ExecutionModeLocalSizeId) {
            ls_id_x = in_spv[p + 3];
            ls_id_y = in_spv[p + 4];
            ls_id_z = in_spv[p + 5];
        } else if (op == sm_spv::OpDecorate && wc >= 4u && in_spv[p + 2] == sm_spv::DecorationSpecId) {
            id_to_spec_id[in_spv[p + 1]] = in_spv[p + 3];
        } else if ((op == sm_spv::OpConstant || op == sm_spv::OpSpecConstant) && wc >= 4u) {
            uint32_t cid = in_spv[p + 2];
            uint32_t val = in_spv[p + 3];
            if (op == sm_spv::OpSpecConstant && entries && spec_data && entry_count > 0u) {
                auto sit = id_to_spec_id.find(cid);
                if (sit != id_to_spec_id.end()) {
                    for (uint32_t e = 0u; e < entry_count; ++e) {
                        const auto& me = entries[e];
                        if (me.constant_id == sit->second && me.size == 4u &&
                            (size_t)me.offset + 4u <= spec_data_size) {
                            std::memcpy(&val, (const uint8_t*)spec_data + me.offset, 4u);
                            break;
                        }
                    }
                }
            }
            const_u32[cid] = val;
        }
        p += wc;
    }
    if (ls_id_x || ls_id_y || ls_id_z) {
        auto ix = const_u32.find(ls_id_x); if (ix != const_u32.end()) local_x = std::max(1u, ix->second);
        auto iy = const_u32.find(ls_id_y); if (iy != const_u32.end()) local_y = std::max(1u, iy->second);
        auto iz = const_u32.find(ls_id_z); if (iz != const_u32.end()) local_z = std::max(1u, iz->second);
    }
}

uint32_t sm_spirv_nop_color_output_stores(std::vector<uint32_t>& spv,
                                          bool all_color_outputs,
                                          uint32_t active_write_mask_bits,
                                          uint32_t max_mrt,
                                          bool require_kill_op) {
    if (!sm_spirv_validate_stream(spv)) return 0u;

    std::unordered_set<uint32_t> builtin_vars;
    std::unordered_set<uint32_t> scalar_or_vec_types;
    std::unordered_map<uint32_t, uint32_t> ptr_pointee;
    std::unordered_map<uint32_t, uint32_t> var_loc;
    std::unordered_map<uint32_t, uint32_t> out_var_type;
    bool has_kill_op = false;

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == sm_spv::OpTypeInt || op == sm_spv::OpTypeFloat || op == sm_spv::OpTypeVector) {
            if (wc >= 2u) scalar_or_vec_types.insert(spv[p + 1]);
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            ptr_pointee[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationBuiltIn) {
            builtin_vars.insert(spv[p + 1]);
        } else if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationLocation) {
            var_loc[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpVariable && wc >= 4u && spv[p + 3] == sm_spv::StorageClassOutput) {
            out_var_type[spv[p + 2]] = spv[p + 1];
        } else if (op == sm_spv::OpKill || op == sm_spv::OpDemoteToHelperInvocation || op == sm_spv::OpTerminateInvocation) {
            has_kill_op = true;
        }
        p += wc;
    }

    if (require_kill_op && !has_kill_op) return 0u;

    std::unordered_map<uint32_t, uint32_t> ptr_root;
    for (const auto& kv : out_var_type) {
        uint32_t vid = kv.first;
        if (builtin_vars.count(vid)) continue;
        if (!all_color_outputs) {
            auto lit = var_loc.find(vid);
            if (lit == var_loc.end() || lit->second >= max_mrt) continue;
            if ((active_write_mask_bits & (1u << lit->second)) != 0u) continue;
            auto pit = ptr_pointee.find(kv.second);
            // Fail-closed on array/struct outputs for partial dead-MRT slicing
            if (pit == ptr_pointee.end() || !scalar_or_vec_types.count(pit->second)) continue;
        }
        ptr_root[vid] = vid;
    }
    if (ptr_root.empty()) return 0u;

    // Fixed-point pointer alias propagation (AccessChain / CopyObject)
    bool changed = true;
    for (int iter = 0; iter < 8 && changed; ++iter) {
        changed = false;
        for (size_t p = 5u; p < spv.size(); ) {
            uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
            if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain ||
                 op == sm_spv::OpPtrAccessChain || op == sm_spv::OpInBoundsPtrAccessChain ||
                 op == sm_spv::OpCopyObject) && wc >= 4u) {
                uint32_t res = spv[p + 2];
                uint32_t base = spv[p + 3];
                auto it = ptr_root.find(base);
                if (it != ptr_root.end() && ptr_root.find(res) == ptr_root.end()) {
                    ptr_root[res] = it->second;
                    changed = true;
                }
            }
            p += wc;
        }
    }

    // Fail-closed safety check: never strip an Output var that is loaded or passed to call/copy/phi/select
    std::unordered_set<uint32_t> unsafe_out;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == sm_spv::OpLoad && wc >= 4u) {
            auto it = ptr_root.find(spv[p + 3]);
            if (it != ptr_root.end()) unsafe_out.insert(it->second);
        } else if (op == sm_spv::OpFunctionCall && wc >= 5u) {
            for (uint32_t k = 4u; k < wc; ++k) {
                auto it = ptr_root.find(spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        } else if ((op == sm_spv::OpCopyMemory || op == sm_spv::OpCopyMemorySized) && wc >= 3u) {
            for (uint32_t k = 1u; k <= 2u; ++k) {
                auto it = ptr_root.find(spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        } else if ((op == sm_spv::OpPhi || op == sm_spv::OpSelect) && wc >= 4u) {
            for (uint32_t k = 3u; k < wc; ++k) {
                auto it = ptr_root.find(spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        }
        p += wc;
    }

    uint32_t n_noped = 0u;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == sm_spv::OpStore && wc >= 3u) {
            auto it = ptr_root.find(spv[p + 1]);
            if (it != ptr_root.end() && unsafe_out.find(it->second) == unsafe_out.end()) {
                for (uint32_t k = 0u; k < wc; ++k) spv[p + k] = sm_spv::make_op(1u, sm_spv::OpNop);
                n_noped++;
            }
        }
        p += wc;
    }
    return n_noped;
}

SmSpirvBuiltins sm_spirv_reflect_builtins(const std::vector<uint32_t>& spv) {
    SmSpirvBuiltins out{};
    if (!sm_spirv_validate_stream(spv)) return out;
    out.valid = true;

    std::unordered_map<uint32_t, uint32_t> const_u32;
    std::unordered_map<uint32_t, uint32_t> arr_elem_type;
    std::unordered_map<uint32_t, uint32_t> arr_len_id;
    std::unordered_map<uint32_t, std::vector<uint32_t>> struct_members;
    std::unordered_map<uint32_t, uint32_t> ptr_pointee;
    std::unordered_map<uint32_t, uint32_t> var_builtin;
    std::unordered_map<uint64_t, uint32_t> member_builtin; // ((uint64_t)struct_ty << 32) | member -> BuiltIn
    std::unordered_map<uint32_t, std::vector<uint32_t>> struct_builtin_members; // struct_ty -> list of member indices

    struct VarStructRef {
        uint32_t struct_ty = 0u;
        uint32_t array_depth = 0u;
        uint32_t storage_class = 0u;
    };
    std::unordered_map<uint32_t, uint32_t> var_ptr_type;
    std::unordered_map<uint32_t, uint32_t> var_storage_class;
    std::unordered_map<uint32_t, VarStructRef> ptr_struct_ref; // var_id or intermediate AccessChain -> struct ref

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == sm_spv::OpExecutionMode && wc >= 3u) {
            const uint32_t em = spv[p + 2];
            if (em == sm_spv::ExecutionModeEarlyFragmentTests) out.uses_early_fragment_tests = true;
            else if (em == sm_spv::ExecutionModeDepthGreater)  out.uses_depth_greater = true;
            else if (em == sm_spv::ExecutionModeDepthLess)     out.uses_depth_less = true;
        } else if ((op == sm_spv::OpConstant || op == sm_spv::OpSpecConstant) && wc == 4u) {
            const_u32[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpTypeArray && wc >= 4u) {
            arr_elem_type[spv[p + 1]] = spv[p + 2];
            arr_len_id[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpTypeRuntimeArray && wc >= 3u) {
            arr_elem_type[spv[p + 1]] = spv[p + 2];
        } else if (op == sm_spv::OpTypeStruct && wc >= 2u) {
            uint32_t sty = spv[p + 1];
            auto& mv = struct_members[sty];
            mv.reserve(wc - 2u);
            for (uint32_t k = 2u; k < wc; ++k) mv.push_back(spv[p + k]);
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            ptr_pointee[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationBuiltIn) {
            var_builtin[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpMemberDecorate && wc >= 5u && spv[p + 3] == sm_spv::DecorationBuiltIn) {
            uint32_t sty = spv[p + 1];
            uint32_t mem = spv[p + 2];
            uint64_t key = ((uint64_t)sty << 32) | mem;
            member_builtin[key] = spv[p + 4];
            struct_builtin_members[sty].push_back(mem);
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            uint32_t pty = spv[p + 1];
            uint32_t vid = spv[p + 2];
            uint32_t sc  = spv[p + 3];
            var_ptr_type[vid] = pty;
            var_storage_class[vid] = sc;
            if (sc == sm_spv::StorageClassPushConstant) {
                out.uses_push_constant = true;
            }
        }
        p += wc;
    }

    // Identify variables pointing to structs (or arrays of structs) that have BuiltIn members
    for (const auto& kv : var_ptr_type) {
        uint32_t vid = kv.first;
        auto pit = ptr_pointee.find(kv.second);
        if (pit == ptr_pointee.end()) continue;
        uint32_t ty = pit->second;
        uint32_t depth = 0u;
        while (depth < 2u) {
            auto ait = arr_elem_type.find(ty);
            if (ait == arr_elem_type.end()) break;
            ty = ait->second;
            depth++;
        }
        if (struct_builtin_members.count(ty)) {
            ptr_struct_ref[vid] = {ty, depth, var_storage_class[vid]};
        }
    }

    uint32_t raw_clip_len = 0u;
    uint32_t raw_cull_len = 0u;

    auto lookup_array_len = [&](uint32_t ty) -> uint32_t {
        auto lit = arr_len_id.find(ty);
        if (lit == arr_len_id.end()) return 0u;
        auto cit = const_u32.find(lit->second);
        if (cit == const_u32.end()) return 0u;
        return cit->second;
    };

    auto record_builtin = [&](uint32_t bi, uint32_t value_ty, uint32_t storage_class) {
        switch (bi) {
            case sm_spv::BuiltInPointSize:
                out.uses_point_size = true;
                break;
            case sm_spv::BuiltInClipDistance:
                out.uses_clip_distance = true;
                if (uint32_t n = lookup_array_len(value_ty); n > raw_clip_len) raw_clip_len = n;
                break;
            case sm_spv::BuiltInCullDistance:
                out.uses_cull_distance = true;
                if (uint32_t n = lookup_array_len(value_ty); n > raw_cull_len) raw_cull_len = n;
                break;
            case sm_spv::BuiltInPrimitiveId:
                out.uses_primitive_id = true;
                if (storage_class == sm_spv::StorageClassOutput) out.writes_primitive_id = true;
                break;
            case sm_spv::BuiltInLayer:
                out.uses_layer = true;
                break;
            case sm_spv::BuiltInViewportIndex:
                out.uses_viewport_index = true;
                break;
            case sm_spv::BuiltInFragDepth:
                out.uses_frag_depth = true;
                break;
            case sm_spv::BuiltInFullyCoveredEXT:
                out.uses_fully_covered = true;
                break;
            case sm_spv::BuiltInPrimitiveShadingRateKHR:
                out.uses_primitive_shading_rate = true;
                break;
            case sm_spv::BuiltInShadingRateKHR:
                out.uses_shading_rate = true;
                break;
            case sm_spv::BuiltInBaryCoordKHR:
            case sm_spv::BuiltInBaryCoordNoPerspKHR:
            case sm_spv::BuiltInBaryCoordNoPerspAMD:
            case sm_spv::BuiltInBaryCoordNoPerspCentroidAMD:
            case sm_spv::BuiltInBaryCoordNoPerspSampleAMD:
            case sm_spv::BuiltInBaryCoordSmoothAMD:
            case sm_spv::BuiltInBaryCoordSmoothCentroidAMD:
            case sm_spv::BuiltInBaryCoordSmoothSampleAMD:
                out.uses_bary_coord = true;
                break;
            default:
                break;
        }
    };

    auto record_all_struct_builtins = [&](uint32_t sty, uint32_t sc) {
        auto mit = struct_builtin_members.find(sty);
        if (mit == struct_builtin_members.end()) return;
        const auto sit = struct_members.find(sty);
        for (uint32_t mem : mit->second) {
            uint64_t key = ((uint64_t)sty << 32) | mem;
            auto bit = member_builtin.find(key);
            if (bit == member_builtin.end()) continue;
            uint32_t mty = (sit != struct_members.end() && mem < sit->second.size()) ? sit->second[mem] : 0u;
            record_builtin(bit->second, mty, sc);
        }
    };

    // Walk function bodies to find actively referenced BuiltIns and Interlock ops
    bool in_func = false;
    std::unordered_map<uint32_t, uint32_t> alias_var_bi; // derived pointer -> BuiltIn var id
    for (const auto& kv : var_builtin) alias_var_bi[kv.first] = kv.first;

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == sm_spv::OpFunction) {
            in_func = true;
            p += wc;
            continue;
        }
        if (op == sm_spv::OpFunctionEnd) {
            in_func = false;
            p += wc;
            continue;
        }
        if (!in_func) {
            p += wc;
            continue;
        }

        if (op == sm_spv::OpBeginInvocationInterlockEXT || op == sm_spv::OpEndInvocationInterlockEXT) {
            out.uses_invocation_interlock = true;
        } else if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain || op == sm_spv::OpPtrAccessChain) && wc >= 4u) {
            uint32_t res  = spv[p + 2];
            uint32_t base = spv[p + 3];
            uint32_t first_idx_op = (op == sm_spv::OpPtrAccessChain) ? 5u : 4u; // OpPtrAccessChain has Element before Indexes
            auto avit = alias_var_bi.find(base);
            if (avit != alias_var_bi.end()) {
                alias_var_bi[res] = avit->second;
                auto ptit = var_ptr_type.find(avit->second);
                uint32_t pty = (ptit != var_ptr_type.end() && ptr_pointee.count(ptit->second)) ? ptr_pointee[ptit->second] : 0u;
                record_builtin(var_builtin[avit->second], pty, var_storage_class[avit->second]);
            }
            auto srit = ptr_struct_ref.find(base);
            if (srit != ptr_struct_ref.end()) {
                uint32_t n_idx = (wc > first_idx_op) ? (wc - first_idx_op) : 0u;
                if (n_idx == 0u) {
                    ptr_struct_ref[res] = srit->second;
                } else if (n_idx <= srit->second.array_depth) {
                    ptr_struct_ref[res] = {srit->second.struct_ty, srit->second.array_depth - n_idx, srit->second.storage_class};
                } else {
                    uint32_t mem_id = spv[p + first_idx_op + srit->second.array_depth];
                    auto cit = const_u32.find(mem_id);
                    if (cit != const_u32.end()) {
                        uint32_t mem = cit->second;
                        uint64_t key = ((uint64_t)srit->second.struct_ty << 32) | mem;
                        auto bit = member_builtin.find(key);
                        if (bit != member_builtin.end()) {
                            const auto sit = struct_members.find(srit->second.struct_ty);
                            uint32_t mty = (sit != struct_members.end() && mem < sit->second.size()) ? sit->second[mem] : 0u;
                            record_builtin(bit->second, mty, srit->second.storage_class);
                        }
                    } else {
                        // Fail-closed: dynamic member index on BuiltIn struct
                        record_all_struct_builtins(srit->second.struct_ty, srit->second.storage_class);
                    }
                }
            }
        } else if ((op == sm_spv::OpCopyObject || op == sm_spv::OpBitcast) && wc >= 4u) {
            uint32_t res = spv[p + 2], src = spv[p + 3];
            if (auto it = alias_var_bi.find(src); it != alias_var_bi.end()) alias_var_bi[res] = it->second;
            if (auto it = ptr_struct_ref.find(src); it != ptr_struct_ref.end()) ptr_struct_ref[res] = it->second;
        } else {
            // Check operands of loads/stores/calls/atomics referencing standalone BuiltIn vars or whole BuiltIn structs
            uint32_t op_start = 1u;
            if (op == sm_spv::OpLoad) op_start = 3u;
            else if (op == sm_spv::OpStore) op_start = 1u;
            else if (op == sm_spv::OpFunctionCall) op_start = 4u;
            for (uint32_t k = op_start; k < wc; ++k) {
                uint32_t id = spv[p + k];
                if (auto avit = alias_var_bi.find(id); avit != alias_var_bi.end()) {
                    auto ptit = var_ptr_type.find(avit->second);
                    uint32_t pty = (ptit != var_ptr_type.end() && ptr_pointee.count(ptit->second)) ? ptr_pointee[ptit->second] : 0u;
                    record_builtin(var_builtin[avit->second], pty, var_storage_class[avit->second]);
                }
                if (auto srit = ptr_struct_ref.find(id); srit != ptr_struct_ref.end()) {
                    record_all_struct_builtins(srit->second.struct_ty, srit->second.storage_class);
                }
            }
        }
        p += wc;
    }

    if (out.uses_clip_distance) {
        out.clip_distance_len = (raw_clip_len > 0u) ? std::max(1u, std::min(8u, raw_clip_len)) : 8u;
    }
    if (out.uses_cull_distance) {
        uint32_t rem = (out.clip_distance_len < 8u) ? (8u - out.clip_distance_len) : 0u;
        if (rem > 0u) {
            out.cull_distance_len = (raw_cull_len > 0u) ? std::max(1u, std::min(rem, raw_cull_len)) : rem;
        }
    }

    return out;
}

bool sm_spirv_has_op_array_length(const std::vector<uint32_t>& spv) {
    if (!sm_spirv_validate_stream(spv)) return true; // fail-closed
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == sm_spv::OpArrayLength) return true;
        p += wc;
    }
    return false;
}

bool sm_reflect_xfb_spirv(const std::vector<uint32_t>& spv,
                          std::vector<SmXfbAttr>& out_attrs,
                          uint32_t out_strides[4]) {
    constexpr uint32_t kMaxVaryings = 15u;
    out_attrs.clear();
    for (int i = 0; i < 4; ++i) out_strides[i] = 0u;
    if (!sm_spirv_validate_stream(spv)) return false;

    bool has_xfb_mode = false;
    std::unordered_map<uint32_t, uint32_t> vec_comps;   // type_id -> component count (1..4)
    std::unordered_map<uint32_t, uint32_t> ptr_pointee; // ptr_type_id -> pointee type_id
    std::unordered_map<uint32_t, std::vector<uint32_t>> struct_members;
    std::unordered_map<uint32_t, uint32_t> out_vars;    // var_id -> pointee type_id

    struct Decs {
        int32_t  builtin = -1;
        int32_t  loc = -1;
        uint32_t comp = 0u;
        int32_t  xfb_buf = -1;
        uint32_t xfb_stride = 0u;
        int32_t  xfb_off = -1;
    };
    std::unordered_map<uint32_t, Decs> var_decs;
    std::unordered_map<uint64_t, Decs> mem_decs; // (struct_tid<<32 | member)

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == sm_spv::OpExecutionMode && wc >= 3u && spv[p + 2] == sm_spv::ExecutionModeXfb) {
            has_xfb_mode = true;
        } else if ((op == sm_spv::OpTypeInt || op == sm_spv::OpTypeFloat) && wc >= 2u) {
            vec_comps[spv[p + 1]] = 1u;
        } else if (op == sm_spv::OpTypeVector && wc >= 4u) {
            vec_comps[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpTypeStruct && wc >= 2u) {
            std::vector<uint32_t> ms;
            for (uint32_t k = 2u; k < wc; ++k) ms.push_back(spv[p + k]);
            struct_members[spv[p + 1]] = std::move(ms);
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            ptr_pointee[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpVariable && wc >= 4u && spv[p + 3] == sm_spv::StorageClassOutput) {
            auto it = ptr_pointee.find(spv[p + 1]);
            if (it != ptr_pointee.end()) out_vars[spv[p + 2]] = it->second;
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            uint32_t tid = spv[p + 1], dec = spv[p + 2], val = spv[p + 3];
            auto& d = var_decs[tid];
            if (dec == sm_spv::DecorationBuiltIn) d.builtin = (int32_t)val;
            else if (dec == sm_spv::DecorationLocation) d.loc = (int32_t)val;
            else if (dec == sm_spv::DecorationComponent) d.comp = val;
            else if (dec == sm_spv::DecorationOffset) d.xfb_off = (int32_t)val;
            else if (dec == sm_spv::DecorationXfbBuffer) d.xfb_buf = (int32_t)val;
            else if (dec == sm_spv::DecorationXfbStride) d.xfb_stride = val;
        } else if (op == sm_spv::OpMemberDecorate && wc >= 5u) {
            uint64_t key = ((uint64_t)spv[p + 1] << 32) | spv[p + 2];
            uint32_t dec = spv[p + 3], val = spv[p + 4];
            auto& d = mem_decs[key];
            if (dec == sm_spv::DecorationBuiltIn) d.builtin = (int32_t)val;
            else if (dec == sm_spv::DecorationLocation) d.loc = (int32_t)val;
            else if (dec == sm_spv::DecorationComponent) d.comp = val;
            else if (dec == sm_spv::DecorationOffset) d.xfb_off = (int32_t)val;
            else if (dec == sm_spv::DecorationXfbBuffer) d.xfb_buf = (int32_t)val;
            else if (dec == sm_spv::DecorationXfbStride) d.xfb_stride = val;
        }
        p += wc;
    }
    if (!has_xfb_mode) return false;

    for (const auto& kv : out_vars) {
        uint32_t vid = kv.first, ptid = kv.second;
        const Decs vd = var_decs.count(vid) ? var_decs[vid] : Decs{};
        auto sit = struct_members.find(ptid);
        if (sit != struct_members.end()) {
            for (uint32_t m = 0u; m < sit->second.size(); ++m) {
                uint64_t mk = ((uint64_t)ptid << 32) | m;
                const Decs md = mem_decs.count(mk) ? mem_decs[mk] : Decs{};
                int32_t buf = (md.xfb_buf >= 0) ? md.xfb_buf : vd.xfb_buf;
                uint32_t stride = md.xfb_stride ? md.xfb_stride : vd.xfb_stride;
                int32_t off = md.xfb_off;
                if (buf < 0 || buf >= 4 || off < 0) continue;
                uint32_t nc = vec_comps.count(sit->second[m]) ? vec_comps[sit->second[m]] : 4u;
                if (stride > 0u) out_strides[buf] = std::max(out_strides[buf], stride);
                else out_strides[buf] = std::max(out_strides[buf], (uint32_t)off + nc * 4u);
                SmXfbAttr a{};
                if (md.builtin == (int32_t)sm_spv::BuiltInPosition) { a.src_vec4 = 0u; a.src_comp = 0u; }
                else if (md.loc >= 0 && md.loc < (int32_t)kMaxVaryings) { a.src_vec4 = 1u + (uint32_t)md.loc; a.src_comp = md.comp & 3u; }
                else continue;
                a.dst_buf = (uint32_t)buf; a.n_comps = std::min(nc, 4u); a.dst_off = (uint32_t)off;
                out_attrs.push_back(a);
            }
        } else if (vd.xfb_buf >= 0 && vd.xfb_buf < 4 && vd.xfb_off >= 0) {
            uint32_t nc = vec_comps.count(ptid) ? vec_comps[ptid] : 4u;
            if (vd.xfb_stride > 0u) out_strides[vd.xfb_buf] = std::max(out_strides[vd.xfb_buf], vd.xfb_stride);
            else out_strides[vd.xfb_buf] = std::max(out_strides[vd.xfb_buf], (uint32_t)vd.xfb_off + nc * 4u);
            SmXfbAttr a{};
            if (vd.builtin == (int32_t)sm_spv::BuiltInPosition) { a.src_vec4 = 0u; a.src_comp = 0u; }
            else if (vd.loc >= 0 && vd.loc < (int32_t)kMaxVaryings) { a.src_vec4 = 1u + (uint32_t)vd.loc; a.src_comp = vd.comp & 3u; }
            else continue;
            a.dst_buf = (uint32_t)vd.xfb_buf; a.n_comps = std::min(nc, 4u); a.dst_off = (uint32_t)vd.xfb_off;
            out_attrs.push_back(a);
        }
    }
    return !out_attrs.empty();
}

