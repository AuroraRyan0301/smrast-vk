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

bool sm_spirv_validate_stream(const std::vector<uint32_t>& spv) {
    if (spv.size() < 5u || spv[0] != SM_SPIRV_MAGIC) return false;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        if (wc == 0u || p + wc > spv.size()) return false;
        p += wc;
    }
    return true;
}

// Vulkan SPIR-V spec rule (VUID-StandaloneSpirv-OpSampledImage-04651 / 06671):
//   "All OpSampledImage instructions must be in the same basic block in which their Result <id> are consumed."
// Complex ternary/conditional coordinate expressions inside `textureGrad(sampler2D(tex, smp), cond ? a : b, ...)`
// cause glslang to emit OpSampledImage before the branch and OpImageSample* after the merge block, which crashes
// NVIDIA's libnvidia-glvkspirv.so (_nv002nvvm, si_addr=0x4) when compiled at -O0!
// Sinking each cross-block OpSampledImage immediately before its consumer instruction(s) guarantees 100% valid SPIR-V.
void sm_sink_op_sampled_image(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != sm_spv::kMagicNumber) return;
    struct Inst { uint32_t pos, wc, op; };
    std::vector<Inst> insts;
    insts.reserve(spv.size() / 4);
    for (uint32_t p = 5; p < (uint32_t)spv.size(); ) {
        uint32_t w0 = spv[p];
        uint32_t wc = w0 >> 16;
        uint32_t op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return; // malformed
        insts.push_back({p, wc, op});
        p += wc;
    }

    struct SDef {
        uint32_t inst_idx;
        uint32_t block_id;
        uint32_t res_type, res_id, img_id, smp_id;
    };
    struct SUse {
        uint32_t inst_idx;
        uint32_t word_k;
        uint32_t block_id;
    };

    uint32_t id_bound = spv[3];
    std::vector<uint8_t> skip_inst(insts.size(), 0);
    std::unordered_map<uint32_t, std::vector<std::array<uint32_t, 5>>> insert_before;
    std::unordered_map<uint64_t, uint32_t> rewrite_word; // (inst_idx<<32 | k) -> new_id
    std::vector<std::pair<uint32_t, uint32_t>> cloned_ids; // (orig_id, new_id) for OpDecorate cloning
    bool modified = false;

    for (size_t i = 0; i < insts.size(); ++i) {
        if (insts[i].op != sm_spv::OpFunction) continue;
        size_t fn_end = i + 1;
        while (fn_end < insts.size() && insts[fn_end].op != sm_spv::OpFunctionEnd) ++fn_end;
        if (fn_end >= insts.size()) break;

        std::unordered_map<uint32_t, SDef> defs;
        uint32_t blk = 0;
        for (size_t j = i + 1; j < fn_end; ++j) {
            if (insts[j].op == sm_spv::OpLabel) ++blk;
            else if (insts[j].op == sm_spv::OpSampledImage && insts[j].wc == 5) {
                uint32_t p = insts[j].pos;
                SDef d{(uint32_t)j, blk, spv[p+1], spv[p+2], spv[p+3], spv[p+4]};
                defs[d.res_id] = d;
            }
        }
        if (defs.empty()) { i = fn_end; continue; }

        std::unordered_map<uint32_t, std::vector<SUse>> uses;
        blk = 0;
        for (size_t j = i + 1; j < fn_end; ++j) {
            uint32_t op = insts[j].op;
            if (op == sm_spv::OpLabel) { ++blk; continue; }
            if (op == sm_spv::OpSampledImage) continue;
            uint32_t p = insts[j].pos, wc = insts[j].wc;
            // ONLY inspect exact SSA SampledImage operand positions (NEVER literal bitmasks like OpImageFetch ImageOperands,
            // OpCompositeExtract indices, OpVectorShuffle components, or OpConstant literals!).
            bool is_sampled_img_op =
                (op >= sm_spv::OpImageSampleImplicitLod && op <= sm_spv::OpImageSampleProjDrefExplicitLod) ||
                op == sm_spv::OpImageGather || op == sm_spv::OpImageDrefGather ||
                op == sm_spv::OpImage || op == sm_spv::OpImageQueryLod ||
                (op >= sm_spv::OpImageSparseSampleImplicitLod && op <= sm_spv::OpImageSparseSampleProjDrefExplicitLod) ||
                op == sm_spv::OpImageSparseGather || op == sm_spv::OpImageSparseDrefGather ||
                op == sm_spv::OpCopyObject;
            if (is_sampled_img_op && wc >= 4u) {
                uint32_t w = spv[p + 3u];
                if (defs.find(w) != defs.end()) uses[w].push_back({(uint32_t)j, 3u, blk});
            } else if (op == sm_spv::OpFunctionCall && wc >= 5u) { // OpFunctionCall arguments at k >= 4
                for (uint32_t k = 4u; k < wc; ++k) {
                    uint32_t w = spv[p + k];
                    if (defs.find(w) != defs.end()) uses[w].push_back({(uint32_t)j, k, blk});
                }
            }
        }

        for (const auto& kv : defs) {
            const SDef& d = kv.second;
            auto uit = uses.find(d.res_id);
            if (uit == uses.end() || uit->second.empty()) continue;
            bool cross_block = false;
            for (const auto& u : uit->second) {
                if (u.block_id != d.block_id) { cross_block = true; break; }
            }
            if (!cross_block) continue;

            modified = true;
            skip_inst[d.inst_idx] = 1;
            // Group uses by consumer instruction index so each consumer gets its OpSampledImage right before it
            std::unordered_map<uint32_t, uint32_t> inst_to_id;
            bool reused_orig = false;
            for (const auto& u : uit->second) {
                auto it_id = inst_to_id.find(u.inst_idx);
                uint32_t use_id = 0;
                if (it_id != inst_to_id.end()) {
                    use_id = it_id->second;
                } else {
                    if (!reused_orig) {
                        use_id = d.res_id;
                        reused_orig = true;
                    } else {
                        use_id = id_bound++;
                        cloned_ids.push_back({d.res_id, use_id});
                    }
                    inst_to_id[u.inst_idx] = use_id;
                    insert_before[u.inst_idx].push_back({sm_spv::make_op(5u, sm_spv::OpSampledImage), d.res_type, use_id, d.img_id, d.smp_id});
                }
                if (use_id != d.res_id) {
                    rewrite_word[((uint64_t)u.inst_idx << 32) | u.word_k] = use_id;
                }
            }
        }
        i = fn_end;
    }

    if (!modified) return;

    // Collect any OpDecorate instructions targeting cloned original IDs
    std::vector<std::vector<uint32_t>> extra_decs;
    if (!cloned_ids.empty()) {
        for (size_t i = 0; i < insts.size(); ++i) {
            if (insts[i].op == sm_spv::OpDecorate && insts[i].wc >= 3) {
                uint32_t tgt = spv[insts[i].pos + 1];
                for (const auto& pr : cloned_ids) {
                    if (pr.first == tgt) {
                        std::vector<uint32_t> dec(spv.begin() + insts[i].pos, spv.begin() + insts[i].pos + insts[i].wc);
                        dec[1] = pr.second;
                        extra_decs.push_back(std::move(dec));
                    }
                }
            }
        }
    }

    // Emit cloned OpDecorate instructions inside the SPIR-V Annotations section (right before types/globals!)
    size_t insert_decs_before = insts.size();
    if (!extra_decs.empty()) {
        for (size_t i = 0; i < insts.size(); ++i) {
            uint32_t op = insts[i].op;
            if (sm_spv::is_type_op(op) || op == sm_spv::OpFunction) { // first OpType* or OpFunction
                insert_decs_before = i;
                break;
            }
        }
    }

    std::vector<uint32_t> out;
    out.reserve(spv.size() + insert_before.size() * 5 + extra_decs.size() * 4);
    for (uint32_t h = 0; h < 5; ++h) out.push_back(spv[h]);
    out[3] = id_bound;
    bool emitted_extra_decs = extra_decs.empty();

    for (size_t i = 0; i < insts.size(); ++i) {
        if (!emitted_extra_decs && i == insert_decs_before) {
            for (const auto& dec : extra_decs) out.insert(out.end(), dec.begin(), dec.end());
            emitted_extra_decs = true;
        }
        if (skip_inst[i]) continue;
        auto iit = insert_before.find((uint32_t)i);
        if (iit != insert_before.end()) {
            for (const auto& ins5 : iit->second) out.insert(out.end(), ins5.begin(), ins5.end());
        }
        uint32_t p = insts[i].pos, wc = insts[i].wc;
        for (uint32_t k = 0; k < wc; ++k) {
            uint32_t w = spv[p + k];
            if (k >= 1) {
                auto rit = rewrite_word.find(((uint64_t)i << 32) | k);
                if (rit != rewrite_word.end()) w = rit->second;
            }
            out.push_back(w);
        }
    }
    spv.swap(out);
}

// Khronos SPIR-V Spec Sanitizer: glslang in Compute mode can lower `textureClampARB(..., minLod, bias)` into
// `OpImageSampleExplicitLod ... Bias|Lod|MinLod`, which violates SPIR-V (Bias is legal ONLY on ImplicitLod!).
// Bit 0 (Bias) is always the very first image operand right after the ImageOperands mask word, so clearing
// bit 0 and dropping word (mask_idx + 1) restores 100% spec-valid SPIR-V!
void sm_strip_explicit_lod_bias(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != sm_spv::kMagicNumber) return;
    auto is_dref_expl_op = [](uint32_t op) {
        return op == sm_spv::OpImageSampleDrefExplicitLod || op == sm_spv::OpImageSampleProjDrefExplicitLod ||
               op == sm_spv::OpImageSparseSampleDrefExplicitLod || op == sm_spv::OpImageSparseSampleProjDrefExplicitLod;
    };
    auto is_expl_op = [&](uint32_t op) {
        return is_dref_expl_op(op) ||
               op == sm_spv::OpImageSampleExplicitLod || op == sm_spv::OpImageSampleProjExplicitLod ||
               op == sm_spv::OpImageSparseSampleExplicitLod || op == sm_spv::OpImageSparseSampleProjExplicitLod;
    };
    bool need_fix = false;
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return;
        uint32_t midx = is_dref_expl_op(op) ? 6u : 5u;
        if (is_expl_op(op) && wc > midx + 1u && (spv[p + midx] & sm_spv::ImgOpBiasMask) != 0u) { need_fix = true; break; }
        p += wc;
    }
    if (!need_fix) return;
    std::vector<uint32_t> out;
    out.reserve(spv.size());
    for (size_t h = 0; h < 5; ++h) out.push_back(spv[h]);
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        uint32_t midx = is_dref_expl_op(op) ? 6u : 5u;
        if (is_expl_op(op) && wc > midx + 1u && (spv[p + midx] & sm_spv::ImgOpBiasMask) != 0u) {
            out.push_back(sm_spv::make_op(wc - 1u, op));
            for (uint32_t k = 1u; k < wc; ++k) {
                if (k == midx) out.push_back(spv[p + k] & ~sm_spv::ImgOpBiasMask);
                else if (k == midx + 1u) continue; // drop illegal Bias operand
                else out.push_back(spv[p + k]);
            }
        } else {
            for (uint32_t k = 0u; k < wc; ++k) out.push_back(spv[p + k]);
        }
        p += wc;
    }
    spv.swap(out);
}

// NVIDIA Hopper (GH100/H20) Graphics Constant Cache (GPCCLIENT_GCC) workaround:
// Accessing a bindless/mutable Uniform Buffer descriptor array (`StorageClass Uniform` array of
// `Block` structs) in compute pipelines on Hopper can trigger `Xid 31 GPCCLIENT_GCC FAULT_PDE`
// in NVIDIA's internal constant-cache VA window. Promoting all UBO descriptor arrays (`dims >= 1`)
// to read-only `StorageClass StorageBuffer` (with matching `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`
// updates in `sm_UpdateDescriptorSets` / `sm_CreateDescriptorSetLayout`) routes reads through
// 64-bit L1/L2 global loads (`LDG`) with bit-identical `Block` std140 layout, bypassing
// `GPCCLIENT_GCC` completely. Non-array single UBOs (`dims == 0`) remain untouched.
bool sm_promote_ubo_array_to_ssbo(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != sm_spv::kMagicNumber) return false;

    struct InstRef { size_t pos; uint32_t wc; uint32_t op; bool in_func; };
    std::vector<InstRef> insts;
    insts.reserve(spv.size() / 4);

    bool has_cap_ubo_dyn = false, has_cap_sb_dyn = false;
    bool has_cap_ubo_nu  = false, has_cap_sb_nu  = false;
    bool has_ext_sb_sc   = false;
    std::unordered_set<uint32_t> block_structs;
    std::unordered_set<uint32_t> bufblock_structs;
    std::unordered_set<uint32_t> nonwritable_ids;
    std::unordered_set<uint32_t> const_ids;
    std::unordered_map<uint32_t, uint32_t> arr_elem; // array_tid -> elem_tid
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptr_info; // ptr_tid -> {sc, pointee}
    std::unordered_map<uint32_t, size_t> ptr_def_idx;                     // ptr_tid -> inst idx
    std::unordered_map<uint32_t, uint32_t> existing_sb_ptr;               // pointee_tid -> existing StorageBuffer ptr_tid

    auto is_header_or_annot_op = [](uint32_t op) -> bool {
        switch (op) {
            case sm_spv::OpCapability: case sm_spv::OpExtension: case sm_spv::OpExtInstImport:
            case sm_spv::OpMemoryModel: case sm_spv::OpEntryPoint: case sm_spv::OpExecutionMode:
            case sm_spv::OpExecutionModeId:
            case sm_spv::OpSourceContinued: case sm_spv::OpSource: case sm_spv::OpSourceExtension:
            case sm_spv::OpName: case sm_spv::OpMemberName: case sm_spv::OpString: case sm_spv::OpModuleProcessed:
            case sm_spv::OpDecorate: case sm_spv::OpMemberDecorate: case sm_spv::OpDecorationGroup:
            case sm_spv::OpGroupDecorate: case sm_spv::OpGroupMemberDecorate: case sm_spv::OpDecorateId:
            case sm_spv::OpDecorateString: case sm_spv::OpMemberDecorateString:
                return true;
            default: return false;
        }
    };

    size_t cap_insert_idx = 0;
    size_t ext_insert_idx = 0;
    size_t dec_insert_idx = SIZE_MAX;
    bool in_func = false;

    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return false;
        if (op == sm_spv::OpFunction) in_func = true;
        size_t idx = insts.size();
        insts.push_back({p, wc, op, in_func});

        if (op == sm_spv::OpCapability && wc >= 2) {
            cap_insert_idx = idx + 1;
            ext_insert_idx = idx + 1;
            uint32_t cap = spv[p + 1];
            if (cap == sm_spv::CapUniformBufferArrayDynamicIndexing) has_cap_ubo_dyn = true;
            else if (cap == sm_spv::CapStorageBufferArrayDynamicIndexing) has_cap_sb_dyn = true;
            else if (cap == sm_spv::CapUniformBufferArrayNonUniformIndexing) has_cap_ubo_nu = true;
            else if (cap == sm_spv::CapStorageBufferArrayNonUniformIndexing) has_cap_sb_nu = true;
        } else if (op == sm_spv::OpExtension && wc >= 2) {
            ext_insert_idx = idx + 1;
            const char* ext = reinterpret_cast<const char*>(&spv[p + 1]);
            size_t max_len = (size_t)(wc - 1) * 4;
            if (strnlen(ext, max_len) == 36 && memcmp(ext, "SPV_KHR_storage_buffer_storage_class", 36) == 0)
                has_ext_sb_sc = true;
        }
        if (dec_insert_idx == SIZE_MAX && !is_header_or_annot_op(op)) dec_insert_idx = idx;

        if (op == sm_spv::OpDecorate && wc >= 3) {
            uint32_t tid = spv[p + 1], dec = spv[p + 2];
            if (dec == sm_spv::DecorationBlock) block_structs.insert(tid);
            else if (dec == sm_spv::DecorationBufferBlock) bufblock_structs.insert(tid);
            else if (dec == sm_spv::DecorationNonWritable) nonwritable_ids.insert(tid);
        } else if (op == sm_spv::OpTypeArray && wc >= 4) {
            arr_elem[spv[p + 1]] = spv[p + 2];
        } else if (op == sm_spv::OpTypeRuntimeArray && wc >= 3) {
            arr_elem[spv[p + 1]] = spv[p + 2];
        } else if (op == sm_spv::OpTypePointer && wc >= 4) {
            uint32_t tid = spv[p + 1], sc = spv[p + 2], pt = spv[p + 3];
            ptr_info[tid] = {sc, pt};
            ptr_def_idx[tid] = idx;
            if (sc == sm_spv::StorageClassStorageBuffer) existing_sb_ptr[pt] = tid;
        } else if ((op >= sm_spv::OpConstantTrue && op <= sm_spv::OpConstantNull) ||
                   (op >= sm_spv::OpSpecConstantTrue && op <= sm_spv::OpSpecConstantOp) ||
                   op == sm_spv::OpUndef) {
            if (wc >= 3) const_ids.insert(spv[p + 2]);
        }
        if (op == sm_spv::OpFunctionEnd) in_func = false;
        p += wc;
    }
    if (dec_insert_idx == SIZE_MAX) return false;

    // Step 1: Identify every global OpVariable of StorageClass Uniform whose pointee is an array of Block struct
    std::unordered_map<uint32_t, uint32_t> ubo_arr_dims; // var_id -> leading array dims
    std::unordered_set<uint32_t> promoted_ptrs;
    std::unordered_map<size_t, uint32_t> rewrite_rtype;  // inst_idx -> old Uniform ptr_tid to convert to StorageBuffer
    std::unordered_set<size_t> rewrite_var_sc;           // OpVariable inst_idx whose StorageClass Uniform -> StorageBuffer

    for (size_t i = 0; i < insts.size(); ++i) {
        const auto& ins = insts[i];
        if (ins.op != sm_spv::OpVariable || ins.wc < 4) continue;
        uint32_t ptype = spv[ins.pos + 1];
        uint32_t vid   = spv[ins.pos + 2];
        uint32_t sc    = spv[ins.pos + 3];
        if (sc != sm_spv::StorageClassUniform) continue;
        auto pit = ptr_info.find(ptype);
        if (pit == ptr_info.end()) continue;
        uint32_t cur = pit->second.second;
        uint32_t dims = 0;
        while (true) {
            auto ait = arr_elem.find(cur);
            if (ait == arr_elem.end()) break;
            cur = ait->second;
            ++dims;
        }
        if (dims > 0 && block_structs.count(cur) && !bufblock_structs.count(cur)) {
            ubo_arr_dims[vid] = dims;
            promoted_ptrs.insert(vid);
            rewrite_rtype[i] = ptype;
            rewrite_var_sc.insert(i);
        }
    }
    if (ubo_arr_dims.empty()) return false;

    // Step 2: Propagate StorageBuffer pointer type through every derived AccessChain / CopyObject / Phi / Select
    bool uses_dyn_idx = false;
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 0; i < insts.size(); ++i) {
            const auto& ins = insts[i];
            if (!ins.in_func) continue;
            if ((ins.op == sm_spv::OpAccessChain || ins.op == sm_spv::OpInBoundsAccessChain || ins.op == sm_spv::OpPtrAccessChain) && ins.wc >= 4) {
                uint32_t rtype = spv[ins.pos + 1], res_id = spv[ins.pos + 2], base = spv[ins.pos + 3];
                auto vit = ubo_arr_dims.find(base);
                if (vit != ubo_arr_dims.end()) {
                    uint32_t nidx = ins.wc - 4u;
                    uint32_t check = std::min(vit->second, nidx);
                    for (uint32_t k = 0; k < check; ++k) {
                        if (!const_ids.count(spv[ins.pos + 4 + k])) uses_dyn_idx = true;
                    }
                }
                if (promoted_ptrs.count(base) && promoted_ptrs.insert(res_id).second) {
                    rewrite_rtype[i] = rtype;
                    changed = true;
                }
            } else if (ins.op == sm_spv::OpCopyObject && ins.wc >= 4) {
                uint32_t rtype = spv[ins.pos + 1], res_id = spv[ins.pos + 2], opnd = spv[ins.pos + 3];
                if (promoted_ptrs.count(opnd) && promoted_ptrs.insert(res_id).second) {
                    rewrite_rtype[i] = rtype;
                    changed = true;
                }
            } else if (ins.op == sm_spv::OpPhi && ins.wc >= 5) {
                uint32_t rtype = spv[ins.pos + 1], res_id = spv[ins.pos + 2];
                if (!promoted_ptrs.count(res_id)) {
                    for (uint32_t k = 3; k + 1 < ins.wc; k += 2) {
                        if (promoted_ptrs.count(spv[ins.pos + k])) {
                            promoted_ptrs.insert(res_id);
                            rewrite_rtype[i] = rtype;
                            changed = true;
                            break;
                        }
                    }
                }
            } else if (ins.op == sm_spv::OpSelect && ins.wc >= 6) {
                uint32_t rtype = spv[ins.pos + 1], res_id = spv[ins.pos + 2];
                if (!promoted_ptrs.count(res_id) &&
                    (promoted_ptrs.count(spv[ins.pos + 4]) || promoted_ptrs.count(spv[ins.pos + 5]))) {
                    promoted_ptrs.insert(res_id);
                    rewrite_rtype[i] = rtype;
                    changed = true;
                }
            }
        }
    }

    // Step 3: Map each used Uniform OpTypePointer -> existing or freshly allocated StorageBuffer OpTypePointer
    uint32_t id_bound = spv[3];
    std::unordered_map<uint32_t, uint32_t> uniform_to_sb_ptr; // old Uniform ptr_tid -> StorageBuffer ptr_tid
    std::unordered_map<size_t, std::vector<std::array<uint32_t, 4>>> insert_ptr_after;

    for (const auto& kv : rewrite_rtype) {
        uint32_t old_ptid = kv.second;
        if (uniform_to_sb_ptr.count(old_ptid)) continue;
        auto pit = ptr_info.find(old_ptid);
        if (pit == ptr_info.end() || pit->second.first != sm_spv::StorageClassUniform) {
            uniform_to_sb_ptr[old_ptid] = old_ptid;
            continue;
        }
        uint32_t pointee = pit->second.second;
        auto eit = existing_sb_ptr.find(pointee);
        if (eit != existing_sb_ptr.end()) {
            uniform_to_sb_ptr[old_ptid] = eit->second;
        } else {
            uint32_t new_ptid = id_bound++;
            existing_sb_ptr[pointee] = new_ptid;
            uniform_to_sb_ptr[old_ptid] = new_ptid;
            // Emit immediately after the original OpTypePointer Uniform <pointee> so <pointee> is guaranteed defined!
            insert_ptr_after[ptr_def_idx[old_ptid]].push_back({
                sm_spv::make_op(4u, sm_spv::OpTypePointer), new_ptid, sm_spv::StorageClassStorageBuffer, pointee
            });
        }
    }

    std::vector<uint32_t> add_nonwritable;
    for (const auto& kv : ubo_arr_dims) {
        if (!nonwritable_ids.count(kv.first)) add_nonwritable.push_back(kv.first);
    }
    std::sort(add_nonwritable.begin(), add_nonwritable.end());

    bool add_cap_sb_dyn = (has_cap_ubo_dyn || uses_dyn_idx) && !has_cap_sb_dyn;
    bool add_cap_sb_nu  = has_cap_ubo_nu && !has_cap_sb_nu;
    bool add_ext_sb_sc  = (spv[1] < sm_spv::kVersion1_3) && !has_ext_sb_sc;

    std::vector<uint32_t> out;
    out.reserve(spv.size() + insert_ptr_after.size() * 4 + add_nonwritable.size() * 3 + 24);
    for (size_t h = 0; h < 5; ++h) out.push_back(spv[h]);
    out[3] = id_bound;

    auto emit_caps = [&]() {
        if (add_cap_sb_dyn) { out.push_back(sm_spv::make_op(2u, sm_spv::OpCapability)); out.push_back(sm_spv::CapStorageBufferArrayDynamicIndexing); }
        if (add_cap_sb_nu)  { out.push_back(sm_spv::make_op(2u, sm_spv::OpCapability)); out.push_back(sm_spv::CapStorageBufferArrayNonUniformIndexing); }
    };
    auto emit_ext = [&]() {
        if (add_ext_sb_sc) {
            static const char kExt[] = "SPV_KHR_storage_buffer_storage_class"; // 36 + NUL = 37 -> 40B = 10 words
            uint32_t w[10] = {0};
            memcpy(w, kExt, sizeof(kExt));
            out.push_back(sm_spv::make_op(11u, sm_spv::OpExtension));
            for (uint32_t k = 0; k < 10; ++k) out.push_back(w[k]);
        }
    };
    auto emit_decs = [&]() {
        for (uint32_t vid : add_nonwritable) {
            out.push_back(sm_spv::make_op(3u, sm_spv::OpDecorate));
            out.push_back(vid);
            out.push_back(sm_spv::DecorationNonWritable);
        }
    };

    bool caps_done = false, ext_done = false, decs_done = false;
    for (size_t i = 0; i < insts.size(); ++i) {
        if (!caps_done && i == cap_insert_idx) { emit_caps(); caps_done = true; }
        if (!ext_done  && i == ext_insert_idx) { emit_ext();  ext_done  = true; }
        if (!decs_done && i == dec_insert_idx) { emit_decs(); decs_done = true; }

        const auto& ins = insts[i];
        auto rwit = rewrite_rtype.find(i);
        if (rwit != rewrite_rtype.end()) {
            uint32_t new_ptid = uniform_to_sb_ptr[rwit->second];
            bool is_var = rewrite_var_sc.count(i) != 0;
            for (uint32_t k = 0; k < ins.wc; ++k) {
                uint32_t w = spv[ins.pos + k];
                if (k == 1) w = new_ptid;
                else if (is_var && k == 3) w = sm_spv::StorageClassStorageBuffer;
                out.push_back(w);
            }
        } else {
            out.insert(out.end(), spv.begin() + ins.pos, spv.begin() + ins.pos + ins.wc);
        }

        auto npit = insert_ptr_after.find(i);
        if (npit != insert_ptr_after.end()) {
            for (const auto& np : npit->second) out.insert(out.end(), np.begin(), np.end());
        }
    }
    if (!caps_done) emit_caps();
    if (!ext_done)  emit_ext();
    if (!decs_done) emit_decs();
    spv.swap(out);
    return true;
}

// Vulkan SPIR-V Independent-Thread-Scheduling Safety Sanitizer (Hopper/Ampere/Ada Warp32 GPUs):
// Compute shaders authored for Wave64 (LocalSize = 64 == 1 subgroup) occasionally emit
// `if (subgroupElect()) { init shared from read-only SSBO; } OpControlBarrier(Workgroup, Workgroup, ...)`
// inside per-thread divergent selection blocks (`OpSelectionMerge`). On Warp32 GPUs with Independent
// Thread Scheduling:
//   - `OpControlBarrier(Workgroup)` (`BAR.SYNC`) deadlocks whenever only 1 of 2 warps enters the branch.
//   - `OpControlBarrier(Subgroup)` (`WARPSYNC 0xFFFFFFFF`) deadlocks whenever only K < 32 lanes enter.
//   - Plain `OpMemoryBarrier` without letting non-elected lanes initialize shared memory races with
//     the elected lane's HBM loads, reading uninitialized shared memory (e.g., loop bounds -> Xid 109).
// When the `if (subgroupElect())` then-block is statically proven pure/idempotent (only `Workgroup`
// `OpStore`s, zero atomics, zero global/image writes, single straight-line block branching to `merge`
// with no `OpPhi` in `merge`), removing the `subgroupElect` branch so every active lane performs the
// cached shared-memory init itself + lowering the merge `OpControlBarrier` to `OpMemoryBarrier`
// guarantees BOTH zero deadlock AND zero uninitialized shared-memory race!
bool sm_sanitize_divergent_workgroup_barrier_ir(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != sm_spv::kMagicNumber) return false;

    std::unordered_set<uint32_t> int32_types;
    std::unordered_map<uint32_t, uint32_t> const_val; // id -> val
    std::unordered_map<uint32_t, uint32_t> ptr_sc;    // ptr_type_id -> storage class
    std::unordered_set<uint32_t> wg_ptr_vals;         // value ids pointing into StorageClass Workgroup
    bool has_barrier = false, has_elect = false;
    bool has_local_size = false;
    uint64_t local_size_prod = 0;

    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return false;
        if (op == sm_spv::OpExecutionMode && wc >= 6u && spv[p + 2] == sm_spv::ExecutionModeLocalSize) {
            has_local_size = true;
            local_size_prod = (uint64_t)spv[p + 3] * (uint64_t)spv[p + 4] * (uint64_t)spv[p + 5];
        } else if (op == sm_spv::OpTypeInt && wc == 4u && spv[p + 2] == 32u) {
            int32_types.insert(spv[p + 1]);
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            ptr_sc[spv[p + 1]] = spv[p + 2];
        } else if (op == sm_spv::OpVariable && wc >= 4u && spv[p + 3] == sm_spv::StorageClassWorkgroup) {
            wg_ptr_vals.insert(spv[p + 2]);
        } else if (op == sm_spv::OpConstant && wc == 4u && int32_types.count(spv[p + 1])) {
            const_val[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpControlBarrier) {
            has_barrier = true;
        } else if (op == sm_spv::OpGroupNonUniformElect) {
            has_elect = true;
        }
        p += wc;
    }
    if (!has_barrier || !has_elect) return false;
    if (has_local_size && local_size_prod > 0 && local_size_prod <= 32u) return false;

    std::unordered_set<size_t> drop_positions;            // OpSelectionMerge positions to remove
    std::unordered_map<size_t, uint32_t> branch_to_then;  // OpBranchConditional pos -> unconditional OpBranch target
    std::unordered_set<size_t> bar_to_membar;             // OpControlBarrier pos -> OpMemoryBarrier

    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op != sm_spv::OpFunction) { p += wc; continue; }
        p += wc;

        struct Block {
            uint32_t label = 0;
            uint32_t merge_lbl = 0;
            size_t   sel_merge_pos = 0;
            size_t   term_pos = 0;
            uint32_t term_op = 0;
            uint32_t cond_id = 0;
            uint32_t true_lbl = 0, false_lbl = 0;
            uint32_t elect_res_id = 0;
            bool is_sel = false;
            bool has_phi = false;
            bool pure_wg_init = true; // true iff zero atomics, zero image writes, only Workgroup stores
            std::vector<uint32_t> succ_lbls;
            std::vector<size_t> wg_barriers;
        };
        std::vector<Block> blks;
        std::unordered_map<uint32_t, size_t> lbl_to_idx;
        bool fn_has_bar = false, fn_has_elect = false;

        while (p < spv.size()) {
            uint32_t bw0 = spv[p], bwc = bw0 >> 16, bop = bw0 & 0xFFFFu;
            if (bwc == 0 || p + bwc > spv.size()) return false;
            if (bop == sm_spv::OpFunctionEnd) { p += bwc; break; }
            if (bop == sm_spv::OpLabel && bwc >= 2u) {
                lbl_to_idx[spv[p + 1]] = blks.size();
                Block blk{};
                blk.label = spv[p + 1];
                blks.push_back(std::move(blk));
            } else if (!blks.empty()) {
                Block& cur = blks.back();
                if ((bop == sm_spv::OpAccessChain || bop == sm_spv::OpInBoundsAccessChain || bop == sm_spv::OpPtrAccessChain) && bwc >= 4u) {
                    auto pit = ptr_sc.find(spv[p + 1]);
                    if (pit != ptr_sc.end() && pit->second == sm_spv::StorageClassWorkgroup) wg_ptr_vals.insert(spv[p + 2]);
                } else if (bop == sm_spv::OpPhi) {
                    cur.has_phi = true;
                } else if (bop == sm_spv::OpStore && bwc >= 3u) {
                    if (!wg_ptr_vals.count(spv[p + 1])) cur.pure_wg_init = false;
                } else if (bop == sm_spv::OpImageWrite || sm_spv::is_atomic_op(bop) || bop == sm_spv::OpFunctionCall) {
                    cur.pure_wg_init = false;
                } else if (bop == sm_spv::OpSelectionMerge && bwc >= 3u) {
                    cur.merge_lbl = spv[p + 1];
                    cur.sel_merge_pos = p;
                    cur.is_sel = true;
                } else if (bop == sm_spv::OpLoopMerge && bwc >= 4u) {
                    cur.merge_lbl = spv[p + 1];
                    cur.is_sel = false;
                } else if (bop == sm_spv::OpBranch && bwc >= 2u) {
                    cur.term_pos = p; cur.term_op = bop;
                    cur.succ_lbls.push_back(spv[p + 1]);
                } else if (bop == sm_spv::OpBranchConditional && bwc >= 4u) {
                    cur.term_pos = p; cur.term_op = bop;
                    cur.cond_id = spv[p + 1]; cur.true_lbl = spv[p + 2]; cur.false_lbl = spv[p + 3];
                    cur.succ_lbls.push_back(spv[p + 2]);
                    cur.succ_lbls.push_back(spv[p + 3]);
                } else if (bop == sm_spv::OpSwitch && bwc >= 3u) {
                    cur.term_pos = p; cur.term_op = bop;
                    cur.succ_lbls.push_back(spv[p + 2]);
                    for (uint32_t k = 3u; k < bwc; ++k) cur.succ_lbls.push_back(spv[p + k]);
                } else if (bop == sm_spv::OpGroupNonUniformElect && bwc >= 4u) {
                    cur.elect_res_id = spv[p + 2];
                    fn_has_elect = true;
                } else if (bop == sm_spv::OpControlBarrier && bwc == 4u) {
                    auto cit = const_val.find(spv[p + 1]);
                    if (cit != const_val.end() && cit->second == sm_spv::ScopeWorkgroup) {
                        cur.wg_barriers.push_back(p);
                        fn_has_bar = true;
                    }
                }
            }
            p += bwc;
        }
        if (!fn_has_bar || !fn_has_elect || blks.empty()) continue;

        const size_t nb = blks.size();
        std::vector<uint32_t> sel_depth(nb, 0u);
        std::vector<uint32_t> visited_gen(nb, 0u);
        std::vector<size_t> queue;
        queue.reserve(64);
        uint32_t gen = 0;

        for (size_t h = 0; h < nb; ++h) {
            if (!blks[h].is_sel || blks[h].merge_lbl == 0u) continue;
            auto mit = lbl_to_idx.find(blks[h].merge_lbl);
            if (mit == lbl_to_idx.end()) continue;
            size_t m_idx = mit->second;

            ++gen;
            queue.clear();
            for (uint32_t sl : blks[h].succ_lbls) {
                auto sit = lbl_to_idx.find(sl);
                if (sit == lbl_to_idx.end() || sit->second == m_idx) continue;
                if (visited_gen[sit->second] != gen) {
                    visited_gen[sit->second] = gen;
                    queue.push_back(sit->second);
                }
            }
            for (size_t qi = 0; qi < queue.size(); ++qi) {
                size_t u = queue[qi];
                sel_depth[u]++;
                for (uint32_t sl : blks[u].succ_lbls) {
                    auto sit = lbl_to_idx.find(sl);
                    if (sit == lbl_to_idx.end() || sit->second == m_idx) continue;
                    if (visited_gen[sit->second] != gen) {
                        visited_gen[sit->second] = gen;
                        queue.push_back(sit->second);
                    }
                }
            }
        }

        // Match exact divergent `if (subgroupElect()) { pure_wg_init; } merge: OpControlBarrier(Workgroup)` pattern!
        for (size_t h = 0; h < nb; ++h) {
            const Block& H = blks[h];
            if (!H.is_sel || H.term_op != sm_spv::OpBranchConditional || H.elect_res_id == 0u || H.cond_id != H.elect_res_id) continue;
            if (H.false_lbl != H.merge_lbl || H.true_lbl == H.merge_lbl) continue;
            auto tit = lbl_to_idx.find(H.true_lbl);
            auto mit = lbl_to_idx.find(H.merge_lbl);
            if (tit == lbl_to_idx.end() || mit == lbl_to_idx.end()) continue;
            const Block& T = blks[tit->second];
            const Block& M = blks[mit->second];
            if (sel_depth[mit->second] == 0u || M.wg_barriers.empty() || M.has_phi) continue;
            if (!T.pure_wg_init || T.term_op != sm_spv::OpBranch || T.succ_lbls.size() != 1u || T.succ_lbls[0] != H.merge_lbl) continue;

            // Safe! Every active lane executes T (idempotent Workgroup shared-memory init) + OpMemoryBarrier in M!
            drop_positions.insert(H.sel_merge_pos);
            branch_to_then[H.term_pos] = H.true_lbl;
            for (size_t bp : M.wg_barriers) bar_to_membar.insert(bp);
        }
    }

    if (bar_to_membar.empty()) return false;

    std::vector<uint32_t> out;
    out.reserve(spv.size());
    for (size_t h = 0; h < 5; ++h) out.push_back(spv[h]);
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        if (drop_positions.count(p)) {
            // drop OpSelectionMerge
        } else if (branch_to_then.count(p)) {
            out.push_back(sm_spv::make_op(2u, sm_spv::OpBranch)); // OpBranch %then_lbl
            out.push_back(branch_to_then[p]);
        } else if (bar_to_membar.count(p) && wc == 4u) {
            out.push_back(sm_spv::make_op(3u, sm_spv::OpMemoryBarrier)); // OpMemoryBarrier %mem %sem
            out.push_back(spv[p + 2]);
            out.push_back(spv[p + 3]);
        } else {
            out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        }
        p += wc;
    }
    spv.swap(out);
    return true;
}

// Lower multisampled OpTypeImage (MS=1) and all multisample image ops to single-sampled (MS=0).
// For 2D non-arrayed MSAA images, SmRast-VK spatially packs 4x (or 2x) samples into a (2W x 2H)
// single-sampled image where logical texel (x, y) sample s maps to physical ((x<<1)|(s&1), (y<<1)|((s>>1)&1)).
// Unless SMRAST_NO_MSAA4 is set, OpImageFetch/OpImageQuerySize/OpImageQuerySamples are remapped exactly.
bool sm_lower_msaa_image_to_1x_ex(std::vector<uint32_t>& spv, bool enable_spatial_pack) {
    if (spv.size() < 5 || spv[0] != sm_spv::kMagicNumber) return false;
    const bool kNoMsaa4 = !enable_spatial_pack;

    auto make_img_key = [](const std::vector<uint32_t>& s, size_t p, uint32_t wc) -> std::string {
        // Key by (sampled_ty, dim, depth, arrayed, MS=0, sampled, fmt, optional_access)
        std::string k;
        k.reserve(36);
        for (uint32_t i = 2; i < wc; ++i) {
            uint32_t w = (i == 6u) ? 0u : s[p + i];
            k.append((const char*)&w, 4);
        }
        return k;
    };

    std::unordered_map<std::string, uint32_t> ms0_img_by_key;
    std::unordered_set<uint32_t> ms_img_types;
    std::unordered_set<uint32_t> ms_2d_img_types;
    std::unordered_set<uint32_t> ms_sampled1_img_types;
    std::unordered_map<uint32_t, uint32_t> img_type_remap; // dropped duplicate MS=1 OpTypeImage -> existing MS=0 id
    std::unordered_map<uint32_t, uint32_t> ptr_pointee;
    std::unordered_map<uint32_t, uint32_t> vec_elem_type;
    std::unordered_map<uint32_t, uint32_t> vec_len;
    std::unordered_map<uint32_t, uint32_t> val_type;
    std::unordered_map<uint64_t, uint32_t> const_map; // ((uint64_t)ty << 32) | val -> id
    uint32_t i32_type_id = 0, u32_type_id = 0;
    size_t first_func_pos = spv.size();

    std::unordered_map<uint32_t, uint32_t> sampled_img_by_img;

    // Single forward pre-pass: keep the EARLIEST OpTypeImage in module order for each
    // (MS=0-normalized) key so def-before-use SSA dominance is preserved even when
    // an MS=1 OpTypeImage is declared before an otherwise-identical MS=0 OpTypeImage!
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return false;
        if (op == sm_spv::OpFunction && first_func_pos == spv.size()) first_func_pos = p;
        if (op == sm_spv::OpTypeImage && wc >= 9u) {
            uint32_t tid = spv[p + 1];
            if (spv[p + 6] == 1u) {
                ms_img_types.insert(tid);
                if (spv[p + 3] == sm_spv::Dim2D && spv[p + 5] == 0u) ms_2d_img_types.insert(tid);
                if (spv[p + 7] == 1u) ms_sampled1_img_types.insert(tid);
            }
            if (spv[p + 6] == 0u || spv[p + 6] == 1u) {
                std::string key = make_img_key(spv, p, wc);
                auto it = ms0_img_by_key.find(key);
                if (it != ms0_img_by_key.end()) {
                    img_type_remap[tid] = it->second;
                } else {
                    ms0_img_by_key[key] = tid;
                }
            }
        } else if (op == sm_spv::OpTypeSampledImage && wc == 3u) {
            uint32_t sid = spv[p + 1];
            uint32_t img_id = spv[p + 2];
            auto rit = img_type_remap.find(img_id);
            if (rit != img_type_remap.end()) img_id = rit->second;
            auto sit = sampled_img_by_img.find(img_id);
            if (sit != sampled_img_by_img.end()) {
                img_type_remap[sid] = sit->second;
            } else {
                sampled_img_by_img[img_id] = sid;
            }
        } else if (op == sm_spv::OpTypeInt && wc == 4u && spv[p + 2] == 32u) {
            if (spv[p + 3] == 1u && i32_type_id == 0) i32_type_id = spv[p + 1];
            if (spv[p + 3] == 0u && u32_type_id == 0) u32_type_id = spv[p + 1];
        } else if (op == sm_spv::OpTypeVector && wc == 4u) {
            vec_elem_type[spv[p + 1]] = spv[p + 2];
            vec_len[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpTypePointer && wc == 4u) {
            ptr_pointee[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpConstant && wc == 4u) {
            const_map[((uint64_t)spv[p + 1] << 32) | (uint64_t)spv[p + 3]] = spv[p + 2];
            val_type[spv[p + 2]] = spv[p + 1];
        } else if (wc >= 3u && (op == sm_spv::OpUndef || op == sm_spv::OpExtInst ||
                                (op >= sm_spv::OpConstantComposite && op <= sm_spv::OpConstantNull) ||
                                (op >= sm_spv::OpSpecConstant && op <= sm_spv::OpSpecConstantOp) ||
                                op == sm_spv::OpFunctionParameter || op == sm_spv::OpFunctionCall ||
                                op == sm_spv::OpVariable || op == sm_spv::OpImageTexelPointer || op == sm_spv::OpLoad ||
                                (op >= sm_spv::OpAccessChain && op <= sm_spv::OpArrayLength) ||
                                (op >= sm_spv::OpVectorExtractDynamic && op <= sm_spv::OpImageQuerySamples && op != sm_spv::OpImageWrite) ||
                                (op >= sm_spv::OpConvertFToU && op <= sm_spv::OpDPdx) ||
                                op == sm_spv::OpPhi ||
                                (op >= sm_spv::OpImageSparseSampleImplicitLod && op <= sm_spv::OpImageSparseRead))) {
            val_type[spv[p + 2]] = spv[p + 1];
        }
        p += wc;
    }

    if (ms_img_types.empty()) return false;

    auto remap_ty = [&](uint32_t id) -> uint32_t {
        auto it = img_type_remap.find(id);
        return (it != img_type_remap.end()) ? it->second : id;
    };

    uint32_t next_id = spv[3];
    std::vector<uint32_t> extra_decls;
    auto get_or_make_int_type = [&]() -> uint32_t {
        if (i32_type_id) return i32_type_id;
        if (u32_type_id) return u32_type_id;
        i32_type_id = next_id++;
        extra_decls.push_back(sm_spv::make_op(4u, sm_spv::OpTypeInt));
        extra_decls.push_back(i32_type_id);
        extra_decls.push_back(32u);
        extra_decls.push_back(1u);
        return i32_type_id;
    };
    auto get_or_make_const = [&](uint32_t ty_id, uint32_t val) -> uint32_t {
        uint64_t key = ((uint64_t)ty_id << 32) | (uint64_t)val;
        auto it = const_map.find(key);
        if (it != const_map.end()) return it->second;
        uint32_t cid = next_id++;
        const_map[key] = cid;
        extra_decls.push_back(sm_spv::make_op(4u, sm_spv::OpConstant));
        extra_decls.push_back(ty_id);
        extra_decls.push_back(cid);
        extra_decls.push_back(val);
        return cid;
    };
    auto img_op_bit_words = [](uint32_t bit) -> uint32_t {
        if (bit == sm_spv::ImgOpGradMask) return 2u;
        if (bit == sm_spv::ImgOpBiasMask || bit == sm_spv::ImgOpLodMask ||
            bit == sm_spv::ImgOpConstOffsetMask || bit == sm_spv::ImgOpOffsetMask ||
            bit == sm_spv::ImgOpConstOffsetsMask || bit == sm_spv::ImgOpSampleMask ||
            bit == sm_spv::ImgOpMinLodMask || bit == sm_spv::ImgOpMakeTexelAvailableMask ||
            bit == sm_spv::ImgOpMakeTexelVisibleMask || bit == sm_spv::ImgOpOffsetsMask) return 1u;
        return 0u;
    };
    auto emit_msaa4_coord = [&](std::vector<uint32_t>& dst, uint32_t coord_id, uint32_t sample_id) -> uint32_t {
        auto ctit = val_type.find(coord_id);
        if (ctit == val_type.end()) return coord_id;
        uint32_t coord_ty = ctit->second;
        auto etit = vec_elem_type.find(coord_ty);
        auto vlit = vec_len.find(coord_ty);
        if (etit == vec_elem_type.end() || vlit == vec_len.end() || vlit->second < 2u) return coord_id;
        uint32_t elem_ty = etit->second;
        uint32_t vlen = vlit->second;
        uint32_t c1 = get_or_make_const(elem_ty, 1u);

        uint32_t cx = next_id++, cy = next_id++;
        dst.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeExtract)); dst.push_back(elem_ty); dst.push_back(cx); dst.push_back(coord_id); dst.push_back(0u);
        dst.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeExtract)); dst.push_back(elem_ty); dst.push_back(cy); dst.push_back(coord_id); dst.push_back(1u);
        uint32_t cx2 = next_id++, cy2 = next_id++;
        dst.push_back(sm_spv::make_op(5u, sm_spv::OpShiftLeftLogical)); dst.push_back(elem_ty); dst.push_back(cx2); dst.push_back(cx); dst.push_back(c1);
        dst.push_back(sm_spv::make_op(5u, sm_spv::OpShiftLeftLogical)); dst.push_back(elem_ty); dst.push_back(cy2); dst.push_back(cy); dst.push_back(c1);

        uint32_t nx = cx2, ny = cy2;
        if (sample_id != 0u) {
            uint32_t s_val = sample_id;
            auto stit = val_type.find(sample_id);
            if (stit != val_type.end() && stit->second != elem_ty) {
                s_val = next_id++;
                dst.push_back(sm_spv::make_op(4u, sm_spv::OpBitcast)); dst.push_back(elem_ty); dst.push_back(s_val); dst.push_back(sample_id);
            }
            uint32_t sx = next_id++, s_hi = next_id++, sy = next_id++;
            dst.push_back(sm_spv::make_op(5u, sm_spv::OpBitwiseAnd));        dst.push_back(elem_ty); dst.push_back(sx);   dst.push_back(s_val); dst.push_back(c1);
            dst.push_back(sm_spv::make_op(5u, sm_spv::OpShiftRightLogical)); dst.push_back(elem_ty); dst.push_back(s_hi); dst.push_back(s_val); dst.push_back(c1);
            dst.push_back(sm_spv::make_op(5u, sm_spv::OpBitwiseAnd));        dst.push_back(elem_ty); dst.push_back(sy);   dst.push_back(s_hi);  dst.push_back(c1);
            nx = next_id++; ny = next_id++;
            dst.push_back(sm_spv::make_op(5u, sm_spv::OpBitwiseOr)); dst.push_back(elem_ty); dst.push_back(nx); dst.push_back(cx2); dst.push_back(sx);
            dst.push_back(sm_spv::make_op(5u, sm_spv::OpBitwiseOr)); dst.push_back(elem_ty); dst.push_back(ny); dst.push_back(cy2); dst.push_back(sy);
        }
        std::vector<uint32_t> comps = { nx, ny };
        for (uint32_t k = 2u; k < vlen; ++k) {
            uint32_t ck = next_id++;
            dst.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeExtract)); dst.push_back(elem_ty); dst.push_back(ck); dst.push_back(coord_id); dst.push_back(k);
            comps.push_back(ck);
        }
        uint32_t ncoord = next_id++;
        dst.push_back(sm_spv::make_op(3u + vlen, sm_spv::OpCompositeConstruct));
        dst.push_back(coord_ty);
        dst.push_back(ncoord);
        for (uint32_t cid : comps) dst.push_back(cid);
        return ncoord;
    };

    // Build pre-function section and function-body section separately so any newly
    // created OpTypeInt / OpConstant lands cleanly right before first OpFunction.
    std::vector<uint32_t> head, body;
    head.reserve(first_func_pos + 16);
    body.reserve(spv.size() - first_func_pos + 128);
    for (size_t h = 0; h < 5; ++h) head.push_back(spv[h]);

    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        std::vector<uint32_t>& dst = (p < first_func_pos) ? head : body;

        if ((op == sm_spv::OpName || op == sm_spv::OpDecorate || op == sm_spv::OpDecorateId || op == sm_spv::OpDecorateString) &&
            wc >= 2u && img_type_remap.count(spv[p + 1])) {
            // Drop OpName / OpDecorate targeting a deduplicated OpTypeImage
        } else if (op == sm_spv::OpTypeImage && wc >= 9u) {
            if (!img_type_remap.count(spv[p + 1])) {
                size_t base = dst.size();
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
                if (dst[base + 6] == 1u) dst[base + 6] = 0u; // Flip MS = 1 -> MS = 0
            }
        } else if (op == sm_spv::OpTypeSampledImage && wc >= 3u) {
            if (!img_type_remap.count(spv[p + 1])) {
                size_t base = dst.size();
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
                dst[base + 2] = remap_ty(dst[base + 2]);
            }
        } else if ((op == sm_spv::OpTypeArray || op == sm_spv::OpTypeRuntimeArray) && wc >= 3u) {
            size_t base = dst.size();
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            dst[base + 2] = remap_ty(dst[base + 2]);
        } else if ((op == sm_spv::OpTypeStruct || op == sm_spv::OpTypeFunction) && wc >= 3u) {
            size_t base = dst.size();
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            for (uint32_t k = 2; k < wc; ++k) dst[base + k] = remap_ty(dst[base + k]);
        } else if (op == sm_spv::OpTypePointer && wc == 4u) {
            size_t base = dst.size();
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            dst[base + 3] = remap_ty(dst[base + 3]);
        } else if (op == sm_spv::OpImageQuerySize && wc == 4u) {
            auto it = val_type.find(spv[p + 3]);
            bool is_ms_s1 = (it != val_type.end() && ms_sampled1_img_types.count(it->second) != 0u);
            bool is_ms_2d = (!kNoMsaa4 && it != val_type.end() && ms_2d_img_types.count(it->second) != 0u);
            if (is_ms_2d) {
                uint32_t rt = spv[p + 1], res = spv[p + 2];
                auto etit = vec_elem_type.find(rt);
                auto vlit = vec_len.find(rt);
                if (etit != vec_elem_type.end() && vlit != vec_len.end() && vlit->second == 2u) {
                    uint32_t raw_id = next_id++;
                    if (is_ms_s1) {
                        uint32_t z_id = get_or_make_const(get_or_make_int_type(), 0u);
                        dst.push_back(sm_spv::make_op(5u, sm_spv::OpImageQuerySizeLod)); dst.push_back(rt); dst.push_back(raw_id); dst.push_back(spv[p + 3]); dst.push_back(z_id);
                    } else {
                        dst.push_back(sm_spv::make_op(4u, sm_spv::OpImageQuerySize)); dst.push_back(rt); dst.push_back(raw_id); dst.push_back(spv[p + 3]);
                    }
                    uint32_t elem_ty = etit->second;
                    uint32_t c1 = get_or_make_const(elem_ty, 1u);
                    uint32_t rx = next_id++, ry = next_id++, sx = next_id++, sy = next_id++;
                    dst.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeExtract));  dst.push_back(elem_ty); dst.push_back(rx); dst.push_back(raw_id); dst.push_back(0u);
                    dst.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeExtract));  dst.push_back(elem_ty); dst.push_back(ry); dst.push_back(raw_id); dst.push_back(1u);
                    dst.push_back(sm_spv::make_op(5u, sm_spv::OpShiftRightLogical)); dst.push_back(elem_ty); dst.push_back(sx); dst.push_back(rx);     dst.push_back(c1);
                    dst.push_back(sm_spv::make_op(5u, sm_spv::OpShiftRightLogical)); dst.push_back(elem_ty); dst.push_back(sy); dst.push_back(ry);     dst.push_back(c1);
                    dst.push_back(sm_spv::make_op(5u, sm_spv::OpCompositeConstruct)); dst.push_back(rt);     dst.push_back(res); dst.push_back(sx);    dst.push_back(sy);
                } else if (is_ms_s1) {
                    uint32_t z_id = get_or_make_const(get_or_make_int_type(), 0u);
                    dst.push_back(sm_spv::make_op(5u, sm_spv::OpImageQuerySizeLod)); dst.push_back(rt); dst.push_back(res); dst.push_back(spv[p + 3]); dst.push_back(z_id);
                } else {
                    dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
                }
            } else if (is_ms_s1) {
                uint32_t z_id = get_or_make_const(get_or_make_int_type(), 0u);
                dst.push_back(sm_spv::make_op(5u, sm_spv::OpImageQuerySizeLod));
                dst.push_back(spv[p + 1]);
                dst.push_back(spv[p + 2]);
                dst.push_back(spv[p + 3]);
                dst.push_back(z_id);
            } else {
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            }
        } else if (op == sm_spv::OpImageQuerySamples && wc == 4u) {
            auto it = val_type.find(spv[p + 3]);
            bool is_ms_2d = (!kNoMsaa4 && it != val_type.end() && ms_2d_img_types.count(it->second) != 0u);
            uint32_t cn = get_or_make_const(spv[p + 1], is_ms_2d ? 4u : 1u);
            dst.push_back(sm_spv::make_op(4u, sm_spv::OpCopyObject));
            dst.push_back(spv[p + 1]);
            dst.push_back(spv[p + 2]);
            dst.push_back(cn);
        } else if (op == sm_spv::OpImageTexelPointer && wc == 6u) {
            bool is_ms_ptr = false;
            auto it = val_type.find(spv[p + 3]);
            if (it != val_type.end()) {
                auto pit = ptr_pointee.find(it->second);
                if (pit != ptr_pointee.end() && ms_img_types.count(pit->second)) is_ms_ptr = true;
            }
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            if (is_ms_ptr) {
                auto sit = val_type.find(spv[p + 5]);
                uint32_t sty = (sit != val_type.end()) ? sit->second : get_or_make_int_type();
                dst[dst.size() - 1] = get_or_make_const(sty, 0u);
            }
        } else if ((op == sm_spv::OpImageFetch || op == sm_spv::OpImageSparseFetch) && wc >= 5u) {
            auto it = val_type.find(spv[p + 3]);
            bool is_ms_2d = (!kNoMsaa4 && it != val_type.end() && ms_2d_img_types.count(it->second) != 0u);
            bool is_ms = (it != val_type.end() && ms_img_types.count(it->second)) ||
                         (wc > 5u && (spv[p + 5] & sm_spv::ImgOpSampleMask) != 0u);
            if (is_ms) {
                uint32_t old_mask = (wc > 5u) ? spv[p + 5] : 0u;
                uint32_t new_mask = (old_mask & ~sm_spv::ImgOpSampleMask) | sm_spv::ImgOpLodMask; // Drop Sample, ensure Lod=0
                uint32_t z_id = get_or_make_const(get_or_make_int_type(), 0u);
                uint32_t sample_id = 0u;
                std::vector<uint32_t> ops;
                size_t cur = p + 6;
                for (uint32_t b = 0; b < 32; ++b) {
                    uint32_t bit = 1u << b;
                    if (old_mask & bit) {
                        uint32_t nw = img_op_bit_words(bit);
                        if (bit == sm_spv::ImgOpSampleMask) {
                            if (nw >= 1u && cur < p + wc) sample_id = spv[cur];
                            cur += nw; // Strip Sample operand word
                        } else {
                            for (uint32_t k = 0; k < nw && cur < p + wc; ++k) ops.push_back(spv[cur++]);
                        }
                    } else if (bit == sm_spv::ImgOpLodMask) {
                        ops.push_back(z_id);
                    }
                }
                while (cur < p + wc) ops.push_back(spv[cur++]);
                uint32_t eff_coord = is_ms_2d ? emit_msaa4_coord(dst, spv[p + 4], sample_id) : spv[p + 4];
                uint32_t nwc = 6u + (uint32_t)ops.size();
                dst.push_back(sm_spv::make_op(nwc, op));
                dst.push_back(spv[p + 1]);
                dst.push_back(spv[p + 2]);
                dst.push_back(spv[p + 3]);
                dst.push_back(eff_coord);
                dst.push_back(new_mask);
                dst.insert(dst.end(), ops.begin(), ops.end());
            } else {
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            }
        } else if ((op == sm_spv::OpImageRead || op == sm_spv::OpImageSparseRead || op == sm_spv::OpImageWrite) && wc >= 5u) {
            uint32_t midx = (op == sm_spv::OpImageWrite) ? 4u : 5u;
            uint32_t img_idx = (op == sm_spv::OpImageWrite) ? 1u : 3u;
            uint32_t coord_idx = (op == sm_spv::OpImageWrite) ? 2u : 4u;
            auto it = val_type.find(spv[p + img_idx]);
            bool is_ms_2d = (!kNoMsaa4 && it != val_type.end() && ms_2d_img_types.count(it->second) != 0u);
            if ((wc > midx && (spv[p + midx] & sm_spv::ImgOpSampleMask) != 0u) || is_ms_2d) {
                uint32_t old_mask = (wc > midx) ? spv[p + midx] : 0u;
                uint32_t new_mask = old_mask & ~sm_spv::ImgOpSampleMask;
                uint32_t sample_id = 0u;
                std::vector<uint32_t> ops;
                size_t cur = p + midx + 1;
                for (uint32_t b = 0; b < 32; ++b) {
                    uint32_t bit = 1u << b;
                    if (old_mask & bit) {
                        uint32_t nw = img_op_bit_words(bit);
                        if (bit == sm_spv::ImgOpSampleMask) {
                            if (nw >= 1u && cur < p + wc) sample_id = spv[cur];
                            cur += nw; // Strip Sample operand word
                        } else {
                            for (uint32_t k = 0; k < nw && cur < p + wc; ++k) ops.push_back(spv[cur++]);
                        }
                    }
                }
                while (cur < p + wc) ops.push_back(spv[cur++]);
                uint32_t eff_coord = is_ms_2d ? emit_msaa4_coord(dst, spv[p + coord_idx], sample_id) : spv[p + coord_idx];
                if (new_mask == 0u && ops.empty()) {
                    dst.push_back(sm_spv::make_op(midx, op));
                    for (uint32_t k = 1; k < midx; ++k) dst.push_back((k == coord_idx) ? eff_coord : spv[p + k]);
                } else {
                    uint32_t nwc = midx + 1u + (uint32_t)ops.size();
                    dst.push_back(sm_spv::make_op(nwc, op));
                    for (uint32_t k = 1; k < midx; ++k) dst.push_back((k == coord_idx) ? eff_coord : spv[p + k]);
                    dst.push_back(new_mask);
                    dst.insert(dst.end(), ops.begin(), ops.end());
                }
            } else {
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            }
        } else {
            size_t base = dst.size();
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            // Remap Result Type for any value-producing op that can yield an OpTypeImage
            if (wc >= 3u && (op == sm_spv::OpUndef || op == sm_spv::OpConstantComposite ||
                             op == sm_spv::OpFunctionParameter || op == sm_spv::OpFunctionCall ||
                             op == sm_spv::OpLoad || op == sm_spv::OpSampledImage ||
                             op == sm_spv::OpCompositeExtract || op == sm_spv::OpCopyObject ||
                             op == sm_spv::OpImage || op == sm_spv::OpSelect || op == sm_spv::OpPhi)) {
                dst[base + 1] = remap_ty(dst[base + 1]);
            }
        }
        p += wc;
    }

    head[3] = next_id;
    head.insert(head.end(), extra_decls.begin(), extra_decls.end());
    head.insert(head.end(), body.begin(), body.end());
    spv.swap(head);
    return true;
}

bool sm_lower_msaa_image_to_1x(std::vector<uint32_t>& spv) {
    return sm_lower_msaa_image_to_1x_ex(spv, !sm_config().no_msaa4);
}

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
    if (spv.size() < 5u || spv.size() > 2048u || spv[0] != SM_SPIRV_MAGIC) return false;
    // Full interprocedural side-effect analysis (SSBO/BDA/image writes, atomics): NEVER duplicate side effects per tile!
    if (sm_analyze_fragment_spirv(spv).has_side_effects()) return false;
    size_t p = 5u;
    while (p < spv.size()) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) return false;
        // Reject texture/image reads in VS so we never multiply VS texture samples across screen tiles
        if ((op >= sm_spv::OpImageSampleImplicitLod && op <= sm_spv::OpImageWrite) ||
            (op >= sm_spv::OpImageSparseSampleImplicitLod && op <= sm_spv::OpImageSparseRead)) return false;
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
        if ((op == sm_spv::OpConstant || op == sm_spv::OpSpecConstant) && wc == 4u) {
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

// ============================================================================
// Universal SPIR-V Instance-ID Extraction & Inline MRT Appender (Track A)
// ============================================================================

bool sm_spirv_max_io_location(const std::vector<uint32_t>& spv, bool is_output, uint32_t& out_max_loc) {
    out_max_loc = 0xFFFFFFFFu;
    if (!sm_spirv_validate_stream(spv)) return false;
    const uint32_t target_sc = is_output ? sm_spv::StorageClassOutput : sm_spv::StorageClassInput;
    std::unordered_set<uint32_t> target_vars;
    std::unordered_map<uint32_t, uint32_t> var_loc;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpVariable && wc >= 4u && spv[p + 3] == target_sc) {
            target_vars.insert(spv[p + 2]);
        } else if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationLocation) {
            var_loc[spv[p + 1]] = spv[p + 3];
        }
        p += wc;
    }
    uint32_t max_loc = 0xFFFFFFFFu;
    for (uint32_t vid : target_vars) {
        auto it = var_loc.find(vid);
        if (it != var_loc.end()) {
            if (max_loc == 0xFFFFFFFFu || it->second > max_loc) max_loc = it->second;
        }
    }
    out_max_loc = max_loc;
    return true;
}

SmSpirvFsNormalInfo sm_spirv_detect_fs_normal_mrt(const std::vector<uint32_t>& spv) {
    SmSpirvFsNormalInfo info{};
    if (!sm_spirv_validate_stream(spv)) return info;

    constexpr uint32_t kExecModelFragment   = 4u;
    constexpr uint32_t kOpExtInstImport     = 11u;
    constexpr uint32_t kOpExtInst           = 12u;
    constexpr uint32_t kOpFMul              = 133u;
    constexpr uint32_t kOpFAdd              = 129u;
    constexpr uint32_t kOpFSub              = 131u;
    constexpr uint32_t kOpFDiv              = 136u;
    constexpr uint32_t kOpVectorTimesScalar = 142u;
    constexpr uint32_t kOpDot               = 148u;
    constexpr uint32_t kOpConvertFToU       = 109u;
    constexpr uint32_t kOpConvertUToF       = 112u;
    constexpr uint32_t kOpShiftRightLogical = 194u;
    constexpr uint32_t kOpShiftLeftLogical  = 196u;
    constexpr uint32_t kOpBitwiseAnd        = 199u;
    constexpr uint32_t kGlslFAbs            = 4u;
    constexpr uint32_t kGlslFloor           = 8u;
    constexpr uint32_t kGlslFract           = 10u;
    constexpr uint32_t kGlslPow             = 26u;
    constexpr uint32_t kGlslExp2            = 29u;
    constexpr uint32_t kGlslLog2            = 30u;
    constexpr uint32_t kGlslInverseSqrt     = 32u;
    constexpr uint32_t kGlslFma             = 50u;
    constexpr uint32_t kGlslCross           = 68u;
    constexpr uint32_t kGlslNormalize       = 69u;

    uint32_t main_func_id = 0u, glsl_ext_id = 0u;
    std::unordered_set<uint32_t> f32_types;
    std::unordered_map<uint32_t, float> const_f32;
    std::unordered_map<uint32_t, uint32_t> var_sc, loc_dec;
    std::unordered_map<uint32_t, uint32_t> out_var_loc;
    struct DefNode {
        uint32_t op = 0u;
        uint32_t ext_op = 0u;
        uint32_t args[4]{};
        uint32_t nargs = 0u;
    };
    std::unordered_map<uint32_t, DefNode> defs;
    std::unordered_map<uint32_t, uint32_t> ptr_to_loc;
    std::unordered_map<uint32_t, uint32_t> local_var_last_val;
    std::vector<uint32_t> stored_vals[8];

    bool in_main = false;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 1] == kExecModelFragment && main_func_id == 0u) {
            main_func_id = spv[p + 2];
        } else if (op == kOpExtInstImport && wc >= 3u) {
            const char* nm = reinterpret_cast<const char*>(&spv[p + 2]);
            if (std::strcmp(nm, "GLSL.std.450") == 0) glsl_ext_id = spv[p + 1];
        } else if (op == sm_spv::OpTypeFloat && wc >= 3u && spv[p + 2] == 32u) {
            f32_types.insert(spv[p + 1]);
        } else if (op == sm_spv::OpConstant && wc >= 4u && f32_types.count(spv[p + 1])) {
            float fv = 0.0f;
            std::memcpy(&fv, &spv[p + 3], 4);
            const_f32[spv[p + 2]] = fv;
        } else if (op == sm_spv::OpConstantComposite && wc >= 5u) {
            auto c0 = const_f32.find(spv[p + 3]);
            if (c0 != const_f32.end()) {
                bool all_same = true;
                for (uint32_t k = 4u; k < wc; ++k) {
                    auto ck = const_f32.find(spv[p + k]);
                    if (ck == const_f32.end() || std::fabs(ck->second - c0->second) > 1e-4f) { all_same = false; break; }
                }
                if (all_same) const_f32[spv[p + 2]] = c0->second;
            }
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            var_sc[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationLocation) {
            loc_dec[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpFunction && wc >= 3u) {
            if (out_var_loc.empty()) {
                for (const auto& kv : var_sc) {
                    if (kv.second == sm_spv::StorageClassOutput) {
                        auto lit = loc_dec.find(kv.first);
                        if (lit != loc_dec.end() && lit->second < 8u) {
                            out_var_loc[kv.first] = lit->second;
                            ptr_to_loc[kv.first] = lit->second;
                        }
                    }
                }
            }
            in_main = (spv[p + 2] == main_func_id);
        } else if (op == sm_spv::OpFunctionEnd) {
            in_main = false;
        } else if (in_main) {
            if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 4u) {
                auto pit = ptr_to_loc.find(spv[p + 3]);
                if (pit != ptr_to_loc.end()) ptr_to_loc[spv[p + 2]] = pit->second;
            } else if (op == sm_spv::OpStore && wc >= 3u) {
                auto pit = ptr_to_loc.find(spv[p + 1]);
                if (pit != ptr_to_loc.end() && pit->second < 8u && stored_vals[pit->second].size() < 16u) {
                    stored_vals[pit->second].push_back(spv[p + 2]);
                } else {
                    local_var_last_val[spv[p + 1]] = spv[p + 2];
                }
            } else if (op == sm_spv::OpLoad && wc >= 4u) {
                auto lit = local_var_last_val.find(spv[p + 3]);
                if (lit != local_var_last_val.end()) {
                    DefNode dn{};
                    dn.op = sm_spv::OpLoad;
                    dn.args[0] = lit->second;
                    dn.nargs = 1u;
                    defs[spv[p + 2]] = dn;
                }
            } else if (op == kOpExtInst && wc >= 5u && spv[p + 3] == glsl_ext_id) {
                DefNode dn{};
                dn.op = op;
                dn.ext_op = spv[p + 4];
                for (uint32_t k = 5u; k < wc && dn.nargs < 4u; ++k) dn.args[dn.nargs++] = spv[p + k];
                defs[spv[p + 2]] = dn;
            } else if (wc >= 4u && (op == kOpFMul || op == kOpFAdd || op == kOpFSub || op == kOpFDiv ||
                                    op == kOpVectorTimesScalar || op == kOpDot ||
                                    op == kOpConvertFToU || op == kOpConvertUToF ||
                                    op == kOpShiftRightLogical || op == kOpShiftLeftLogical || op == kOpBitwiseAnd ||
                                    op == sm_spv::OpCompositeConstruct || op == sm_spv::OpCompositeExtract)) {
                if (op == sm_spv::OpCompositeConstruct && wc >= 5u) {
                    auto c0 = const_f32.find(spv[p + 3]);
                    if (c0 != const_f32.end()) {
                        bool all_same = true;
                        for (uint32_t k = 4u; k < wc; ++k) {
                            auto ck = const_f32.find(spv[p + k]);
                            if (ck == const_f32.end() || std::fabs(ck->second - c0->second) > 1e-4f) { all_same = false; break; }
                        }
                        if (all_same) const_f32[spv[p + 2]] = c0->second;
                    }
                }
                DefNode dn{};
                dn.op = op;
                uint32_t end_k = (op == sm_spv::OpCompositeExtract) ? 4u : wc;
                for (uint32_t k = 3u; k < end_k && dn.nargs < 4u; ++k) dn.args[dn.nargs++] = spv[p + k];
                defs[spv[p + 2]] = dn;
            }
        }
        p += wc;
    }
    if (main_func_id == 0u) return info;

    auto is_near = [&](uint32_t id, float target, float tol = 1e-3f) -> bool {
        auto it = const_f32.find(id);
        return it != const_f32.end() && std::fabs(it->second - target) <= tol;
    };

    int32_t best_loc = -1;
    int32_t best_score = 0;
    bool best_oct = false;

    for (uint32_t loc = 0u; loc < 8u; ++loc) {
        if (stored_vals[loc].empty()) continue;
        std::unordered_set<uint32_t> vis;
        std::vector<std::pair<uint32_t, uint32_t>> q;
        for (uint32_t v : stored_vals[loc]) {
            if (vis.insert(v).second) q.push_back({v, 0u});
        }
        uint32_t half_mul_add_cnt = 0u;
        uint32_t norm_ops_cnt = 0u;
        uint32_t oct_div_cnt = 0u, oct_abs_cnt = 0u;
        auto mul_chain_has_half = [&](auto& self, uint32_t id, uint32_t hops) -> bool {
            if (is_near(id, 0.5f)) return true;
            if (hops == 0u) return false;
            auto oit = defs.find(id);
            if (oit == defs.end()) return false;
            const DefNode& od = oit->second;
            if ((od.op == kOpFMul || od.op == kOpVectorTimesScalar) && od.nargs == 2u) {
                return self(self, od.args[0], hops - 1u) || self(self, od.args[1], hops - 1u);
            }
            return false;
        };
        bool has_log2 = false, has_exp2 = false, has_pow025 = false, has_pow_fn = false;
        bool has_nibble_pack = false, has_scale_2047 = false, has_int_bitpack = false;

        for (size_t qi = 0; qi < q.size() && vis.size() < 256u; ++qi) {
            uint32_t cur = q[qi].first;
            uint32_t depth = q[qi].second;
            auto dit = defs.find(cur);
            if (dit == defs.end()) continue;
            const DefNode& dn = dit->second;
            if (dn.op == kOpFAdd && dn.nargs == 2u) {
                if (depth <= 5u && (is_near(dn.args[0], 0.5f) || is_near(dn.args[1], 0.5f))) {
                    uint32_t other = is_near(dn.args[0], 0.5f) ? dn.args[1] : dn.args[0];
                    if (!is_near(other, 0.5f) && mul_chain_has_half(mul_chain_has_half, other, 4u)) {
                        half_mul_add_cnt++;
                    }
                }
            } else if (dn.op == kOpExtInst && dn.ext_op == kGlslFma && dn.nargs == 3u) {
                if (depth <= 5u && is_near(dn.args[2], 0.5f) &&
                    (mul_chain_has_half(mul_chain_has_half, dn.args[0], 3u) ||
                     mul_chain_has_half(mul_chain_has_half, dn.args[1], 3u))) {
                    half_mul_add_cnt++;
                }
            } else if (dn.op == kOpExtInst && (dn.ext_op == kGlslNormalize || dn.ext_op == kGlslInverseSqrt || dn.ext_op == kGlslCross)) {
                norm_ops_cnt++;
            } else if (dn.op == kOpDot) {
                norm_ops_cnt++;
            } else if (dn.op == kOpExtInst && dn.ext_op == kGlslLog2) {
                has_log2 = true;
            } else if (dn.op == kOpExtInst && dn.ext_op == kGlslExp2) {
                has_exp2 = true;
            } else if (dn.op == kOpExtInst && dn.ext_op == kGlslPow && dn.nargs == 2u) {
                has_pow_fn = true;
                if (is_near(dn.args[1], 0.25f)) has_pow025 = true;
            } else if (dn.op == kOpFMul && dn.nargs == 2u) {
                if (is_near(dn.args[0], 0.25f) || is_near(dn.args[1], 0.25f)) has_pow025 = true;
                if (is_near(dn.args[0], 2047.0f, 1.5f) || is_near(dn.args[1], 2047.0f, 1.5f) ||
                    is_near(dn.args[0], 4095.0f, 1.5f) || is_near(dn.args[1], 4095.0f, 1.5f)) has_scale_2047 = true;
                if (depth <= 6u && (is_near(dn.args[0], 0.0625f) || is_near(dn.args[1], 0.0625f))) has_nibble_pack = true;
            } else if (dn.op == kOpShiftRightLogical || dn.op == kOpBitwiseAnd) {
                if (depth <= 6u) has_int_bitpack = true;
            } else if (dn.op == kOpExtInst && (dn.ext_op == kGlslFract || dn.ext_op == kGlslFloor) && depth <= 5u) {
                if (has_scale_2047) has_nibble_pack = true;
            } else if (dn.op == kOpFDiv && depth <= 8u) {
                oct_div_cnt++;
            } else if (dn.op == kOpExtInst && dn.ext_op == kGlslFAbs && depth <= 8u) {
                oct_abs_cnt++;
            }
            if (depth < 14u) {
                for (uint32_t k = 0u; k < dn.nargs; ++k) {
                    if (vis.insert(dn.args[k]).second) q.push_back({dn.args[k], depth + 1u});
                }
            }
        }

        const bool is_vel_pack = (has_log2 && has_exp2 && has_pow025) ||
                                 (has_pow_fn && has_pow025 && (has_scale_2047 || has_int_bitpack)) ||
                                 (has_nibble_pack && has_scale_2047 && has_log2);
        info.is_packed_velocity[loc] = is_vel_pack;
        if (is_vel_pack) continue;

        int32_t score = 0;
        bool is_oct = false;
        if (half_mul_add_cnt >= 2u || (half_mul_add_cnt >= 1u && norm_ops_cnt >= 1u)) {
            score = 100 + (int32_t)std::min<uint32_t>(half_mul_add_cnt, 4u) * 10 + (int32_t)std::min<uint32_t>(norm_ops_cnt, 5u) * 5;
        } else if (norm_ops_cnt >= 2u && oct_div_cnt >= 1u && oct_abs_cnt >= 1u && (oct_div_cnt + oct_abs_cnt) >= 3u && !has_log2) {
            score = 65 + (int32_t)std::min<uint32_t>(norm_ops_cnt, 5u) * 4;
            is_oct = true;
        }
        if (score > best_score) {
            best_score = score;
            best_loc = (int32_t)loc;
            best_oct = is_oct;
        }
    }
    info.normal_loc = best_loc;
    info.is_octahedral = best_oct;
    return info;
}

bool sm_strip_glsl_local_precise_line(std::string& line) {
    const size_t n = line.size();
    size_t i = 0u;
    while (i < n && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    constexpr size_t kPreciseLen = 7u; // "precise"
    if (i + kPreciseLen >= n || line.compare(i, kPreciseLen, "precise") != 0) return false;
    size_t j = i + kPreciseLen;
    if (!std::isspace(static_cast<unsigned char>(line[j]))) return false;
    while (j < n && std::isspace(static_cast<unsigned char>(line[j]))) ++j;

    auto is_word = [](char ch) {
        return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_';
    };
    auto match_kw = [&](const char* kw, size_t len) -> bool {
        return j + len <= n && line.compare(j, len, kw) == 0 &&
               (j + len == n || !is_word(line[j + len]));
    };
    bool ok = match_kw("float", 5u) || match_kw("double", 6u);
    if (!ok && j < n) {
        size_t k = j;
        if (line[k] == 'd' || line[k] == 'i' || line[k] == 'u') ++k;
        if (k + 4u <= n && line.compare(k, 3u, "vec") == 0 &&
            (line[k + 3u] >= '2' && line[k + 3u] <= '4') &&
            (k + 4u == n || !is_word(line[k + 4u]))) {
            ok = true;
        }
    }
    if (!ok && j < n) {
        size_t k = j;
        if (line[k] == 'd') ++k;
        if (k + 4u <= n && line.compare(k, 3u, "mat") == 0 &&
            (line[k + 3u] >= '2' && line[k + 3u] <= '4')) {
            size_t end = k + 4u;
            if (end + 2u <= n && line[end] == 'x' &&
                (line[end + 1u] >= '2' && line[end + 1u] <= '4')) {
                end += 2u;
            }
            if (end == n || !is_word(line[end])) ok = true;
        }
    }
    if (!ok) return false;
    line.erase(i, j - i);
    return true;
}


bool sm_fold_nan_minmax(std::vector<uint32_t>& spv) {
    if (!sm_spirv_validate_stream(spv)) return false;
    const uint32_t bound = spv[3];
    if (bound == 0u || bound > 4000000u) return false;

    constexpr uint32_t kOpName = 5u, kOpMemberName = 6u, kOpLine = 8u, kOpNoLine = 317u;
    constexpr uint32_t kOpExtInstImport = 11u, kOpExtInst = 12u;
    constexpr uint32_t kOpTypeFloat = 22u, kOpTypeVector = 23u;
    constexpr uint32_t kOpConstant = 43u, kOpConstantComposite = 44u, kOpConstantNull = 46u;
    constexpr uint32_t kOpFunction = 54u, kOpFunctionEnd = 56u;
    constexpr uint32_t kOpDecorate = 71u, kOpDecorateId = 332u, kOpDecorateString = 5632u;
    constexpr uint32_t kOpIsNan = 156u;
    constexpr uint32_t kOpPhi = 245u, kOpLoopMerge = 246u, kOpSelectionMerge = 247u;
    constexpr uint32_t kOpLabel = 248u, kOpBranch = 249u, kOpBranchConditional = 250u, kOpSwitch = 251u;
    constexpr uint32_t kGlslFMin = 37u, kGlslFMax = 40u, kGlslNMin = 79u, kGlslNMax = 80u;

    uint32_t glsl_std = 0u;
    std::vector<uint8_t> float_width(bound, 0u); // 16/32/64 for scalar float or vec of float
    std::vector<uint8_t> non_nan_const(bound, 0u);
    std::vector<uint32_t> id_type(bound, 0u);
    std::vector<uint32_t> use_cnt(bound, 0u);
    std::vector<uint32_t> pred_cnt(bound, 0u);
    std::vector<uint32_t> merge_cnt(bound, 0u);
    std::vector<uint8_t> has_other_dec(bound, 0u);
    std::vector<uint8_t> has_no_contract(bound, 0u);
    std::vector<uint8_t> has_relaxed(bound, 0u);

    struct Inst { uint32_t off, wc, op; };
    std::vector<Inst> insts;
    insts.reserve(spv.size() / 4u + 16u);
    std::vector<int32_t> def_inst(bound, -1);


    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) return false;
        int32_t idx = (int32_t)insts.size();
        insts.push_back({(uint32_t)p, wc, op});
        const uint32_t* w = spv.data() + p;
        if (op == kOpExtInstImport && wc >= 6u) {
            if (w[2] == 0x4C534C47u && w[3] == 0x6474732Eu && w[4] == 0x3035342Eu && (w[5] & 0xFFu) == 0u) {
                glsl_std = w[1];
            }
        } else if (op == kOpTypeFloat && wc >= 3u && w[1] < bound) {
            if (w[2] == 16u || w[2] == 32u || w[2] == 64u) float_width[w[1]] = (uint8_t)w[2];
        } else if (op == kOpTypeVector && wc >= 4u && w[1] < bound && w[2] < bound) {
            float_width[w[1]] = float_width[w[2]];
        } else if (op == kOpConstant && wc >= 4u && w[1] < bound && w[2] < bound) {
            id_type[w[2]] = w[1];
            if (float_width[w[1]] != 0u) {
                if (float_width[w[1]] == 32u && ((w[3] & 0x7F800000u) != 0x7F800000u || (w[3] & 0x007FFFFFu) == 0u))
                    non_nan_const[w[2]] = 1u;
                else if (float_width[w[1]] == 16u && ((w[3] & 0x7C00u) != 0x7C00u || (w[3] & 0x03FFu) == 0u))
                    non_nan_const[w[2]] = 1u;
                else if (float_width[w[1]] == 64u && wc >= 5u && ((w[4] & 0x7FF00000u) != 0x7FF00000u || ((w[4] & 0x000FFFFFu) == 0u && w[3] == 0u)))
                    non_nan_const[w[2]] = 1u;
            }
        } else if (op == kOpConstantNull && wc == 3u && w[1] < bound && w[2] < bound) {
            id_type[w[2]] = w[1];
            if (float_width[w[1]] != 0u) non_nan_const[w[2]] = 1u;
        } else if (op == kOpConstantComposite && wc >= 4u && w[1] < bound && w[2] < bound) {
            id_type[w[2]] = w[1];
            if (float_width[w[1]] != 0u) {
                bool ok = true;
                for (uint32_t k = 3u; k < wc; ++k) if (w[k] >= bound || !non_nan_const[w[k]]) { ok = false; break; }
                if (ok) non_nan_const[w[2]] = 1u;
            }
        } else if (op == kOpDecorate && wc >= 3u && w[1] < bound) {
            if (w[2] == 42u) has_no_contract[w[1]] = 1u;
            else if (w[2] == 0u) has_relaxed[w[1]] = 1u;
            else has_other_dec[w[1]] = 1u;
        } else if ((op == kOpDecorateId || op == kOpDecorateString) && wc >= 2u && w[1] < bound) {
            has_other_dec[w[1]] = 1u;
        } else if (op == kOpIsNan && wc == 4u && w[2] < bound) {
            def_inst[w[2]] = idx;
            id_type[w[2]] = w[1];
        } else if (op == kOpExtInst && wc >= 5u && w[2] < bound) {
            def_inst[w[2]] = idx;
            id_type[w[2]] = w[1];
        } else if (op == kOpPhi && wc >= 3u && w[2] < bound) {
            def_inst[w[2]] = idx;
            id_type[w[2]] = w[1];
        } else if (op == kOpBranch && wc == 2u && w[1] < bound) {
            pred_cnt[w[1]]++;
        } else if (op == kOpBranchConditional && wc >= 4u) {
            if (w[2] < bound) pred_cnt[w[2]]++;
            if (w[3] < bound) pred_cnt[w[3]]++;
        } else if (op == kOpSwitch && wc >= 3u) {
            if (w[2] < bound) pred_cnt[w[2]]++;
            for (uint32_t k = 4u; k < wc; k += 2u) if (w[k] < bound) pred_cnt[w[k]]++;
        } else if (op == kOpSelectionMerge && wc >= 2u && w[1] < bound) {
            merge_cnt[w[1]]++;
        } else if (op == kOpLoopMerge && wc >= 3u) {
            if (w[1] < bound) merge_cnt[w[1]]++;
            if (w[2] < bound) merge_cnt[w[2]]++;
        }
        p += wc;
    }
    if (glsl_std == 0u) return false;

    // Conservative use count over all words in functions (excluding each instruction's own result ID).
    bool in_fn = false;
    for (const auto& ins : insts) {
        if (ins.op == kOpFunction) { in_fn = true; continue; }
        if (ins.op == kOpFunctionEnd) { in_fn = false; continue; }
        if (!in_fn || ins.op == kOpLabel || ins.op == kOpLine || ins.op == kOpNoLine) continue;
        const uint32_t* w = spv.data() + ins.off;
        uint32_t start = 1u;
        if (ins.op == kOpIsNan || ins.op == kOpPhi) start = 3u;
        else if (ins.op == kOpExtInst) start = 5u;
        for (uint32_t k = start; k < ins.wc; ++k) {
            if (w[k] < bound) use_cnt[w[k]]++;
        }
    }
    // Wait: other instructions (e.g. OpSelect, OpStore, OpCompositeConstruct) start operands at 3 or 1;
    // since we over-count only for non-result words, use_cnt[r] for r defined by OpExtInst or OpIsNan
    // can be inflated only by 1 on a literal integer equal to r (safe: skips folding) and NEVER under-counted
    // for SSA uses because r's only defining word is skipped above!

    // Parse basic blocks inside functions.
    struct Block {
        uint32_t lbl = 0u;
        std::vector<int32_t> ins; // indices into insts, excluding OpLabel
        bool alive = true;
        bool has_loop_merge = false;
    };
    std::vector<Block> blocks;
    std::vector<int32_t> lbl_to_blk(bound, -1);
    std::vector<int32_t> ins_to_blk(insts.size(), -1);
    int32_t cur_blk = -1;
    for (int32_t i = 0; i < (int32_t)insts.size(); ++i) {
        const auto& ins = insts[i];
        if (ins.op == kOpFunctionEnd) { cur_blk = -1; continue; }
        if (ins.op == kOpLabel && ins.wc == 2u && spv[ins.off + 1u] < bound) {
            cur_blk = (int32_t)blocks.size();
            blocks.push_back({spv[ins.off + 1u], {}, true, false});
            lbl_to_blk[spv[ins.off + 1u]] = cur_blk;
            ins_to_blk[i] = cur_blk;
        } else if (cur_blk >= 0) {
            blocks[cur_blk].ins.push_back(i);
            ins_to_blk[i] = cur_blk;
            if (ins.op == kOpLoopMerge) blocks[cur_blk].has_loop_merge = true;
        }
    }

    // Track per-block synthetic instructions added (as raw word arrays) and replaced/deleted markers.
    std::vector<uint8_t> inst_del(insts.size(), 0u);
    std::vector<std::vector<uint32_t>> extra_words;
    std::vector<uint8_t> id_deleted(bound, 0u);
    std::vector<std::pair<uint32_t, uint32_t>> copy_dec; // (src_r, dst_res)
    std::vector<uint32_t> blk_alias(bound, 0u); // label -> replacement label (union-find)
    for (uint32_t i = 0u; i < bound; ++i) blk_alias[i] = i;
    auto find_alias = [&](uint32_t id) -> uint32_t {
        if (id >= bound) return id;
        while (blk_alias[id] != id) { blk_alias[id] = blk_alias[blk_alias[id]]; id = blk_alias[id]; }
        return id;
    };

    // Represent each block's body as vector<int32_t>: >=0 = index into insts, <0 = -(extra_idx + 1).
    uint32_t folded = 0u;
    for (int32_t bi = 0; bi < (int32_t)blocks.size(); ++bi) {
        while (blocks[bi].alive) {
            auto& B = blocks[bi];
            // Strip any deleted tail markers
            if (B.ins.size() < 2u) break;
            int32_t i_br = B.ins[B.ins.size() - 1u];
            int32_t i_mg = B.ins[B.ins.size() - 2u];
            if (i_br < 0 || i_mg < 0) break;
            if (insts[i_mg].op != kOpSelectionMerge || insts[i_br].op != kOpBranchConditional) break;
            const uint32_t* w_mg = spv.data() + insts[i_mg].off;
            const uint32_t* w_br = spv.data() + insts[i_br].off;
            if (insts[i_mg].wc < 3u || insts[i_br].wc < 4u) break;
            uint32_t mlbl = w_mg[1];
            uint32_t cond = w_br[1], tlbl = w_br[2], flbl = w_br[3];
            if (mlbl >= bound || cond >= bound || tlbl >= bound || flbl >= bound) break;
            if (tlbl == flbl || tlbl == mlbl || flbl == mlbl) break;
            int32_t i_nan = def_inst[cond];
            if (i_nan < 0 || insts[i_nan].op != kOpIsNan) break;
            uint32_t x = spv[insts[i_nan].off + 3u];
            if (x >= bound) break;
            if (pred_cnt[tlbl] != 1u || pred_cnt[flbl] != 1u || merge_cnt[tlbl] != 0u || merge_cnt[flbl] != 0u) break;
            if (pred_cnt[mlbl] != 2u || merge_cnt[mlbl] != 1u) break;
            int32_t tb = lbl_to_blk[tlbl], fb = lbl_to_blk[flbl], mb = lbl_to_blk[mlbl];
            if (tb < 0 || fb < 0 || mb < 0 || tb == bi || fb == bi || mb == bi) break;
            if (!blocks[tb].alive || !blocks[fb].alive || !blocks[mb].alive) break;
            // tlbl (cond=true, i.e. isnan(x)) must be just `OpBranch %mlbl`
            if (blocks[tb].ins.size() != 1u || blocks[tb].ins[0] < 0) break;
            const auto& t_br = insts[blocks[tb].ins[0]];
            if (t_br.op != kOpBranch || spv[t_br.off + 1u] != mlbl) break;
            // flbl (cond=false, i.e. !isnan(x)) must be `r = OpExtInst FMin/FMax(x, y); OpBranch %mlbl`
            if (blocks[fb].ins.size() != 2u || blocks[fb].ins[0] < 0 || blocks[fb].ins[1] < 0) break;
            const auto& f_op = insts[blocks[fb].ins[0]];
            const auto& f_br = insts[blocks[fb].ins[1]];
            if (f_br.op != kOpBranch || spv[f_br.off + 1u] != mlbl) break;
            if (f_op.op != kOpExtInst || f_op.wc != 7u) break;
            const uint32_t* wf = spv.data() + f_op.off;
            if (wf[3] != glsl_std || (wf[4] != kGlslFMin && wf[4] != kGlslFMax)) break;
            uint32_t rtype = wf[1], r_id = wf[2], a = wf[5], b = wf[6];
            if (r_id >= bound || rtype >= bound || a >= bound || b >= bound) break;
            if (has_other_dec[r_id] || use_cnt[r_id] != 1u) break;
            if (float_width[rtype] == 0u) break;
            uint32_t y = 0u;
            if (a == x && non_nan_const[b] && id_type[b] == rtype) y = b;
            else if (b == x && non_nan_const[a] && id_type[a] == rtype) y = a;
            else break;
            // Also verify x is not a vector while rtype is scalar (must match: x's scalar/vec float width == rtype)
            // Find the single OpPhi at the top of mb
            auto& M = blocks[mb];
            uint32_t phi_cnt = 0u;
            int32_t phi_pos = -1;
            for (size_t k = 0u; k < M.ins.size(); ++k) {
                int32_t mi = M.ins[k];
                if (mi >= 0 && insts[mi].op == kOpPhi) { phi_cnt++; phi_pos = (int32_t)k; }
                else if (mi >= 0 && insts[mi].op != kOpLine && insts[mi].op != kOpNoLine) break;
            }
            if (phi_cnt != 1u) break;
            const auto& p_ins = insts[M.ins[phi_pos]];
            if (p_ins.wc != 7u) break;
            const uint32_t* wp = spv.data() + p_ins.off;
            if (wp[1] != rtype) break;
            uint32_t res_id = wp[2];
            if (res_id >= bound) break;
            bool p_ok = (wp[3] == r_id && wp[4] == flbl && wp[5] == y && wp[6] == tlbl) ||
                        (wp[3] == y && wp[4] == tlbl && wp[5] == r_id && wp[6] == flbl);
            if (!p_ok) break;
            // Ensure no other OpPhi later in M (invalid SPIR-V anyway)
            bool splice_ok = !M.has_loop_merge;
            // Ensure M is placed after B in RPO (always true since B dominates M). Perform fold!
            uint32_t new_ext = (wf[4] == kGlslFMin) ? kGlslNMin : kGlslNMax;
            int32_t e_idx = (int32_t)extra_words.size();
            extra_words.push_back({(7u << 16) | kOpExtInst, rtype, res_id, glsl_std, new_ext, x, y});
            if (has_no_contract[r_id] || has_relaxed[r_id]) copy_dec.push_back({r_id, res_id});

            // Drop OpSelectionMerge & OpBranchConditional from B
            B.ins.pop_back();
            B.ins.pop_back();
            inst_del[i_mg] = 1u;
            inst_del[i_br] = 1u;
            if (use_cnt[cond] == 1u && ins_to_blk[i_nan] >= 0) {
                inst_del[i_nan] = 1u;
                id_deleted[cond] = 1u;
            }
            B.ins.push_back(-(e_idx + 1));

            // Kill tb & fb
            blocks[tb].alive = false;
            blocks[fb].alive = false;
            id_deleted[tlbl] = 1u;
            id_deleted[flbl] = 1u;
            id_deleted[r_id] = 1u;
            inst_del[M.ins[phi_pos]] = 1u;
            M.ins.erase(M.ins.begin() + phi_pos);

            if (splice_ok) {
                // Splice remaining instructions of M directly into B and alias mlbl -> B.lbl
                B.ins.insert(B.ins.end(), M.ins.begin(), M.ins.end());
                M.ins.clear();
                M.alive = false;
                id_deleted[mlbl] = 1u;
                blk_alias[mlbl] = find_alias(B.lbl);
                folded++;
                // Continue while-loop on B to fold chained saturate(x) = NMin(NMax(x, 0), 1)!
            } else {
                int32_t br_idx = (int32_t)extra_words.size();
                extra_words.push_back({(2u << 16) | kOpBranch, mlbl});
                B.ins.push_back(-(br_idx + 1));
                pred_cnt[mlbl] = 1u;
                merge_cnt[mlbl] = 0u;
                folded++;
                break;
            }
        }
    }
    if (folded == 0u) return false;

    // Note: OpNoLine / OpLine inside insts handled normally. Emit rebuilt SPIR-V stream.
    std::vector<uint32_t> out;
    out.reserve(spv.size());
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);

    auto emit_inst_raw = [&](int32_t ref) {
        if (ref < 0) {
            const auto& ew = extra_words[-(ref + 1)];
            out.insert(out.end(), ew.begin(), ew.end());
            return;
        }
        if (inst_del[ref]) return;
        const auto& ins = insts[ref];
        const uint32_t* w = spv.data() + ins.off;
        if (ins.op == kOpPhi && ins.wc >= 5u) {
            out.push_back(w[0]); out.push_back(w[1]); out.push_back(w[2]);
            for (uint32_t k = 3u; k + 1u < ins.wc; k += 2u) {
                out.push_back(w[k]);
                out.push_back(find_alias(w[k + 1u]));
            }
        } else {
            out.insert(out.end(), w, w + ins.wc);
        }
    };

    bool emitted_copy_dec = false;
    bool skipping_fn_body = false;
    for (int32_t i = 0; i < (int32_t)insts.size(); ++i) {
        const auto& ins = insts[i];
        const uint32_t* w = spv.data() + ins.off;
        if ((ins.op == kOpName || ins.op == kOpMemberName || ins.op == kOpDecorate ||
             ins.op == kOpDecorateId || ins.op == kOpDecorateString) && ins.wc >= 2u && w[1] < bound && id_deleted[w[1]]) {
            continue;
        }
        if (!emitted_copy_dec && ins.op >= 19u && ins.op <= 54u && ins.op != kOpDecorate) {
            emitted_copy_dec = true;
            for (const auto& cd : copy_dec) {
                if (has_no_contract[cd.first] && !has_no_contract[cd.second]) {
                    out.push_back((3u << 16) | kOpDecorate); out.push_back(cd.second); out.push_back(42u);
                    has_no_contract[cd.second] = 1u;
                }
                if (has_relaxed[cd.first] && !has_relaxed[cd.second]) {
                    out.push_back((3u << 16) | kOpDecorate); out.push_back(cd.second); out.push_back(0u);
                    has_relaxed[cd.second] = 1u;
                }
            }
        }
        if (ins.op == kOpLabel && ins.wc == 2u) {
            skipping_fn_body = true;
            int32_t bi = (w[1] < bound) ? lbl_to_blk[w[1]] : -1;
            if (bi >= 0 && blocks[bi].alive) {
                out.push_back((2u << 16) | kOpLabel);
                out.push_back(blocks[bi].lbl);
                for (int32_t ref : blocks[bi].ins) emit_inst_raw(ref);
            }
            continue;
        }
        if (ins.op == kOpFunctionEnd) {
            skipping_fn_body = false;
            out.insert(out.end(), w, w + ins.wc);
            continue;
        }
        if (skipping_fn_body) continue;
        out.insert(out.end(), w, w + ins.wc);
    }
    spv.swap(out);
    return true;
}

SmGsPassthroughLayerInfo sm_detect_passthrough_layer_gs(const std::vector<uint32_t>& spv) {
    using namespace sm_spv;
    SmGsPassthroughLayerInfo none{};
    const bool dbg = (getenv("SMRAST_DEBUG_GS_BYPASS") != nullptr && atoi(getenv("SMRAST_DEBUG_GS_BYPASS")) != 0);
    auto fail = [&](const char* why) -> SmGsPassthroughLayerInfo {
        if (dbg) fprintf(stderr, "[SmRast GS-Bypass] reject: %s\n", why);
        return none;
    };
    if (spv.size() < 5u || spv[0] != SM_SPIRV_MAGIC) return fail("magic");
    const uint32_t bound = spv[3];
    if (bound == 0u || bound > (1u << 22)) return fail("bound");

    struct Deco {
        int32_t builtin = -1;
        int32_t loc     = -1;
        int32_t comp    = 0;
        bool    has_xfb = false;
    };
    std::unordered_map<uint32_t, Deco> decos;
    std::unordered_map<uint64_t, Deco> mdecos;
    auto mkey = [](uint32_t tid, uint32_t mem) -> uint64_t { return ((uint64_t)tid << 32) | mem; };

    enum class TKind : uint8_t { Unknown, Void, Bool, Int, Float, Vec, Arr, Struct, Ptr, Func };
    struct TypeInfo {
        TKind kind = TKind::Unknown;
        uint32_t width = 0u;
        bool is_signed = false;
        uint32_t elem = 0u;
        uint32_t count = 0u;
        uint32_t len_id = 0u;
        uint32_t sclass = 0u;
        std::vector<uint32_t> members;
    };
    std::unordered_map<uint32_t, TypeInfo> types;

    struct ConstRaw {
        enum : uint8_t { None, Bool, U32, Null, Composite } kind = None;
        uint32_t type_id = 0u;
        uint32_t u32 = 0u;
        bool b = false;
        std::vector<uint32_t> elems;
    };
    std::unordered_map<uint32_t, ConstRaw> consts;

    struct VarDecl {
        uint32_t id = 0u;
        uint32_t ptr_type = 0u;
        uint32_t sclass = 0u;
        uint32_t init_id = 0u;
    };
    std::vector<VarDecl> global_vars;

    uint32_t entry_id = 0u;
    uint32_t entry_count = 0u;
    struct ExecModeRec { uint32_t target, mode, arg; bool has_arg; };
    std::vector<ExecModeRec> emodes;

    struct Inst { uint32_t op, wc; size_t off; };
    std::vector<Inst> insts;
    insts.reserve(spv.size() / 3u + 8u);
    bool in_func = false;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t w0 = spv[p];
        uint32_t wc = w0 >> 16;
        uint32_t op = w0 & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) return fail("trunc");
        insts.push_back({op, wc, p});
        if (op == OpFunction) in_func = true;
        else if (op == OpFunctionEnd) in_func = false;
        else if (!in_func) {
            if (op == OpEntryPoint && wc >= 4u) {
                entry_count++;
                if (spv[p + 1] != 3u) return fail("not_geom_entry");
                entry_id = spv[p + 2];
            } else if (op == OpExecutionMode && wc >= 3u) {
                emodes.push_back({spv[p + 1], spv[p + 2], wc >= 4u ? spv[p + 3] : 0u, wc >= 4u});
            } else if (op == OpDecorate && wc >= 3u) {
                uint32_t tid = spv[p + 1], d = spv[p + 2];
                if (d == DecorationBuiltIn && wc >= 4u) decos[tid].builtin = (int32_t)spv[p + 3];
                else if (d == DecorationLocation && wc >= 4u) decos[tid].loc = (int32_t)spv[p + 3];
                else if (d == DecorationComponent && wc >= 4u) decos[tid].comp = (int32_t)spv[p + 3];
                else if (d == DecorationXfbBuffer || d == DecorationXfbStride) decos[tid].has_xfb = true;
            } else if (op == OpMemberDecorate && wc >= 4u) {
                uint32_t tid = spv[p + 1], mem = spv[p + 2], d = spv[p + 3];
                auto& md = mdecos[mkey(tid, mem)];
                if (d == DecorationBuiltIn && wc >= 5u) md.builtin = (int32_t)spv[p + 4];
                else if (d == DecorationLocation && wc >= 5u) md.loc = (int32_t)spv[p + 4];
                else if (d == DecorationComponent && wc >= 5u) md.comp = (int32_t)spv[p + 4];
                else if (d == DecorationXfbBuffer || d == DecorationXfbStride) md.has_xfb = true;
            } else if (op == OpDecorationGroup || op == OpGroupDecorate || op == OpGroupMemberDecorate) {
                return fail("deco_group");
            } else if (op == OpTypeVoid && wc >= 2u) {
                types[spv[p + 1]].kind = TKind::Void;
            } else if (op == OpTypeBool && wc >= 2u) {
                types[spv[p + 1]].kind = TKind::Bool;
            } else if (op == OpTypeInt && wc >= 4u) {
                TypeInfo t; t.kind = TKind::Int; t.width = spv[p + 2]; t.is_signed = (spv[p + 3] != 0u);
                types[spv[p + 1]] = t;
            } else if (op == OpTypeFloat && wc >= 3u) {
                TypeInfo t; t.kind = TKind::Float; t.width = spv[p + 2];
                types[spv[p + 1]] = t;
            } else if (op == OpTypeVector && wc >= 4u) {
                TypeInfo t; t.kind = TKind::Vec; t.elem = spv[p + 2]; t.count = spv[p + 3];
                types[spv[p + 1]] = t;
            } else if (op == OpTypeArray && wc >= 4u) {
                TypeInfo t; t.kind = TKind::Arr; t.elem = spv[p + 2]; t.len_id = spv[p + 3];
                types[spv[p + 1]] = t;
            } else if (op == OpTypeStruct && wc >= 2u) {
                TypeInfo t; t.kind = TKind::Struct;
                for (uint32_t k = 2u; k < wc; ++k) t.members.push_back(spv[p + k]);
                types[spv[p + 1]] = std::move(t);
            } else if (op == OpTypePointer && wc >= 4u) {
                TypeInfo t; t.kind = TKind::Ptr; t.sclass = spv[p + 2]; t.elem = spv[p + 3];
                types[spv[p + 1]] = t;
            } else if (op == OpTypeFunction && wc >= 3u) {
                TypeInfo t; t.kind = TKind::Func; t.elem = spv[p + 2];
                for (uint32_t k = 3u; k < wc; ++k) t.members.push_back(spv[p + k]);
                types[spv[p + 1]] = std::move(t);
            } else if (op == OpConstantTrue && wc >= 3u) {
                consts[spv[p + 2]] = {ConstRaw::Bool, spv[p + 1], 1u, true, {}};
            } else if (op == OpConstantFalse && wc >= 3u) {
                consts[spv[p + 2]] = {ConstRaw::Bool, spv[p + 1], 0u, false, {}};
            } else if (op == OpConstant && wc >= 4u) {
                auto it = types.find(spv[p + 1]);
                if (it != types.end() && (it->second.kind == TKind::Int || it->second.kind == TKind::Float) && it->second.width == 32u && wc == 4u) {
                    consts[spv[p + 2]] = {ConstRaw::U32, spv[p + 1], spv[p + 3], false, {}};
                }
            } else if (op == OpConstantNull && wc >= 3u) {
                consts[spv[p + 2]] = {ConstRaw::Null, spv[p + 1], 0u, false, {}};
            } else if (op == OpConstantComposite && wc >= 3u) {
                ConstRaw cr; cr.kind = ConstRaw::Composite; cr.type_id = spv[p + 1];
                for (uint32_t k = 3u; k < wc; ++k) cr.elems.push_back(spv[p + k]);
                consts[spv[p + 2]] = std::move(cr);
            } else if (op >= OpSpecConstantTrue && op <= OpSpecConstantOp) {
                return fail("spec_const");
            } else if (op == OpVariable && wc >= 4u) {
                global_vars.push_back({spv[p + 2], spv[p + 1], spv[p + 3], wc >= 5u ? spv[p + 4] : 0u});
            }
        }
        p += wc;
    }
    if (entry_count != 1u || entry_id == 0u) return fail("entry_count");

    bool has_tris = false, has_tristrip = false;
    uint32_t invoc = 1u, max_v = 0u;
    for (const auto& em : emodes) {
        if (em.target != entry_id) continue;
        if (em.mode == 0u && em.has_arg) invoc = em.arg;
        else if (em.mode == 22u) has_tris = true;
        else if (em.mode == 19u || em.mode == 20u || em.mode == 21u || em.mode == 23u) return fail("in_topo");
        else if (em.mode == 26u && em.has_arg) max_v = em.arg;
        else if (em.mode == 29u) has_tristrip = true;
        else if (em.mode == 27u || em.mode == 28u) return fail("out_topo");
        else if (em.mode == ExecutionModeXfb) return fail("xfb_mode");
    }
    if (!has_tris || !has_tristrip || invoc != 1u || max_v != 3u) return fail("exec_mode");

    auto get_const_u32 = [&](uint32_t cid, uint32_t& out) -> bool {
        auto it = consts.find(cid);
        if (it == consts.end()) return false;
        if (it->second.kind == ConstRaw::U32) { out = it->second.u32; return true; }
        if (it->second.kind == ConstRaw::Null) { out = 0u; return true; }
        return false;
    };
    for (auto& kv : types) {
        if (kv.second.kind == TKind::Arr) {
            uint32_t n = 0u;
            if (!get_const_u32(kv.second.len_id, n) || n > 64u) kv.second.count = 0xFFFFFFFFu;
            else kv.second.count = n;
        }
    }

    auto leaf_count = [&](auto& self, uint32_t tid, int depth) -> uint32_t {
        if (depth > 8) return 0u;
        auto it = types.find(tid);
        if (it == types.end()) return 0u;
        const auto& t = it->second;
        if (t.kind == TKind::Bool || t.kind == TKind::Int || t.kind == TKind::Float) return 1u;
        if (t.kind == TKind::Vec) return (t.count >= 1u && t.count <= 4u) ? t.count : 0u;
        if (t.kind == TKind::Arr) {
            if (t.count == 0xFFFFFFFFu || t.count == 0u) return 0u;
            uint32_t ec = self(self, t.elem, depth + 1);
            return (ec > 0u && ec * t.count <= 256u) ? (ec * t.count) : 0u;
        }
        if (t.kind == TKind::Struct) {
            uint32_t sum = 0u;
            for (uint32_t m : t.members) {
                uint32_t mc = self(self, m, depth + 1);
                if (mc == 0u || sum + mc > 256u) return 0u;
                sum += mc;
            }
            return sum;
        }
        return 0u;
    };

    enum class VKind : uint8_t { Unknown, ConstBool, ConstU32, InPos, InAttr };
    struct Val {
        VKind kind = VKind::Unknown;
        uint8_t vtx = 0u;
        uint8_t loc = 0u;
        uint8_t comp = 0u;
        bool is_int32 = false;
        bool b = false;
        uint32_t u32 = 0u;
    };
    enum class OutKind : uint8_t { Forbidden, Pos, Layer, Attr };
    struct OutMeta {
        OutKind kind = OutKind::Forbidden;
        uint8_t loc = 0u;
        uint8_t comp = 0u;
    };
    struct VarState {
        uint32_t sclass = 0u;
        uint32_t val_type = 0u;
        std::vector<Val> vals;
        std::vector<uint8_t> written;
        std::vector<OutMeta> ometa;
    };
    std::unordered_map<uint32_t, VarState> vars;

    auto is_scalar_or_vec32 = [&](uint32_t tid, bool& is_int, bool& is_flt, uint32_t& ncomp) -> bool {
        auto it = types.find(tid);
        if (it == types.end()) return false;
        if (it->second.kind == TKind::Int && it->second.width == 32u) { is_int = true; is_flt = false; ncomp = 1u; return true; }
        if (it->second.kind == TKind::Float && it->second.width == 32u) { is_int = false; is_flt = true; ncomp = 1u; return true; }
        if (it->second.kind == TKind::Vec) {
            auto eit = types.find(it->second.elem);
            if (eit == types.end()) return false;
            if (eit->second.kind == TKind::Int && eit->second.width == 32u) { is_int = true; is_flt = false; ncomp = it->second.count; return ncomp >= 1u && ncomp <= 4u; }
            if (eit->second.kind == TKind::Float && eit->second.width == 32u) { is_int = false; is_flt = true; ncomp = it->second.count; return ncomp >= 1u && ncomp <= 4u; }
        }
        return false;
    };

    auto eval_const = [&](auto& self, uint32_t cid, std::vector<Val>& out) -> bool {
        auto it = consts.find(cid);
        if (it == consts.end()) return false;
        const auto& cr = it->second;
        if (cr.kind == ConstRaw::Bool) { Val v; v.kind = VKind::ConstBool; v.b = cr.b; out.push_back(v); return true; }
        if (cr.kind == ConstRaw::U32)  { Val v; v.kind = VKind::ConstU32; v.u32 = cr.u32; out.push_back(v); return true; }
        if (cr.kind == ConstRaw::Null) {
            uint32_t n = leaf_count(leaf_count, cr.type_id, 0);
            if (n == 0u) return false;
            Val v; v.kind = VKind::ConstU32; v.u32 = 0u;
            auto tit = types.find(cr.type_id);
            if (tit != types.end() && tit->second.kind == TKind::Bool) { v.kind = VKind::ConstBool; v.b = false; }
            out.insert(out.end(), n, v);
            return true;
        }
        if (cr.kind == ConstRaw::Composite) {
            for (uint32_t e : cr.elems) if (!self(self, e, out)) return false;
            return true;
        }
        return false;
    };

    uint32_t pos_decl_mask = 0u;
    uint32_t layer_decl_cnt = 0u;
    std::vector<std::pair<uint32_t, uint32_t>> req_out_leaves;

    auto fill_in_elem = [&](auto& self, uint32_t tid, uint32_t vtx, const Deco& d, std::vector<Val>& dst, int depth) -> void {
        if (depth > 6) return;
        auto it = types.find(tid);
        if (it == types.end()) return;
        const auto& t = it->second;
        if (t.kind == TKind::Struct) {
            int32_t cur_loc = d.loc;
            for (uint32_t mi = 0u; mi < t.members.size(); ++mi) {
                Deco md = d;
                auto mit = mdecos.find(mkey(tid, mi));
                if (mit != mdecos.end()) {
                    if (mit->second.builtin >= 0) md.builtin = mit->second.builtin;
                    if (mit->second.loc >= 0) { md.loc = mit->second.loc; cur_loc = md.loc; }
                    else if (md.builtin < 0 && cur_loc >= 0) { md.loc = cur_loc; }
                    md.comp = mit->second.comp;
                } else if (md.builtin < 0 && cur_loc >= 0) {
                    md.loc = cur_loc;
                }
                self(self, t.members[mi], vtx, md, dst, depth + 1);
                if (md.builtin < 0 && cur_loc >= 0) cur_loc++;
            }
            return;
        }
        bool is_int = false, is_flt = false; uint32_t nc = 0u;
        if (is_scalar_or_vec32(tid, is_int, is_flt, nc)) {
            if (d.builtin == 0 && is_flt && nc == 4u) {
                for (uint32_t c = 0u; c < 4u; ++c) { Val v; v.kind = VKind::InPos; v.vtx = (uint8_t)vtx; v.comp = (uint8_t)c; dst.push_back(v); }
                return;
            }
            if (d.builtin < 0 && d.loc >= 0 && d.loc < 32 && d.comp >= 0 && (uint32_t)d.comp + nc <= 4u) {
                for (uint32_t c = 0u; c < nc; ++c) {
                    Val v; v.kind = VKind::InAttr; v.vtx = (uint8_t)vtx;
                    v.loc = (uint8_t)d.loc; v.comp = (uint8_t)(d.comp + c); v.is_int32 = is_int;
                    dst.push_back(v);
                }
                return;
            }
        }
        uint32_t n = leaf_count(leaf_count, tid, 0);
        dst.insert(dst.end(), n, Val{});
    };

    auto fill_out_elem = [&](auto& self, uint32_t vid, uint32_t tid, const Deco& d, VarState& vs, int depth) -> bool {
        if (depth > 6) return false;
        auto it = types.find(tid);
        if (it == types.end()) return false;
        const auto& t = it->second;
        if (t.kind == TKind::Struct) {
            int32_t cur_loc = d.loc;
            for (uint32_t mi = 0u; mi < t.members.size(); ++mi) {
                Deco md = d;
                auto mit = mdecos.find(mkey(tid, mi));
                if (mit != mdecos.end()) {
                    if (mit->second.has_xfb) return false;
                    if (mit->second.builtin >= 0) md.builtin = mit->second.builtin;
                    if (mit->second.loc >= 0) { md.loc = mit->second.loc; cur_loc = md.loc; }
                    else if (md.builtin < 0 && cur_loc >= 0) { md.loc = cur_loc; }
                    md.comp = mit->second.comp;
                } else if (md.builtin < 0 && cur_loc >= 0) {
                    md.loc = cur_loc;
                }
                if (!self(self, vid, t.members[mi], md, vs, depth + 1)) return false;
                if (md.builtin < 0 && cur_loc >= 0) cur_loc++;
            }
            return true;
        }
        bool is_int = false, is_flt = false; uint32_t nc = 0u;
        if (is_scalar_or_vec32(tid, is_int, is_flt, nc)) {
            if (d.builtin == 0) {
                if (!is_flt || nc != 4u) return false;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    req_out_leaves.push_back({vid, (uint32_t)vs.ometa.size()});
                    vs.ometa.push_back({OutKind::Pos, 0u, (uint8_t)c});
                    pos_decl_mask |= (1u << c);
                }
                return true;
            }
            if (d.builtin == 9) {
                if (!is_int || nc != 1u) return false;
                req_out_leaves.push_back({vid, (uint32_t)vs.ometa.size()});
                vs.ometa.push_back({OutKind::Layer, 0u, 0u});
                layer_decl_cnt++;
                return true;
            }
            if (d.builtin < 0) {
                if (d.loc < 0 || d.loc >= 32 || d.comp < 0 || (uint32_t)d.comp + nc > 4u) return false;
                for (uint32_t c = 0u; c < nc; ++c) {
                    req_out_leaves.push_back({vid, (uint32_t)vs.ometa.size()});
                    vs.ometa.push_back({OutKind::Attr, (uint8_t)d.loc, (uint8_t)(d.comp + c)});
                }
                return true;
            }
            for (uint32_t c = 0u; c < nc; ++c) vs.ometa.push_back({OutKind::Forbidden, 0u, 0u});
            return true;
        }
        if (d.builtin >= 0) {
            uint32_t n = leaf_count(leaf_count, tid, 0);
            if (n == 0u) return false;
            vs.ometa.insert(vs.ometa.end(), n, OutMeta{OutKind::Forbidden, 0u, 0u});
            return true;
        }
        return false;
    };

    for (const auto& gv : global_vars) {
        if (gv.sclass != StorageClassInput && gv.sclass != StorageClassOutput && gv.sclass != StorageClassPrivate) {
            return fail("global_storage_class");
        }
        auto pit = types.find(gv.ptr_type);
        if (pit == types.end() || pit->second.kind != TKind::Ptr) return fail("var_ptr_type");
        uint32_t vt = pit->second.elem;
        uint32_t n = leaf_count(leaf_count, vt, 0);
        if (n == 0u) return fail("var_leaf_count");
        Deco d;
        auto dit = decos.find(gv.id);
        if (dit != decos.end()) d = dit->second;
        if (d.has_xfb) return fail("var_xfb");

        VarState vs;
        vs.sclass = gv.sclass;
        vs.val_type = vt;
        if (gv.sclass == StorageClassInput) {
            auto vtit = types.find(vt);
            if (vtit != types.end() && vtit->second.kind == TKind::Arr && vtit->second.count == 3u) {
                vs.vals.reserve(n);
                for (uint32_t vtx = 0u; vtx < 3u; ++vtx) {
                    fill_in_elem(fill_in_elem, vtit->second.elem, vtx, d, vs.vals, 0);
                }
                if (vs.vals.size() != n) return fail("in_flatten");
            } else if (d.builtin == 7 || d.builtin == 8) {
                vs.vals.assign(n, Val{});
            } else {
                return fail("in_not_arr3");
            }
        } else if (gv.sclass == StorageClassOutput) {
            vs.vals.assign(n, Val{});
            vs.written.assign(n, 0u);
            vs.ometa.reserve(n);
            if (!fill_out_elem(fill_out_elem, gv.id, vt, d, vs, 0) || vs.ometa.size() != n) return fail("out_flatten");
        } else {
            vs.vals.assign(n, Val{});
            if (gv.init_id != 0u) {
                std::vector<Val> iv;
                if (eval_const(eval_const, gv.init_id, iv) && iv.size() == n) vs.vals = std::move(iv);
            }
        }
        vars[gv.id] = std::move(vs);
    }
    if (pos_decl_mask != 0xFu || layer_decl_cnt != 1u) return fail("missing_pos_or_layer");

    size_t f_start = insts.size(), f_end = insts.size();
    for (size_t i = 0u; i < insts.size(); ++i) {
        if (insts[i].op == OpFunction && insts[i].wc >= 5u && spv[insts[i].off + 2] == entry_id) {
            f_start = i + 1u;
            for (size_t j = f_start; j < insts.size(); ++j) {
                if (insts[j].op == OpFunctionEnd) { f_end = j; break; }
            }
            break;
        }
    }
    if (f_start >= f_end || f_end - f_start > 4096u) return fail("entry_body");

    std::unordered_map<uint32_t, size_t> label_idx;
    size_t first_label = insts.size();
    for (size_t i = f_start; i < f_end; ++i) {
        if (insts[i].op == OpLabel && insts[i].wc >= 2u) {
            if (first_label == insts.size()) first_label = i;
            label_idx[spv[insts[i].off + 1]] = i;
        }
    }
    if (first_label == insts.size()) return fail("no_label");

    struct PtrRef { uint32_t var_id = 0u; uint32_t off = 0u; uint32_t val_type = 0u; };
    std::unordered_map<uint32_t, PtrRef> ptrs;
    for (const auto& kv : vars) ptrs[kv.first] = {kv.first, 0u, kv.second.val_type};

    struct SsaVal { uint32_t type_id = 0u; std::vector<Val> vals; };
    std::unordered_map<uint32_t, SsaVal> ssa;
    auto get_ssa = [&](uint32_t id, std::vector<Val>& out) -> bool {
        auto it = ssa.find(id);
        if (it != ssa.end()) { out = it->second.vals; return true; }
        std::vector<Val> cv;
        if (eval_const(eval_const, id, cv)) { out = std::move(cv); return true; }
        return false;
    };
    auto get_val_type = [&](uint32_t id) -> uint32_t {
        auto it = ssa.find(id);
        if (it != ssa.end()) return it->second.type_id;
        auto cit = consts.find(id);
        if (cit != consts.end()) return cit->second.type_id;
        return 0u;
    };

    uint32_t emit_count = 0u;
    bool ended = false;
    bool have_layer_src = false;
    uint8_t layer_loc = 0u, layer_comp = 0u;

    std::unordered_set<uint32_t> visited_labels;
    size_t pc = first_label;
    uint32_t steps = 0u;
    while (pc < f_end) {
        if (++steps > 8192u) return fail("step_limit");
        const Inst& in = insts[pc];
        const size_t p = in.off;
        const uint32_t op = in.op, wc = in.wc;
        if (op == OpLabel) {
            uint32_t lid = spv[p + 1];
            if (!visited_labels.insert(lid).second || visited_labels.size() > 64u) return fail("loop_or_revisit");
            pc++; continue;
        }
        if (op == OpNop || op == OpLine || op == 317u /*OpNoLine*/ || op == OpSelectionMerge) { pc++; continue; }
        if (op == OpVariable && wc >= 4u) {
            if (spv[p + 3] != StorageClassFunction) return fail("func_var_sc");
            uint32_t vid = spv[p + 2];
            auto pit = types.find(spv[p + 1]);
            if (pit == types.end() || pit->second.kind != TKind::Ptr) return fail("func_var_ptr");
            uint32_t vt = pit->second.elem;
            uint32_t n = leaf_count(leaf_count, vt, 0);
            if (n == 0u) return fail("func_var_leaves");
            VarState vs; vs.sclass = StorageClassFunction; vs.val_type = vt; vs.vals.assign(n, Val{});
            if (wc >= 5u) {
                std::vector<Val> iv;
                if (get_ssa(spv[p + 4], iv) && iv.size() == n) vs.vals = std::move(iv);
            }
            vars[vid] = std::move(vs);
            ptrs[vid] = {vid, 0u, vt};
            pc++; continue;
        }
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && wc >= 4u) {
            auto bit = ptrs.find(spv[p + 3]);
            if (bit == ptrs.end()) return fail("ac_base");
            PtrRef pr = bit->second;
            for (uint32_t k = 4u; k < wc; ++k) {
                uint32_t idx = 0u;
                if (!get_const_u32(spv[p + k], idx)) return fail("ac_dyn_idx");
                auto tit = types.find(pr.val_type);
                if (tit == types.end()) return fail("ac_type");
                const auto& t = tit->second;
                if (t.kind == TKind::Arr) {
                    if (idx >= t.count || t.count == 0xFFFFFFFFu) return fail("ac_arr_oob");
                    pr.off += idx * leaf_count(leaf_count, t.elem, 0);
                    pr.val_type = t.elem;
                } else if (t.kind == TKind::Vec) {
                    if (idx >= t.count) return fail("ac_vec_oob");
                    pr.off += idx;
                    pr.val_type = t.elem;
                } else if (t.kind == TKind::Struct) {
                    if (idx >= t.members.size()) return fail("ac_struct_oob");
                    for (uint32_t mi = 0u; mi < idx; ++mi) pr.off += leaf_count(leaf_count, t.members[mi], 0);
                    pr.val_type = t.members[idx];
                } else return fail("ac_kind");
            }
            ptrs[spv[p + 2]] = pr;
            pc++; continue;
        }
        if (op == OpLoad && wc >= 4u) {
            auto bit = ptrs.find(spv[p + 3]);
            if (bit == ptrs.end()) return fail("load_ptr");
            if (wc >= 5u && (spv[p + 4] & ~0x3u) != 0u) return fail("load_mem_access");
            const auto& vs = vars.at(bit->second.var_id);
            uint32_t n = leaf_count(leaf_count, spv[p + 1], 0);
            if (n == 0u || bit->second.off + n > vs.vals.size()) return fail("load_oob");
            SsaVal sv; sv.type_id = spv[p + 1];
            sv.vals.assign(vs.vals.begin() + bit->second.off, vs.vals.begin() + bit->second.off + n);
            ssa[spv[p + 2]] = std::move(sv);
            pc++; continue;
        }
        if (op == OpStore && wc >= 3u) {
            auto bit = ptrs.find(spv[p + 1]);
            if (bit == ptrs.end()) return fail("store_ptr");
            if (wc >= 4u && (spv[p + 3] & ~0x3u) != 0u) return fail("store_mem_access");
            auto& vs = vars.at(bit->second.var_id);
            if (vs.sclass == StorageClassInput) return fail("store_input");
            std::vector<Val> sv;
            uint32_t n = leaf_count(leaf_count, bit->second.val_type, 0);
            if (!get_ssa(spv[p + 2], sv)) sv.assign(n, Val{});
            if (n == 0u || sv.size() != n || bit->second.off + n > vs.vals.size()) return fail("store_oob");
            for (uint32_t k = 0u; k < n; ++k) {
                uint32_t li = bit->second.off + k;
                if (vs.sclass == StorageClassOutput) {
                    if (vs.ometa[li].kind == OutKind::Forbidden) return fail("store_forbidden_builtin");
                    vs.written[li] = 1u;
                }
                vs.vals[li] = sv[k];
            }
            pc++; continue;
        }
        if (op == OpCopyObject && wc >= 4u) {
            auto pit = ptrs.find(spv[p + 3]);
            if (pit != ptrs.end()) { ptrs[spv[p + 2]] = pit->second; pc++; continue; }
            std::vector<Val> sv;
            if (get_ssa(spv[p + 3], sv)) ssa[spv[p + 2]] = {spv[p + 1], std::move(sv)};
            pc++; continue;
        }
        if (op == OpBitcast && wc >= 4u) {
            bool di = false, df = false, si = false, sf = false; uint32_t dn = 0u, sn = 0u;
            uint32_t st = get_val_type(spv[p + 3]);
            if (is_scalar_or_vec32(spv[p + 1], di, df, dn) && is_scalar_or_vec32(st, si, sf, sn) && dn == sn) {
                std::vector<Val> sv;
                if (get_ssa(spv[p + 3], sv) && sv.size() == dn) {
                    for (auto& v : sv) if (v.kind == VKind::ConstBool) v = Val{};
                    ssa[spv[p + 2]] = {spv[p + 1], std::move(sv)};
                }
            }
            pc++; continue;
        }
        if (op == OpCompositeConstruct && wc >= 4u) {
            SsaVal sv; sv.type_id = spv[p + 1];
            bool ok = true;
            for (uint32_t k = 3u; k < wc; ++k) {
                std::vector<Val> ev;
                uint32_t et = get_val_type(spv[p + k]);
                if (!get_ssa(spv[p + k], ev)) {
                    uint32_t en = leaf_count(leaf_count, et, 0);
                    if (en == 0u) { ok = false; break; }
                    ev.assign(en, Val{});
                }
                sv.vals.insert(sv.vals.end(), ev.begin(), ev.end());
            }
            if (ok) ssa[spv[p + 2]] = std::move(sv);
            pc++; continue;
        }
        if (op == OpCompositeExtract && wc >= 5u) {
            uint32_t ct = get_val_type(spv[p + 3]);
            std::vector<Val> cv;
            if (ct != 0u && get_ssa(spv[p + 3], cv)) {
                uint32_t off = 0u, cur = ct; bool ok = true;
                for (uint32_t k = 4u; k < wc && ok; ++k) {
                    uint32_t idx = spv[p + k];
                    auto tit = types.find(cur);
                    if (tit == types.end()) { ok = false; break; }
                    const auto& t = tit->second;
                    if (t.kind == TKind::Vec && idx < t.count) { off += idx; cur = t.elem; }
                    else if (t.kind == TKind::Arr && idx < t.count && t.count != 0xFFFFFFFFu) { off += idx * leaf_count(leaf_count, t.elem, 0); cur = t.elem; }
                    else if (t.kind == TKind::Struct && idx < t.members.size()) { for (uint32_t mi = 0u; mi < idx; ++mi) off += leaf_count(leaf_count, t.members[mi], 0); cur = t.members[idx]; }
                    else ok = false;
                }
                uint32_t n = ok ? leaf_count(leaf_count, spv[p + 1], 0) : 0u;
                if (ok && n > 0u && off + n <= cv.size()) {
                    ssa[spv[p + 2]] = {spv[p + 1], std::vector<Val>(cv.begin() + off, cv.begin() + off + n)};
                }
            }
            pc++; continue;
        }
        if (op == OpCompositeInsert && wc >= 6u) {
            uint32_t ct = spv[p + 1];
            std::vector<Val> ov, cv;
            if (get_ssa(spv[p + 3], ov) && get_ssa(spv[p + 4], cv)) {
                uint32_t off = 0u, cur = ct; bool ok = true;
                for (uint32_t k = 5u; k < wc && ok; ++k) {
                    uint32_t idx = spv[p + k];
                    auto tit = types.find(cur);
                    if (tit == types.end()) { ok = false; break; }
                    const auto& t = tit->second;
                    if (t.kind == TKind::Vec && idx < t.count) { off += idx; cur = t.elem; }
                    else if (t.kind == TKind::Arr && idx < t.count && t.count != 0xFFFFFFFFu) { off += idx * leaf_count(leaf_count, t.elem, 0); cur = t.elem; }
                    else if (t.kind == TKind::Struct && idx < t.members.size()) { for (uint32_t mi = 0u; mi < idx; ++mi) off += leaf_count(leaf_count, t.members[mi], 0); cur = t.members[idx]; }
                    else ok = false;
                }
                if (ok && off + ov.size() <= cv.size()) {
                    for (size_t k = 0u; k < ov.size(); ++k) cv[off + k] = ov[k];
                    ssa[spv[p + 2]] = {ct, std::move(cv)};
                }
            }
            pc++; continue;
        }
        if (op == OpVectorShuffle && wc >= 6u) {
            std::vector<Val> v1, v2;
            uint32_t n1 = leaf_count(leaf_count, get_val_type(spv[p + 3]), 0);
            uint32_t n2 = leaf_count(leaf_count, get_val_type(spv[p + 4]), 0);
            if (!get_ssa(spv[p + 3], v1)) v1.assign(n1, Val{});
            if (!get_ssa(spv[p + 4], v2)) v2.assign(n2, Val{});
            if (n1 > 0u && n2 > 0u) {
                SsaVal sv; sv.type_id = spv[p + 1];
                for (uint32_t k = 5u; k < wc; ++k) {
                    uint32_t idx = spv[p + k];
                    if (idx < v1.size()) sv.vals.push_back(v1[idx]);
                    else if (idx < v1.size() + v2.size()) sv.vals.push_back(v2[idx - v1.size()]);
                    else sv.vals.push_back(Val{});
                }
                ssa[spv[p + 2]] = std::move(sv);
            }
            pc++; continue;
        }
        if ((op == OpLogicalNot && wc >= 4u) ||
            ((op == OpLogicalOr || op == OpLogicalAnd || (op >= OpIEqual && op <= OpSLessThanEqual)) && wc >= 5u)) {
            uint32_t n = leaf_count(leaf_count, spv[p + 1], 0);
            if (n > 0u) {
                SsaVal sv; sv.type_id = spv[p + 1]; sv.vals.assign(n, Val{});
                std::vector<Val> a, b;
                if (op == OpLogicalNot) {
                    if (get_ssa(spv[p + 3], a) && a.size() == n) {
                        for (uint32_t k = 0u; k < n; ++k) if (a[k].kind == VKind::ConstBool) { sv.vals[k].kind = VKind::ConstBool; sv.vals[k].b = !a[k].b; }
                    }
                } else if (get_ssa(spv[p + 3], a) && get_ssa(spv[p + 4], b) && a.size() == n && b.size() == n) {
                    for (uint32_t k = 0u; k < n; ++k) {
                        if ((op == OpLogicalOr || op == OpLogicalAnd) && a[k].kind == VKind::ConstBool && b[k].kind == VKind::ConstBool) {
                            sv.vals[k].kind = VKind::ConstBool;
                            sv.vals[k].b = (op == OpLogicalOr) ? (a[k].b || b[k].b) : (a[k].b && b[k].b);
                        } else if (op >= OpIEqual && a[k].kind == VKind::ConstU32 && b[k].kind == VKind::ConstU32) {
                            uint32_t ua = a[k].u32, ub = b[k].u32;
                            int32_t sa = (int32_t)ua, sb = (int32_t)ub;
                            bool r = false;
                            if      (op == OpIEqual)            r = (ua == ub);
                            else if (op == OpINotEqual)         r = (ua != ub);
                            else if (op == OpUGreaterThan)      r = (ua > ub);
                            else if (op == OpSGreaterThan)      r = (sa > sb);
                            else if (op == OpUGreaterThanEqual) r = (ua >= ub);
                            else if (op == OpSGreaterThanEqual) r = (sa >= sb);
                            else if (op == OpULessThan)         r = (ua < ub);
                            else if (op == OpSLessThan)         r = (sa < sb);
                            else if (op == OpULessThanEqual)    r = (ua <= ub);
                            else if (op == OpSLessThanEqual)    r = (sa <= sb);
                            sv.vals[k].kind = VKind::ConstBool; sv.vals[k].b = r;
                        }
                    }
                }
                ssa[spv[p + 2]] = std::move(sv);
            }
            pc++; continue;
        }
        if (op == OpSelect && wc >= 6u) {
            uint32_t n = leaf_count(leaf_count, spv[p + 1], 0);
            std::vector<Val> cv, tv, fv;
            if (n > 0u && get_ssa(spv[p + 3], cv)) {
                if (!get_ssa(spv[p + 4], tv)) tv.assign(n, Val{});
                if (!get_ssa(spv[p + 5], fv)) fv.assign(n, Val{});
                if (tv.size() == n && fv.size() == n && (cv.size() == 1u || cv.size() == n)) {
                    SsaVal sv; sv.type_id = spv[p + 1]; sv.vals.assign(n, Val{});
                    for (uint32_t k = 0u; k < n; ++k) {
                        const Val& c = (cv.size() == 1u) ? cv[0] : cv[k];
                        if (c.kind == VKind::ConstBool) sv.vals[k] = c.b ? tv[k] : fv[k];
                    }
                    ssa[spv[p + 2]] = std::move(sv);
                }
            }
            pc++; continue;
        }
        if (op == OpEmitVertex) {
            if (ended || emit_count >= 3u) return fail("emit_count");
            for (const auto& rl : req_out_leaves) {
                const auto& vs = vars.at(rl.first);
                const uint32_t li = rl.second;
                if (!vs.written[li]) return fail("out_unwritten");
                const Val& v = vs.vals[li];
                const OutMeta& om = vs.ometa[li];
                if (om.kind == OutKind::Pos) {
                    if (v.kind != VKind::InPos || v.vtx != emit_count || v.comp != om.comp) return fail("pos_mismatch");
                } else if (om.kind == OutKind::Layer) {
                    if (v.kind != VKind::InAttr || v.vtx != emit_count || !v.is_int32) return fail("layer_mismatch");
                    if (!have_layer_src) { layer_loc = v.loc; layer_comp = v.comp; have_layer_src = true; }
                    else if (layer_loc != v.loc || layer_comp != v.comp) return fail("layer_src_varies");
                } else if (om.kind == OutKind::Attr) {
                    if (v.kind != VKind::InAttr || v.vtx != emit_count || v.loc != om.loc || v.comp != om.comp) return fail("attr_mismatch");
                }
            }
            emit_count++;
            for (auto& kv : vars) {
                if (kv.second.sclass == StorageClassOutput) {
                    std::fill(kv.second.vals.begin(), kv.second.vals.end(), Val{});
                    std::fill(kv.second.written.begin(), kv.second.written.end(), 0u);
                }
            }
            pc++; continue;
        }
        if (op == OpEndPrimitive) {
            if (emit_count != 3u) return fail("end_prim_early");
            ended = true;
            pc++; continue;
        }
        if (op == OpBranch && wc >= 2u) {
            auto lit = label_idx.find(spv[p + 1]);
            if (lit == label_idx.end()) return fail("br_target");
            pc = lit->second; continue;
        }
        if (op == OpBranchConditional && wc >= 4u) {
            std::vector<Val> cv;
            if (!get_ssa(spv[p + 1], cv) || cv.size() != 1u || cv[0].kind != VKind::ConstBool) return fail("dyn_branch");
            auto lit = label_idx.find(cv[0].b ? spv[p + 2] : spv[p + 3]);
            if (lit == label_idx.end()) return fail("brc_target");
            pc = lit->second; continue;
        }
        if (op == OpReturn) break;
        if (op == OpUndef || (op >= 109u && op <= 206u && op != 117u && op != 120u)) {
            pc++; continue;
        }
        if (dbg) fprintf(stderr, "[SmRast GS-Bypass] reject opcode=%u\n", op);
        return none;
    }

    if (emit_count != 3u || !have_layer_src) return fail("final_emit_count");
    if (dbg) fprintf(stderr, "[SmRast GS-Bypass] MATCH loc=%u comp=%u\n", layer_loc, layer_comp);
    return {true, layer_loc, layer_comp};
}
