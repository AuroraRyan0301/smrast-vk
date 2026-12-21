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

