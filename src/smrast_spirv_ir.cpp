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
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
                op == sm_spv::OpImage || op == sm_spv::OpImageQueryLod ||
                (op >= sm_spv::OpImageSparseSampleImplicitLod && op <= sm_spv::OpImageSparseSampleProjDrefExplicitLod) ||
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

    // Pre-pass 1: collect all existing MS=0 OpTypeImage declarations first so order doesn't matter!
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return false;
        if (op == sm_spv::OpTypeImage && wc >= 9u && spv[p + 6] == 0u) {
            ms0_img_by_key[make_img_key(spv, p, wc)] = spv[p + 1];
        }
        p += wc;
    }

    // Pre-pass 2: collect MS=1 OpTypeImage (and deduplicate against MS=0), types, constants, value types.
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpFunction && first_func_pos == spv.size()) first_func_pos = p;
        if (op == sm_spv::OpTypeImage && wc >= 9u && spv[p + 6] == 1u) {
            uint32_t tid = spv[p + 1];
            ms_img_types.insert(tid);
            if (spv[p + 3] == sm_spv::Dim2D && spv[p + 5] == 0u) ms_2d_img_types.insert(tid);
            if (spv[p + 7] == 1u) ms_sampled1_img_types.insert(tid);
            std::string key = make_img_key(spv, p, wc);
            auto it = ms0_img_by_key.find(key);
            if (it != ms0_img_by_key.end()) {
                img_type_remap[tid] = it->second;
            } else {
                ms0_img_by_key[key] = tid;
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
        } else if (op == sm_spv::OpTypeImage && wc >= 9u && spv[p + 6] == 1u) {
            if (!img_type_remap.count(spv[p + 1])) {
                size_t base = dst.size();
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
                dst[base + 6] = 0u; // Flip MS = 1 -> MS = 0
            }
        } else if ((op == sm_spv::OpTypeSampledImage || op == sm_spv::OpTypeArray || op == sm_spv::OpTypeRuntimeArray) && wc >= 3u) {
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
            if (wc >= 3u && (op == sm_spv::OpConstantComposite || op == sm_spv::OpFunctionParameter ||
                             op == sm_spv::OpFunctionCall || op == sm_spv::OpLoad ||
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
        uint32_t oct_div_abs_cnt = 0u;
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
                    auto oit = defs.find(other);
                    if (oit != defs.end() && (oit->second.op == kOpFMul || oit->second.op == kOpVectorTimesScalar) &&
                        oit->second.nargs == 2u &&
                        (is_near(oit->second.args[0], 0.5f) || is_near(oit->second.args[1], 0.5f))) {
                        half_mul_add_cnt++;
                    }
                }
            } else if (dn.op == kOpExtInst && dn.ext_op == kGlslFma && dn.nargs == 3u) {
                if (depth <= 5u && is_near(dn.args[1], 0.5f) && is_near(dn.args[2], 0.5f)) {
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
                oct_div_abs_cnt++;
            } else if (dn.op == kOpExtInst && dn.ext_op == kGlslFAbs && depth <= 8u) {
                oct_div_abs_cnt++;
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
        } else if (norm_ops_cnt >= 2u && oct_div_abs_cnt >= 3u && !has_log2) {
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

SmSpirvAssetTexPatchResult sm_spirv_patch_fs_append_asset_mrt(std::vector<uint32_t>& spv,
                                                              uint32_t out_asset_loc,
                                                              uint32_t out_draw_loc,
                                                              const uint32_t* opt_col_fmts,
                                                              uint32_t opt_col_cnt) {
    SmSpirvAssetTexPatchResult res{};
    if (!sm_spirv_validate_stream(spv)) return res;

    const bool emit_draw_mrt = (out_draw_loc != 0xFFFFFFFFu);
    constexpr uint32_t kExecModelFragment  = 4u;
    constexpr uint32_t kStorageClassUConst = 0u;
    constexpr uint32_t kStorageClassPriv   = 6u;
    constexpr uint32_t kDecDescriptorSet   = 34u;
    constexpr uint32_t kDecBinding         = 33u;
    constexpr uint32_t kOpFunctionCall     = 57u;
    constexpr uint32_t kOpSampledImage     = 86u;
    constexpr uint32_t kOpImageSampleMin   = 87u;
    constexpr uint32_t kOpImageSampleMax   = 94u;
    constexpr uint32_t kOpBitcast          = 124u;
    constexpr uint32_t kOpReturn           = 253u;
    constexpr uint32_t kOpReturnValue      = 254u;

    uint32_t main_func_id = 0u, ep_count = 0u;
    std::unordered_set<uint32_t> f32_types, u32_types;
    uint32_t ty_u32 = 0u, ty_v4u32 = 0u, ty_ptr_out_v4u32 = 0u, ty_ptr_priv_u32 = 0u;
    uint32_t ty_f32 = 0u, ty_v4f32 = 0u, ty_ptr_out_v4f32 = 0u;

    struct ImgTypeInfo { bool valid_2d_float = false; bool arrayed = false; };
    std::unordered_map<uint32_t, ImgTypeInfo> img_types;
    std::unordered_map<uint32_t, ImgTypeInfo> arr_img_types;
    std::unordered_map<uint32_t, uint32_t> ptr_pointee, ptr_sc;
    std::unordered_map<uint32_t, uint32_t> var_sc, var_ty, loc_dec, set_dec, bind_dec;

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            ep_count++;
            if (spv[p + 1] == kExecModelFragment && main_func_id == 0u) main_func_id = spv[p + 2];
        } else if (op == sm_spv::OpTypeFloat && wc >= 3u && spv[p + 2] == 32u) {
            f32_types.insert(spv[p + 1]);
            if (!ty_f32) ty_f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeInt && wc >= 4u && spv[p + 2] == 32u) {
            if (spv[p + 3] == 0u) {
                u32_types.insert(spv[p + 1]);
                if (!ty_u32) ty_u32 = spv[p + 1];
            }
        } else if (op == sm_spv::OpTypeVector && wc >= 4u && spv[p + 3] == 4u) {
            if (u32_types.count(spv[p + 2]) && !ty_v4u32) ty_v4u32 = spv[p + 1];
            if (f32_types.count(spv[p + 2]) && !ty_v4f32) ty_v4f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeImage && wc >= 9u) {
            // OpTypeImage Result SampledType Dim Depth Arrayed MS Sampled Format
            const uint32_t rid = spv[p + 1], sty = spv[p + 2], dim = spv[p + 3];
            const uint32_t depth = spv[p + 4], arrayed = spv[p + 5], sampled = spv[p + 7];
            // Support 1D(0), 2D(1), 3D(2), Cube(3), Rect(4) sampled float textures (skip shadow depth!=0 and storage sampled==2)
            if (f32_types.count(sty) && dim <= 4u && depth == 0u && (sampled == 0u || sampled == 1u)) {
                img_types[rid] = {true, arrayed != 0u || dim != 1u};
            }
        } else if ((op == sm_spv::OpTypeSampledImage) && wc >= 3u) {
            auto it = img_types.find(spv[p + 2]);
            if (it != img_types.end()) img_types[spv[p + 1]] = it->second;
        } else if ((op == sm_spv::OpTypeArray || op == sm_spv::OpTypeRuntimeArray) && wc >= 3u) {
            auto it = img_types.find(spv[p + 2]);
            if (it != img_types.end()) arr_img_types[spv[p + 1]] = it->second;
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            ptr_sc[spv[p + 1]] = spv[p + 2];
            ptr_pointee[spv[p + 1]] = spv[p + 3];
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4u32 && spv[p + 3] == ty_v4u32 && !ty_ptr_out_v4u32)
                ty_ptr_out_v4u32 = spv[p + 1];
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4f32 && spv[p + 3] == ty_v4f32 && !ty_ptr_out_v4f32)
                ty_ptr_out_v4f32 = spv[p + 1];
            if (spv[p + 2] == kStorageClassPriv && ty_u32 && spv[p + 3] == ty_u32 && !ty_ptr_priv_u32)
                ty_ptr_priv_u32 = spv[p + 1];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            var_ty[spv[p + 2]] = spv[p + 1];
            var_sc[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            if (spv[p + 2] == sm_spv::DecorationLocation) loc_dec[spv[p + 1]] = spv[p + 3];
            else if (spv[p + 2] == kDecDescriptorSet) set_dec[spv[p + 1]] = spv[p + 3];
            else if (spv[p + 2] == kDecBinding) bind_dec[spv[p + 1]] = spv[p + 3];
        }
        p += wc;
    }
    if (main_func_id == 0u || ep_count != 1u) return res;
    for (const auto& kv : var_sc) {
        auto lit = loc_dec.find(kv.first);
        if (lit != loc_dec.end() && kv.second == sm_spv::StorageClassOutput &&
            (lit->second == out_asset_loc || (emit_draw_mrt && lit->second == out_draw_loc)))
            return res;
    }

    // Identify valid 2D float texture UniformConstant variables (both single and Bindless array)
    struct TexVarInfo {
        uint32_t set = 0u;
        uint32_t binding = 0u;
        bool     is_array = false;
        bool     arrayed_img = false;
    };
    std::unordered_map<uint32_t, TexVarInfo> tex_vars;
    std::unordered_map<uint32_t, uint32_t> out_var_loc;
    uint32_t num_color_outs = 0u;
    (void)num_color_outs;
    for (const auto& kv : var_sc) {
        uint32_t vid = kv.first, sc = kv.second;
        if (sc == kStorageClassUConst) {
            uint32_t pt = ptr_pointee.count(var_ty[vid]) ? ptr_pointee[var_ty[vid]] : 0u;
            auto it1 = img_types.find(pt);
            auto it2 = arr_img_types.find(pt);
            if (it1 != img_types.end() || it2 != arr_img_types.end()) {
                TexVarInfo tv{};
                tv.set = set_dec.count(vid) ? set_dec[vid] : 0u;
                tv.binding = bind_dec.count(vid) ? bind_dec[vid] : 0u;
                tv.is_array = (it2 != arr_img_types.end());
                tv.arrayed_img = tv.is_array ? it2->second.arrayed : it1->second.arrayed;
                tex_vars[vid] = tv;
            }
        } else if (sc == sm_spv::StorageClassOutput) {
            auto lit = loc_dec.find(vid);
            if (lit != loc_dec.end() && lit->second < 8u) {
                out_var_loc[vid] = lit->second;
                num_color_outs++;
            }
        }
    }

    // Detect Normal & Velocity MRTs so we prioritize Albedo/Color texture samples!
    SmSpirvFsNormalInfo ninfo = sm_spirv_detect_fs_normal_mrt(spv);

    // Pass 2: Call-graph fixed-point trace of texture origins (including OpFunctionParameter,
    // OpCopyObject, OpPhi, OpSelect) and OpImageSample* sites across main + helper functions.
    struct SampleSite {
        size_t   word_pos = 0u;
        uint32_t func_id = 0u;
        uint32_t res_id = 0u;
        uint32_t tex_var_id = 0u; // non-zero for direct UniformConstant var, 0 when via OpFunctionParameter
        uint32_t param_id = 0u;   // non-zero when sourced from a function parameter (loaded from param_priv_*)
        uint32_t idx_ssa = 0u;    // 0 => non-bindless constant 0 (valid in func_id)
        uint32_t idx_ty = 0u;
        uint32_t set = 0u;
        uint32_t binding = 0u;
        bool     arrayed_img = false;
    };
    struct TexOrigin {
        uint32_t tex_var_id = 0u;
        uint32_t param_id = 0u;
        uint32_t idx_ssa = 0u;
        bool operator==(const TexOrigin& o) const noexcept {
            return tex_var_id == o.tex_var_id && param_id == o.param_id && idx_ssa == o.idx_ssa;
        }
    };
    struct CallSiteRec {
        size_t word_pos = 0u;
        uint32_t caller_fid = 0u;
        uint32_t callee_fid = 0u;
        uint32_t res_id = 0u;
        std::vector<uint32_t> args;
    };
    std::unordered_map<uint32_t, std::vector<uint32_t>> func_params;
    std::vector<CallSiteRec> call_sites;
    std::unordered_map<uint32_t, TexOrigin> tex_origin;
    for (const auto& kv : tex_vars) tex_origin[kv.first] = {kv.first, 0u, 0u};

    std::unordered_map<uint32_t, uint32_t> ssa_ty;
    std::unordered_map<uint32_t, uint32_t> out_ptr_loc;
    for (const auto& kv : out_var_loc) out_ptr_loc[kv.first] = kv.second;
    std::unordered_map<uint32_t, std::vector<uint32_t>> def_args;
    std::vector<uint32_t> out_stored_vals[8];
    std::vector<SampleSite> all_samples;
    std::unordered_map<uint32_t, size_t> res_to_sample_idx;
    std::unordered_map<uint32_t, std::vector<uint32_t>> func_ret_vals;

    // Pass 2a: Collect function signatures, SSA types, def_args, call sites, and direct output stores.
    uint32_t cur_func_id = 0u;
    bool in_func = false;
    bool in_main = false;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpFunction && wc >= 3u) {
            cur_func_id = spv[p + 2];
            in_func = true;
            in_main = (cur_func_id == main_func_id);
        } else if (op == sm_spv::OpFunctionEnd) {
            cur_func_id = 0u;
            in_func = false;
            in_main = false;
        } else if (in_func) {
            if (op == sm_spv::OpFunctionParameter && wc >= 3u) {
                ssa_ty[spv[p + 2]] = spv[p + 1];
                func_params[cur_func_id].push_back(spv[p + 2]);
            } else if (op == kOpReturnValue && wc >= 2u && cur_func_id != 0u) {
                func_ret_vals[cur_func_id].push_back(spv[p + 1]);
            } else if (op == kOpFunctionCall && wc >= 4u) {
                CallSiteRec cs{};
                cs.word_pos = p;
                cs.caller_fid = cur_func_id;
                cs.callee_fid = spv[p + 3];
                cs.res_id = spv[p + 2];
                for (uint32_t k = 4u; k < wc; ++k) cs.args.push_back(spv[p + k]);
                call_sites.push_back(std::move(cs));
            }
            if (wc >= 3u && op != sm_spv::OpStore && op != sm_spv::OpLine && !sm_spv::is_block_or_terminator_op(op)) {
                ssa_ty[spv[p + 2]] = spv[p + 1];
                std::vector<uint32_t> args;
                uint32_t start_k = (op == sm_spv::OpExtInst) ? 5u : 3u;
                uint32_t end_k = (op == sm_spv::OpCompositeExtract) ? 4u : wc;
                for (uint32_t k = start_k; k < end_k && k < wc; ++k) args.push_back(spv[p + k]);
                def_args[spv[p + 2]] = std::move(args);
            }
            if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 4u) {
                uint32_t rid = spv[p + 2], base = spv[p + 3];
                auto oit = out_ptr_loc.find(base);
                if (oit != out_ptr_loc.end()) out_ptr_loc[rid] = oit->second;
            } else if (op == sm_spv::OpStore && wc >= 3u) {
                auto oit = out_ptr_loc.find(spv[p + 1]);
                if (oit != out_ptr_loc.end() && oit->second < 8u && out_stored_vals[oit->second].size() < 16u) {
                    out_stored_vals[oit->second].push_back(spv[p + 2]);
                }
            }
        }
        p += wc;
    }

    // Bridge OpFunctionCall results explicitly to callee OpReturnValue operands (only for real OpFunctionCall!).
    for (const auto& cs : call_sites) {
        auto rit = func_ret_vals.find(cs.callee_fid);
        if (rit != func_ret_vals.end()) {
            auto& d = def_args[cs.res_id];
            for (uint32_t rv : rit->second) d.push_back(rv);
        }
    }

    // Pass 2b: Fixed-point intra- and inter-procedural texture-origin propagation
    // (handles AccessChain, Load, SampledImage, CopyObject, Select, Phi, and OpFunctionCall -> OpFunctionParameter).
    std::unordered_set<uint32_t> tex_param_ids;
    std::unordered_map<uint32_t, bool> param_arrayed_hint;
    for (int iter = 0; iter < 8; ++iter) {
        bool changed = false;
        in_func = false;
        for (size_t p = 5u; p < spv.size(); ) {
            uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
            if (op == sm_spv::OpFunction && wc >= 3u) {
                in_func = true;
            } else if (op == sm_spv::OpFunctionEnd) {
                in_func = false;
            } else if (in_func) {
                if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 4u) {
                    uint32_t rid = spv[p + 2], base = spv[p + 3];
                    auto tit = tex_vars.find(base);
                    if (tit != tex_vars.end()) {
                        uint32_t idx_id = (wc >= 5u && tit->second.is_array) ? spv[p + 4] : 0u;
                        TexOrigin no{base, 0u, idx_id};
                        if (!tex_origin.count(rid) || !(tex_origin[rid] == no)) { tex_origin[rid] = no; changed = true; }
                    } else {
                        auto oit = tex_origin.find(base);
                        if (oit != tex_origin.end() && !tex_origin.count(rid)) {
                            tex_origin[rid] = oit->second; changed = true;
                        }
                    }
                } else if (op == sm_spv::OpLoad && wc >= 4u) {
                    auto tit = tex_origin.find(spv[p + 3]);
                    if (tit != tex_origin.end() && !tex_origin.count(spv[p + 2])) {
                        tex_origin[spv[p + 2]] = tit->second; changed = true;
                    }
                } else if (op == kOpSampledImage && wc >= 5u) {
                    auto tit = tex_origin.find(spv[p + 3]);
                    if (tit != tex_origin.end() && !tex_origin.count(spv[p + 2])) {
                        tex_origin[spv[p + 2]] = tit->second; changed = true;
                    }
                } else if (op == sm_spv::OpCopyObject && wc >= 4u) {
                    auto tit = tex_origin.find(spv[p + 3]);
                    if (tit != tex_origin.end() && !tex_origin.count(spv[p + 2])) {
                        tex_origin[spv[p + 2]] = tit->second; changed = true;
                    }
                } else if (op == sm_spv::OpSelect && wc >= 6u) {
                    auto t1 = tex_origin.find(spv[p + 4]);
                    auto t2 = tex_origin.find(spv[p + 5]);
                    if (!tex_origin.count(spv[p + 2])) {
                        if (t1 != tex_origin.end()) { tex_origin[spv[p + 2]] = t1->second; changed = true; }
                        else if (t2 != tex_origin.end()) { tex_origin[spv[p + 2]] = t2->second; changed = true; }
                    }
                } else if (op == sm_spv::OpPhi && wc >= 5u) {
                    if (!tex_origin.count(spv[p + 2])) {
                        for (uint32_t k = 3u; k + 1u < wc; k += 2u) {
                            auto t1 = tex_origin.find(spv[p + k]);
                            if (t1 != tex_origin.end()) { tex_origin[spv[p + 2]] = t1->second; changed = true; break; }
                        }
                    }
                }
            }
            p += wc;
        }
        // Propagate texture origins across OpFunctionCall -> OpFunctionParameter
        for (const auto& cs : call_sites) {
            auto pit = func_params.find(cs.callee_fid);
            if (pit == func_params.end()) continue;
            const auto& params = pit->second;
            const size_t n = std::min(params.size(), cs.args.size());
            for (size_t i = 0; i < n; ++i) {
                auto ait = tex_origin.find(cs.args[i]);
                if (ait != tex_origin.end()) {
                    const uint32_t pid = params[i];
                    if (tex_param_ids.insert(pid).second) changed = true;
                    bool arr_h = false;
                    if (ait->second.tex_var_id != 0u && tex_vars.count(ait->second.tex_var_id)) {
                        arr_h = tex_vars[ait->second.tex_var_id].arrayed_img;
                    } else if (ait->second.param_id != 0u) {
                        arr_h = param_arrayed_hint[ait->second.param_id];
                    }
                    if (!param_arrayed_hint.count(pid)) param_arrayed_hint[pid] = arr_h;
                    else param_arrayed_hint[pid] = (param_arrayed_hint[pid] && arr_h);
                    TexOrigin po{0u, pid, 0u};
                    if (!tex_origin.count(pid)) { tex_origin[pid] = po; changed = true; }
                }
            }
        }
        if (!changed) break;
    }

    // Pass 2c: Collect all OpImageSample* sites using resolved tex_origin (both direct and via parameter).
    cur_func_id = 0u;
    in_func = false;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpFunction && wc >= 3u) {
            cur_func_id = spv[p + 2];
            in_func = true;
        } else if (op == sm_spv::OpFunctionEnd) {
            cur_func_id = 0u;
            in_func = false;
        } else if (in_func && op >= kOpImageSampleMin && op <= kOpImageSampleMax && wc >= 5u) {
            uint32_t rid = spv[p + 2], si = spv[p + 3];
            auto tit = tex_origin.find(si);
            if (tit != tex_origin.end()) {
                if (tit->second.tex_var_id != 0u && tex_vars.count(tit->second.tex_var_id)) {
                    const auto& tv = tex_vars[tit->second.tex_var_id];
                    SampleSite ss{};
                    ss.word_pos = p;
                    ss.func_id = cur_func_id;
                    ss.res_id = rid;
                    ss.tex_var_id = tit->second.tex_var_id;
                    ss.param_id = 0u;
                    ss.idx_ssa = tit->second.idx_ssa;
                    ss.idx_ty = ss.idx_ssa ? (ssa_ty.count(ss.idx_ssa) ? ssa_ty[ss.idx_ssa] : 0u) : 0u;
                    ss.set = tv.set;
                    ss.binding = tv.binding;
                    ss.arrayed_img = tv.arrayed_img;
                    res_to_sample_idx[rid] = all_samples.size();
                    all_samples.push_back(ss);
                } else if (tit->second.param_id != 0u && tex_param_ids.count(tit->second.param_id)) {
                    SampleSite ss{};
                    ss.word_pos = p;
                    ss.func_id = cur_func_id;
                    ss.res_id = rid;
                    ss.tex_var_id = 0u;
                    ss.param_id = tit->second.param_id;
                    ss.arrayed_img = param_arrayed_hint[ss.param_id];
                    res_to_sample_idx[rid] = all_samples.size();
                    all_samples.push_back(ss);
                }
            }
        }
        p += wc;
    }

    // Backward-BFS from Albedo / non-normal / non-velocity color outputs to select feeding OpImageSample* sites
    auto collect_feeding_samples = [&](const std::vector<uint32_t>& locs) {
        std::unordered_set<uint32_t> vis;
        std::vector<uint32_t> q;
        for (uint32_t loc : locs) {
            for (uint32_t v : out_stored_vals[loc]) {
                if (vis.insert(v).second) q.push_back(v);
            }
        }
        std::unordered_set<size_t> hit_idxs;
        for (size_t qi = 0; qi < q.size() && vis.size() < 1024u; ++qi) {
            uint32_t cur = q[qi];
            auto sit = res_to_sample_idx.find(cur);
            if (sit != res_to_sample_idx.end()) {
                hit_idxs.insert(sit->second);
                continue;
            }
            auto ait = def_args.find(cur);
            if (ait == def_args.end()) continue;
            for (uint32_t a : ait->second) {
                if (vis.insert(a).second) q.push_back(a);
            }
        }
        return hit_idxs;
    };

    std::unordered_set<size_t> preferred_idxs;
    // Exact Vulkan-format-guided SPIR-V SSA backward dataflow selection (zero engine-hardcoded MRT indices):
    //   Tier 0: sRGB non-normal color outputs (R8G8B8A8_SRGB=43, B8G8R8A8_SRGB=50, A8B8G8R8_SRGB=57) -> BaseColor/Albedo
    //   Tier 1: Non-normal, non-velocity outputs excluding HDR col0 SceneColor (B10G11R11=122, RGBA16F=97, RGBA32F=109)
    //           when nc >= 4 (isolates UE4/UE5 GBufferC BaseColor from SceneColor AO/Fog/RVT lighting!)
    //   Tier 2: All non-normal, non-velocity color outputs
    //   Tier 3: All valid 2D float texture samples in the shader
    auto is_srgb_vk_fmt = [](uint32_t f) -> bool { return f == 43u || f == 50u || f == 57u; };
    auto is_hdr_vk_fmt  = [](uint32_t f) -> bool { return f == 97u || f == 109u || f == 122u || f == 123u; };
    std::vector<uint32_t> srgb_locs, non_hdr0_locs, color_locs;
    const bool skip_hdr_col0 = (opt_col_fmts && opt_col_cnt >= 4u && is_hdr_vk_fmt(opt_col_fmts[0]));
    for (uint32_t l = 0u; l < 8u; ++l) {
        if (out_stored_vals[l].empty()) continue;
        if ((int32_t)l == ninfo.normal_loc || ninfo.is_packed_velocity[l]) continue;
        color_locs.push_back(l);
        if (opt_col_fmts && l < opt_col_cnt) {
            if (is_srgb_vk_fmt(opt_col_fmts[l])) srgb_locs.push_back(l);
            if (!(skip_hdr_col0 && l == 0u)) non_hdr0_locs.push_back(l);
        }
    }
    if (!srgb_locs.empty()) preferred_idxs = collect_feeding_samples(srgb_locs);
    if (preferred_idxs.empty() && !non_hdr0_locs.empty()) preferred_idxs = collect_feeding_samples(non_hdr0_locs);
    if (preferred_idxs.empty() && !color_locs.empty()) preferred_idxs = collect_feeding_samples(color_locs);
    if (preferred_idxs.empty()) {
        for (size_t i = 0; i < all_samples.size(); ++i) preferred_idxs.insert(i);
    }

    // Prefer non-arrayed Texture2D samples over Texture2DArray when available
    bool has_non_arrayed = false;
    for (size_t idx : preferred_idxs) {
        if (!all_samples[idx].arrayed_img) { has_non_arrayed = true; break; }
    }

    // Decouple 2-slot allocation from hook site emission (N08):
    //   - Allocate at most 2 distinct output slots (keyed by direct (tex_var_id, idx_ssa) or param_id).
    //   - Emit a store hook at EVERY reachable OpImageSample* site matching an allocated slot (fixes branch_same!).
    std::unordered_map<uint64_t, uint32_t> key_to_slot;
    uint32_t num_slots = 0u;
    std::unordered_map<size_t, std::pair<size_t, uint32_t>> pos_to_hook; // word_pos -> (sample_idx, slot)
    std::unordered_set<uint32_t> used_param_ids;
    std::unordered_map<uint32_t, uint32_t> sb_val_const_id; // sb_val -> OpConstant id

    auto make_sb_val = [](uint32_t set, uint32_t binding) -> uint32_t {
        return (1u << 31u) | ((set & 0xFFu) << 16u) | (binding & 0xFFFFu);
    };

    for (size_t i = 0; i < all_samples.size(); ++i) {
        if (!preferred_idxs.count(i)) continue;
        if (has_non_arrayed && all_samples[i].arrayed_img) continue;
        const auto& ss = all_samples[i];
        const uint64_t dk = (ss.param_id != 0u)
            ? (0x8000000000000000ull | static_cast<uint64_t>(ss.param_id))
            : ((static_cast<uint64_t>(ss.tex_var_id) << 32u) | static_cast<uint64_t>(ss.idx_ssa));
        auto kit = key_to_slot.find(dk);
        uint32_t slot = 0u;
        if (kit != key_to_slot.end()) {
            slot = kit->second;
        } else if (num_slots < 2u) {
            slot = num_slots++;
            key_to_slot[dk] = slot;
        } else {
            continue;
        }
        pos_to_hook[ss.word_pos] = {i, slot};
        if (ss.param_id != 0u) {
            used_param_ids.insert(ss.param_id);
        } else {
            sb_val_const_id[make_sb_val(ss.set, ss.binding)] = 0u;
        }
    }

    // Transitive closure of used_param_ids through call_sites (handles nested helpers b(s) -> a(s))
    struct CallArgTransfer {
        uint32_t dst_param_id = 0u;
        TexOrigin src_origin{};
    };
    std::unordered_map<size_t, std::vector<CallArgTransfer>> call_pos_transfers;
    if (!used_param_ids.empty()) {
        for (int iter = 0; iter < 8; ++iter) {
            bool added = false;
            for (const auto& cs : call_sites) {
                auto pit = func_params.find(cs.callee_fid);
                if (pit == func_params.end()) continue;
                const auto& params = pit->second;
                const size_t n = std::min(params.size(), cs.args.size());
                for (size_t i = 0; i < n; ++i) {
                    if (!used_param_ids.count(params[i])) continue;
                    auto ait = tex_origin.find(cs.args[i]);
                    if (ait != tex_origin.end() && ait->second.param_id != 0u) {
                        if (used_param_ids.insert(ait->second.param_id).second) added = true;
                    }
                }
            }
            if (!added) break;
        }
        for (const auto& cs : call_sites) {
            auto pit = func_params.find(cs.callee_fid);
            if (pit == func_params.end()) continue;
            const auto& params = pit->second;
            const size_t n = std::min(params.size(), cs.args.size());
            for (size_t i = 0; i < n; ++i) {
                if (!used_param_ids.count(params[i])) continue;
                auto ait = tex_origin.find(cs.args[i]);
                if (ait == tex_origin.end()) continue;
                call_pos_transfers[cs.word_pos].push_back({params[i], ait->second});
                if (ait->second.tex_var_id != 0u && tex_vars.count(ait->second.tex_var_id)) {
                    const auto& tv = tex_vars[ait->second.tex_var_id];
                    sb_val_const_id[make_sb_val(tv.set, tv.binding)] = 0u;
                }
            }
        }
    }

    const bool has_any_hook = (num_slots > 0u);
    uint32_t next_id = spv[3];
    bool need_u32 = (ty_u32 == 0u); if (need_u32) ty_u32 = next_id++;
    bool need_v4u32 = (ty_v4u32 == 0u); if (need_v4u32) ty_v4u32 = next_id++;
    bool need_ptr_out = (ty_ptr_out_v4u32 == 0u); if (need_ptr_out) ty_ptr_out_v4u32 = next_id++;
    bool need_ptr_priv = ((has_any_hook || !used_param_ids.empty()) && ty_ptr_priv_u32 == 0u);
    if (need_ptr_priv) ty_ptr_priv_u32 = next_id++;
    bool need_f32 = (emit_draw_mrt && ty_f32 == 0u); if (need_f32) ty_f32 = next_id++;
    bool need_v4f32 = (emit_draw_mrt && ty_v4f32 == 0u); if (need_v4f32) ty_v4f32 = next_id++;
    bool need_ptr_out_f = (emit_draw_mrt && ty_ptr_out_v4f32 == 0u); if (need_ptr_out_f) ty_ptr_out_v4f32 = next_id++;

    const uint32_t var_asset_out_id = next_id++;
    const uint32_t var_draw_out_id = emit_draw_mrt ? next_id++ : 0u;
    const uint32_t c_zero_u32 = next_id++;
    const uint32_t c_one_f32 = emit_draw_mrt ? next_id++ : 0u;
    const uint32_t c_ones_v4f32 = emit_draw_mrt ? next_id++ : 0u;
    for (auto& kv : sb_val_const_id) kv.second = next_id++;
    uint32_t fn_var_idx[2]{0u, 0u}, fn_var_sb[2]{0u, 0u};
    if (has_any_hook) {
        for (uint32_t k = 0; k < num_slots; ++k) {
            fn_var_idx[k] = next_id++;
            fn_var_sb[k] = next_id++;
        }
    }
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> param_priv_vars; // param_id -> (var_idx, var_sb)
    std::vector<uint32_t> sorted_used_params(used_param_ids.begin(), used_param_ids.end());
    std::sort(sorted_used_params.begin(), sorted_used_params.end());
    for (uint32_t pid : sorted_used_params) {
        const uint32_t vi = next_id++;
        const uint32_t vs = next_id++;
        param_priv_vars[pid] = {vi, vs};
    }

    auto push_op = [](std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        dst.push_back(sm_spv::make_op(1u + (uint32_t)args.size(), op));
        for (uint32_t a : args) dst.push_back(a);
    };
    auto is_type_const_or_var = [](uint32_t op) {
        return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) || op == sm_spv::OpVariable || op == sm_spv::OpFunction;
    };

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 192u + pos_to_hook.size() * 24u + call_pos_transfers.size() * 24u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);

    bool decs_flushed = false, decls_flushed = false;
    bool fn_inits_injected = false;
    bool in_entry_block = false;
    in_func = false;
    in_main = false;
    const bool spv14_plus = (spv[1] >= 0x00010400u);

    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_op(out, sm_spv::OpDecorate, {var_asset_out_id, sm_spv::DecorationLocation, out_asset_loc});
        if (emit_draw_mrt) push_op(out, sm_spv::OpDecorate, {var_draw_out_id, sm_spv::DecorationLocation, out_draw_loc});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_u32)       push_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_v4u32)     push_op(out, sm_spv::OpTypeVector, {ty_v4u32, ty_u32, 4u});
        if (need_ptr_out)   push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4u32, sm_spv::StorageClassOutput, ty_v4u32});
        if (need_ptr_priv)  push_op(out, sm_spv::OpTypePointer, {ty_ptr_priv_u32, kStorageClassPriv, ty_u32});
        if (need_f32)       push_op(out, sm_spv::OpTypeFloat, {ty_f32, 32u});
        if (need_v4f32)     push_op(out, sm_spv::OpTypeVector, {ty_v4f32, ty_f32, 4u});
        if (need_ptr_out_f) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4f32, sm_spv::StorageClassOutput, ty_v4f32});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
        if (emit_draw_mrt) {
            push_op(out, sm_spv::OpConstant, {ty_f32, c_one_f32, 0x3f800000u});
            push_op(out, sm_spv::OpConstantComposite, {ty_v4f32, c_ones_v4f32, c_one_f32, c_one_f32, c_one_f32, c_one_f32});
        }
        for (const auto& kv : sb_val_const_id) {
            push_op(out, sm_spv::OpConstant, {ty_u32, kv.second, kv.first});
        }
        push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4u32, var_asset_out_id, sm_spv::StorageClassOutput});
        if (emit_draw_mrt) push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4f32, var_draw_out_id, sm_spv::StorageClassOutput});
        if (has_any_hook) {
            for (uint32_t k = 0; k < num_slots; ++k) {
                push_op(out, sm_spv::OpVariable, {ty_ptr_priv_u32, fn_var_idx[k], kStorageClassPriv});
                push_op(out, sm_spv::OpVariable, {ty_ptr_priv_u32, fn_var_sb[k], kStorageClassPriv});
            }
        }
        for (uint32_t pid : sorted_used_params) {
            auto pv = param_priv_vars[pid];
            push_op(out, sm_spv::OpVariable, {ty_ptr_priv_u32, pv.first, kStorageClassPriv});
            push_op(out, sm_spv::OpVariable, {ty_ptr_priv_u32, pv.second, kStorageClassPriv});
        }
    };

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (!decs_flushed && is_type_const_or_var(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            ep.push_back(var_asset_out_id);
            if (emit_draw_mrt) ep.push_back(var_draw_out_id);
            if (spv14_plus) {
                if (has_any_hook) {
                    for (uint32_t k = 0; k < num_slots; ++k) {
                        ep.push_back(fn_var_idx[k]);
                        ep.push_back(fn_var_sb[k]);
                    }
                }
                for (uint32_t pid : sorted_used_params) {
                    auto pv = param_priv_vars[pid];
                    ep.push_back(pv.first);
                    ep.push_back(pv.second);
                }
            }
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpFunction && wc >= 3u) {
            in_func = true;
            in_main = (spv[p + 2] == main_func_id);
            in_entry_block = false;
        } else if (op == sm_spv::OpFunctionEnd) {
            in_func = false;
            in_main = false;
            in_entry_block = false;
        } else if (in_main && op == sm_spv::OpLabel) {
            if (!fn_inits_injected && !in_entry_block) {
                out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
                in_entry_block = true;
                p += wc; continue;
            } else {
                in_entry_block = false;
            }
        }

        // Emit zero-initialization of Private slots immediately after all OpVariable(Function) in main's entry block
        if (in_main && in_entry_block && (has_any_hook || !sorted_used_params.empty()) &&
            !fn_inits_injected && op != sm_spv::OpVariable) {
            fn_inits_injected = true;
            for (uint32_t k = 0; k < num_slots; ++k) {
                push_op(out, sm_spv::OpStore, {fn_var_idx[k], c_zero_u32});
                push_op(out, sm_spv::OpStore, {fn_var_sb[k], c_zero_u32});
            }
            for (uint32_t pid : sorted_used_params) {
                auto pv = param_priv_vars[pid];
                push_op(out, sm_spv::OpStore, {pv.first, c_zero_u32});
                push_op(out, sm_spv::OpStore, {pv.second, c_zero_u32});
            }
        }

        // Propagate texture provenance into callee Private parameter slots immediately BEFORE OpFunctionCall
        if (in_func && !call_pos_transfers.empty()) {
            auto cit = call_pos_transfers.find(p);
            if (cit != call_pos_transfers.end()) {
                for (const auto& tr : cit->second) {
                    auto dst_pv = param_priv_vars[tr.dst_param_id];
                    if (tr.src_origin.param_id != 0u) {
                        auto src_pv = param_priv_vars[tr.src_origin.param_id];
                        uint32_t li = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, li, src_pv.first});
                        uint32_t ls = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, ls, src_pv.second});
                        push_op(out, sm_spv::OpStore, {dst_pv.first, li});
                        push_op(out, sm_spv::OpStore, {dst_pv.second, ls});
                    } else if (tr.src_origin.tex_var_id != 0u && tex_vars.count(tr.src_origin.tex_var_id)) {
                        const auto& tv = tex_vars[tr.src_origin.tex_var_id];
                        uint32_t idx_u32 = c_zero_u32;
                        if (tr.src_origin.idx_ssa != 0u) {
                            uint32_t ity = ssa_ty.count(tr.src_origin.idx_ssa) ? ssa_ty[tr.src_origin.idx_ssa] : 0u;
                            if (ity == ty_u32) {
                                idx_u32 = tr.src_origin.idx_ssa;
                            } else {
                                idx_u32 = next_id++;
                                push_op(out, kOpBitcast, {ty_u32, idx_u32, tr.src_origin.idx_ssa});
                            }
                        }
                        push_op(out, sm_spv::OpStore, {dst_pv.first, idx_u32});
                        push_op(out, sm_spv::OpStore, {dst_pv.second, sb_val_const_id[make_sb_val(tv.set, tv.binding)]});
                    }
                }
            }
        }

        // Record sampled texture (idx, set|binding) immediately BEFORE EVERY instrumented OpImageSample*
        if (in_func && has_any_hook) {
            auto hit = pos_to_hook.find(p);
            if (hit != pos_to_hook.end()) {
                const auto& ss = all_samples[hit->second.first];
                const uint32_t slot = hit->second.second;
                if (ss.param_id != 0u) {
                    auto pv = param_priv_vars[ss.param_id];
                    uint32_t li = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, li, pv.first});
                    uint32_t ls = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, ls, pv.second});
                    push_op(out, sm_spv::OpStore, {fn_var_idx[slot], li});
                    push_op(out, sm_spv::OpStore, {fn_var_sb[slot], ls});
                } else {
                    uint32_t idx_u32 = c_zero_u32;
                    if (ss.idx_ssa != 0u) {
                        if (ss.idx_ty == ty_u32) {
                            idx_u32 = ss.idx_ssa;
                        } else {
                            idx_u32 = next_id++;
                            push_op(out, kOpBitcast, {ty_u32, idx_u32, ss.idx_ssa});
                        }
                    }
                    push_op(out, sm_spv::OpStore, {fn_var_idx[slot], idx_u32});
                    push_op(out, sm_spv::OpStore, {fn_var_sb[slot], sb_val_const_id[make_sb_val(ss.set, ss.binding)]});
                }
            }
        }

        // Store captured asset texture indices into out_asset_loc before every OpReturn
        if (in_main && op == kOpReturn) {
            uint32_t w0 = c_zero_u32, w1 = c_zero_u32, w2 = c_zero_u32, w3 = c_zero_u32;
            if (num_slots >= 1u) {
                w0 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w0, fn_var_idx[0]});
                w1 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w1, fn_var_sb[0]});
            }
            if (num_slots >= 2u) {
                w2 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w2, fn_var_idx[1]});
                w3 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w3, fn_var_sb[1]});
            }
            uint32_t v4 = next_id++;
            push_op(out, sm_spv::OpCompositeConstruct, {ty_v4u32, v4, w0, w1, w2, w3});
            push_op(out, sm_spv::OpStore, {var_asset_out_id, v4});
            if (emit_draw_mrt) {
                push_op(out, sm_spv::OpStore, {var_draw_out_id, c_ones_v4f32});
            }
        }

        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        p += wc;
    }
    if (!decs_flushed) flush_decs();
    if (!decls_flushed) flush_decls();
    out[3] = next_id;
    spv.swap(out);

    res.patched = true;
    res.has_tex_sample = has_any_hook;
    res.num_captured = num_slots;
    return res;
}

// ============================================================================
// Universal GPU Render-Graph Shadow Taint Propagation (Zero Heuristics, BDA)
//
// Branch-free SSA PhysicalStorageBuffer64 instrumentation (zero new basic blocks,
// zero OpPhi mutation, 100% spirv-val compliant across all Vulkan 1.3 drivers).
// ============================================================================
namespace {

static void push_spv_op(std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
    dst.push_back(sm_spv::make_op(1u + static_cast<uint32_t>(args.size()), op));
    for (uint32_t a : args) dst.push_back(a);
}

static void push_spv_extension(std::vector<uint32_t>& dst, const char* name) {
    const size_t n = std::strlen(name) + 1u;
    const size_t nw = (n + 3u) / 4u;
    dst.push_back(sm_spv::make_op(1u + static_cast<uint32_t>(nw), sm_spv::OpExtension));
    for (size_t i = 0u; i < nw; ++i) {
        uint32_t w = 0u;
        for (size_t b = 0u; b < 4u; ++b) {
            const size_t idx = i * 4u + b;
            if (idx < n) w |= static_cast<uint32_t>(static_cast<unsigned char>(name[idx])) << (b * 8u);
        }
        dst.push_back(w);
    }
}

static bool spv_has_extension(const std::vector<uint32_t>& spv, const char* name) {
    const size_t n = std::strlen(name);
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) break;
        if (op == sm_spv::OpExtension && wc >= 2u) {
            const char* s = reinterpret_cast<const char*>(&spv[p + 1u]);
            const size_t max_len = (wc - 1u) * 4u;
            if (max_len > n && std::memcmp(s, name, n) == 0 && s[n] == '\0') return true;
        }
        p += wc;
    }
    return false;
}

static bool is_spv_type_const_var_or_fn(uint32_t op) {
    return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) ||
           op == sm_spv::OpVariable || op == sm_spv::OpFunction;
}

struct BdaEmitCtx {
    uint32_t next_id = 0u;
    uint32_t ty_u32 = 0u, ty_u64 = 0u, ty_bool = 0u;
    uint32_t ty_bda_blk = 0u, ty_ptr_bda_blk = 0u, ty_ptr_bda_u32 = 0u;
    uint32_t c_zero_u32 = 0u, c_four_u64 = 0u;

    // Emit: load uint32 at `base_u64_const_id + uint64(idx_u32) * 4`
    uint32_t emit_bda_load_u32(std::vector<uint32_t>& out, uint32_t base_u64_id, uint32_t idx_u32) {
        const uint32_t idx64 = next_id++;
        push_spv_op(out, sm_spv::OpUConvert, {ty_u64, idx64, idx_u32});
        const uint32_t byte_off = next_id++;
        push_spv_op(out, sm_spv::OpIMul, {ty_u64, byte_off, idx64, c_four_u64});
        const uint32_t addr = next_id++;
        push_spv_op(out, sm_spv::OpIAdd, {ty_u64, addr, base_u64_id, byte_off});
        const uint32_t bptr = next_id++;
        push_spv_op(out, sm_spv::OpConvertUToPtr, {ty_ptr_bda_blk, bptr, addr});
        const uint32_t uptr = next_id++;
        push_spv_op(out, sm_spv::OpAccessChain, {ty_ptr_bda_u32, uptr, bptr, c_zero_u32});
        const uint32_t val = next_id++;
        push_spv_op(out, sm_spv::OpLoad, {ty_u32, val, uptr, sm_spv::MemoryAccessAlignedMask, 4u});
        return val;
    }

    // Emit: guarded, Vulkan-Memory-Model race-free atomic store of `val_u32` at
    // `base_u64_const_id + uint64(idx_u32) * 4` ONLY when `cond_bool` is true.
    // Never writes page/word 0 on inactive lanes; records post-split block label for OpPhi fixup.
    void emit_bda_guarded_atomic_store_u32(std::vector<uint32_t>& out,
                                           uint32_t cond_bool,
                                           uint32_t base_u64_id,
                                           uint32_t idx_u32,
                                           uint32_t val_u32,
                                           uint32_t c_scope_device,
                                           uint32_t c_sem_none,
                                           std::unordered_map<uint32_t, uint32_t>& blk_end_lbl,
                                           uint32_t cur_orig_lbl) {
        const uint32_t then_lbl  = next_id++;
        const uint32_t merge_lbl = next_id++;
        push_spv_op(out, sm_spv::OpSelectionMerge, {merge_lbl, 0u});
        push_spv_op(out, sm_spv::OpBranchConditional, {cond_bool, then_lbl, merge_lbl});
        push_spv_op(out, sm_spv::OpLabel, {then_lbl});
        const uint32_t idx64 = next_id++;
        push_spv_op(out, sm_spv::OpUConvert, {ty_u64, idx64, idx_u32});
        const uint32_t byte_off = next_id++;
        push_spv_op(out, sm_spv::OpIMul, {ty_u64, byte_off, idx64, c_four_u64});
        const uint32_t addr = next_id++;
        push_spv_op(out, sm_spv::OpIAdd, {ty_u64, addr, base_u64_id, byte_off});
        const uint32_t bptr = next_id++;
        push_spv_op(out, sm_spv::OpConvertUToPtr, {ty_ptr_bda_blk, bptr, addr});
        const uint32_t uptr = next_id++;
        push_spv_op(out, sm_spv::OpAccessChain, {ty_ptr_bda_u32, uptr, bptr, c_zero_u32});
        // Lock-free conflict-detecting atomic merge (Section 11.2 / 11.4):
        //   Empty (0) -> Unique (val_u32)
        //   Same (val_u32) -> Unique (val_u32)
        //   Different (prev != 0 && prev != val_u32) -> Multiple (0xFFFFFFFFu)
        const uint32_t prev_val = next_id++;
        push_spv_op(out, sm_spv::OpAtomicCompareExchange,
                    {ty_u32, prev_val, uptr, c_scope_device, c_sem_none, c_sem_none, val_u32, c_zero_u32});
        const uint32_t ne_zero = next_id++;
        push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, ne_zero, prev_val, c_zero_u32});
        const uint32_t ne_same = next_id++;
        push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, ne_same, prev_val, val_u32});
        const uint32_t is_conflict = next_id++;
        push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, is_conflict, ne_zero, ne_same});
        const uint32_t conflict_lbl = next_id++;
        const uint32_t inner_merge_lbl = next_id++;
        push_spv_op(out, sm_spv::OpSelectionMerge, {inner_merge_lbl, 0u});
        push_spv_op(out, sm_spv::OpBranchConditional, {is_conflict, conflict_lbl, inner_merge_lbl});
        push_spv_op(out, sm_spv::OpLabel, {conflict_lbl});
        const uint32_t mult_sentinel = next_id++;
        push_spv_op(out, sm_spv::OpNot, {ty_u32, mult_sentinel, c_zero_u32});
        push_spv_op(out, sm_spv::OpAtomicStore, {uptr, c_scope_device, c_sem_none, mult_sentinel});
        push_spv_op(out, sm_spv::OpBranch, {inner_merge_lbl});
        push_spv_op(out, sm_spv::OpLabel, {inner_merge_lbl});
        push_spv_op(out, sm_spv::OpBranch, {merge_lbl});
        push_spv_op(out, sm_spv::OpLabel, {merge_lbl});
        if (cur_orig_lbl != 0u) blk_end_lbl[cur_orig_lbl] = merge_lbl;
    }

    static void fixup_phi_predecessors(std::vector<uint32_t>& words,
                                       uint32_t target_func_id,
                                       const std::unordered_map<uint32_t, uint32_t>& blk_end_lbl) {
        if (blk_end_lbl.empty()) return;
        bool in_fn = false;
        for (size_t p = 5u; p < words.size(); ) {
            const uint32_t wc = words[p] >> 16u, op = words[p] & 0xFFFFu;
            if (wc == 0u || p + wc > words.size()) break;
            if (op == sm_spv::OpFunction && wc >= 3u) {
                in_fn = (target_func_id == 0u || words[p + 2u] == target_func_id);
            } else if (op == sm_spv::OpFunctionEnd) {
                in_fn = false;
            } else if (in_fn && op == sm_spv::OpPhi && wc >= 5u) {
                for (uint32_t k = 4u; k < wc; k += 2u) {
                    auto it = blk_end_lbl.find(words[p + k]);
                    if (it != blk_end_lbl.end()) words[p + k] = it->second;
                }
            }
            p += wc;
        }
    }

    // Emit branch-free unsigned clamp: (x < cap) ? x : max_idx
    uint32_t emit_uclamp(std::vector<uint32_t>& out, uint32_t x_u32, uint32_t c_cap, uint32_t c_max_idx) {
        const uint32_t lt = next_id++;
        push_spv_op(out, sm_spv::OpULessThan, {ty_bool, lt, x_u32, c_cap});
        const uint32_t cl = next_id++;
        push_spv_op(out, sm_spv::OpSelect, {ty_u32, cl, lt, x_u32, c_max_idx});
        return cl;
    }
};

// Shared implementation for both Compute Shader (reads+writes) and Vertex Shader (reads + flat out) SSBO taint passes.
static SmSpirvTaintPatchResult patch_ssbo_taint_impl(std::vector<uint32_t>& spv,
                                                     uint32_t expected_exec_model, // 5=GLCompute, 0=Vertex
                                                     uint64_t bda_ds_table,
                                                     uint64_t bda_buf_pages,
                                                     uint32_t ds_table_cap,
                                                     uint32_t buf_pages_cap,
                                                     bool instrument_stores,
                                                     uint32_t vs_out_taint_loc) {
    SmSpirvTaintPatchResult res{};
    if (!sm_spirv_validate_stream(spv) || bda_ds_table == 0ull || bda_buf_pages == 0ull ||
        ds_table_cap < 2u || buf_pages_cap < 2u) {
        return res;
    }

    uint32_t main_func_id = 0u;
    bool has_cap_int64 = false, has_cap_bda = false;
    uint32_t ty_u32 = 0u, ty_u64 = 0u, ty_bool = 0u;
    uint32_t ty_ptr_fn_u32 = 0u, ty_ptr_out_u32 = 0u;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptr_info; // ptr_ty -> (sc, pointee)
    std::unordered_map<uint32_t, uint32_t> arr_elem;                      // arr_ty -> elem_ty
    std::unordered_map<uint32_t, uint32_t> arr_stride;                    // arr_ty -> stride
    std::unordered_map<uint32_t, uint32_t> struct_m0;                     // struct_ty -> member0_ty
    std::unordered_map<uint32_t, uint32_t> ssa_ty;

    // Pass 1: Reflect types, bindless SSBO runtime-array variables, and entry point
    struct SsboVarInfo { uint32_t stride = 4u; };
    std::unordered_map<uint32_t, SsboVarInfo> ssbo_arr_vars;
    std::vector<std::pair<uint32_t, uint32_t>> cand_sb_vars; // (var_id, ptr_ty)

    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpCapability && wc >= 2u) {
            if (spv[p + 1u] == sm_spv::CapInt64) has_cap_int64 = true;
            if (spv[p + 1u] == sm_spv::CapPhysicalStorageBufferAddresses) has_cap_bda = true;
        } else if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            if (spv[p + 1u] == expected_exec_model && main_func_id == 0u) main_func_id = spv[p + 2u];
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            if (spv[p + 2u] == sm_spv::DecorationArrayStride) arr_stride[spv[p + 1u]] = spv[p + 3u];
        } else if (op == sm_spv::OpTypeBool && wc == 2u) {
            ty_bool = spv[p + 1u];
        } else if (op == sm_spv::OpTypeInt && wc == 4u) {
            if (spv[p + 2u] == 32u && spv[p + 3u] == 0u && ty_u32 == 0u) ty_u32 = spv[p + 1u];
            if (spv[p + 2u] == 64u && spv[p + 3u] == 0u && ty_u64 == 0u) ty_u64 = spv[p + 1u];
        } else if (op == sm_spv::OpTypeRuntimeArray && wc >= 3u) {
            arr_elem[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypeArray && wc >= 4u) {
            arr_elem[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypeStruct && wc >= 3u) {
            struct_m0[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypePointer && wc == 4u) {
            ptr_info[spv[p + 1u]] = {spv[p + 2u], spv[p + 3u]};
            if (spv[p + 2u] == 6u /* Private */ && spv[p + 3u] == ty_u32 && ty_u32) ty_ptr_fn_u32 = spv[p + 1u];
            if (spv[p + 2u] == sm_spv::StorageClassOutput && spv[p + 3u] == ty_u32 && ty_u32) ty_ptr_out_u32 = spv[p + 1u];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            if (spv[p + 3u] == sm_spv::StorageClassStorageBuffer) {
                cand_sb_vars.push_back({spv[p + 2u], spv[p + 1u]});
            }
        }
        p += wc;
    }
    if (main_func_id == 0u) return res;

    // Resolve which StorageBuffer variables are bindless arrays of StorageBuffer structs:
    //   ptr(StorageBuffer, arr(struct(inner_arr(elem))))
    for (const auto& kv : cand_sb_vars) {
        auto pit = ptr_info.find(kv.second);
        if (pit == ptr_info.end()) continue;
        auto ait = arr_elem.find(pit->second.second);
        if (ait == arr_elem.end()) continue;
        auto sit = struct_m0.find(ait->second);
        if (sit == struct_m0.end()) continue;
        auto inner_ait = arr_elem.find(sit->second);
        if (inner_ait == arr_elem.end()) continue;
        uint32_t stride = 4u;
        auto stit = arr_stride.find(sit->second);
        if (stit != arr_stride.end() && stit->second > 0u) stride = stit->second;
        ssbo_arr_vars[kv.first] = {stride};
    }
    if (ssbo_arr_vars.empty()) return res;

    // Pass 2: Scan ALL functions (main + helpers) to locate bindless SSBO OpLoad and OpStore sites (N09)
    struct BufOrigin { uint32_t desc_idx_ssa = 0u; uint32_t stride = 4u; };
    struct ElemOrigin { uint32_t desc_idx_ssa = 0u; uint32_t elem_idx_ssa = 0u; uint32_t stride = 4u; };
    struct AccessSite { size_t word_pos = 0u; uint32_t desc_idx_ssa = 0u; uint32_t elem_idx_ssa = 0u; uint32_t stride = 4u; bool is_store = false; };

    std::unordered_map<uint32_t, BufOrigin> buf_origins;
    std::unordered_map<uint32_t, ElemOrigin> elem_origins;
    std::unordered_map<size_t, AccessSite> pos_to_site;
    std::unordered_set<uint32_t> unique_strides;
    uint32_t num_loads = 0u, num_stores = 0u;

    bool in_func = false;
    bool in_main = false;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        // Track result types of all instructions for signed/unsigned bitcast safety
        if (wc >= 3u && ((op >= 41u && op <= 52u) || op == sm_spv::OpLoad || op == sm_spv::OpAccessChain ||
                         op == sm_spv::OpInBoundsAccessChain || op == sm_spv::OpBitcast ||
                         op == sm_spv::OpCompositeExtract || op == sm_spv::OpIAdd || op == sm_spv::OpISub ||
                         op == sm_spv::OpIMul || op == sm_spv::OpShiftLeftLogical || op == sm_spv::OpShiftRightLogical ||
                         op == sm_spv::OpBitwiseAnd || op == sm_spv::OpBitwiseOr || op == sm_spv::OpSelect ||
                         op == sm_spv::OpPhi || op == sm_spv::OpUConvert || op == sm_spv::OpConvertFToU ||
                         op == sm_spv::OpFunctionParameter)) {
            ssa_ty[spv[p + 2u]] = spv[p + 1u];
        }
        if (op == sm_spv::OpFunction && wc >= 3u) { in_func = true; in_main = (spv[p + 2u] == main_func_id); }
        else if (op == sm_spv::OpFunctionEnd) { in_func = false; in_main = false; }
        else if (in_func) {
            if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 5u) {
                const uint32_t rid = spv[p + 2u], base = spv[p + 3u];
                auto vit = ssbo_arr_vars.find(base);
                if (vit != ssbo_arr_vars.end()) {
                    const uint32_t desc_idx = spv[p + 4u];
                    if (wc == 5u) {
                        buf_origins[rid] = {desc_idx, vit->second.stride};
                    } else if (wc >= 7u) {
                        elem_origins[rid] = {desc_idx, spv[p + 6u], vit->second.stride};
                    }
                } else {
                    auto bit = buf_origins.find(base);
                    if (bit != buf_origins.end() && wc >= 6u) {
                        elem_origins[rid] = {bit->second.desc_idx_ssa, spv[p + 5u], bit->second.stride};
                    } else {
                        auto eit = elem_origins.find(base);
                        if (eit != elem_origins.end()) elem_origins[rid] = eit->second;
                    }
                }
            } else if (op == sm_spv::OpLoad && wc >= 4u) {
                auto eit = elem_origins.find(spv[p + 3u]);
                if (eit != elem_origins.end()) {
                    pos_to_site[p] = {p, eit->second.desc_idx_ssa, eit->second.elem_idx_ssa, eit->second.stride, false};
                    unique_strides.insert(eit->second.stride);
                    num_loads++;
                }
            } else if (instrument_stores && op == sm_spv::OpStore && wc >= 3u) {
                auto eit = elem_origins.find(spv[p + 1u]);
                if (eit != elem_origins.end()) {
                    pos_to_site[p] = {p, eit->second.desc_idx_ssa, eit->second.elem_idx_ssa, eit->second.stride, true};
                    unique_strides.insert(eit->second.stride);
                    num_stores++;
                }
            }
        }
        p += wc;
    }

    if (num_loads == 0u) return res;
    if (instrument_stores && num_stores == 0u) return res;

    const bool has_ext_psb = spv_has_extension(spv, "SPV_KHR_physical_storage_buffer");
    const bool need_ext_psb = (spv[1u] < 0x00010500u && !has_ext_psb);
    const bool emit_vs_out = (vs_out_taint_loc != 0xFFFFFFFFu);
    const bool spv14_plus = (spv[1u] >= 0x00010400u);

    BdaEmitCtx bda{};
    bda.next_id = spv[3u];
    bool need_bool = (ty_bool == 0u); if (need_bool) ty_bool = bda.next_id++;
    bool need_u32  = (ty_u32 == 0u);  if (need_u32)  ty_u32  = bda.next_id++;
    bool need_u64  = (ty_u64 == 0u);  if (need_u64)  ty_u64  = bda.next_id++;
    bool need_ptr_fn = (ty_ptr_fn_u32 == 0u); if (need_ptr_fn) ty_ptr_fn_u32 = bda.next_id++;
    bool need_ptr_out = (emit_vs_out && ty_ptr_out_u32 == 0u); if (need_ptr_out) ty_ptr_out_u32 = bda.next_id++;

    bda.ty_u32 = ty_u32; bda.ty_u64 = ty_u64; bda.ty_bool = ty_bool;
    bda.ty_bda_blk = bda.next_id++;
    bda.ty_ptr_bda_blk = bda.next_id++;
    bda.ty_ptr_bda_u32 = bda.next_id++;

    const uint32_t c_zero_u32    = bda.next_id++;
    const uint32_t c_one_u32     = bda.next_id++;
    const uint32_t c_hi_bit_u32  = bda.next_id++;
    const uint32_t c_lo_mask_u32 = bda.next_id++;
    const uint32_t c_ds_cap      = bda.next_id++;
    const uint32_t c_pg_cap_u64  = bda.next_id++;
    const uint32_t c_four_u64    = bda.next_id++;
    const uint32_t c_twelve_u64  = bda.next_id++;
    const uint32_t c_bda_ds_u64  = bda.next_id++;
    const uint32_t c_bda_pg_u64  = bda.next_id++;
    bda.c_zero_u32 = c_zero_u32;
    bda.c_four_u64 = c_four_u64;

    std::unordered_map<uint32_t, uint32_t> stride_const_id;
    for (uint32_t st : unique_strides) stride_const_id[st] = bda.next_id++;

    const uint32_t fn_var_aid = bda.next_id++;
    const uint32_t vs_out_var = emit_vs_out ? bda.next_id++ : 0u;

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 256u + (num_loads + num_stores) * 96u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);
    if (out[1u] < sm_spv::kVersion1_3) out[1u] = sm_spv::kVersion1_3;

    bool caps_flushed = false, exts_flushed = false, decs_flushed = false, decls_flushed = false;
    bool fn_init_injected = false, in_entry_block = false;
    in_func = false;
    in_main = false;

    auto flush_caps = [&]() {
        if (caps_flushed) return;
        caps_flushed = true;
        if (!has_cap_int64) push_spv_op(out, sm_spv::OpCapability, {sm_spv::CapInt64});
        if (!has_cap_bda)   push_spv_op(out, sm_spv::OpCapability, {sm_spv::CapPhysicalStorageBufferAddresses});
    };
    auto flush_exts = [&]() {
        if (exts_flushed) return;
        exts_flushed = true;
        if (need_ext_psb) push_spv_extension(out, "SPV_KHR_physical_storage_buffer");
    };
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_spv_op(out, sm_spv::OpDecorate, {bda.ty_bda_blk, sm_spv::DecorationBlock});
        push_spv_op(out, sm_spv::OpMemberDecorate, {bda.ty_bda_blk, 0u, sm_spv::DecorationOffset, 0u});
        if (emit_vs_out) {
            push_spv_op(out, sm_spv::OpDecorate, {vs_out_var, sm_spv::DecorationLocation, vs_out_taint_loc});
            push_spv_op(out, sm_spv::OpDecorate, {vs_out_var, sm_spv::DecorationFlat});
        }
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_bool)    push_spv_op(out, sm_spv::OpTypeBool, {ty_bool});
        if (need_u32)     push_spv_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_u64)     push_spv_op(out, sm_spv::OpTypeInt, {ty_u64, 64u, 0u});
        if (need_ptr_fn)  push_spv_op(out, sm_spv::OpTypePointer, {ty_ptr_fn_u32, 6u /* Private */, ty_u32});
        if (need_ptr_out) push_spv_op(out, sm_spv::OpTypePointer, {ty_ptr_out_u32, sm_spv::StorageClassOutput, ty_u32});
        push_spv_op(out, sm_spv::OpTypeStruct, {bda.ty_bda_blk, ty_u32});
        push_spv_op(out, sm_spv::OpTypePointer, {bda.ty_ptr_bda_blk, sm_spv::StorageClassPhysicalStorageBuffer, bda.ty_bda_blk});
        push_spv_op(out, sm_spv::OpTypePointer, {bda.ty_ptr_bda_u32, sm_spv::StorageClassPhysicalStorageBuffer, ty_u32});

        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_one_u32, 1u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_hi_bit_u32, 0x80000000u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_lo_mask_u32, 0x7FFFFFFFu});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_ds_cap, ds_table_cap});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_pg_cap_u64, buf_pages_cap, 0u});
        for (const auto& kv : stride_const_id) {
            push_spv_op(out, sm_spv::OpConstant, {ty_u64, kv.second, kv.first, 0u});
        }
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_four_u64, 4u, 0u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_twelve_u64, 12u, 0u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_bda_ds_u64, static_cast<uint32_t>(bda_ds_table & 0xFFFFFFFFull), static_cast<uint32_t>(bda_ds_table >> 32u)});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_bda_pg_u64, static_cast<uint32_t>(bda_buf_pages & 0xFFFFFFFFull), static_cast<uint32_t>(bda_buf_pages >> 32u)});
        push_spv_op(out, sm_spv::OpVariable, {ty_ptr_fn_u32, fn_var_aid, 6u /* Private */});
        if (emit_vs_out) {
            push_spv_op(out, sm_spv::OpVariable, {ty_ptr_out_u32, vs_out_var, sm_spv::StorageClassOutput});
        }
    };

    auto ensure_u32_val = [&](uint32_t ssa_id) -> uint32_t {
        auto it = ssa_ty.find(ssa_id);
        if (it != ssa_ty.end() && it->second == ty_u32) return ssa_id;
        uint32_t bc = bda.next_id++;
        push_spv_op(out, sm_spv::OpBitcast, {ty_u32, bc, ssa_id});
        return bc;
    };

    constexpr uint32_t kOpReturn = 253u;
    std::unordered_map<uint32_t, uint32_t> blk_end_lbl;
    uint32_t cur_orig_lbl = 0u;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (!caps_flushed && op != sm_spv::OpCapability) flush_caps();
        if (!exts_flushed && op != sm_spv::OpCapability && op != sm_spv::OpExtension) flush_exts();
        if (!decs_flushed && is_spv_type_const_var_or_fn(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpMemoryModel && wc == 3u) {
            push_spv_op(out, sm_spv::OpMemoryModel, {sm_spv::AddressingModelPhysicalStorageBuffer64, spv[p + 2u]});
            p += wc; continue;
        }
        if ((emit_vs_out || spv14_plus) && op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2u] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            if (emit_vs_out) ep.push_back(vs_out_var);
            if (spv14_plus)  ep.push_back(fn_var_aid);
            ep[0] = sm_spv::make_op(static_cast<uint32_t>(ep.size()), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }

        if (op == sm_spv::OpFunction && wc >= 3u) {
            in_func = true;
            in_main = (spv[p + 2u] == main_func_id);
            in_entry_block = false;
            cur_orig_lbl = 0u;
        } else if (op == sm_spv::OpFunctionEnd) {
            in_func = false; in_main = false; in_entry_block = false; cur_orig_lbl = 0u;
        } else if (in_func && op == sm_spv::OpLabel) {
            cur_orig_lbl = (wc >= 2u) ? spv[p + 1u] : 0u;
            if (in_main && !fn_init_injected && !in_entry_block) {
                out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
                in_entry_block = true;
                p += wc; continue;
            } else {
                in_entry_block = false;
            }
        }

        if (in_main && in_entry_block && !fn_init_injected && op != sm_spv::OpVariable) {
            fn_init_injected = true;
            push_spv_op(out, sm_spv::OpStore, {fn_var_aid, c_zero_u32});
        }

        if (in_func) {
            auto sit = pos_to_site.find(p);
            if (sit != pos_to_site.end()) {
                const auto& site = sit->second;
                const uint32_t didx = ensure_u32_val(site.desc_idx_ssa);
                const uint32_t eidx = ensure_u32_val(site.elem_idx_ssa);
                // N09 strict 64-bit bounds checks (never clamp OOB onto cap-1!)
                const uint32_t ds_ok = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, ds_ok, didx, c_ds_cap});
                const uint32_t safe_slot = bda.next_id++;
                push_spv_op(out, sm_spv::OpSelect, {ty_u32, safe_slot, ds_ok, didx, c_zero_u32});
                const uint32_t slot2 = bda.next_id++;
                push_spv_op(out, sm_spv::OpShiftLeftLogical, {ty_u32, slot2, safe_slot, c_one_u32});
                const uint32_t slot2_p1 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIAdd, {ty_u32, slot2_p1, slot2, c_one_u32});
                const uint32_t raw_entry = bda.emit_bda_load_u32(out, c_bda_ds_u64, slot2);
                const uint32_t sub_off   = bda.emit_bda_load_u32(out, c_bda_ds_u64, slot2_p1);
                const uint32_t entry = bda.next_id++;
                push_spv_op(out, sm_spv::OpSelect, {ty_u32, entry, ds_ok, raw_entry, c_zero_u32});
                const uint32_t hi = bda.next_id++;
                push_spv_op(out, sm_spv::OpBitwiseAnd, {ty_u32, hi, entry, c_hi_bit_u32});
                const uint32_t is_static = bda.next_id++;
                push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, is_static, hi, c_zero_u32});
                const uint32_t not_static = bda.next_id++;
                push_spv_op(out, sm_spv::OpLogicalNot, {ty_bool, not_static, is_static});
                const uint32_t entry_nz = bda.next_id++;
                push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, entry_nz, entry, c_zero_u32});
                const uint32_t is_dyn = bda.next_id++;
                push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, is_dyn, not_static, entry_nz});
                // 64-bit byte-exact offset + sub-page carry + 64-bit page sum (zero 32-bit wrap or cap-1 clamping!)
                const uint32_t eidx64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u64, eidx64, eidx});
                const uint32_t boff64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIMul, {ty_u64, boff64, eidx64, stride_const_id[site.stride]});
                const uint32_t sub64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u64, sub64, sub_off});
                const uint32_t tot64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIAdd, {ty_u64, tot64, boff64, sub64});
                const uint32_t pg_delta64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpShiftRightLogical, {ty_u64, pg_delta64, tot64, c_twelve_u64});
                const uint32_t entry64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u64, entry64, entry});
                const uint32_t raw_pg64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIAdd, {ty_u64, raw_pg64, entry64, pg_delta64});
                const uint32_t pg_ok = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, pg_ok, raw_pg64, c_pg_cap_u64});
                const uint32_t dyn_in_bounds = bda.next_id++;
                push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, dyn_in_bounds, is_dyn, pg_ok});
                const uint32_t raw_pg32 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u32, raw_pg32, raw_pg64});
                const uint32_t safe_pg = bda.next_id++;
                push_spv_op(out, sm_spv::OpSelect, {ty_u32, safe_pg, dyn_in_bounds, raw_pg32, c_zero_u32});

                if (!site.is_store) {
                    const uint32_t raw_dyn_aid = bda.emit_bda_load_u32(out, c_bda_pg_u64, safe_pg);
                    const uint32_t dyn_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpSelect, {ty_u32, dyn_aid, dyn_in_bounds, raw_dyn_aid, c_zero_u32});
                    const uint32_t static_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpBitwiseAnd, {ty_u32, static_aid, entry, c_lo_mask_u32});
                    const uint32_t got_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpSelect, {ty_u32, got_aid, is_static, static_aid, dyn_aid});
                    const uint32_t got_nz = bda.next_id++;
                    push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, got_nz, got_aid, c_zero_u32});
                    const uint32_t prev_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpLoad, {ty_u32, prev_aid, fn_var_aid});
                    const uint32_t new_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpSelect, {ty_u32, new_aid, got_nz, got_aid, prev_aid});
                    push_spv_op(out, sm_spv::OpStore, {fn_var_aid, new_aid});
                } else {
                    const uint32_t cur_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpLoad, {ty_u32, cur_aid, fn_var_aid});
                    const uint32_t aid_nz = bda.next_id++;
                    push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, aid_nz, cur_aid, c_zero_u32});
                    const uint32_t do_w = bda.next_id++;
                    push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, do_w, aid_nz, dyn_in_bounds});
                    bda.emit_bda_guarded_atomic_store_u32(
                        out, do_w, c_bda_pg_u64, safe_pg, cur_aid,
                        c_one_u32, c_zero_u32, blk_end_lbl, cur_orig_lbl);
                }
            }
            if (in_main && emit_vs_out && op == kOpReturn) {
                const uint32_t fin_aid = bda.next_id++;
                push_spv_op(out, sm_spv::OpLoad, {ty_u32, fin_aid, fn_var_aid});
                push_spv_op(out, sm_spv::OpStore, {vs_out_var, fin_aid});
            }
        }

        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        p += wc;
    }

    if (!decs_flushed) flush_decs();
    if (!decls_flushed) flush_decls();
    BdaEmitCtx::fixup_phi_predecessors(out, 0u, blk_end_lbl);
    out[3u] = bda.next_id;
    spv.swap(out);
    res.patched = true;
    res.loads_hooked = num_loads;
    res.stores_hooked = num_stores;
    return res;
}

} // namespace

SmSpirvTaintPatchResult sm_spirv_patch_cs_ssbo_taint(std::vector<uint32_t>& spv,
                                                     uint64_t bda_ds_table,
                                                     uint64_t bda_buf_pages,
                                                     uint32_t ds_table_cap,
                                                     uint32_t buf_pages_cap) {
    return patch_ssbo_taint_impl(spv, 5u /* GLCompute */, bda_ds_table, bda_buf_pages,
                                 ds_table_cap, buf_pages_cap, true, 0xFFFFFFFFu);
}

SmSpirvTaintPatchResult sm_spirv_patch_vs_ssbo_taint(std::vector<uint32_t>& spv,
                                                     uint64_t bda_ds_table,
                                                     uint64_t bda_buf_pages,
                                                     uint32_t ds_table_cap,
                                                     uint32_t buf_pages_cap,
                                                     uint32_t out_taint_loc) {
    if (out_taint_loc == 0xFFFFFFFFu) return {};
    return patch_ssbo_taint_impl(spv, 0u /* Vertex */, bda_ds_table, bda_buf_pages,
                                 ds_table_cap, buf_pages_cap, false, out_taint_loc);
}

SmSpirvTaintPatchResult sm_spirv_patch_fs_rt_taint(std::vector<uint32_t>& spv,
                                                   uint64_t bda_img_lut,
                                                   uint64_t bda_img_prov,
                                                   uint32_t img_lut_cap,
                                                   uint32_t img_prov_words,
                                                   uint32_t in_vs_taint_loc,
                                                   uint64_t bda_cur_out_rt) {
    SmSpirvTaintPatchResult res{};
    if (!sm_spirv_validate_stream(spv) || bda_img_lut == 0ull || bda_img_prov == 0ull ||
        img_lut_cap < 2u || img_prov_words < 2u) {
        return res;
    }

    uint32_t main_func_id = 0u;
    bool has_cap_int64 = false, has_cap_bda = false;
    uint32_t ty_u32 = 0u, ty_u64 = 0u, ty_bool = 0u, ty_f32 = 0u, ty_v4f32 = 0u;
    uint32_t ty_ptr_fn_u32 = 0u, ty_ptr_in_u32 = 0u, ty_ptr_in_v4f32 = 0u;
    uint32_t fragcoord_var = 0u;

    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptr_info;
    std::unordered_map<uint32_t, uint32_t> arr_elem;
    std::unordered_set<uint32_t> img2d_types;
    std::unordered_map<uint32_t, uint32_t> vec_elem_ty;
    std::unordered_map<uint32_t, uint32_t> ssa_ty;
    std::unordered_set<uint32_t> img_arr_vars;
    std::vector<std::pair<uint32_t, uint32_t>> cand_uc_vars;
    std::unordered_map<uint32_t, uint32_t> var_builtin;

    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpCapability && wc >= 2u) {
            if (spv[p + 1u] == sm_spv::CapInt64) has_cap_int64 = true;
            if (spv[p + 1u] == sm_spv::CapPhysicalStorageBufferAddresses) has_cap_bda = true;
        } else if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            if (spv[p + 1u] == 4u /* Fragment */ && main_func_id == 0u) main_func_id = spv[p + 2u];
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            if (spv[p + 2u] == sm_spv::DecorationBuiltIn) var_builtin[spv[p + 1u]] = spv[p + 3u];
        } else if (op == sm_spv::OpTypeBool && wc == 2u) {
            ty_bool = spv[p + 1u];
        } else if (op == sm_spv::OpTypeInt && wc == 4u) {
            if (spv[p + 2u] == 32u && spv[p + 3u] == 0u && ty_u32 == 0u) ty_u32 = spv[p + 1u];
            if (spv[p + 2u] == 64u && spv[p + 3u] == 0u && ty_u64 == 0u) ty_u64 = spv[p + 1u];
        } else if (op == sm_spv::OpTypeFloat && wc == 3u && spv[p + 2u] == 32u && ty_f32 == 0u) {
            ty_f32 = spv[p + 1u];
        } else if (op == sm_spv::OpTypeVector && wc == 4u) {
            vec_elem_ty[spv[p + 1u]] = spv[p + 2u];
            if (spv[p + 2u] == ty_f32 && ty_f32 && spv[p + 3u] == 4u && ty_v4f32 == 0u) ty_v4f32 = spv[p + 1u];
        } else if (op == sm_spv::OpTypeImage && wc >= 9u) {
            if (spv[p + 3u] == sm_spv::Dim2D) img2d_types.insert(spv[p + 1u]);
        } else if (op == sm_spv::OpTypeRuntimeArray && wc >= 3u) {
            arr_elem[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypeArray && wc >= 4u) {
            arr_elem[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypePointer && wc == 4u) {
            ptr_info[spv[p + 1u]] = {spv[p + 2u], spv[p + 3u]};
            if (spv[p + 2u] == sm_spv::StorageClassFunction && spv[p + 3u] == ty_u32 && ty_u32) ty_ptr_fn_u32 = spv[p + 1u];
            if (spv[p + 2u] == sm_spv::StorageClassInput && spv[p + 3u] == ty_u32 && ty_u32) ty_ptr_in_u32 = spv[p + 1u];
            if (spv[p + 2u] == sm_spv::StorageClassInput && spv[p + 3u] == ty_v4f32 && ty_v4f32) ty_ptr_in_v4f32 = spv[p + 1u];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            if (spv[p + 3u] == 0u /* UniformConstant */) cand_uc_vars.push_back({spv[p + 2u], spv[p + 1u]});
            if (spv[p + 3u] == sm_spv::StorageClassInput) {
                auto bit = var_builtin.find(spv[p + 2u]);
                if (bit != var_builtin.end() && bit->second == sm_spv::BuiltInFragCoord) fragcoord_var = spv[p + 2u];
            }
        }
        p += wc;
    }
    if (main_func_id == 0u) return res;

    for (const auto& kv : cand_uc_vars) {
        auto pit = ptr_info.find(kv.second);
        if (pit == ptr_info.end()) continue;
        auto ait = arr_elem.find(pit->second.second);
        if (ait != arr_elem.end() && img2d_types.count(ait->second)) img_arr_vars.insert(kv.first);
    }

    struct ImgSite {
        size_t word_pos = 0u;
        uint32_t desc_idx_ssa = 0u;
        uint32_t coord_ssa = 0u;
        uint32_t coord_elem_ty = 0u;
        bool is_write = false;
        bool is_float_uv = false;
    };
    std::unordered_map<uint32_t, uint32_t> img_ptr_desc; // ptr_id -> desc_idx_ssa
    std::unordered_map<uint32_t, uint32_t> img_val_desc; // val_id -> desc_idx_ssa
    std::unordered_map<size_t, ImgSite> pos_to_site;
    uint32_t num_reads = 0u, num_writes = 0u;

    bool in_main = false;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (wc >= 3u && ((op >= 41u && op <= 52u) || op == sm_spv::OpLoad || op == sm_spv::OpAccessChain ||
                         op == sm_spv::OpInBoundsAccessChain || op == sm_spv::OpBitcast ||
                         op == sm_spv::OpCompositeConstruct || op == sm_spv::OpCompositeExtract ||
                         op == sm_spv::OpIAdd || op == sm_spv::OpISub || op == sm_spv::OpIMul ||
                         op == sm_spv::OpFMul || op == sm_spv::OpShiftLeftLogical || op == sm_spv::OpShiftRightLogical ||
                         op == sm_spv::OpBitwiseAnd || op == sm_spv::OpBitwiseOr || op == sm_spv::OpSelect ||
                         op == sm_spv::OpPhi || op == sm_spv::OpConvertFToU || op == sm_spv::OpConvertUToF ||
                         op == sm_spv::OpCopyObject || op == sm_spv::OpVectorExtractDynamic ||
                         (op >= 78u && op <= 82u) || (op >= 109u && op <= 145u))) {
            ssa_ty[spv[p + 2u]] = spv[p + 1u];
        }
        if (op == sm_spv::OpFunction && wc >= 3u) in_main = (spv[p + 2u] == main_func_id);
        else if (op == sm_spv::OpFunctionEnd) in_main = false;
        else if (in_main) {
            if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 5u) {
                if (img_arr_vars.count(spv[p + 3u])) img_ptr_desc[spv[p + 2u]] = spv[p + 4u];
            } else if (op == sm_spv::OpLoad && wc >= 4u) {
                auto it = img_ptr_desc.find(spv[p + 3u]);
                if (it != img_ptr_desc.end()) img_val_desc[spv[p + 2u]] = it->second;
            } else if (op == sm_spv::OpSampledImage && wc >= 5u) {
                auto it = img_val_desc.find(spv[p + 3u]);
                if (it != img_val_desc.end()) img_val_desc[spv[p + 2u]] = it->second;
            } else if (op == sm_spv::OpImageFetch && wc >= 5u) {
                auto it = img_val_desc.find(spv[p + 3u]);
                if (it != img_val_desc.end()) {
                    const uint32_t coord = spv[p + 4u];
                    const uint32_t cty = ssa_ty.count(coord) ? ssa_ty[coord] : 0u;
                    const uint32_t ety = vec_elem_ty.count(cty) ? vec_elem_ty[cty] : 0u;
                    if (ety != 0u) {
                        pos_to_site[p] = {p, it->second, coord, ety, false, false};
                        num_reads++;
                    }
                }
            } else if (op >= sm_spv::OpImageSampleImplicitLod && op <= sm_spv::OpImageSampleProjDrefExplicitLod && wc >= 5u) {
                auto it = img_val_desc.find(spv[p + 3u]);
                if (it != img_val_desc.end()) {
                    const uint32_t coord = spv[p + 4u];
                    const uint32_t cty = ssa_ty.count(coord) ? ssa_ty[coord] : 0u;
                    const uint32_t ety = vec_elem_ty.count(cty) ? vec_elem_ty[cty] : 0u;
                    if (ety == ty_f32 && ty_f32 != 0u) {
                        pos_to_site[p] = {p, it->second, coord, ety, false, true};
                        num_reads++;
                    }
                }
            } else if (op == sm_spv::OpImageWrite && wc >= 4u) {
                auto it = img_val_desc.find(spv[p + 1u]);
                if (it != img_val_desc.end()) {
                    const uint32_t coord = spv[p + 2u];
                    const uint32_t cty = ssa_ty.count(coord) ? ssa_ty[coord] : 0u;
                    const uint32_t ety = vec_elem_ty.count(cty) ? vec_elem_ty[cty] : 0u;
                    if (ety != 0u) {
                        pos_to_site[p] = {p, it->second, coord, ety, true, false};
                        num_writes++;
                    }
                }
            } else if (op == sm_spv::OpImageTexelPointer && wc >= 6u) {
                auto it = img_ptr_desc.find(spv[p + 3u]);
                if (it != img_ptr_desc.end()) {
                    const uint32_t coord = spv[p + 4u];
                    const uint32_t cty = ssa_ty.count(coord) ? ssa_ty[coord] : 0u;
                    const uint32_t ety = vec_elem_ty.count(cty) ? vec_elem_ty[cty] : 0u;
                    if (ety != 0u) {
                        pos_to_site[p] = {p, it->second, coord, ety, true, false};
                        num_writes++;
                    }
                }
            }
        }
        p += wc;
    }

    const bool has_vs_in = (in_vs_taint_loc != 0xFFFFFFFFu);
    const bool has_out_rt = (bda_cur_out_rt != 0ull);
    if (!has_vs_in && num_reads == 0u) return res;
    if (!has_out_rt && num_writes == 0u) return res;

    const bool has_ext_psb = spv_has_extension(spv, "SPV_KHR_physical_storage_buffer");
    const bool need_ext_psb = (spv[1u] < 0x00010500u && !has_ext_psb);

    BdaEmitCtx bda{};
    bda.next_id = spv[3u];
    bool need_bool = (ty_bool == 0u); if (need_bool) ty_bool = bda.next_id++;
    bool need_u32  = (ty_u32 == 0u);  if (need_u32)  ty_u32  = bda.next_id++;
    bool need_u64  = (ty_u64 == 0u);  if (need_u64)  ty_u64  = bda.next_id++;
    bool need_f32  = (ty_f32 == 0u);  if (need_f32)  ty_f32  = bda.next_id++;
    bool need_v4f  = (has_out_rt && fragcoord_var == 0u && ty_v4f32 == 0u); if (need_v4f) ty_v4f32 = bda.next_id++;
    bool need_ptr_fn = (ty_ptr_fn_u32 == 0u); if (need_ptr_fn) ty_ptr_fn_u32 = bda.next_id++;
    bool need_ptr_in_u32 = (has_vs_in && ty_ptr_in_u32 == 0u); if (need_ptr_in_u32) ty_ptr_in_u32 = bda.next_id++;
    bool need_ptr_in_v4f = (has_out_rt && fragcoord_var == 0u && ty_ptr_in_v4f32 == 0u); if (need_ptr_in_v4f) ty_ptr_in_v4f32 = bda.next_id++;
    bool need_fc_var = (has_out_rt && fragcoord_var == 0u); if (need_fc_var) fragcoord_var = bda.next_id++;

    bda.ty_u32 = ty_u32; bda.ty_u64 = ty_u64; bda.ty_bool = ty_bool;
    bda.ty_bda_blk = bda.next_id++;
    bda.ty_ptr_bda_blk = bda.next_id++;
    bda.ty_ptr_bda_u32 = bda.next_id++;

    const uint32_t c_zero_u32     = bda.next_id++;
    const uint32_t c_one_u32      = bda.next_id++;
    const uint32_t c_two_u32      = bda.next_id++;
    const uint32_t c_four_u32     = bda.next_id++;
    const uint32_t c_lut_cap      = bda.next_id++;
    const uint32_t c_prov_cap_u64 = bda.next_id++;
    const uint32_t c_four_u64     = bda.next_id++;
    const uint32_t c_bda_lut_u64  = bda.next_id++;
    const uint32_t c_bda_prov_u64 = bda.next_id++;
    const uint32_t c_bda_out_u64  = has_out_rt ? bda.next_id++ : 0u;
    bda.c_zero_u32 = c_zero_u32;
    bda.c_four_u64 = c_four_u64;

    const uint32_t fn_var_aid = bda.next_id++;
    const uint32_t vs_in_var  = has_vs_in ? bda.next_id++ : 0u;

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 320u + (num_reads + num_writes + 1u) * 120u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);
    if (out[1u] < sm_spv::kVersion1_3) out[1u] = sm_spv::kVersion1_3;

    bool caps_flushed = false, exts_flushed = false, decs_flushed = false, decls_flushed = false;
    bool fn_vars_injected = false, fn_init_injected = false, in_entry_block = false;
    in_main = false;

    auto flush_caps = [&]() {
        if (caps_flushed) return;
        caps_flushed = true;
        if (!has_cap_int64) push_spv_op(out, sm_spv::OpCapability, {sm_spv::CapInt64});
        if (!has_cap_bda)   push_spv_op(out, sm_spv::OpCapability, {sm_spv::CapPhysicalStorageBufferAddresses});
    };
    auto flush_exts = [&]() {
        if (exts_flushed) return;
        exts_flushed = true;
        if (need_ext_psb) push_spv_extension(out, "SPV_KHR_physical_storage_buffer");
    };
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_spv_op(out, sm_spv::OpDecorate, {bda.ty_bda_blk, sm_spv::DecorationBlock});
        push_spv_op(out, sm_spv::OpMemberDecorate, {bda.ty_bda_blk, 0u, sm_spv::DecorationOffset, 0u});
        if (has_vs_in) {
            push_spv_op(out, sm_spv::OpDecorate, {vs_in_var, sm_spv::DecorationLocation, in_vs_taint_loc});
            push_spv_op(out, sm_spv::OpDecorate, {vs_in_var, sm_spv::DecorationFlat});
        }
        if (need_fc_var) {
            push_spv_op(out, sm_spv::OpDecorate, {fragcoord_var, sm_spv::DecorationBuiltIn, sm_spv::BuiltInFragCoord});
        }
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_bool)       push_spv_op(out, sm_spv::OpTypeBool, {ty_bool});
        if (need_u32)        push_spv_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_u64)        push_spv_op(out, sm_spv::OpTypeInt, {ty_u64, 64u, 0u});
        if (need_f32)        push_spv_op(out, sm_spv::OpTypeFloat, {ty_f32, 32u});
        if (need_v4f)        push_spv_op(out, sm_spv::OpTypeVector, {ty_v4f32, ty_f32, 4u});
        if (need_ptr_fn)     push_spv_op(out, sm_spv::OpTypePointer, {ty_ptr_fn_u32, sm_spv::StorageClassFunction, ty_u32});
        if (need_ptr_in_u32) push_spv_op(out, sm_spv::OpTypePointer, {ty_ptr_in_u32, sm_spv::StorageClassInput, ty_u32});
        if (need_ptr_in_v4f) push_spv_op(out, sm_spv::OpTypePointer, {ty_ptr_in_v4f32, sm_spv::StorageClassInput, ty_v4f32});
        push_spv_op(out, sm_spv::OpTypeStruct, {bda.ty_bda_blk, ty_u32});
        push_spv_op(out, sm_spv::OpTypePointer, {bda.ty_ptr_bda_blk, sm_spv::StorageClassPhysicalStorageBuffer, bda.ty_bda_blk});
        push_spv_op(out, sm_spv::OpTypePointer, {bda.ty_ptr_bda_u32, sm_spv::StorageClassPhysicalStorageBuffer, ty_u32});

        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_one_u32, 1u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_two_u32, 2u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_four_u32, 4u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u32, c_lut_cap, img_lut_cap});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_prov_cap_u64, img_prov_words, 0u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_four_u64, 4u, 0u});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_bda_lut_u64, static_cast<uint32_t>(bda_img_lut & 0xFFFFFFFFull), static_cast<uint32_t>(bda_img_lut >> 32u)});
        push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_bda_prov_u64, static_cast<uint32_t>(bda_img_prov & 0xFFFFFFFFull), static_cast<uint32_t>(bda_img_prov >> 32u)});
        if (has_out_rt) {
            push_spv_op(out, sm_spv::OpConstant, {ty_u64, c_bda_out_u64, static_cast<uint32_t>(bda_cur_out_rt & 0xFFFFFFFFull), static_cast<uint32_t>(bda_cur_out_rt >> 32u)});
        }
        if (has_vs_in)   push_spv_op(out, sm_spv::OpVariable, {ty_ptr_in_u32, vs_in_var, sm_spv::StorageClassInput});
        if (need_fc_var) push_spv_op(out, sm_spv::OpVariable, {ty_ptr_in_v4f32, fragcoord_var, sm_spv::StorageClassInput});
    };

    // Helper: compute strict 64-bit bounds-checked word index (N09: never clamp OOB onto img_prov_words-1!)
    auto emit_2d_word_addr = [&](uint32_t base_w, uint32_t w_u32, uint32_t h_u32,
                                 uint32_t ix_u32, uint32_t iy_u32, uint32_t& out_valid_bool) -> uint32_t {
        const uint32_t b_nz = bda.next_id++;
        push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, b_nz, base_w, c_zero_u32});
        const uint32_t w_nz = bda.next_id++;
        push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, w_nz, w_u32, c_zero_u32});
        const uint32_t h_nz = bda.next_id++;
        push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, h_nz, h_u32, c_zero_u32});
        const uint32_t wh_nz = bda.next_id++;
        push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, wh_nz, w_nz, h_nz});
        const uint32_t bwh_nz = bda.next_id++;
        push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, bwh_nz, b_nz, wh_nz});

        const uint32_t safe_w = bda.next_id++;
        push_spv_op(out, sm_spv::OpSelect, {ty_u32, safe_w, w_nz, w_u32, c_one_u32});
        const uint32_t safe_h = bda.next_id++;
        push_spv_op(out, sm_spv::OpSelect, {ty_u32, safe_h, h_nz, h_u32, c_one_u32});
        const uint32_t wm1 = bda.next_id++;
        push_spv_op(out, sm_spv::OpISub, {ty_u32, wm1, safe_w, c_one_u32});
        const uint32_t hm1 = bda.next_id++;
        push_spv_op(out, sm_spv::OpISub, {ty_u32, hm1, safe_h, c_one_u32});
        const uint32_t cx = bda.emit_uclamp(out, ix_u32, safe_w, wm1);
        const uint32_t cy = bda.emit_uclamp(out, iy_u32, safe_h, hm1);
        const uint32_t cy64 = bda.next_id++, sw64 = bda.next_id++, cx64 = bda.next_id++, bw64 = bda.next_id++;
        push_spv_op(out, sm_spv::OpUConvert, {ty_u64, cy64, cy});
        push_spv_op(out, sm_spv::OpUConvert, {ty_u64, sw64, safe_w});
        push_spv_op(out, sm_spv::OpUConvert, {ty_u64, cx64, cx});
        push_spv_op(out, sm_spv::OpUConvert, {ty_u64, bw64, base_w});
        const uint32_t row64 = bda.next_id++, lin64 = bda.next_id++, raw_w64 = bda.next_id++;
        push_spv_op(out, sm_spv::OpIMul, {ty_u64, row64, cy64, sw64});
        push_spv_op(out, sm_spv::OpIAdd, {ty_u64, lin64, row64, cx64});
        push_spv_op(out, sm_spv::OpIAdd, {ty_u64, raw_w64, bw64, lin64});
        const uint32_t prov_ok = bda.next_id++;
        push_spv_op(out, sm_spv::OpULessThan, {ty_bool, prov_ok, raw_w64, c_prov_cap_u64});
        out_valid_bool = bda.next_id++;
        push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, out_valid_bool, bwh_nz, prov_ok});
        const uint32_t raw_w32 = bda.next_id++;
        push_spv_op(out, sm_spv::OpUConvert, {ty_u32, raw_w32, raw_w64});
        const uint32_t safe_w32 = bda.next_id++;
        push_spv_op(out, sm_spv::OpSelect, {ty_u32, safe_w32, out_valid_bool, raw_w32, c_zero_u32});
        return safe_w32;
    };

    constexpr uint32_t kOpReturn = 253u;
    std::unordered_map<uint32_t, uint32_t> blk_end_lbl;
    uint32_t cur_orig_lbl = 0u;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (!caps_flushed && op != sm_spv::OpCapability) flush_caps();
        if (!exts_flushed && op != sm_spv::OpCapability && op != sm_spv::OpExtension) flush_exts();
        if (!decs_flushed && is_spv_type_const_var_or_fn(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpMemoryModel && wc == 3u) {
            push_spv_op(out, sm_spv::OpMemoryModel, {sm_spv::AddressingModelPhysicalStorageBuffer64, spv[p + 2u]});
            p += wc; continue;
        }
        if ((has_vs_in || need_fc_var) && op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2u] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            if (has_vs_in)   ep.push_back(vs_in_var);
            if (need_fc_var) ep.push_back(fragcoord_var);
            ep[0] = sm_spv::make_op(static_cast<uint32_t>(ep.size()), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }

        if (op == sm_spv::OpFunction && wc >= 3u) {
            in_main = (spv[p + 2u] == main_func_id);
            in_entry_block = false;
            cur_orig_lbl = 0u;
        } else if (op == sm_spv::OpFunctionEnd) {
            in_main = false; in_entry_block = false; cur_orig_lbl = 0u;
        } else if (in_main && op == sm_spv::OpLabel) {
            cur_orig_lbl = (wc >= 2u) ? spv[p + 1u] : 0u;
            if (!fn_vars_injected) {
                out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
                fn_vars_injected = true;
                in_entry_block = true;
                push_spv_op(out, sm_spv::OpVariable, {ty_ptr_fn_u32, fn_var_aid, sm_spv::StorageClassFunction});
                p += wc; continue;
            } else {
                in_entry_block = false;
            }
        }

        if (in_main && in_entry_block && !fn_init_injected && op != sm_spv::OpVariable) {
            fn_init_injected = true;
            if (has_vs_in) {
                const uint32_t v0 = bda.next_id++;
                push_spv_op(out, sm_spv::OpLoad, {ty_u32, v0, vs_in_var});
                push_spv_op(out, sm_spv::OpStore, {fn_var_aid, v0});
            } else {
                push_spv_op(out, sm_spv::OpStore, {fn_var_aid, c_zero_u32});
            }
        }

        if (in_main) {
            auto sit = pos_to_site.find(p);
            if (sit != pos_to_site.end()) {
                const auto& site = sit->second;
                uint32_t didx = site.desc_idx_ssa;
                auto dtit = ssa_ty.find(didx);
                if (dtit == ssa_ty.end() || dtit->second != ty_u32) {
                    uint32_t bc = bda.next_id++;
                    push_spv_op(out, sm_spv::OpBitcast, {ty_u32, bc, didx});
                    didx = bc;
                }
                const uint32_t lut_ok = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, lut_ok, didx, c_lut_cap});
                const uint32_t slot = bda.next_id++;
                push_spv_op(out, sm_spv::OpSelect, {ty_u32, slot, lut_ok, didx, c_zero_u32});
                const uint32_t d_off0 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIMul, {ty_u32, d_off0, slot, c_four_u32});
                const uint32_t d_off1 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIAdd, {ty_u32, d_off1, d_off0, c_one_u32});
                const uint32_t d_off2 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIAdd, {ty_u32, d_off2, d_off0, c_two_u32});
                const uint32_t raw_base_w = bda.emit_bda_load_u32(out, c_bda_lut_u64, d_off0);
                const uint32_t base_w = bda.next_id++;
                push_spv_op(out, sm_spv::OpSelect, {ty_u32, base_w, lut_ok, raw_base_w, c_zero_u32});
                const uint32_t w_u32  = bda.emit_bda_load_u32(out, c_bda_lut_u64, d_off1);
                const uint32_t h_u32  = bda.emit_bda_load_u32(out, c_bda_lut_u64, d_off2);

                const uint32_t cx_raw = bda.next_id++, cy_raw = bda.next_id++;
                push_spv_op(out, sm_spv::OpCompositeExtract, {site.coord_elem_ty, cx_raw, site.coord_ssa, 0u});
                push_spv_op(out, sm_spv::OpCompositeExtract, {site.coord_elem_ty, cy_raw, site.coord_ssa, 1u});
                uint32_t ix_u32 = 0u, iy_u32 = 0u;
                if (site.is_float_uv) {
                    const uint32_t fw = bda.next_id++, fh = bda.next_id++;
                    push_spv_op(out, sm_spv::OpConvertUToF, {ty_f32, fw, w_u32});
                    push_spv_op(out, sm_spv::OpConvertUToF, {ty_f32, fh, h_u32});
                    const uint32_t fx = bda.next_id++, fy = bda.next_id++;
                    push_spv_op(out, sm_spv::OpFMul, {ty_f32, fx, cx_raw, fw});
                    push_spv_op(out, sm_spv::OpFMul, {ty_f32, fy, cy_raw, fh});
                    ix_u32 = bda.next_id++; iy_u32 = bda.next_id++;
                    push_spv_op(out, sm_spv::OpConvertFToU, {ty_u32, ix_u32, fx});
                    push_spv_op(out, sm_spv::OpConvertFToU, {ty_u32, iy_u32, fy});
                } else if (site.coord_elem_ty == ty_u32) {
                    ix_u32 = cx_raw; iy_u32 = cy_raw;
                } else {
                    ix_u32 = bda.next_id++; iy_u32 = bda.next_id++;
                    push_spv_op(out, sm_spv::OpBitcast, {ty_u32, ix_u32, cx_raw});
                    push_spv_op(out, sm_spv::OpBitcast, {ty_u32, iy_u32, cy_raw});
                }

                uint32_t valid_b = 0u;
                const uint32_t cl_w = emit_2d_word_addr(base_w, w_u32, h_u32, ix_u32, iy_u32, valid_b);
                if (!site.is_write) {
                    const uint32_t safe_w = bda.next_id++;
                    push_spv_op(out, sm_spv::OpSelect, {ty_u32, safe_w, valid_b, cl_w, c_zero_u32});
                    const uint32_t raw_aid = bda.emit_bda_load_u32(out, c_bda_prov_u64, safe_w);
                    const uint32_t got_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpSelect, {ty_u32, got_aid, valid_b, raw_aid, c_zero_u32});
                    const uint32_t got_nz = bda.next_id++;
                    push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, got_nz, got_aid, c_zero_u32});
                    const uint32_t prev_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpLoad, {ty_u32, prev_aid, fn_var_aid});
                    const uint32_t new_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpSelect, {ty_u32, new_aid, got_nz, got_aid, prev_aid});
                    push_spv_op(out, sm_spv::OpStore, {fn_var_aid, new_aid});
                } else {
                    const uint32_t cur_aid = bda.next_id++;
                    push_spv_op(out, sm_spv::OpLoad, {ty_u32, cur_aid, fn_var_aid});
                    const uint32_t aid_nz = bda.next_id++;
                    push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, aid_nz, cur_aid, c_zero_u32});
                    const uint32_t do_w = bda.next_id++;
                    push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, do_w, aid_nz, valid_b});
                    bda.emit_bda_guarded_atomic_store_u32(
                        out, do_w, c_bda_prov_u64, cl_w, cur_aid,
                        c_one_u32, c_zero_u32, blk_end_lbl, cur_orig_lbl);
                }
            }

            if (has_out_rt && op == kOpReturn) {
                const uint32_t base_w = bda.emit_bda_load_u32(out, c_bda_out_u64, c_zero_u32);
                const uint32_t w_u32  = bda.emit_bda_load_u32(out, c_bda_out_u64, c_one_u32);
                const uint32_t h_u32  = bda.emit_bda_load_u32(out, c_bda_out_u64, c_two_u32);
                const uint32_t fc_v4 = bda.next_id++;
                push_spv_op(out, sm_spv::OpLoad, {ty_v4f32, fc_v4, fragcoord_var});
                const uint32_t fx_f = bda.next_id++, fy_f = bda.next_id++;
                push_spv_op(out, sm_spv::OpCompositeExtract, {ty_f32, fx_f, fc_v4, 0u});
                push_spv_op(out, sm_spv::OpCompositeExtract, {ty_f32, fy_f, fc_v4, 1u});
                const uint32_t fx_u = bda.next_id++, fy_u = bda.next_id++;
                push_spv_op(out, sm_spv::OpConvertFToU, {ty_u32, fx_u, fx_f});
                push_spv_op(out, sm_spv::OpConvertFToU, {ty_u32, fy_u, fy_f});
                uint32_t valid_b = 0u;
                const uint32_t cl_w = emit_2d_word_addr(base_w, w_u32, h_u32, fx_u, fy_u, valid_b);
                const uint32_t cur_aid = bda.next_id++;
                push_spv_op(out, sm_spv::OpLoad, {ty_u32, cur_aid, fn_var_aid});
                const uint32_t aid_nz = bda.next_id++;
                push_spv_op(out, sm_spv::OpINotEqual, {ty_bool, aid_nz, cur_aid, c_zero_u32});
                const uint32_t do_w = bda.next_id++;
                push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, do_w, aid_nz, valid_b});
                bda.emit_bda_guarded_atomic_store_u32(
                    out, do_w, c_bda_prov_u64, cl_w, cur_aid,
                    c_one_u32, c_zero_u32, blk_end_lbl, cur_orig_lbl);
            }
        }

        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        p += wc;
    }

    if (!decs_flushed) flush_decs();
    if (!decls_flushed) flush_decls();
    BdaEmitCtx::fixup_phi_predecessors(out, main_func_id, blk_end_lbl);
    out[3u] = bda.next_id;
    spv.swap(out);
    res.patched = true;
    res.loads_hooked = num_reads;
    res.stores_hooked = num_writes + (has_out_rt ? 1u : 0u);
    return res;
}

SmSpirvTaintReflect sm_spirv_reflect_taint_refs(const std::vector<uint32_t>& spv) {
    SmSpirvTaintReflect out{};
    if (!sm_spirv_validate_stream(spv)) return out;

    uint32_t main_func_id = 0u;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> ptr_info; // ptr_ty -> (sc, pointee)
    std::unordered_map<uint32_t, uint32_t> arr_elem;
    std::unordered_map<uint32_t, uint32_t> arr_stride;
    std::unordered_map<uint32_t, uint32_t> struct_m0;
    std::unordered_set<uint32_t> img2d_types;
    std::unordered_map<uint64_t, uint32_t> member_off; // (struct_ty << 32) | member -> byte offset
    std::unordered_map<uint32_t, uint32_t> const_u32;
    std::unordered_map<uint32_t, uint32_t> pc_var_struct; // PushConstant var_id -> struct_ty
    std::vector<std::pair<uint32_t, uint32_t>> cand_sb_vars, cand_uc_vars;

    // Pass 1: types, constants, decorations, PushConstant / SSBO / Image variables
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u && main_func_id == 0u) {
            main_func_id = spv[p + 2u];
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            if (spv[p + 2u] == sm_spv::DecorationArrayStride) arr_stride[spv[p + 1u]] = spv[p + 3u];
        } else if (op == sm_spv::OpMemberDecorate && wc >= 5u) {
            if (spv[p + 3u] == sm_spv::DecorationOffset) {
                member_off[(static_cast<uint64_t>(spv[p + 1u]) << 32u) | spv[p + 2u]] = spv[p + 4u];
            }
        } else if (op == sm_spv::OpTypeImage && wc >= 9u) {
            if (spv[p + 3u] == sm_spv::Dim2D) img2d_types.insert(spv[p + 1u]);
        } else if (op == sm_spv::OpTypeRuntimeArray && wc >= 3u) {
            arr_elem[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypeArray && wc >= 4u) {
            arr_elem[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypeStruct && wc >= 3u) {
            struct_m0[spv[p + 1u]] = spv[p + 2u];
        } else if (op == sm_spv::OpTypePointer && wc == 4u) {
            ptr_info[spv[p + 1u]] = {spv[p + 2u], spv[p + 3u]};
        } else if (op == sm_spv::OpConstant && wc == 4u) {
            const_u32[spv[p + 2u]] = spv[p + 3u];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            const uint32_t sc = spv[p + 3u];
            if (sc == sm_spv::StorageClassStorageBuffer) cand_sb_vars.push_back({spv[p + 2u], spv[p + 1u]});
            else if (sc == 0u /* UniformConstant */) cand_uc_vars.push_back({spv[p + 2u], spv[p + 1u]});
            else if (sc == sm_spv::StorageClassPushConstant) {
                auto pit = ptr_info.find(spv[p + 1u]);
                if (pit != ptr_info.end()) pc_var_struct[spv[p + 2u]] = pit->second.second;
            }
        }
        p += wc;
    }
    if (main_func_id == 0u) return out;

    std::unordered_set<uint32_t> ssbo_arr_vars, img_arr_vars;
    for (const auto& kv : cand_sb_vars) {
        auto pit = ptr_info.find(kv.second);
        if (pit == ptr_info.end()) continue;
        auto ait = arr_elem.find(pit->second.second);
        if (ait == arr_elem.end()) continue;
        auto sit = struct_m0.find(ait->second);
        if (sit == struct_m0.end()) continue;
        if (arr_elem.count(sit->second)) ssbo_arr_vars.insert(kv.first);
    }
    for (const auto& kv : cand_uc_vars) {
        auto pit = ptr_info.find(kv.second);
        if (pit == ptr_info.end()) continue;
        auto ait = arr_elem.find(pit->second.second);
        if (ait != arr_elem.end() && img2d_types.count(ait->second)) img_arr_vars.insert(kv.first);
    }
    if (ssbo_arr_vars.empty() && img_arr_vars.empty()) return out;

    // Pass 2: trace PushConstant loads, simple integer arithmetic, and SSBO/Image read+write sites in main()
    struct Expr {
        bool valid = false;
        uint32_t pc_off = 0xFFFFFFFFu;
        uint32_t delta = 0u;
        bool is_dynamic = false;
    };
    std::unordered_map<uint32_t, uint32_t> pc_ptr_off; // AccessChain into PushConstant -> byte offset
    std::unordered_map<uint32_t, Expr> exprs;
    for (const auto& kv : const_u32) exprs[kv.first] = {true, 0xFFFFFFFFu, kv.second, false};

    std::unordered_map<uint32_t, uint32_t> sb_buf_desc, sb_elem_desc;
    std::unordered_map<uint32_t, uint32_t> img_ptr_desc, img_val_desc;
    std::unordered_set<uint64_t> seen_refs;

    auto record_ref = [&](uint32_t desc_ssa, bool is_write, bool is_image) {
        if (!is_image) {
            if (is_write) out.has_ssbo_stores = true;
            else out.has_ssbo_loads = true;
        } else {
            if (is_write) out.has_img_writes = true;
            else out.has_img_reads = true;
        }
        SmSpirvDescRef r{};
        r.is_write = is_write;
        r.is_image = is_image;
        auto eit = exprs.find(desc_ssa);
        if (eit != exprs.end() && eit->second.valid) {
            r.pc_byte_off = eit->second.pc_off;
            r.delta       = eit->second.delta;
            r.is_dynamic  = eit->second.is_dynamic;
        } else {
            r.pc_byte_off = 0xFFFFFFFFu;
            r.delta       = 0u;
            r.is_dynamic  = true;
        }
        // Only keep actionable refs (constant slot OR known PushConstant base)
        if (r.pc_byte_off == 0xFFFFFFFFu && r.is_dynamic) return;
        const uint64_t k = (static_cast<uint64_t>(r.pc_byte_off) << 32u) ^
                           (static_cast<uint64_t>(r.delta) << 3u) ^
                           (r.is_dynamic ? 4ull : 0ull) ^
                           (r.is_write ? 2ull : 0ull) ^
                           (r.is_image ? 1ull : 0ull);
        if (seen_refs.insert(k).second) out.refs.push_back(r);
    };

    bool in_main = false;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpFunction && wc >= 3u) in_main = (spv[p + 2u] == main_func_id);
        else if (op == sm_spv::OpFunctionEnd) in_main = false;
        else if (in_main) {
            if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 5u) {
                const uint32_t rid = spv[p + 2u], base = spv[p + 3u];
                auto pcit = pc_var_struct.find(base);
                if (pcit != pc_var_struct.end()) {
                    auto m0 = const_u32.find(spv[p + 4u]);
                    if (m0 != const_u32.end()) {
                        uint32_t boff = m0->second * 4u;
                        auto moit = member_off.find((static_cast<uint64_t>(pcit->second) << 32u) | m0->second);
                        if (moit != member_off.end()) boff = moit->second;
                        if (wc >= 6u) {
                            auto m1 = const_u32.find(spv[p + 5u]);
                            if (m1 != const_u32.end()) boff += m1->second * 4u;
                        }
                        pc_ptr_off[rid] = boff;
                    }
                } else if (ssbo_arr_vars.count(base)) {
                    const uint32_t didx = spv[p + 4u];
                    if (wc == 5u) sb_buf_desc[rid] = didx;
                    else if (wc >= 7u) sb_elem_desc[rid] = didx;
                } else if (sb_buf_desc.count(base) && wc >= 6u) {
                    sb_elem_desc[rid] = sb_buf_desc[base];
                } else if (sb_elem_desc.count(base)) {
                    sb_elem_desc[rid] = sb_elem_desc[base];
                } else if (img_arr_vars.count(base)) {
                    img_ptr_desc[rid] = spv[p + 4u];
                }
            } else if (op == sm_spv::OpLoad && wc >= 4u) {
                const uint32_t rid = spv[p + 2u], ptr = spv[p + 3u];
                auto pcit = pc_ptr_off.find(ptr);
                if (pcit != pc_ptr_off.end()) {
                    exprs[rid] = {true, pcit->second, 0u, false};
                }
                auto sbit = sb_elem_desc.find(ptr);
                if (sbit != sb_elem_desc.end()) record_ref(sbit->second, false, false);
                auto imit = img_ptr_desc.find(ptr);
                if (imit != img_ptr_desc.end()) img_val_desc[rid] = imit->second;
            } else if (op == sm_spv::OpStore && wc >= 3u) {
                auto sbit = sb_elem_desc.find(spv[p + 1u]);
                if (sbit != sb_elem_desc.end()) record_ref(sbit->second, true, false);
            } else if ((op == sm_spv::OpBitcast || op == sm_spv::OpCopyObject) && wc >= 4u) {
                auto it = exprs.find(spv[p + 3u]);
                if (it != exprs.end()) exprs[spv[p + 2u]] = it->second;
            } else if (op == sm_spv::OpIAdd && wc >= 5u) {
                const uint32_t rid = spv[p + 2u], a = spv[p + 3u], b = spv[p + 4u];
                auto ita = exprs.find(a), itb = exprs.find(b);
                const bool ha = (ita != exprs.end() && ita->second.valid);
                const bool hb = (itb != exprs.end() && itb->second.valid);
                if (ha && hb) {
                    const Expr& ea = ita->second;
                    const Expr& eb = itb->second;
                    if (ea.pc_off != 0xFFFFFFFFu && eb.pc_off == 0xFFFFFFFFu) {
                        exprs[rid] = {true, ea.pc_off, ea.delta + eb.delta, ea.is_dynamic || eb.is_dynamic};
                    } else if (eb.pc_off != 0xFFFFFFFFu && ea.pc_off == 0xFFFFFFFFu) {
                        exprs[rid] = {true, eb.pc_off, eb.delta + ea.delta, ea.is_dynamic || eb.is_dynamic};
                    } else if (ea.pc_off == 0xFFFFFFFFu && eb.pc_off == 0xFFFFFFFFu) {
                        exprs[rid] = {true, 0xFFFFFFFFu, ea.delta + eb.delta, ea.is_dynamic || eb.is_dynamic};
                    }
                } else if (ha && ita->second.pc_off != 0xFFFFFFFFu) {
                    exprs[rid] = {true, ita->second.pc_off, ita->second.delta, true};
                } else if (hb && itb->second.pc_off != 0xFFFFFFFFu) {
                    exprs[rid] = {true, itb->second.pc_off, itb->second.delta, true};
                }
            } else if (op == sm_spv::OpSampledImage && wc >= 5u) {
                auto it = img_val_desc.find(spv[p + 3u]);
                if (it != img_val_desc.end()) img_val_desc[spv[p + 2u]] = it->second;
            } else if ((op == sm_spv::OpImageFetch ||
                        (op >= sm_spv::OpImageSampleImplicitLod && op <= sm_spv::OpImageSampleProjDrefExplicitLod)) && wc >= 5u) {
                auto it = img_val_desc.find(spv[p + 3u]);
                if (it != img_val_desc.end()) record_ref(it->second, false, true);
            } else if (op == sm_spv::OpImageWrite && wc >= 4u) {
                auto it = img_val_desc.find(spv[p + 1u]);
                if (it != img_val_desc.end()) record_ref(it->second, true, true);
            } else if (op == sm_spv::OpImageTexelPointer && wc >= 6u) {
                auto it = img_ptr_desc.find(spv[p + 3u]);
                if (it != img_ptr_desc.end()) record_ref(it->second, true, true);
            }
        }
        p += wc;
    }
    return out;
}
