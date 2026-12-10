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

SmSpirvInstPatchResult sm_spirv_patch_vs_emit_instance_id(std::vector<uint32_t>& spv,
                                                          uint32_t out_loc,
                                                          uint32_t inst_input_loc,
                                                          uint32_t pipe_tag) {
    SmSpirvInstPatchResult res{};
    if (!sm_spirv_validate_stream(spv)) return res;

    // SPIR-V standard constants (verbatim from Khronos SPIR-V Unified Spec)
    constexpr uint32_t kExecModelVertex     = 0u;
    constexpr uint32_t kDecFlat             = 14u;
    constexpr uint32_t kBuiltInInstIdx      = 43u;
    constexpr uint32_t kBuiltInDrawIdx      = 4426u;
    constexpr uint32_t kOpBitcast           = 124u;
    constexpr uint32_t kOpConvertFToS       = 110u;
    constexpr uint32_t kOpIAdd              = 128u;
    constexpr uint32_t kOpFAdd              = 129u;
    constexpr uint32_t kOpISub              = 130u;
    constexpr uint32_t kOpIMul              = 132u;
    constexpr uint32_t kOpFMul              = 133u;
    constexpr uint32_t kOpShiftRightLogical = 194u;
    constexpr uint32_t kOpShiftRightArith   = 195u;
    constexpr uint32_t kOpShiftLeftLogical  = 196u;
    constexpr uint32_t kOpBitwiseOr         = 197u;
    constexpr uint32_t kOpBitwiseXor        = 198u;
    constexpr uint32_t kOpBitwiseAnd        = 199u;
    constexpr uint32_t kOpReturn            = 253u;

    uint32_t main_func_id = 0u;
    uint32_t ty_u32 = 0u, ty_s32 = 0u, ty_f32 = 0u, ty_v4u32 = 0u, ty_ptr_out_v4u32 = 0u;
    std::unordered_set<uint32_t> u32_types, s32_types, f32_types;
    std::unordered_map<uint32_t, uint32_t> v4_elem_ty;
    std::unordered_map<uint32_t, uint32_t> ptr_sc, ptr_pointee;
    std::unordered_map<uint32_t, uint32_t> var_ty, var_sc, loc_dec, bi_dec;
    std::unordered_set<uint32_t> out_locs_used;
    uint32_t ep_count = 0u;

    // Pass 1: Reflect types, globals, entry point, and existing decorations
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            ep_count++;
            if (spv[p + 1] == kExecModelVertex && main_func_id == 0u) main_func_id = spv[p + 2];
        } else if (op == sm_spv::OpTypeInt && wc >= 4u && spv[p + 2] == 32u) {
            if (spv[p + 3] == 0u) { u32_types.insert(spv[p + 1]); if (!ty_u32) ty_u32 = spv[p + 1]; }
            else                  { s32_types.insert(spv[p + 1]); if (!ty_s32) ty_s32 = spv[p + 1]; }
        } else if (op == sm_spv::OpTypeFloat && wc >= 3u && spv[p + 2] == 32u) {
            f32_types.insert(spv[p + 1]); if (!ty_f32) ty_f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeVector && wc >= 4u && spv[p + 3] == 4u) {
            v4_elem_ty[spv[p + 1]] = spv[p + 2];
            if (u32_types.count(spv[p + 2]) && !ty_v4u32) ty_v4u32 = spv[p + 1];
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            ptr_sc[spv[p + 1]] = spv[p + 2];
            ptr_pointee[spv[p + 1]] = spv[p + 3];
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4u32 && spv[p + 3] == ty_v4u32 && !ty_ptr_out_v4u32)
                ty_ptr_out_v4u32 = spv[p + 1];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            var_ty[spv[p + 2]] = spv[p + 1];
            var_sc[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            if (spv[p + 2] == sm_spv::DecorationLocation) loc_dec[spv[p + 1]] = spv[p + 3];
            else if (spv[p + 2] == sm_spv::DecorationBuiltIn) bi_dec[spv[p + 1]] = spv[p + 3];
        }
        p += wc;
    }
    if (main_func_id == 0u || ep_count != 1u) return res;
    for (const auto& kv : var_sc) {
        if (kv.second == sm_spv::StorageClassOutput) {
            auto lit = loc_dec.find(kv.first);
            if (lit != loc_dec.end()) out_locs_used.insert(lit->second);
        }
    }
    if (out_locs_used.count(out_loc)) return res;

    // Identify per-instance seed Input variable (Location == inst_input_loc, else BuiltIn InstanceIndex/DrawIndex)
    uint32_t seed_var_loc = 0u, seed_var_bi = 0u;
    for (const auto& kv : var_sc) {
        if (kv.second != sm_spv::StorageClassInput) continue;
        uint32_t vid = kv.first;
        uint32_t pt = ptr_pointee.count(var_ty[vid]) ? ptr_pointee[var_ty[vid]] : 0u;
        if (!u32_types.count(pt) && !s32_types.count(pt)) continue;
        auto bit = bi_dec.find(vid);
        if (bit != bi_dec.end() && (bit->second == kBuiltInInstIdx || bit->second == kBuiltInDrawIdx)) {
            if (!seed_var_bi || bit->second == kBuiltInInstIdx) seed_var_bi = vid;
        } else if (inst_input_loc != UINT32_MAX) {
            auto lit = loc_dec.find(vid);
            if (lit != loc_dec.end() && lit->second == inst_input_loc) seed_var_loc = vid;
        }
    }
    uint32_t seed_var = seed_var_loc ? seed_var_loc : seed_var_bi;

    // Pass 2: Universal arbitrary-depth SSA dataflow inside dominating entry chain of main_func_id.
    // Groups SSBO transform matrix loads by their originating scalar index SSA (`root_idx`),
    // automatically separating M_cur vs M_prev at ANY indirection depth (1, 2, 3...) across engines!
    struct MatGroup {
        uint32_t root_idx = 0u;
        uint32_t v4_ssa[8]{};
        uint32_t v4_elem[8]{};
        bool     v4_is_float[8]{};
        uint32_t v4_cnt = 0u;
        uint32_t base_ssa[3]{};
        bool     base_is_float[3]{};
        uint32_t base_cnt = 0u;
    };
    std::unordered_map<uint32_t, MatGroup> mat_groups;
    std::vector<uint32_t> mat_group_order;
    auto get_group = [&](uint32_t ridx) -> MatGroup& {
        auto it = mat_groups.find(ridx);
        if (it == mat_groups.end()) {
            mat_group_order.push_back(ridx);
            MatGroup& g = mat_groups[ridx];
            g.root_idx = ridx;
            return g;
        }
        return it->second;
    };

    uint32_t raw_inst_ssa = 0u;
    bool raw_inst_is_signed = false;
    uint32_t dom_l2_idx_ssa = 0u;

    if (seed_var != 0u) {
        std::unordered_set<uint32_t> ssbo_ptrs;
        for (const auto& kv : var_sc) {
            if (kv.second == sm_spv::StorageClassStorageBuffer) ssbo_ptrs.insert(kv.first);
        }
        std::unordered_set<uint32_t> tainted;
        std::unordered_set<uint32_t> dom_u32_tainted;
        std::unordered_set<uint32_t> ssbo_loaded;
        std::unordered_map<uint32_t, uint32_t> root_idx_of;
        std::unordered_map<uint32_t, std::vector<uint32_t>> vec_comp_roots;
        std::unordered_map<uint32_t, uint32_t> ssa_ty;

        bool in_main = false, in_dom_chain = false;
        uint32_t next_dom_label = 0u;

        for (size_t p = 5u; p < spv.size(); ) {
            uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
            if (op == sm_spv::OpFunction && wc >= 3u) {
                in_main = (spv[p + 2] == main_func_id);
                in_dom_chain = false;
                next_dom_label = 0u;
            } else if (op == sm_spv::OpFunctionEnd) {
                if (in_main) break;
                in_main = false;
            } else if (in_main) {
                if (op == sm_spv::OpLabel && wc >= 2u) {
                    if (next_dom_label == 0u && !raw_inst_ssa) {
                        in_dom_chain = true;
                    } else if (next_dom_label != 0u && spv[p + 1] == next_dom_label) {
                        in_dom_chain = true;
                        next_dom_label = 0u;
                    } else {
                        in_dom_chain = false;
                    }
                } else if (in_dom_chain) {
                    if (op == 249u && wc >= 2u) {
                        next_dom_label = spv[p + 1];
                        in_dom_chain = false;
                    } else if (op == 250u || op == 251u || op == 253u || op == 254u) {
                        in_dom_chain = false;
                        next_dom_label = 0u;
                    } else if (op == sm_spv::OpLoad && wc >= 4u) {
                        uint32_t rty = spv[p + 1], rid = spv[p + 2], ptr = spv[p + 3];
                        ssa_ty[rid] = rty;
                        if (ptr == seed_var && raw_inst_ssa == 0u) {
                            raw_inst_ssa = rid;
                            raw_inst_is_signed = (s32_types.count(rty) != 0u);
                            tainted.insert(rid);
                            root_idx_of[rid] = rid;
                        } else if (ssbo_ptrs.count(ptr) && tainted.count(ptr)) {
                            uint32_t pr = root_idx_of.count(ptr) ? root_idx_of[ptr] : raw_inst_ssa;
                            tainted.insert(rid);
                            ssbo_loaded.insert(rid);
                            auto vit = v4_elem_ty.find(rty);
                            if (vit != v4_elem_ty.end() && (u32_types.count(vit->second) || f32_types.count(vit->second))) {
                                MatGroup& mg = get_group(pr);
                                if (mg.v4_cnt < 8u) {
                                    mg.v4_ssa[mg.v4_cnt] = rid;
                                    mg.v4_elem[mg.v4_cnt] = vit->second;
                                    mg.v4_is_float[mg.v4_cnt] = (f32_types.count(vit->second) != 0u);
                                    mg.v4_cnt++;
                                }
                                root_idx_of[rid] = rid;
                            } else if (u32_types.count(rty) || f32_types.count(rty)) {
                                auto git = mat_groups.find(pr);
                                if (git != mat_groups.end() && git->second.v4_cnt >= 3u && git->second.base_cnt < 3u) {
                                    git->second.base_ssa[git->second.base_cnt] = rid;
                                    git->second.base_is_float[git->second.base_cnt] = (f32_types.count(rty) != 0u);
                                    git->second.base_cnt++;
                                }
                                root_idx_of[rid] = rid;
                                if (u32_types.count(rty)) dom_u32_tainted.insert(rid);
                            } else {
                                root_idx_of[rid] = rid;
                            }
                        }
                    } else if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 5u) {
                        uint32_t rty = spv[p + 1], rid = spv[p + 2], base = spv[p + 3];
                        ssa_ty[rid] = rty;
                        if (ssbo_ptrs.count(base)) {
                            ssbo_ptrs.insert(rid);
                            uint32_t idx_root = 0u;
                            bool any_t = tainted.count(base) != 0u;
                            bool any_sl = ssbo_loaded.count(base) != 0u;
                            if (root_idx_of.count(base)) idx_root = root_idx_of[base];
                            for (uint32_t k = 4u; k < wc; ++k) {
                                uint32_t idx_id = spv[p + k];
                                if (tainted.count(idx_id)) {
                                    any_t = true;
                                    if (root_idx_of.count(idx_id)) idx_root = root_idx_of[idx_id];
                                }
                                if (ssbo_loaded.count(idx_id)) any_sl = true;
                                if (dom_l2_idx_ssa == 0u && dom_u32_tainted.count(idx_id)) dom_l2_idx_ssa = idx_id;
                            }
                            if (any_t) {
                                tainted.insert(rid);
                                if (idx_root) root_idx_of[rid] = idx_root;
                            }
                            if (any_sl) ssbo_loaded.insert(rid);
                        }
                    } else if (op == sm_spv::OpCompositeConstruct && wc >= 4u) {
                        uint32_t rty = spv[p + 1], rid = spv[p + 2];
                        ssa_ty[rid] = rty;
                        std::vector<uint32_t> croots;
                        bool any_t = false, any_sl = false;
                        uint32_t first_r = 0u;
                        for (uint32_t k = 3u; k < wc; ++k) {
                            uint32_t cid = spv[p + k];
                            uint32_t cr = root_idx_of.count(cid) ? root_idx_of[cid] : 0u;
                            croots.push_back(cr);
                            if (tainted.count(cid)) { any_t = true; if (!first_r && cr) first_r = cr; }
                            if (ssbo_loaded.count(cid)) any_sl = true;
                        }
                        if (any_t) {
                            tainted.insert(rid);
                            if (first_r) root_idx_of[rid] = first_r;
                            vec_comp_roots[rid] = std::move(croots);
                        }
                        if (any_sl) ssbo_loaded.insert(rid);
                    } else if (op == sm_spv::OpCompositeExtract && wc >= 5u) {
                        uint32_t rty = spv[p + 1], rid = spv[p + 2], src = spv[p + 3], comp = spv[p + 4];
                        ssa_ty[rid] = rty;
                        if (tainted.count(src)) {
                            tainted.insert(rid);
                            auto vit = vec_comp_roots.find(src);
                            if (vit != vec_comp_roots.end() && comp < vit->second.size() && vit->second[comp] != 0u) {
                                root_idx_of[rid] = vit->second[comp];
                            } else if (root_idx_of.count(src)) {
                                root_idx_of[rid] = root_idx_of[src];
                            }
                            if (ssbo_loaded.count(src)) {
                                ssbo_loaded.insert(rid);
                                if (u32_types.count(rty)) dom_u32_tainted.insert(rid);
                            }
                        }
                    } else if (op == kOpBitcast && wc >= 4u) {
                        uint32_t rty = spv[p + 1], rid = spv[p + 2], src = spv[p + 3];
                        ssa_ty[rid] = rty;
                        if (tainted.count(src)) {
                            tainted.insert(rid);
                            if (root_idx_of.count(src)) root_idx_of[rid] = root_idx_of[src];
                            auto vit = vec_comp_roots.find(src);
                            if (vit != vec_comp_roots.end()) vec_comp_roots[rid] = vit->second;
                            if (ssbo_loaded.count(src)) {
                                ssbo_loaded.insert(rid);
                                if (u32_types.count(rty)) dom_u32_tainted.insert(rid);
                            }
                        }
                    } else if ((op == kOpIAdd || op == kOpISub || op == kOpIMul ||
                                op == kOpShiftRightLogical || op == kOpShiftRightArith ||
                                op == kOpShiftLeftLogical || op == kOpBitwiseOr ||
                                op == kOpBitwiseXor || op == kOpBitwiseAnd) && wc >= 4u) {
                        uint32_t rty = spv[p + 1], rid = spv[p + 2];
                        ssa_ty[rid] = rty;
                        bool any_t = false, any_sl = false;
                        uint32_t r = 0u;
                        for (uint32_t k = 3u; k < wc; ++k) {
                            uint32_t arg = spv[p + k];
                            if (tainted.count(arg)) { any_t = true; if (!r && root_idx_of.count(arg)) r = root_idx_of[arg]; }
                            if (ssbo_loaded.count(arg)) any_sl = true;
                        }
                        if (any_t) {
                            tainted.insert(rid);
                            if (r) root_idx_of[rid] = r;
                            if (any_sl) {
                                ssbo_loaded.insert(rid);
                                if (u32_types.count(rty)) dom_u32_tainted.insert(rid);
                            }
                        }
                    }
                } else {
                    if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 5u) {
                        uint32_t base = spv[p + 3];
                        if (ssbo_ptrs.count(base)) {
                            ssbo_ptrs.insert(spv[p + 2]);
                            if (dom_l2_idx_ssa == 0u) {
                                for (uint32_t k = 4u; k < wc; ++k) {
                                    if (dom_u32_tainted.count(spv[p + k])) {
                                        dom_l2_idx_ssa = spv[p + k];
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            p += wc;
        }
    }

    std::vector<const MatGroup*> clean_mats;
    for (uint32_t ridx : mat_group_order) {
        const MatGroup& g = mat_groups[ridx];
        if (g.v4_cnt >= 3u && g.v4_cnt <= 4u) clean_mats.push_back(&g);
    }
    const MatGroup* mat_cur = nullptr;
    const MatGroup* mat_prev = nullptr;
    bool use_dual_mat = false;
    bool use_single_mat = false;
    bool use_l2_idx = false;

    if (clean_mats.size() >= 2u) {
        mat_cur = clean_mats[0];
        mat_prev = clean_mats[1];
        use_dual_mat = true;
    } else if (clean_mats.size() == 1u && dom_l2_idx_ssa == 0u) {
        mat_cur = clean_mats[0];
        use_single_mat = true;
    } else if (dom_l2_idx_ssa != 0u) {
        use_l2_idx = true;
    } else if (clean_mats.size() == 1u) {
        mat_cur = clean_mats[0];
        use_single_mat = true;
    }

    const bool has_mat = (use_dual_mat || use_single_mat);
    const uint32_t hash_v4_cnt = use_dual_mat ? std::min(mat_cur->v4_cnt, mat_prev->v4_cnt)
                                              : (has_mat ? mat_cur->v4_cnt : 0u);
    const bool hash_has_base = use_dual_mat ? (mat_cur->base_cnt == 3u && mat_prev->base_cnt == 3u)
                                            : (has_mat && mat_cur->base_cnt == 3u);
    const uint32_t flags_4 = use_dual_mat   ? (SM_INST_FLAG_DUAL_MAT | SM_INST_FLAG_WORLD_POS)
                           : use_single_mat ? (SM_INST_FLAG_STATIC   | SM_INST_FLAG_WORLD_POS)
                           : use_l2_idx     ? (SM_INST_FLAG_STATIC)
                                            : 0u;
    const uint32_t tag_and_flags = ((flags_4 & 0xFu) << 12u) | (pipe_tag & 0xFFFu);

    uint32_t next_id = spv[3];
    bool need_u32 = (ty_u32 == 0u); if (need_u32) ty_u32 = next_id++;
    bool need_s32 = (has_mat && ty_s32 == 0u); if (need_s32) ty_s32 = next_id++;
    bool need_f32 = (has_mat && ty_f32 == 0u); if (need_f32) ty_f32 = next_id++;
    bool need_v4u32 = (ty_v4u32 == 0u); if (need_v4u32) ty_v4u32 = next_id++;
    bool need_ptr_out = (ty_ptr_out_v4u32 == 0u); if (need_ptr_out) ty_ptr_out_v4u32 = next_id++;

    const uint32_t var_out_id = next_id++;
    const uint32_t c_zero_u32 = next_id++;
    const uint32_t c_tag_flags = next_id++;
    uint32_t c_fnv_init = 0u, c_fnv_prime = 0u, c_pipe_full = 0u;
    uint32_t c_100_f32 = 0u, c_ffff_u32 = 0u, c_16_u32 = 0u;
    if (has_mat || use_l2_idx) {
        c_fnv_init  = next_id++;
        c_fnv_prime = next_id++;
    }
    if (use_l2_idx) c_pipe_full = next_id++;
    if (has_mat) {
        c_100_f32  = next_id++;
        c_ffff_u32 = next_id++;
        c_16_u32   = next_id++;
    }

    auto push_op = [](std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        dst.push_back(sm_spv::make_op(1u + (uint32_t)args.size(), op));
        for (uint32_t a : args) dst.push_back(a);
    };
    auto is_type_const_or_var = [](uint32_t op) {
        return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) || op == sm_spv::OpVariable || op == sm_spv::OpFunction;
    };

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 256u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);

    bool decs_flushed = false, decls_flushed = false, in_main = false;
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_op(out, sm_spv::OpDecorate, {var_out_id, sm_spv::DecorationLocation, out_loc});
        push_op(out, sm_spv::OpDecorate, {var_out_id, kDecFlat});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_u32)   push_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_s32)   push_op(out, sm_spv::OpTypeInt, {ty_s32, 32u, 1u});
        if (need_f32)   push_op(out, sm_spv::OpTypeFloat, {ty_f32, 32u});
        if (need_v4u32) push_op(out, sm_spv::OpTypeVector, {ty_v4u32, ty_u32, 4u});
        if (need_ptr_out) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4u32, sm_spv::StorageClassOutput, ty_v4u32});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_tag_flags, tag_and_flags});
        if (has_mat || use_l2_idx) {
            push_op(out, sm_spv::OpConstant, {ty_u32, c_fnv_init, 2166136261u});
            push_op(out, sm_spv::OpConstant, {ty_u32, c_fnv_prime, 16777619u});
        }
        if (use_l2_idx) push_op(out, sm_spv::OpConstant, {ty_u32, c_pipe_full, pipe_tag});
        if (has_mat) {
            uint32_t f100 = 0u; float s100 = 100.0f; std::memcpy(&f100, &s100, 4);
            push_op(out, sm_spv::OpConstant, {ty_f32, c_100_f32, f100});
            push_op(out, sm_spv::OpConstant, {ty_u32, c_ffff_u32, 0xFFFFu});
            push_op(out, sm_spv::OpConstant, {ty_u32, c_16_u32, 16u});
        }
        push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4u32, var_out_id, sm_spv::StorageClassOutput});
    };

    auto emit_hash_mat = [&](const MatGroup& mg) -> uint32_t {
        uint32_t h = c_fnv_init;
        for (uint32_t r = 0u; r < hash_v4_cnt; ++r) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                uint32_t comp = next_id++;
                push_op(out, sm_spv::OpCompositeExtract, {mg.v4_elem[r], comp, mg.v4_ssa[r], c});
                uint32_t w = comp;
                if (mg.v4_is_float[r]) {
                    w = next_id++;
                    push_op(out, kOpBitcast, {ty_u32, w, comp});
                }
                uint32_t x = next_id++, m = next_id++;
                push_op(out, kOpBitwiseXor, {ty_u32, x, h, w});
                push_op(out, kOpIMul, {ty_u32, m, x, c_fnv_prime});
                h = m;
            }
        }
        if (hash_has_base) {
            for (uint32_t k = 0u; k < 3u; ++k) {
                uint32_t w = mg.base_ssa[k];
                if (mg.base_is_float[k]) {
                    w = next_id++;
                    push_op(out, kOpBitcast, {ty_u32, w, mg.base_ssa[k]});
                }
                uint32_t x = next_id++, m = next_id++;
                push_op(out, kOpBitwiseXor, {ty_u32, x, h, w});
                push_op(out, kOpIMul, {ty_u32, m, x, c_fnv_prime});
                h = m;
            }
        }
        return h;
    };

    auto emit_f32_from_ssa = [&](uint32_t val_id, bool is_f32) -> uint32_t {
        if (is_f32) return val_id;
        uint32_t fv = next_id++;
        push_op(out, kOpBitcast, {ty_f32, fv, val_id});
        return fv;
    };

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (!decs_flushed && is_type_const_or_var(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            ep.push_back(var_out_id);
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpFunction && wc >= 3u) in_main = (spv[p + 2] == main_func_id);
        else if (op == sm_spv::OpFunctionEnd) in_main = false;

        if (in_main && op == kOpReturn) {
            uint32_t out_raw = c_zero_u32;
            if (raw_inst_ssa != 0u) {
                if (raw_inst_is_signed) {
                    out_raw = next_id++;
                    push_op(out, kOpBitcast, {ty_u32, out_raw, raw_inst_ssa});
                } else {
                    out_raw = raw_inst_ssa;
                }
            }
            uint32_t out_r = c_zero_u32, out_g = c_zero_u32, out_b = out_raw, out_a = c_tag_flags;
            if (has_mat) {
                out_r = emit_hash_mat(*mat_cur);
                out_g = use_dual_mat ? emit_hash_mat(*mat_prev) : out_r;
                uint32_t pcm16[3];
                for (uint32_t k = 0u; k < 3u; ++k) {
                    uint32_t rw_c = next_id++;
                    push_op(out, sm_spv::OpCompositeExtract, {mat_cur->v4_elem[k], rw_c, mat_cur->v4_ssa[k], 3u});
                    uint32_t coord = emit_f32_from_ssa(rw_c, mat_cur->v4_is_float[k]);
                    if (mat_cur->base_cnt == 3u) {
                        uint32_t bf = emit_f32_from_ssa(mat_cur->base_ssa[k], mat_cur->base_is_float[k]);
                        uint32_t sum = next_id++;
                        push_op(out, kOpFAdd, {ty_f32, sum, coord, bf});
                        coord = sum;
                    } else if (mat_cur->v4_cnt >= 4u) {
                        uint32_t c3 = next_id++;
                        push_op(out, sm_spv::OpCompositeExtract, {mat_cur->v4_elem[3], c3, mat_cur->v4_ssa[3], k});
                        uint32_t bf = emit_f32_from_ssa(c3, mat_cur->v4_is_float[3]);
                        uint32_t sum = next_id++;
                        push_op(out, kOpFAdd, {ty_f32, sum, coord, bf});
                        coord = sum;
                    }
                    uint32_t sc = next_id++, si = next_id++, ui = next_id++, m16 = next_id++;
                    push_op(out, kOpFMul, {ty_f32, sc, coord, c_100_f32});
                    push_op(out, kOpConvertFToS, {ty_s32, si, sc});
                    push_op(out, kOpBitcast, {ty_u32, ui, si});
                    push_op(out, kOpBitwiseAnd, {ty_u32, m16, ui, c_ffff_u32});
                    pcm16[k] = m16;
                }
                uint32_t py_hi = next_id++, pxy = next_id++;
                push_op(out, kOpShiftLeftLogical, {ty_u32, py_hi, pcm16[1], c_16_u32});
                push_op(out, kOpBitwiseOr, {ty_u32, pxy, pcm16[0], py_hi});
                out_b = pxy;
                uint32_t pz_hi = next_id++, pza = next_id++;
                push_op(out, kOpShiftLeftLogical, {ty_u32, pz_hi, pcm16[2], c_16_u32});
                push_op(out, kOpBitwiseOr, {ty_u32, pza, pz_hi, c_tag_flags});
                out_a = pza;
            } else if (use_l2_idx) {
                uint32_t x0 = next_id++, m0 = next_id++, x1 = next_id++, m1 = next_id++;
                push_op(out, kOpBitwiseXor, {ty_u32, x0, c_fnv_init, dom_l2_idx_ssa});
                push_op(out, kOpIMul, {ty_u32, m0, x0, c_fnv_prime});
                push_op(out, kOpBitwiseXor, {ty_u32, x1, m0, c_pipe_full});
                push_op(out, kOpIMul, {ty_u32, m1, x1, c_fnv_prime});
                out_r = m1;
                out_g = m1;
            }
            uint32_t packed = next_id++;
            push_op(out, sm_spv::OpCompositeConstruct, {ty_v4u32, packed, out_r, out_g, out_b, out_a});
            push_op(out, sm_spv::OpStore, {var_out_id, packed});
        }

        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        p += wc;
    }
    if (!decs_flushed) flush_decs();
    if (!decls_flushed) flush_decls();
    out[3] = next_id;
    spv.swap(out);

    res.patched = true;
    res.has_raw_inst_id = (raw_inst_ssa != 0u);
    res.has_l1_mat_idx = (has_mat || use_l2_idx);
    res.has_l2_pivot = (has_mat || use_l2_idx);
    res.has_dual_mat = use_dual_mat;
    res.has_world_pos = has_mat;
    return res;
}

SmSpirvInstPatchResult sm_spirv_patch_ms_emit_instance_id(std::vector<uint32_t>& spv,
                                                          uint32_t out_loc,
                                                          uint32_t pipe_tag) {
    SmSpirvInstPatchResult res{};
    if (!sm_spirv_validate_stream(spv)) return res;

    constexpr uint32_t kExecModelMeshEXT       = 5365u;
    constexpr uint32_t kExecModeOutPrimsEXT    = 5270u;
    constexpr uint32_t kDecPerPrimitiveEXT     = 5271u;
    constexpr uint32_t kBuiltInWorkgroupId     = 26u;
    constexpr uint32_t kOpTypeArray            = 28u;
    constexpr uint32_t kOpBitcast              = 124u;
    constexpr uint32_t kOpIAdd                 = 128u;
    constexpr uint32_t kOpISub                 = 130u;
    constexpr uint32_t kOpIMul                 = 132u;
    constexpr uint32_t kOpShiftRightLogical    = 194u;
    constexpr uint32_t kOpShiftLeftLogical     = 196u;
    constexpr uint32_t kOpBitwiseOr            = 197u;
    constexpr uint32_t kOpBitwiseXor           = 198u;
    constexpr uint32_t kOpBitwiseAnd           = 199u;

    uint32_t main_func_id = 0u, ep_count = 0u, max_prims = 0u;
    uint32_t ty_u32 = 0u, ty_v4u32 = 0u, ty_ptr_out_v4u32 = 0u;
    std::unordered_set<uint32_t> u32_types, f32_types;
    std::unordered_map<uint32_t, uint32_t> var_sc, loc_dec, bi_dec, const_u32;
    std::unordered_set<uint32_t> per_prim_vars, out_locs_used;

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            ep_count++;
            if (spv[p + 1] == kExecModelMeshEXT && main_func_id == 0u) main_func_id = spv[p + 2];
        } else if (op == sm_spv::OpExecutionMode && wc >= 4u && spv[p + 2] == kExecModeOutPrimsEXT) {
            max_prims = spv[p + 3];
        } else if (op == sm_spv::OpTypeInt && wc >= 4u && spv[p + 2] == 32u && spv[p + 3] == 0u) {
            u32_types.insert(spv[p + 1]); if (!ty_u32) ty_u32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeFloat && wc >= 3u && spv[p + 2] == 32u) {
            f32_types.insert(spv[p + 1]);
        } else if (op == sm_spv::OpTypeVector && wc >= 4u && spv[p + 3] == 4u && u32_types.count(spv[p + 2])) {
            if (!ty_v4u32) ty_v4u32 = spv[p + 1];
        } else if (op == sm_spv::OpTypePointer && wc >= 4u && spv[p + 2] == sm_spv::StorageClassOutput && ty_v4u32 && spv[p + 3] == ty_v4u32) {
            if (!ty_ptr_out_v4u32) ty_ptr_out_v4u32 = spv[p + 1];
        } else if (op == sm_spv::OpConstant && wc >= 4u && u32_types.count(spv[p + 1])) {
            const_u32[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            var_sc[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 3u) {
            if (spv[p + 2] == sm_spv::DecorationLocation && wc >= 4u) loc_dec[spv[p + 1]] = spv[p + 3];
            else if (spv[p + 2] == sm_spv::DecorationBuiltIn && wc >= 4u) bi_dec[spv[p + 1]] = spv[p + 3];
            else if (spv[p + 2] == kDecPerPrimitiveEXT) per_prim_vars.insert(spv[p + 1]);
        }
        p += wc;
    }
    if (main_func_id == 0u || ep_count != 1u || max_prims == 0u) return res;
    uint32_t wg_var = 0u;
    std::unordered_set<uint32_t> target_per_prim_out_vars;
    for (const auto& kv : var_sc) {
        if (kv.second == sm_spv::StorageClassOutput) {
            auto lit = loc_dec.find(kv.first);
            if (lit != loc_dec.end()) {
                out_locs_used.insert(lit->second);
                if (per_prim_vars.count(kv.first)) target_per_prim_out_vars.insert(kv.first);
            }
        } else if (kv.second == sm_spv::StorageClassInput) {
            auto bit = bi_dec.find(kv.first);
            if (bit != bi_dec.end() && bit->second == kBuiltInWorkgroupId) wg_var = kv.first;
        }
    }
    if (out_locs_used.count(out_loc) || target_per_prim_out_vars.empty()) return res;

    std::unordered_set<uint32_t> ssbo_vars;
    for (const auto& kv : var_sc) {
        if (kv.second == sm_spv::StorageClassStorageBuffer) ssbo_vars.insert(kv.first);
    }
    std::unordered_set<uint32_t> ssbo_ptrs = ssbo_vars;
    std::unordered_set<uint32_t> dom_ssbo_ptrs = ssbo_vars;
    std::unordered_map<uint32_t, uint32_t> ptr_ssbo_root;
    for (uint32_t sv : ssbo_vars) ptr_ssbo_root[sv] = sv;

    std::unordered_set<uint32_t> wg_taint;
    std::vector<uint32_t> l1_u32_loads;
    std::unordered_map<uint32_t, uint32_t> per_prim_ptr_idx;
    uint32_t inst_idx_ssa = 0u, meshlet_off_ssa = 0u;

    struct L2Cand {
        uint32_t ssbo_base = 0u;
        uint32_t mul_c = 1u;
        uint32_t add_c = 0u;
        uint32_t ptr_u32_ty = 0u;
        uint32_t load_val_id = 0u;
        uint32_t float_loads_driven = 0u;
    };
    std::vector<L2Cand> l2_cands;
    std::unordered_map<uint32_t, size_t> ptr_to_cand_idx;
    std::unordered_map<uint32_t, size_t> val_to_cand_idx;
    std::unordered_map<uint32_t, size_t> l3_load_cand_idx;

    std::unordered_map<uint32_t, uint32_t> mul_of_inst;
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> add_of_mul;

    bool in_main = false, in_dom_chain = false;
    uint32_t next_dom_label = 0u;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpFunction && wc >= 3u) {
            in_main = (spv[p + 2] == main_func_id);
            in_dom_chain = false; next_dom_label = 0u;
        } else if (op == sm_spv::OpFunctionEnd) {
            if (in_main) break;
            in_main = false;
        } else if (in_main) {
            if (op == sm_spv::OpLabel && wc >= 2u) {
                if (next_dom_label == 0u && l1_u32_loads.empty()) in_dom_chain = true;
                else if (next_dom_label != 0u && spv[p + 1] == next_dom_label) { in_dom_chain = true; next_dom_label = 0u; }
                else in_dom_chain = false;
            } else if (op == 249u && wc >= 2u && in_dom_chain) {
                next_dom_label = spv[p + 1]; in_dom_chain = false;
            } else if ((op == 250u || op == 251u || op == 253u || op == 254u) && in_dom_chain) {
                in_dom_chain = false; next_dom_label = 0u;
            }

            if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 5u) {
                uint32_t rty = spv[p + 1], rid = spv[p + 2], base = spv[p + 3];
                if (target_per_prim_out_vars.count(base)) {
                    per_prim_ptr_idx[rid] = spv[p + 4];
                } else if (base == wg_var) {
                    if (in_dom_chain) wg_taint.insert(rid);
                } else if (ssbo_ptrs.count(base)) {
                    ssbo_ptrs.insert(rid);
                    if (in_dom_chain && wc == 5u) {
                        dom_ssbo_ptrs.insert(rid);
                        ptr_ssbo_root[rid] = rid;
                    } else if (ptr_ssbo_root.count(base)) {
                        ptr_ssbo_root[rid] = ptr_ssbo_root[base];
                    }
                    if (in_dom_chain) {
                        for (uint32_t k = 4u; k < wc; ++k) {
                            if (wg_taint.count(spv[p + k])) wg_taint.insert(rid);
                        }
                    }
                    if (inst_idx_ssa != 0u && dom_ssbo_ptrs.count(base) && wc == 6u) {
                        auto c0 = const_u32.find(spv[p + 4]);
                        if (c0 != const_u32.end() && c0->second == 0u) {
                            auto ait = add_of_mul.find(spv[p + 5]);
                            auto mit = mul_of_inst.find(spv[p + 5]);
                            if (ait != add_of_mul.end()) {
                                size_t ci = l2_cands.size();
                                l2_cands.push_back({base, ait->second.first, ait->second.second, rty, 0u, 0u});
                                ptr_to_cand_idx[rid] = ci;
                            } else if (mit != mul_of_inst.end()) {
                                size_t ci = l2_cands.size();
                                l2_cands.push_back({base, mit->second, 0u, rty, 0u, 0u});
                                ptr_to_cand_idx[rid] = ci;
                            }
                        }
                    }
                    uint32_t cur_root = ptr_ssbo_root.count(base) ? ptr_ssbo_root[base] : base;
                    for (uint32_t k = 4u; k < wc; ++k) {
                        auto vit = val_to_cand_idx.find(spv[p + k]);
                        if (vit != val_to_cand_idx.end() && l2_cands[vit->second].ssbo_base != cur_root) {
                            val_to_cand_idx[rid] = vit->second;
                            break;
                        }
                    }
                }
            } else if (op == sm_spv::OpLoad && wc >= 4u) {
                uint32_t rty = spv[p + 1], rid = spv[p + 2], ptr = spv[p + 3];
                if (in_dom_chain && wg_taint.count(ptr)) {
                    if (ssbo_ptrs.count(ptr) && u32_types.count(rty)) {
                        l1_u32_loads.push_back(rid);
                        if (l1_u32_loads.size() == 1u) meshlet_off_ssa = rid;
                        else if (l1_u32_loads.size() == 2u) inst_idx_ssa = rid;
                    } else {
                        wg_taint.insert(rid);
                    }
                }
                auto pcit = ptr_to_cand_idx.find(ptr);
                if (pcit != ptr_to_cand_idx.end() && u32_types.count(rty)) {
                    l2_cands[pcit->second].load_val_id = rid;
                    val_to_cand_idx[rid] = pcit->second;
                } else {
                    auto vit = val_to_cand_idx.find(ptr);
                    if (vit != val_to_cand_idx.end() && ssbo_ptrs.count(ptr)) {
                        if (f32_types.count(rty)) l2_cands[vit->second].float_loads_driven++;
                        else l3_load_cand_idx[rid] = vit->second;
                    }
                }
            } else if (op == sm_spv::OpCompositeConstruct && wc >= 4u) {
                for (uint32_t k = 3u; k < wc; ++k) {
                    auto lit = l3_load_cand_idx.find(spv[p + k]);
                    if (lit != l3_load_cand_idx.end()) { l3_load_cand_idx[spv[p + 2]] = lit->second; break; }
                }
            } else if (op == sm_spv::OpCompositeExtract && wc >= 4u) {
                auto lit = l3_load_cand_idx.find(spv[p + 3]);
                if (lit != l3_load_cand_idx.end()) l3_load_cand_idx[spv[p + 2]] = lit->second;
            } else if (op == kOpBitcast && wc >= 4u) {
                auto lit = l3_load_cand_idx.find(spv[p + 3]);
                if (lit != l3_load_cand_idx.end() && f32_types.count(spv[p + 1])) {
                    l2_cands[lit->second].float_loads_driven++;
                }
            } else if (op == kOpIMul && wc >= 5u) {
                uint32_t rid = spv[p + 2], a = spv[p + 3], b = spv[p + 4];
                if (in_dom_chain && (wg_taint.count(a) || wg_taint.count(b))) wg_taint.insert(rid);
                if (inst_idx_ssa != 0u) {
                    if (a == inst_idx_ssa && const_u32.count(b)) mul_of_inst[rid] = const_u32[b];
                    else if (b == inst_idx_ssa && const_u32.count(a)) mul_of_inst[rid] = const_u32[a];
                }
                if (val_to_cand_idx.count(a)) val_to_cand_idx[rid] = val_to_cand_idx[a];
                else if (val_to_cand_idx.count(b)) val_to_cand_idx[rid] = val_to_cand_idx[b];
            } else if (op == kOpIAdd && wc >= 5u) {
                uint32_t rid = spv[p + 2], a = spv[p + 3], b = spv[p + 4];
                if (in_dom_chain && (wg_taint.count(a) || wg_taint.count(b))) wg_taint.insert(rid);
                if (inst_idx_ssa != 0u) {
                    if (mul_of_inst.count(a) && const_u32.count(b)) add_of_mul[rid] = {mul_of_inst[a], const_u32[b]};
                    else if (mul_of_inst.count(b) && const_u32.count(a)) add_of_mul[rid] = {mul_of_inst[b], const_u32[a]};
                }
                if (val_to_cand_idx.count(a)) val_to_cand_idx[rid] = val_to_cand_idx[a];
                else if (val_to_cand_idx.count(b)) val_to_cand_idx[rid] = val_to_cand_idx[b];
            } else if ((op == kOpISub || op == kOpShiftLeftLogical || op == kOpShiftRightLogical ||
                        op == kOpBitwiseOr || op == kOpBitwiseXor || op == kOpBitwiseAnd) && wc >= 5u) {
                uint32_t rid = spv[p + 2], a = spv[p + 3], b = spv[p + 4];
                if (in_dom_chain && (wg_taint.count(a) || wg_taint.count(b))) wg_taint.insert(rid);
                if (val_to_cand_idx.count(a)) val_to_cand_idx[rid] = val_to_cand_idx[a];
                else if (val_to_cand_idx.count(b)) val_to_cand_idx[rid] = val_to_cand_idx[b];
            }
        }
        p += wc;
    }
    if (per_prim_ptr_idx.empty() || inst_idx_ssa == 0u) return res;

    uint32_t l2_ssbo_base = 0u, l2_mul_c = 0u, l2_add_c = 0u, l2_ptr_u32_ty = 0u;
    uint32_t best_floats = 5u;
    for (const auto& cand : l2_cands) {
        if (cand.load_val_id != 0u && cand.float_loads_driven > best_floats) {
            best_floats = cand.float_loads_driven;
            l2_ssbo_base = cand.ssbo_base;
            l2_mul_c = cand.mul_c;
            l2_add_c = cand.add_c;
            l2_ptr_u32_ty = cand.ptr_u32_ty;
        }
    }
    const bool has_l2 = (l2_ssbo_base != 0u && l2_ptr_u32_ty != 0u);
    const uint32_t flags_4 = SM_INST_FLAG_MESH_EXT | (has_l2 ? SM_INST_FLAG_STATIC : 0u);
    const uint32_t tag_and_flags = ((flags_4 & 0xFu) << 12u) | (pipe_tag & 0xFFFu);

    uint32_t next_id = spv[3];
    bool need_u32 = (ty_u32 == 0u); if (need_u32) ty_u32 = next_id++;
    bool need_v4u32 = (ty_v4u32 == 0u); if (need_v4u32) ty_v4u32 = next_id++;
    bool need_ptr_out_v4 = (ty_ptr_out_v4u32 == 0u); if (need_ptr_out_v4) ty_ptr_out_v4u32 = next_id++;
    const uint32_t c_max_prims = next_id++;
    const uint32_t ty_arr_v4u32 = next_id++;
    const uint32_t ty_ptr_out_arr = next_id++;
    const uint32_t var_out_arr = next_id++;
    const uint32_t c_zero_u32 = next_id++;
    const uint32_t c_tag_flags = next_id++;
    const uint32_t c_fnv_init = next_id++;
    const uint32_t c_fnv_prime = next_id++;
    const uint32_t c_pipe_full = next_id++;
    uint32_t c_l2_mul = 0u, c_l2_add = 0u;
    if (has_l2) { c_l2_mul = next_id++; c_l2_add = next_id++; }

    auto push_op = [](std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        dst.push_back(sm_spv::make_op(1u + (uint32_t)args.size(), op));
        for (uint32_t a : args) dst.push_back(a);
    };
    auto is_type_const_or_var = [](uint32_t op) {
        return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) || op == sm_spv::OpVariable || op == sm_spv::OpFunction;
    };

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 144u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);

    bool decs_flushed = false, decls_flushed = false;
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_op(out, sm_spv::OpDecorate, {var_out_arr, sm_spv::DecorationLocation, out_loc});
        push_op(out, sm_spv::OpDecorate, {var_out_arr, kDecPerPrimitiveEXT});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_u32)        push_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_v4u32)      push_op(out, sm_spv::OpTypeVector, {ty_v4u32, ty_u32, 4u});
        if (need_ptr_out_v4) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4u32, sm_spv::StorageClassOutput, ty_v4u32});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_max_prims, max_prims});
        push_op(out, kOpTypeArray, {ty_arr_v4u32, ty_v4u32, c_max_prims});
        push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_arr, sm_spv::StorageClassOutput, ty_arr_v4u32});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_tag_flags, tag_and_flags});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_fnv_init, 2166136261u});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_fnv_prime, 16777619u});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_pipe_full, pipe_tag});
        if (has_l2) {
            push_op(out, sm_spv::OpConstant, {ty_u32, c_l2_mul, l2_mul_c});
            push_op(out, sm_spv::OpConstant, {ty_u32, c_l2_add, l2_add_c});
        }
        push_op(out, sm_spv::OpVariable, {ty_ptr_out_arr, var_out_arr, sm_spv::StorageClassOutput});
    };

    bool cur_in_main = false;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (!decs_flushed && is_type_const_or_var(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            ep.push_back(var_out_arr);
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpFunction && wc >= 3u) cur_in_main = (spv[p + 2] == main_func_id);
        else if (op == sm_spv::OpFunctionEnd) cur_in_main = false;

        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        if (cur_in_main && op == sm_spv::OpStore && wc >= 3u) {
            auto pit = per_prim_ptr_idx.find(spv[p + 1]);
            if (pit != per_prim_ptr_idx.end()) {
                uint32_t prim_idx = pit->second;
                uint32_t raw_id = inst_idx_ssa;
                if (has_l2) {
                    uint32_t m = next_id++, a = next_id++, ptr = next_id++, val = next_id++;
                    push_op(out, kOpIMul, {ty_u32, m, inst_idx_ssa, c_l2_mul});
                    push_op(out, kOpIAdd, {ty_u32, a, m, c_l2_add});
                    push_op(out, sm_spv::OpAccessChain, {l2_ptr_u32_ty, ptr, l2_ssbo_base, c_zero_u32, a});
                    push_op(out, sm_spv::OpLoad, {ty_u32, val, ptr});
                    raw_id = val;
                }
                uint32_t x0 = next_id++, m0 = next_id++, x1 = next_id++, m1 = next_id++;
                push_op(out, kOpBitwiseXor, {ty_u32, x0, c_fnv_init, raw_id});
                push_op(out, kOpIMul, {ty_u32, m0, x0, c_fnv_prime});
                push_op(out, kOpBitwiseXor, {ty_u32, x1, m0, c_pipe_full});
                push_op(out, kOpIMul, {ty_u32, m1, x1, c_fnv_prime});
                uint32_t packed = next_id++, out_ptr = next_id++;
                push_op(out, sm_spv::OpCompositeConstruct, {ty_v4u32, packed, m1, m1, meshlet_off_ssa ? meshlet_off_ssa : c_zero_u32, c_tag_flags});
                push_op(out, sm_spv::OpAccessChain, {ty_ptr_out_v4u32, out_ptr, var_out_arr, prim_idx});
                push_op(out, sm_spv::OpStore, {out_ptr, packed});
            }
        }
        p += wc;
    }
    if (!decs_flushed) flush_decs();
    if (!decls_flushed) flush_decls();
    out[3] = next_id;
    spv.swap(out);

    res.patched = true;
    res.has_raw_inst_id = true;
    res.has_l1_mat_idx = true;
    res.has_l2_pivot = has_l2;
    return res;
}

bool sm_spirv_patch_fs_append_id_mrt(std::vector<uint32_t>& spv,
                                     uint32_t in_loc,
                                     uint32_t out_inst_loc,
                                     uint32_t out_draw_loc,
                                     bool emit_draw_mrt,
                                     bool has_vs_in_loc,
                                     uint32_t fallback_pipe_tag,
                                     bool per_primitive_in) {
    if (!sm_spirv_validate_stream(spv)) return false;

    constexpr uint32_t kExecModelFragment  = 4u;
    constexpr uint32_t kDecFlat            = 14u;
    constexpr uint32_t kDecPerPrimitiveEXT = 5271u;
    constexpr uint32_t kCapMeshShadingEXT  = 5283u;
    constexpr uint32_t kOpConstantComp     = 44u;
    constexpr uint32_t kOpReturn           = 253u;

    uint32_t main_func_id = 0u, ep_count = 0u;
    bool has_mesh_cap = false, has_mesh_ext = false;
    uint32_t ty_u32 = 0u, ty_f32 = 0u, ty_v4u32 = 0u, ty_v4f32 = 0u;
    uint32_t ty_ptr_in_v4u32 = 0u, ty_ptr_out_v4u32 = 0u, ty_ptr_out_v4f32 = 0u;
    std::unordered_set<uint32_t> u32_types, f32_types;
    std::unordered_map<uint32_t, uint32_t> var_sc, loc_dec;

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpCapability && wc >= 2u && spv[p + 1] == kCapMeshShadingEXT) {
            has_mesh_cap = true;
        } else if (op == sm_spv::OpExtension && wc >= 2u) {
            const char* es = reinterpret_cast<const char*>(&spv[p + 1]);
            if (std::strcmp(es, "SPV_EXT_mesh_shader") == 0) has_mesh_ext = true;
        } else if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            ep_count++;
            if (spv[p + 1] == kExecModelFragment && main_func_id == 0u) main_func_id = spv[p + 2];
        } else if (op == sm_spv::OpTypeInt && wc >= 4u && spv[p + 2] == 32u && spv[p + 3] == 0u) {
            u32_types.insert(spv[p + 1]); if (!ty_u32) ty_u32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeFloat && wc >= 3u && spv[p + 2] == 32u) {
            f32_types.insert(spv[p + 1]); if (!ty_f32) ty_f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeVector && wc >= 4u && spv[p + 3] == 4u) {
            if (u32_types.count(spv[p + 2]) && !ty_v4u32) ty_v4u32 = spv[p + 1];
            if (f32_types.count(spv[p + 2]) && !ty_v4f32) ty_v4f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            if (spv[p + 2] == sm_spv::StorageClassInput && ty_v4u32 && spv[p + 3] == ty_v4u32 && !ty_ptr_in_v4u32)
                ty_ptr_in_v4u32 = spv[p + 1];
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4u32 && spv[p + 3] == ty_v4u32 && !ty_ptr_out_v4u32)
                ty_ptr_out_v4u32 = spv[p + 1];
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4f32 && spv[p + 3] == ty_v4f32 && !ty_ptr_out_v4f32)
                ty_ptr_out_v4f32 = spv[p + 1];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            var_sc[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationLocation) {
            loc_dec[spv[p + 1]] = spv[p + 3];
        }
        p += wc;
    }
    if (main_func_id == 0u || ep_count != 1u) return false;
    for (const auto& kv : var_sc) {
        auto lit = loc_dec.find(kv.first);
        if (lit == loc_dec.end()) continue;
        if (has_vs_in_loc && kv.second == sm_spv::StorageClassInput && lit->second == in_loc) return false;
        if (kv.second == sm_spv::StorageClassOutput && (lit->second == out_inst_loc || (emit_draw_mrt && lit->second == out_draw_loc)))
            return false;
    }

    uint32_t next_id = spv[3];
    bool need_u32 = (ty_u32 == 0u); if (need_u32) ty_u32 = next_id++;
    bool need_v4u32 = (ty_v4u32 == 0u); if (need_v4u32) ty_v4u32 = next_id++;
    bool need_ptr_in = (has_vs_in_loc && ty_ptr_in_v4u32 == 0u); if (need_ptr_in) ty_ptr_in_v4u32 = next_id++;
    bool need_ptr_out = (ty_ptr_out_v4u32 == 0u); if (need_ptr_out) ty_ptr_out_v4u32 = next_id++;

    bool need_f32 = (emit_draw_mrt && ty_f32 == 0u); if (need_f32) ty_f32 = next_id++;
    bool need_v4f32 = (emit_draw_mrt && ty_v4f32 == 0u); if (need_v4f32) ty_v4f32 = next_id++;
    bool need_ptr_draw = (emit_draw_mrt && ty_ptr_out_v4f32 == 0u); if (need_ptr_draw) ty_ptr_out_v4f32 = next_id++;

    const uint32_t var_in_id = has_vs_in_loc ? next_id++ : 0u;
    const uint32_t var_inst_out_id = next_id++;
    uint32_t c_zero_u32 = 0u, c_tag_u32 = 0u, c_vec4_fb = 0u;
    if (!has_vs_in_loc) {
        c_zero_u32 = next_id++;
        c_tag_u32 = next_id++;
        c_vec4_fb = next_id++;
    }
    uint32_t var_draw_out_id = 0u, c_one_f32 = 0u, c_vec4_one = 0u;
    if (emit_draw_mrt) {
        var_draw_out_id = next_id++;
        c_one_f32 = next_id++;
        c_vec4_one = next_id++;
    }

    auto push_op = [](std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        dst.push_back(sm_spv::make_op(1u + (uint32_t)args.size(), op));
        for (uint32_t a : args) dst.push_back(a);
    };
    auto is_type_const_or_var = [](uint32_t op) {
        return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) || op == sm_spv::OpVariable || op == sm_spv::OpFunction;
    };

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 64u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);

    bool cap_flushed = !(per_primitive_in && has_vs_in_loc && !has_mesh_cap);
    bool ext_flushed = !(per_primitive_in && has_vs_in_loc && !has_mesh_ext);
    bool decs_flushed = false, decls_flushed = false;
    bool in_main = false;
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        if (has_vs_in_loc) {
            push_op(out, sm_spv::OpDecorate, {var_in_id, sm_spv::DecorationLocation, in_loc});
            push_op(out, sm_spv::OpDecorate, {var_in_id, kDecFlat});
            if (per_primitive_in) push_op(out, sm_spv::OpDecorate, {var_in_id, kDecPerPrimitiveEXT});
        }
        push_op(out, sm_spv::OpDecorate, {var_inst_out_id, sm_spv::DecorationLocation, out_inst_loc});
        if (emit_draw_mrt) {
            push_op(out, sm_spv::OpDecorate, {var_draw_out_id, sm_spv::DecorationLocation, out_draw_loc});
        }
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_u32)     push_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_v4u32)   push_op(out, sm_spv::OpTypeVector, {ty_v4u32, ty_u32, 4u});
        if (need_ptr_in)  push_op(out, sm_spv::OpTypePointer, {ty_ptr_in_v4u32, sm_spv::StorageClassInput, ty_v4u32});
        if (need_ptr_out) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4u32, sm_spv::StorageClassOutput, ty_v4u32});
        if (has_vs_in_loc) {
            push_op(out, sm_spv::OpVariable, {ty_ptr_in_v4u32, var_in_id, sm_spv::StorageClassInput});
        } else {
            push_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
            push_op(out, sm_spv::OpConstant, {ty_u32, c_tag_u32, fallback_pipe_tag});
            push_op(out, kOpConstantComp, {ty_v4u32, c_vec4_fb, c_zero_u32, c_zero_u32, c_zero_u32, c_tag_u32});
        }
        push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4u32, var_inst_out_id, sm_spv::StorageClassOutput});
        if (emit_draw_mrt) {
            if (need_f32)      push_op(out, sm_spv::OpTypeFloat, {ty_f32, 32u});
            if (need_v4f32)    push_op(out, sm_spv::OpTypeVector, {ty_v4f32, ty_f32, 4u});
            if (need_ptr_draw) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4f32, sm_spv::StorageClassOutput, ty_v4f32});
            push_op(out, sm_spv::OpConstant, {ty_f32, c_one_f32, 0x3f800000u});
            push_op(out, kOpConstantComp, {ty_v4f32, c_vec4_one, c_one_f32, c_one_f32, c_one_f32, c_one_f32});
            push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4f32, var_draw_out_id, sm_spv::StorageClassOutput});
        }
    };

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (!cap_flushed && op != sm_spv::OpCapability) {
            cap_flushed = true;
            push_op(out, sm_spv::OpCapability, {kCapMeshShadingEXT});
        }
        if (!ext_flushed && op != sm_spv::OpCapability && op != sm_spv::OpExtension) {
            ext_flushed = true;
            const char* ext_s = "SPV_EXT_mesh_shader";
            size_t elen = std::strlen(ext_s) + 1u;
            uint32_t nw = (uint32_t)((elen + 3u) / 4u);
            out.push_back(sm_spv::make_op(1u + nw, sm_spv::OpExtension));
            for (uint32_t wi = 0; wi < nw; ++wi) {
                uint32_t wv = 0u;
                for (uint32_t b = 0; b < 4u; ++b) {
                    size_t idx = (size_t)wi * 4u + b;
                    if (idx < elen) wv |= ((uint32_t)(uint8_t)ext_s[idx]) << (b * 8u);
                }
                out.push_back(wv);
            }
        }
        if (!decs_flushed && is_type_const_or_var(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            if (has_vs_in_loc) ep.push_back(var_in_id);
            ep.push_back(var_inst_out_id);
            if (emit_draw_mrt) ep.push_back(var_draw_out_id);
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpFunction && wc >= 3u) in_main = (spv[p + 2] == main_func_id);
        else if (op == sm_spv::OpFunctionEnd) in_main = false;

        if (in_main && op == kOpReturn) {
            if (has_vs_in_loc) {
                uint32_t loaded = next_id++;
                push_op(out, sm_spv::OpLoad, {ty_v4u32, loaded, var_in_id});
                push_op(out, sm_spv::OpStore, {var_inst_out_id, loaded});
            } else {
                push_op(out, sm_spv::OpStore, {var_inst_out_id, c_vec4_fb});
            }
            if (emit_draw_mrt) {
                push_op(out, sm_spv::OpStore, {var_draw_out_id, c_vec4_one});
            }
        }
        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        p += wc;
    }
    if (!decs_flushed) flush_decs();
    if (!decls_flushed) flush_decls();
    out[3] = next_id;
    spv.swap(out);
    return true;
}

SmSpirvInstPatchResult sm_spirv_patch_fs_visbuf_id_mrt(std::vector<uint32_t>& spv,
                                                       uint32_t out_inst_loc,
                                                       uint32_t out_draw_loc,
                                                       bool emit_draw_mrt,
                                                       uint32_t pipe_tag) {
    SmSpirvInstPatchResult res{};
    if (!sm_spirv_validate_stream(spv)) return res;

    constexpr uint32_t kExecModelFragment   = 4u;
    constexpr uint32_t kBuiltInFragCoord    = 15u;
    constexpr uint32_t kOpConstantComp      = 44u;
    constexpr uint32_t kOpImageFetch        = 95u;
    constexpr uint32_t kOpConvertFToU       = 109u;
    constexpr uint32_t kOpConvertFToS       = 110u;
    constexpr uint32_t kOpBitcast           = 124u;
    constexpr uint32_t kOpIAdd              = 128u;
    constexpr uint32_t kOpISub              = 130u;
    constexpr uint32_t kOpIMul              = 132u;
    constexpr uint32_t kOpUDiv              = 134u;
    constexpr uint32_t kOpSelect            = 169u;
    constexpr uint32_t kOpShiftRightLogical = 194u;
    constexpr uint32_t kOpShiftRightArith   = 195u;
    constexpr uint32_t kOpShiftLeftLogical  = 196u;
    constexpr uint32_t kOpBitwiseOr         = 197u;
    constexpr uint32_t kOpBitwiseXor        = 198u;
    constexpr uint32_t kOpBitwiseAnd        = 199u;
    constexpr uint32_t kOpBranch            = 249u;
    constexpr uint32_t kOpBranchCond        = 250u;
    constexpr uint32_t kOpSwitch            = 251u;
    constexpr uint32_t kOpReturn            = 253u;

    uint32_t main_func_id = 0u, ep_count = 0u;
    std::unordered_set<uint32_t> u32_types, f32_types, ssbo_ptr_types;
    std::unordered_map<uint32_t, uint32_t> vec_elem_ty;
    uint32_t ty_u32 = 0u, ty_v4u32 = 0u, ty_ptr_out_v4u32 = 0u;
    uint32_t ty_f32 = 0u, ty_v4f32 = 0u, ty_ptr_out_v4f32 = 0u;
    std::unordered_map<uint32_t, uint32_t> var_sc, loc_dec, builtin_dec;
    std::unordered_set<uint32_t> ssbo_vars;

    // Pass 1: Collect types, variables, decorations, SSBO handles
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            ep_count++;
            if (spv[p + 1] == kExecModelFragment && main_func_id == 0u) main_func_id = spv[p + 2];
        } else if (op == sm_spv::OpTypeInt && wc >= 4u && spv[p + 2] == 32u) {
            u32_types.insert(spv[p + 1]);
            if (spv[p + 3] == 0u && !ty_u32) ty_u32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeFloat && wc >= 3u && spv[p + 2] == 32u) {
            f32_types.insert(spv[p + 1]);
            if (!ty_f32) ty_f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeVector && wc >= 4u) {
            vec_elem_ty[spv[p + 1]] = spv[p + 2];
            if (spv[p + 3] == 4u) {
                if (u32_types.count(spv[p + 2]) && !ty_v4u32) ty_v4u32 = spv[p + 1];
                if (f32_types.count(spv[p + 2]) && !ty_v4f32) ty_v4f32 = spv[p + 1];
            }
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            if (spv[p + 2] == sm_spv::StorageClassStorageBuffer) ssbo_ptr_types.insert(spv[p + 1]);
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4u32 && spv[p + 3] == ty_v4u32 && !ty_ptr_out_v4u32)
                ty_ptr_out_v4u32 = spv[p + 1];
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4f32 && spv[p + 3] == ty_v4f32 && !ty_ptr_out_v4f32)
                ty_ptr_out_v4f32 = spv[p + 1];
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            var_sc[spv[p + 2]] = spv[p + 3];
            if (spv[p + 3] == sm_spv::StorageClassStorageBuffer) ssbo_vars.insert(spv[p + 2]);
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            if (spv[p + 2] == sm_spv::DecorationLocation) loc_dec[spv[p + 1]] = spv[p + 3];
            else if (spv[p + 2] == sm_spv::DecorationBuiltIn) builtin_dec[spv[p + 1]] = spv[p + 3];
        }
        p += wc;
    }
    if (main_func_id == 0u || ep_count != 1u || ssbo_vars.empty()) return res;
    for (const auto& kv : var_sc) {
        auto lit = loc_dec.find(kv.first);
        if (lit == loc_dec.end()) continue;
        if (kv.second == sm_spv::StorageClassOutput && (lit->second == out_inst_loc || (emit_draw_mrt && lit->second == out_draw_loc)))
            return res;
    }

    // Pass 2: Universal VisBuf Resolve SSA dataflow trace:
    //   FragCoord -> OpImageFetch(uint) [vis_id] -> L1 SSBO -> L2 persistent object ID -> L3 float transform loads!
    std::unordered_set<uint32_t> frag_coord_tainted;
    for (const auto& kv : builtin_dec) {
        if (kv.second == kBuiltInFragCoord) frag_coord_tainted.insert(kv.first);
    }
    if (frag_coord_tainted.empty()) return res;

    // Identify SSBO descriptor handles (including bindless OpAccessChain %ssbo_arr %desc_idx)
    std::unordered_map<uint32_t, uint32_t> ssbo_handle_of; // ptr -> distinct SSBO handle SSA
    for (uint32_t v : ssbo_vars) ssbo_handle_of[v] = v;

    std::unordered_set<uint32_t> vis_tainted;
    uint32_t first_vis_id_ssa = 0u;
    std::unordered_map<uint32_t, uint32_t> ssa_depth;       // 0=vis_id, 1=L1 SSBO load, 2=L2 SSBO load, ...
    std::unordered_map<uint32_t, uint32_t> ssa_cand_origin; // SSA -> originating SSBO-loaded u32 candidate
    std::unordered_map<uint32_t, uint32_t> cand_src_handle; // candidate -> SSBO handle it was loaded from
    std::unordered_map<uint32_t, uint32_t> cand_depth;      // candidate -> indirection depth (1, 2, ...)
    std::unordered_map<uint32_t, uint32_t> cand_float_loads;// candidate -> count of float transform loads driven in another SSBO
    std::unordered_map<uint32_t, uint32_t> load_src_cand;   // u32 OpLoad result -> candidate that indexed its SSBO (for OpBitcast -> float)
    std::unordered_set<uint32_t> dom_cands;                 // candidates strictly in linear entry chain (dominate all OpReturns)
    std::vector<uint32_t> cand_order;

    bool in_main = false;
    bool in_linear_dom = true;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpFunction && wc >= 3u) {
            in_main = (spv[p + 2] == main_func_id);
            in_linear_dom = true;
        } else if (op == sm_spv::OpFunctionEnd) {
            in_main = false;
        } else if (in_main) {
            if (op == kOpBranchCond || op == kOpSwitch) {
                in_linear_dom = false;
            } else if (op == kOpBranch) {
                // Unconditional branch keeps linear dominance while in_linear_dom is still true
            } else if ((op == sm_spv::OpAccessChain || op == sm_spv::OpInBoundsAccessChain) && wc >= 4u) {
                uint32_t rty = spv[p + 1], rid = spv[p + 2], base = spv[p + 3];
                if (frag_coord_tainted.count(base)) frag_coord_tainted.insert(rid);
                auto hit = ssbo_handle_of.find(base);
                if (hit != ssbo_handle_of.end() || ssbo_ptr_types.count(rty)) {
                    // For bindless runtime-array SSBO (%43[idx]), the 1-index AccessChain result IS the distinct buffer handle!
                    uint32_t h = (hit != ssbo_handle_of.end() && ssbo_vars.count(base) && wc == 5u) ? rid
                               : (hit != ssbo_handle_of.end() ? hit->second : rid);
                    ssbo_handle_of[rid] = h;
                    uint32_t best_d = 0u, best_c = 0u;
                    bool any_v = vis_tainted.count(base) != 0u;
                    if (ssa_depth.count(base)) best_d = ssa_depth[base];
                    if (ssa_cand_origin.count(base)) best_c = ssa_cand_origin[base];
                    for (uint32_t k = 4u; k < wc; ++k) {
                        uint32_t idx_id = spv[p + k];
                        if (vis_tainted.count(idx_id)) {
                            any_v = true;
                            uint32_t d = ssa_depth.count(idx_id) ? ssa_depth[idx_id] : 0u;
                            if (d >= best_d) {
                                best_d = d;
                                if (ssa_cand_origin.count(idx_id)) best_c = ssa_cand_origin[idx_id];
                            }
                        }
                    }
                    if (any_v) {
                        vis_tainted.insert(rid);
                        ssa_depth[rid] = best_d;
                        if (best_c) ssa_cand_origin[rid] = best_c;
                    }
                }
            } else if (op == kOpImageFetch && wc >= 5u) {
                uint32_t rty = spv[p + 1], rid = spv[p + 2], coord = spv[p + 4];
                if (frag_coord_tainted.count(coord)) {
                    auto vit = vec_elem_ty.find(rty);
                    bool is_int_fetch = u32_types.count(rty) != 0u ||
                                        (vit != vec_elem_ty.end() && u32_types.count(vit->second) != 0u);
                    if (is_int_fetch) {
                        vis_tainted.insert(rid);
                        ssa_depth[rid] = 0u;
                        if (in_linear_dom && first_vis_id_ssa == 0u && u32_types.count(rty)) first_vis_id_ssa = rid;
                    }
                }
            } else if (op == sm_spv::OpLoad && wc >= 4u) {
                uint32_t rty = spv[p + 1], rid = spv[p + 2], ptr = spv[p + 3];
                if (frag_coord_tainted.count(ptr)) frag_coord_tainted.insert(rid);
                auto hit = ssbo_handle_of.find(ptr);
                if (hit != ssbo_handle_of.end() && vis_tainted.count(ptr)) {
                    uint32_t cur_h = hit->second;
                    uint32_t ptr_d = ssa_depth.count(ptr) ? ssa_depth[ptr] : 0u;
                    uint32_t src_c = ssa_cand_origin.count(ptr) ? ssa_cand_origin[ptr] : 0u;
                    // Check if this load reads floating-point transform data driven by a candidate from a DIFFERENT SSBO!
                    auto vit = vec_elem_ty.find(rty);
                    bool is_f = f32_types.count(rty) != 0u || (vit != vec_elem_ty.end() && f32_types.count(vit->second) != 0u);
                    if (src_c != 0u && cand_src_handle[src_c] != cur_h) {
                        if (is_f) {
                            cand_float_loads[src_c] += (vit != vec_elem_ty.end() ? 4u : 1u);
                        } else if (u32_types.count(rty) || (vit != vec_elem_ty.end() && u32_types.count(vit->second))) {
                            load_src_cand[rid] = src_c;
                        }
                    }
                    // Register scalar u32 load as a new indirection candidate
                    if (u32_types.count(rty)) {
                        uint32_t new_d = ptr_d + 1u;
                        vis_tainted.insert(rid);
                        ssa_depth[rid] = new_d;
                        ssa_cand_origin[rid] = rid;
                        cand_src_handle[rid] = cur_h;
                        cand_depth[rid] = new_d;
                        if (in_linear_dom) dom_cands.insert(rid);
                        cand_order.push_back(rid);
                    }
                }
            } else if (op == sm_spv::OpCompositeExtract && wc >= 5u) {
                uint32_t rty = spv[p + 1], rid = spv[p + 2], src = spv[p + 3];
                if (frag_coord_tainted.count(src)) frag_coord_tainted.insert(rid);
                if (vis_tainted.count(src)) {
                    vis_tainted.insert(rid);
                    if (ssa_depth.count(src)) ssa_depth[rid] = ssa_depth[src];
                    if (ssa_cand_origin.count(src)) ssa_cand_origin[rid] = ssa_cand_origin[src];
                    if (in_linear_dom && first_vis_id_ssa == 0u && u32_types.count(rty) && ssa_depth[rid] == 0u) {
                        first_vis_id_ssa = rid;
                    }
                }
                if (load_src_cand.count(src)) load_src_cand[rid] = load_src_cand[src];
            } else if (op == sm_spv::OpCompositeConstruct && wc >= 4u) {
                uint32_t rid = spv[p + 2];
                for (uint32_t k = 3u; k < wc; ++k) {
                    if (frag_coord_tainted.count(spv[p + k])) frag_coord_tainted.insert(rid);
                    if (load_src_cand.count(spv[p + k])) load_src_cand[rid] = load_src_cand[spv[p + k]];
                }
            } else if ((op == kOpConvertFToU || op == kOpConvertFToS) && wc >= 4u) {
                if (frag_coord_tainted.count(spv[p + 3])) frag_coord_tainted.insert(spv[p + 2]);
            } else if (op == kOpBitcast && wc >= 4u) {
                uint32_t rty = spv[p + 1], rid = spv[p + 2], src = spv[p + 3];
                if (vis_tainted.count(src)) {
                    vis_tainted.insert(rid);
                    if (ssa_depth.count(src)) ssa_depth[rid] = ssa_depth[src];
                    if (ssa_cand_origin.count(src)) ssa_cand_origin[rid] = ssa_cand_origin[src];
                }
                auto lcit = load_src_cand.find(src);
                if (lcit != load_src_cand.end()) {
                    auto vit = vec_elem_ty.find(rty);
                    if (f32_types.count(rty) || (vit != vec_elem_ty.end() && f32_types.count(vit->second))) {
                        cand_float_loads[lcit->second] += (vit != vec_elem_ty.end() ? 4u : 1u);
                    }
                }
            } else if ((op == kOpIAdd || op == kOpISub || op == kOpIMul || op == kOpUDiv ||
                        op == kOpShiftRightLogical || op == kOpShiftRightArith || op == kOpShiftLeftLogical ||
                        op == kOpBitwiseOr || op == kOpBitwiseXor || op == kOpBitwiseAnd || op == kOpSelect) && wc >= 4u) {
                uint32_t rid = spv[p + 2];
                uint32_t start_k = (op == kOpSelect) ? 4u : 3u;
                bool any_v = false;
                uint32_t best_d = 0u, best_c = 0u;
                for (uint32_t k = start_k; k < wc; ++k) {
                    uint32_t arg = spv[p + k];
                    if (vis_tainted.count(arg)) {
                        any_v = true;
                        uint32_t d = ssa_depth.count(arg) ? ssa_depth[arg] : 0u;
                        if (d >= best_d) {
                            best_d = d;
                            if (ssa_cand_origin.count(arg)) best_c = ssa_cand_origin[arg];
                        }
                    }
                }
                if (any_v) {
                    vis_tainted.insert(rid);
                    ssa_depth[rid] = best_d;
                    if (best_c) ssa_cand_origin[rid] = best_c;
                }
            }
        }
        p += wc;
    }

    // Select the persistent L2 object/transform ID candidate:
    // Prefer shallowest depth >= 2 (e.g. L1 visible_cluster -> L2 persistent object ID -> L3 transform floats,
    // avoiding depth-3 child fields like prev-frame velocity index); fallback to depth == 1 (1-hop Nanite).
    uint32_t chosen_obj_id = 0u;
    uint32_t best_depth = 0xFFFFFFFFu, best_floads = 0u;
    for (uint32_t pass = 0u; pass < 2u && chosen_obj_id == 0u; ++pass) {
        const uint32_t min_d = (pass == 0u) ? 2u : 1u;
        for (uint32_t cid : cand_order) {
            if (!dom_cands.count(cid)) continue;
            uint32_t fl = cand_float_loads.count(cid) ? cand_float_loads[cid] : 0u;
            uint32_t d  = cand_depth.count(cid) ? cand_depth[cid] : 0u;
            if (d < min_d || fl < 5u) continue;
            if (d < best_depth || (d == best_depth && fl > best_floads)) {
                best_depth = d;
                best_floads = fl;
                chosen_obj_id = cid;
            }
        }
    }
    if (chosen_obj_id == 0u) return res;

    // Emit FNV-1a 32-bit hash of chosen_obj_id with SM_INST_FLAG_STATIC | SM_INST_FLAG_MESH_EXT (unified with Mesh Shader!)
    const uint32_t flags_4 = SM_INST_FLAG_STATIC | SM_INST_FLAG_MESH_EXT;
    const uint32_t tag_and_flags = ((flags_4 & 0xFu) << 12u) | (pipe_tag & 0xFFFu);

    uint32_t next_id = spv[3];
    bool need_u32 = (ty_u32 == 0u); if (need_u32) ty_u32 = next_id++;
    bool need_v4u32 = (ty_v4u32 == 0u); if (need_v4u32) ty_v4u32 = next_id++;
    bool need_ptr_out = (ty_ptr_out_v4u32 == 0u); if (need_ptr_out) ty_ptr_out_v4u32 = next_id++;
    bool need_f32 = (emit_draw_mrt && ty_f32 == 0u); if (need_f32) ty_f32 = next_id++;
    bool need_v4f32 = (emit_draw_mrt && ty_v4f32 == 0u); if (need_v4f32) ty_v4f32 = next_id++;
    bool need_ptr_draw = (emit_draw_mrt && ty_ptr_out_v4f32 == 0u); if (need_ptr_draw) ty_ptr_out_v4f32 = next_id++;

    const uint32_t var_inst_out_id = next_id++;
    const uint32_t c_zero_u32      = next_id++;
    const uint32_t c_fnv_init      = next_id++;
    const uint32_t c_fnv_prime     = next_id++;
    const uint32_t c_pipe_full     = next_id++;
    const uint32_t c_tag_flags     = next_id++;
    uint32_t var_draw_out_id = 0u, c_one_f32 = 0u, c_vec4_one = 0u;
    if (emit_draw_mrt) {
        var_draw_out_id = next_id++;
        c_one_f32 = next_id++;
        c_vec4_one = next_id++;
    }

    auto push_op = [](std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        dst.push_back(sm_spv::make_op(1u + (uint32_t)args.size(), op));
        for (uint32_t a : args) dst.push_back(a);
    };
    auto is_type_const_or_var = [](uint32_t op) {
        return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) || op == sm_spv::OpVariable || op == sm_spv::OpFunction;
    };

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 96u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);

    bool decs_flushed = false, decls_flushed = false;
    in_main = false;
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_op(out, sm_spv::OpDecorate, {var_inst_out_id, sm_spv::DecorationLocation, out_inst_loc});
        if (emit_draw_mrt) push_op(out, sm_spv::OpDecorate, {var_draw_out_id, sm_spv::DecorationLocation, out_draw_loc});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_u32)     push_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_v4u32)   push_op(out, sm_spv::OpTypeVector, {ty_v4u32, ty_u32, 4u});
        if (need_ptr_out) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4u32, sm_spv::StorageClassOutput, ty_v4u32});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_fnv_init, 2166136261u});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_fnv_prime, 16777619u});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_pipe_full, pipe_tag});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_tag_flags, tag_and_flags});
        push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4u32, var_inst_out_id, sm_spv::StorageClassOutput});
        if (emit_draw_mrt) {
            if (need_f32)      push_op(out, sm_spv::OpTypeFloat, {ty_f32, 32u});
            if (need_v4f32)    push_op(out, sm_spv::OpTypeVector, {ty_v4f32, ty_f32, 4u});
            if (need_ptr_draw) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4f32, sm_spv::StorageClassOutput, ty_v4f32});
            push_op(out, sm_spv::OpConstant, {ty_f32, c_one_f32, 0x3f800000u});
            push_op(out, kOpConstantComp, {ty_v4f32, c_vec4_one, c_one_f32, c_one_f32, c_one_f32, c_one_f32});
            push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4f32, var_draw_out_id, sm_spv::StorageClassOutput});
        }
    };

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (!decs_flushed && is_type_const_or_var(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            ep.push_back(var_inst_out_id);
            if (emit_draw_mrt) ep.push_back(var_draw_out_id);
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpFunction && wc >= 3u) in_main = (spv[p + 2] == main_func_id);
        else if (op == sm_spv::OpFunctionEnd) in_main = false;

        if (in_main && op == kOpReturn) {
            uint32_t h1 = next_id++, h2 = next_id++, h3 = next_id++, h4 = next_id++, v4 = next_id++;
            push_op(out, kOpBitwiseXor, {ty_u32, h1, c_fnv_init, chosen_obj_id});
            push_op(out, kOpIMul,       {ty_u32, h2, h1, c_fnv_prime});
            push_op(out, kOpBitwiseXor, {ty_u32, h3, h2, c_pipe_full});
            push_op(out, kOpIMul,       {ty_u32, h4, h3, c_fnv_prime});
            uint32_t w2_val = (first_vis_id_ssa != 0u) ? first_vis_id_ssa : c_zero_u32;
            push_op(out, sm_spv::OpCompositeConstruct, {ty_v4u32, v4, h4, h4, w2_val, c_tag_flags});
            push_op(out, sm_spv::OpStore, {var_inst_out_id, v4});
            if (emit_draw_mrt) {
                push_op(out, sm_spv::OpStore, {var_draw_out_id, c_vec4_one});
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
    res.has_raw_inst_id = (first_vis_id_ssa != 0u);
    res.has_l1_mat_idx = true;
    res.has_l2_pivot = true;
    return res;
}

SmSpirvAssetTexPatchResult sm_spirv_patch_fs_append_asset_mrt(std::vector<uint32_t>& spv,
                                                              uint32_t out_asset_loc) {
    SmSpirvAssetTexPatchResult res{};
    if (!sm_spirv_validate_stream(spv)) return res;

    constexpr uint32_t kExecModelFragment  = 4u;
    constexpr uint32_t kStorageClassUConst = 0u;
    constexpr uint32_t kStorageClassFunc   = 7u;
    constexpr uint32_t kDecDescriptorSet   = 34u;
    constexpr uint32_t kDecBinding         = 33u;
    constexpr uint32_t kOpSampledImage     = 86u;
    constexpr uint32_t kOpImageSampleMin   = 87u;
    constexpr uint32_t kOpImageSampleMax   = 94u;
    constexpr uint32_t kOpBitcast          = 124u;
    constexpr uint32_t kOpReturn           = 253u;

    uint32_t main_func_id = 0u, ep_count = 0u;
    std::unordered_set<uint32_t> f32_types, u32_types;
    uint32_t ty_u32 = 0u, ty_v4u32 = 0u, ty_ptr_out_v4u32 = 0u, ty_ptr_fn_u32 = 0u;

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
        } else if (op == sm_spv::OpTypeInt && wc >= 4u && spv[p + 2] == 32u) {
            u32_types.insert(spv[p + 1]);
            if (spv[p + 3] == 0u && !ty_u32) ty_u32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeVector && wc >= 4u && spv[p + 3] == 4u) {
            if (u32_types.count(spv[p + 2]) && !ty_v4u32) ty_v4u32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeImage && wc >= 9u) {
            // OpTypeImage Result SampledType Dim Depth Arrayed MS Sampled Format
            const uint32_t rid = spv[p + 1], sty = spv[p + 2], dim = spv[p + 3];
            const uint32_t depth = spv[p + 4], arrayed = spv[p + 5], sampled = spv[p + 7];
            if (f32_types.count(sty) && dim == 1u && depth == 0u && (sampled == 0u || sampled == 1u)) {
                img_types[rid] = {true, arrayed != 0u};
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
            if (spv[p + 2] == kStorageClassFunc && ty_u32 && spv[p + 3] == ty_u32 && !ty_ptr_fn_u32)
                ty_ptr_fn_u32 = spv[p + 1];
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
        if (lit != loc_dec.end() && kv.second == sm_spv::StorageClassOutput && lit->second == out_asset_loc)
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

    // Pass 2: Trace OpImageSample* sites & backward dependencies from color outputs inside main
    struct SampleSite {
        size_t   word_pos = 0u;
        uint32_t res_id = 0u;
        uint32_t tex_var_id = 0u;
        uint32_t idx_ssa = 0u; // 0 => non-bindless constant 0
        uint32_t idx_ty = 0u;
        uint32_t set = 0u;
        uint32_t binding = 0u;
        bool     arrayed_img = false;
    };
    struct TexOrigin { uint32_t tex_var_id = 0u; uint32_t idx_ssa = 0u; };
    std::unordered_map<uint32_t, TexOrigin> tex_origin;
    for (const auto& kv : tex_vars) tex_origin[kv.first] = {kv.first, 0u};

    std::unordered_map<uint32_t, uint32_t> ssa_ty;
    std::unordered_map<uint32_t, uint32_t> out_ptr_loc;
    for (const auto& kv : out_var_loc) out_ptr_loc[kv.first] = kv.second;
    std::unordered_map<uint32_t, std::vector<uint32_t>> def_args;
    std::vector<uint32_t> out_stored_vals[8];
    std::vector<SampleSite> all_samples;
    std::unordered_map<uint32_t, size_t> res_to_sample_idx;

    bool in_main = false;
    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpFunction && wc >= 3u) {
            in_main = (spv[p + 2] == main_func_id);
        } else if (op == sm_spv::OpFunctionEnd) {
            in_main = false;
        } else if (in_main) {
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
                auto tit = tex_vars.find(base);
                if (tit != tex_vars.end()) {
                    uint32_t idx_id = (wc >= 5u && tit->second.is_array) ? spv[p + 4] : 0u;
                    tex_origin[rid] = {base, idx_id};
                }
            } else if (op == sm_spv::OpLoad && wc >= 4u) {
                auto tit = tex_origin.find(spv[p + 3]);
                if (tit != tex_origin.end()) tex_origin[spv[p + 2]] = tit->second;
            } else if (op == kOpSampledImage && wc >= 5u) {
                auto tit = tex_origin.find(spv[p + 3]);
                if (tit != tex_origin.end()) tex_origin[spv[p + 2]] = tit->second;
            } else if (op >= kOpImageSampleMin && op <= kOpImageSampleMax && wc >= 5u) {
                uint32_t rid = spv[p + 2], si = spv[p + 3];
                auto tit = tex_origin.find(si);
                if (tit != tex_origin.end() && tex_vars.count(tit->second.tex_var_id)) {
                    const auto& tv = tex_vars[tit->second.tex_var_id];
                    SampleSite ss{};
                    ss.word_pos = p;
                    ss.res_id = rid;
                    ss.tex_var_id = tit->second.tex_var_id;
                    ss.idx_ssa = tit->second.idx_ssa;
                    ss.idx_ty = ss.idx_ssa ? (ssa_ty.count(ss.idx_ssa) ? ssa_ty[ss.idx_ssa] : 0u) : 0u;
                    ss.set = tv.set;
                    ss.binding = tv.binding;
                    ss.arrayed_img = tv.arrayed_img;
                    res_to_sample_idx[rid] = all_samples.size();
                    all_samples.push_back(ss);
                }
            } else if (op == sm_spv::OpStore && wc >= 3u) {
                auto oit = out_ptr_loc.find(spv[p + 1]);
                if (oit != out_ptr_loc.end() && oit->second < 8u && out_stored_vals[oit->second].size() < 16u) {
                    out_stored_vals[oit->second].push_back(spv[p + 2]);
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
    // Prefer non-normal, non-velocity MRTs (and specifically loc 2 if 4+ MRTs have Albedo there, else all non-normal/non-vel MRTs)
    std::vector<uint32_t> color_locs;
    for (uint32_t l = 0u; l < 8u; ++l) {
        if (out_stored_vals[l].empty()) continue;
        if ((int32_t)l == ninfo.normal_loc || ninfo.is_packed_velocity[l]) continue;
        color_locs.push_back(l);
    }
    if (num_color_outs >= 4u && !out_stored_vals[2].empty() && ninfo.normal_loc != 2 && !ninfo.is_packed_velocity[2]) {
        preferred_idxs = collect_feeding_samples({2u});
    }
    if (preferred_idxs.empty() && !color_locs.empty()) {
        preferred_idxs = collect_feeding_samples(color_locs);
    }
    if (preferred_idxs.empty()) {
        for (size_t i = 0; i < all_samples.size(); ++i) preferred_idxs.insert(i);
    }

    // Prefer non-arrayed Texture2D samples over Texture2DArray when available
    bool has_non_arrayed = false;
    for (size_t idx : preferred_idxs) {
        if (!all_samples[idx].arrayed_img) { has_non_arrayed = true; break; }
    }

    // Pick up to 2 distinct (tex_var_id, idx_ssa) sites in program order -> slot 0 & slot 1!
    std::vector<std::pair<size_t, uint32_t>> hook_sites; // (sample_idx, slot 0 or 1)
    std::unordered_set<uint64_t> seen_keys;
    for (size_t i = 0; i < all_samples.size() && hook_sites.size() < 2u; ++i) {
        if (!preferred_idxs.count(i)) continue;
        if (has_non_arrayed && all_samples[i].arrayed_img) continue;
        const uint64_t dk = (static_cast<uint64_t>(all_samples[i].tex_var_id) << 32u) | all_samples[i].idx_ssa;
        if (seen_keys.insert(dk).second) {
            hook_sites.push_back({i, static_cast<uint32_t>(hook_sites.size())});
        }
    }

    // Map word_pos -> (sample_idx, slot) for fast emission
    std::unordered_map<size_t, std::pair<size_t, uint32_t>> pos_to_hook;
    for (const auto& hs : hook_sites) pos_to_hook[all_samples[hs.first].word_pos] = hs;

    const bool has_any_hook = !hook_sites.empty();
    uint32_t next_id = spv[3];
    bool need_u32 = (ty_u32 == 0u); if (need_u32) ty_u32 = next_id++;
    bool need_v4u32 = (ty_v4u32 == 0u); if (need_v4u32) ty_v4u32 = next_id++;
    bool need_ptr_out = (ty_ptr_out_v4u32 == 0u); if (need_ptr_out) ty_ptr_out_v4u32 = next_id++;
    bool need_ptr_fn = (has_any_hook && ty_ptr_fn_u32 == 0u); if (need_ptr_fn) ty_ptr_fn_u32 = next_id++;

    const uint32_t var_asset_out_id = next_id++;
    const uint32_t c_zero_u32 = next_id++;
    uint32_t c_sb[2]{0u, 0u};
    uint32_t fn_var_idx[2]{0u, 0u}, fn_var_sb[2]{0u, 0u};
    if (has_any_hook) {
        for (size_t k = 0; k < hook_sites.size(); ++k) {
            c_sb[k] = next_id++;
            fn_var_idx[k] = next_id++;
            fn_var_sb[k] = next_id++;
        }
    }

    auto push_op = [](std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        dst.push_back(sm_spv::make_op(1u + (uint32_t)args.size(), op));
        for (uint32_t a : args) dst.push_back(a);
    };
    auto is_type_const_or_var = [](uint32_t op) {
        return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) || op == sm_spv::OpVariable || op == sm_spv::OpFunction;
    };

    std::vector<uint32_t> out;
    out.reserve(spv.size() + 128u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);

    bool decs_flushed = false, decls_flushed = false;
    bool fn_vars_injected = false, fn_inits_injected = false;
    bool in_entry_block = false;
    in_main = false;

    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_op(out, sm_spv::OpDecorate, {var_asset_out_id, sm_spv::DecorationLocation, out_asset_loc});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_u32)     push_op(out, sm_spv::OpTypeInt, {ty_u32, 32u, 0u});
        if (need_v4u32)   push_op(out, sm_spv::OpTypeVector, {ty_v4u32, ty_u32, 4u});
        if (need_ptr_out) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4u32, sm_spv::StorageClassOutput, ty_v4u32});
        if (need_ptr_fn)  push_op(out, sm_spv::OpTypePointer, {ty_ptr_fn_u32, kStorageClassFunc, ty_u32});
        push_op(out, sm_spv::OpConstant, {ty_u32, c_zero_u32, 0u});
        for (size_t k = 0; k < hook_sites.size(); ++k) {
            const auto& ss = all_samples[hook_sites[k].first];
            const uint32_t sb_val = (1u << 31u) | ((ss.set & 0xFFu) << 16u) | (ss.binding & 0xFFFFu);
            push_op(out, sm_spv::OpConstant, {ty_u32, c_sb[k], sb_val});
        }
        push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4u32, var_asset_out_id, sm_spv::StorageClassOutput});
    };

    for (size_t p = 5u; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (!decs_flushed && is_type_const_or_var(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();

        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            ep.push_back(var_asset_out_id);
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpFunction && wc >= 3u) {
            in_main = (spv[p + 2] == main_func_id);
            in_entry_block = false;
        } else if (op == sm_spv::OpFunctionEnd) {
            in_main = false;
            in_entry_block = false;
        } else if (in_main && op == sm_spv::OpLabel) {
            if (!fn_vars_injected) {
                out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
                fn_vars_injected = true;
                in_entry_block = true;
                if (has_any_hook) {
                    for (size_t k = 0; k < hook_sites.size(); ++k) {
                        push_op(out, sm_spv::OpVariable, {ty_ptr_fn_u32, fn_var_idx[k], kStorageClassFunc});
                        push_op(out, sm_spv::OpVariable, {ty_ptr_fn_u32, fn_var_sb[k], kStorageClassFunc});
                    }
                }
                p += wc; continue;
            } else {
                in_entry_block = false;
            }
        }

        // Emit zero-initialization of Function locals immediately after all OpVariable(Function) in main's entry block
        if (in_main && in_entry_block && has_any_hook && !fn_inits_injected && op != sm_spv::OpVariable) {
            fn_inits_injected = true;
            for (size_t k = 0; k < hook_sites.size(); ++k) {
                push_op(out, sm_spv::OpStore, {fn_var_idx[k], c_zero_u32});
                push_op(out, sm_spv::OpStore, {fn_var_sb[k], c_zero_u32});
            }
        }

        // Record sampled texture (idx, set|binding) immediately BEFORE the instrumented OpImageSample*
        if (in_main && has_any_hook) {
            auto hit = pos_to_hook.find(p);
            if (hit != pos_to_hook.end()) {
                const auto& ss = all_samples[hit->second.first];
                const uint32_t slot = hit->second.second;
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
                push_op(out, sm_spv::OpStore, {fn_var_sb[slot], c_sb[slot]});
            }
        }

        // Store captured asset texture indices into out_asset_loc before every OpReturn
        if (in_main && op == kOpReturn) {
            uint32_t w0 = c_zero_u32, w1 = c_zero_u32, w2 = c_zero_u32, w3 = c_zero_u32;
            if (hook_sites.size() >= 1u) {
                w0 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w0, fn_var_idx[0]});
                w1 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w1, fn_var_sb[0]});
            }
            if (hook_sites.size() >= 2u) {
                w2 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w2, fn_var_idx[1]});
                w3 = next_id++; push_op(out, sm_spv::OpLoad, {ty_u32, w3, fn_var_sb[1]});
            }
            uint32_t v4 = next_id++;
            push_op(out, sm_spv::OpCompositeConstruct, {ty_v4u32, v4, w0, w1, w2, w3});
            push_op(out, sm_spv::OpStore, {var_asset_out_id, v4});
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
    res.num_captured = static_cast<uint32_t>(hook_sites.size());
    return res;
}
