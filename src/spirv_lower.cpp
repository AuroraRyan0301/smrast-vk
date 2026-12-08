// spirv_lower.cpp — SmRast-VK v0.3: Automated SPIR-V VS/FS -> H20 Compute Shader Lowerer
// Features:
//   - In-process thread-local libshaderc compilation (zero fork/exec, lock-free parallel PSO builds!)
//   - In-memory + disk SPIR-V cache
//   - Full 8 Vertex Buffers + all float/half/int/uint/unorm/snorm/packed vertex formats (including unaligned byte offsets)
//   - Integer/Uint flat varyings (provoking vertex bit-cast) + Array stage I/O + location/component qualifiers
//   - Full 4x MRT + 11 HDR/Float/Unorm RT formats + RGBA8 hardware packUnorm4x8 fast-path
//   - Independent per-RT blending + Quad-Subgroup 1-cycle dFdx/dFdy/fwidth + H20 Hardware TMU textureGrad()
//   - DXVK/vkd3d-proton shader qualifiers, separate texture+sampler call-site rewriter, Specialization Constants

#include "smrast_internal.h"
#include <spirv_cross/spirv_cross_c.h>
#include <shaderc/shaderc.h>
#if __has_include(<spirv-tools/optimizer.hpp>)
#include <spirv-tools/optimizer.hpp>
#define SM_HAS_SPV_OPT 1
#else
#define SM_HAS_SPV_OPT 0
#endif

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <cerrno>
#include <pthread.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <atomic>
extern char** environ;

// Prevent Wine thread teardown (pthread_cancel -> __forced_unwind) from firing inside
// libspirv-cross-c-shared / libshaderc C++ catch(...) blocks (which would trigger glibc
// "FATAL: exception not rethrown" during multi-threaded PSO compilation!).
struct SmCancelDisableGuard {
    int old_state = PTHREAD_CANCEL_ENABLE;
    SmCancelDisableGuard()  { pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_state); }
    ~SmCancelDisableGuard() { pthread_setcancelstate(old_state, nullptr); }
};

static uint64_t fnv1a_64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < len; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static std::mutex g_spv_cache_mtx;
static std::unordered_map<uint64_t, std::vector<uint32_t>> g_spv_mem_cache;

// Process-lifetime in-process shaderc compiler (zero fork/exec; avoids thread-exit shaderc_compiler_release()
// tearing down glslang global state concurrently with active worker threads!).
struct GlobalShaderc {
    shaderc_compiler_t compiler = nullptr;
    shaderc_compile_options_t opts = nullptr;
    shaderc_compile_options_t opts_zero = nullptr;
    GlobalShaderc() {
        compiler = shaderc_compiler_initialize();
        opts = shaderc_compile_options_initialize();
        shaderc_compile_options_set_target_env(opts, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
        shaderc_compile_options_set_target_spirv(opts, shaderc_spirv_version_1_6);
        shaderc_compile_options_set_optimization_level(opts, shaderc_optimization_level_performance);

        opts_zero = shaderc_compile_options_initialize();
        shaderc_compile_options_set_target_env(opts_zero, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
        shaderc_compile_options_set_target_spirv(opts_zero, shaderc_spirv_version_1_6);
        shaderc_compile_options_set_optimization_level(opts_zero, shaderc_optimization_level_zero);
    }
};
static GlobalShaderc& sm_get_shaderc() {
    static GlobalShaderc* g = new GlobalShaderc();
    return *g;
}

static std::atomic<uint64_t> g_tmp_seq{0};

// Vulkan SPIR-V spec rule (VUID-StandaloneSpirv-OpSampledImage-04651 / 06671):
//   "All OpSampledImage instructions must be in the same basic block in which their Result <id> are consumed."
// Complex ternary/conditional coordinate expressions inside `textureGrad(sampler2D(tex, smp), cond ? a : b, ...)`
// cause glslang to emit OpSampledImage before the branch and OpImageSample* after the merge block, which crashes
// NVIDIA's libnvidia-glvkspirv.so (_nv002nvvm, si_addr=0x4) when compiled at -O0!
// Sinking each cross-block OpSampledImage immediately before its consumer instruction(s) guarantees 100% valid SPIR-V.
static void sm_sink_op_sampled_image(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return;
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

    constexpr uint32_t kOpFunction     = 54;
    constexpr uint32_t kOpFunctionEnd  = 56;
    constexpr uint32_t kOpDecorate     = 71;
    constexpr uint32_t kOpSampledImage = 86;
    constexpr uint32_t kOpLabel        = 248;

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
        if (insts[i].op != kOpFunction) continue;
        size_t fn_end = i + 1;
        while (fn_end < insts.size() && insts[fn_end].op != kOpFunctionEnd) ++fn_end;
        if (fn_end >= insts.size()) break;

        std::unordered_map<uint32_t, SDef> defs;
        uint32_t blk = 0;
        for (size_t j = i + 1; j < fn_end; ++j) {
            if (insts[j].op == kOpLabel) ++blk;
            else if (insts[j].op == kOpSampledImage && insts[j].wc == 5) {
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
            if (op == kOpLabel) { ++blk; continue; }
            if (op == kOpSampledImage) continue;
            uint32_t p = insts[j].pos, wc = insts[j].wc;
            // ONLY inspect exact SSA SampledImage operand positions (NEVER literal bitmasks like OpImageFetch ImageOperands,
            // OpCompositeExtract indices, OpVectorShuffle components, or OpConstant literals!).
            bool is_sampled_img_op =
                (op >= 87u && op <= 94u) ||   // OpImageSample{,Proj}{,Dref}{Implicit,Explicit}Lod
                op == 100u || op == 101u ||   // OpImage, OpImageQueryLod
                (op >= 305u && op <= 312u) || // OpImageSparseSample*
                op == 83u;                    // OpCopyObject
            if (is_sampled_img_op && wc >= 4u) {
                uint32_t w = spv[p + 3u];
                if (defs.find(w) != defs.end()) uses[w].push_back({(uint32_t)j, 3u, blk});
            } else if (op == 57u && wc >= 5u) { // OpFunctionCall arguments at k >= 4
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
                    insert_before[u.inst_idx].push_back({(5u << 16) | kOpSampledImage, d.res_type, use_id, d.img_id, d.smp_id});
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
            if (insts[i].op == kOpDecorate && insts[i].wc >= 3) {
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
            if ((op >= 19 && op <= 39) || op == kOpFunction) { // first OpType* or OpFunction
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
static void sm_strip_explicit_lod_bias(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return;
    bool need_fix = false;
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return;
        bool is_dref = (op == 90u || op == 94u || op == 308u || op == 312u);
        bool is_expl = is_dref || (op == 88u || op == 92u || op == 306u || op == 310u);
        uint32_t midx = is_dref ? 6u : 5u;
        if (is_expl && wc > midx + 1u && (spv[p + midx] & 0x1u) != 0u) { need_fix = true; break; }
        p += wc;
    }
    if (!need_fix) return;
    std::vector<uint32_t> out;
    out.reserve(spv.size());
    for (size_t h = 0; h < 5; ++h) out.push_back(spv[h]);
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        bool is_dref = (op == 90u || op == 94u || op == 308u || op == 312u);
        bool is_expl = is_dref || (op == 88u || op == 92u || op == 306u || op == 310u);
        uint32_t midx = is_dref ? 6u : 5u;
        if (is_expl && wc > midx + 1u && (spv[p + midx] & 0x1u) != 0u) {
            out.push_back(((wc - 1u) << 16) | op);
            for (uint32_t k = 1u; k < wc; ++k) {
                if (k == midx) out.push_back(spv[p + k] & ~0x1u);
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
    if (spv.size() < 5 || spv[0] != 0x07230203u) return false;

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
            case 17: case 10: case 11: case 14: case 15: case 16: case 331:
            case 2: case 3: case 4: case 5: case 6: case 7: case 330:
            case 71: case 72: case 73: case 74: case 75: case 332: case 5632: case 5633:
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
        if (op == 54) in_func = true;
        size_t idx = insts.size();
        insts.push_back({p, wc, op, in_func});

        if (op == 17 && wc >= 2) { // OpCapability
            cap_insert_idx = idx + 1;
            ext_insert_idx = idx + 1;
            uint32_t cap = spv[p + 1];
            if (cap == 28u) has_cap_ubo_dyn = true;
            else if (cap == 30u) has_cap_sb_dyn = true;
            else if (cap == 5306u) has_cap_ubo_nu = true;
            else if (cap == 5308u) has_cap_sb_nu = true;
        } else if (op == 10 && wc >= 2) { // OpExtension
            ext_insert_idx = idx + 1;
            const char* ext = reinterpret_cast<const char*>(&spv[p + 1]);
            size_t max_len = (size_t)(wc - 1) * 4;
            if (strnlen(ext, max_len) == 36 && memcmp(ext, "SPV_KHR_storage_buffer_storage_class", 36) == 0)
                has_ext_sb_sc = true;
        }
        if (dec_insert_idx == SIZE_MAX && !is_header_or_annot_op(op)) dec_insert_idx = idx;

        if (op == 71 && wc >= 3) { // OpDecorate
            uint32_t tid = spv[p + 1], dec = spv[p + 2];
            if (dec == 2u) block_structs.insert(tid);
            else if (dec == 3u) bufblock_structs.insert(tid);
            else if (dec == 24u) nonwritable_ids.insert(tid);
        } else if (op == 28 && wc >= 4) { // OpTypeArray
            arr_elem[spv[p + 1]] = spv[p + 2];
        } else if (op == 29 && wc >= 3) { // OpTypeRuntimeArray
            arr_elem[spv[p + 1]] = spv[p + 2];
        } else if (op == 32 && wc >= 4) { // OpTypePointer
            uint32_t tid = spv[p + 1], sc = spv[p + 2], pt = spv[p + 3];
            ptr_info[tid] = {sc, pt};
            ptr_def_idx[tid] = idx;
            if (sc == 12u) existing_sb_ptr[pt] = tid;
        } else if ((op >= 41 && op <= 46) || (op >= 48 && op <= 52) || op == 1) {
            if (wc >= 3) const_ids.insert(spv[p + 2]);
        }
        if (op == 56) in_func = false;
        p += wc;
    }
    if (dec_insert_idx == SIZE_MAX) return false;

    // Step 1: Identify every global OpVariable of StorageClass Uniform (2) whose pointee is an array of Block struct
    std::unordered_map<uint32_t, uint32_t> ubo_arr_dims; // var_id -> leading array dims
    std::unordered_set<uint32_t> promoted_ptrs;
    std::unordered_map<size_t, uint32_t> rewrite_rtype;  // inst_idx -> old Uniform ptr_tid to convert to StorageBuffer
    std::unordered_set<size_t> rewrite_var_sc;           // OpVariable inst_idx whose StorageClass 2 -> 12

    for (size_t i = 0; i < insts.size(); ++i) {
        const auto& ins = insts[i];
        if (ins.op != 59 || ins.wc < 4) continue; // OpVariable
        uint32_t ptype = spv[ins.pos + 1];
        uint32_t vid   = spv[ins.pos + 2];
        uint32_t sc    = spv[ins.pos + 3];
        if (sc != 2u) continue;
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
            if ((ins.op == 65 || ins.op == 66 || ins.op == 67) && ins.wc >= 4) {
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
            } else if (ins.op == 83 && ins.wc >= 4) { // OpCopyObject
                uint32_t rtype = spv[ins.pos + 1], res_id = spv[ins.pos + 2], opnd = spv[ins.pos + 3];
                if (promoted_ptrs.count(opnd) && promoted_ptrs.insert(res_id).second) {
                    rewrite_rtype[i] = rtype;
                    changed = true;
                }
            } else if (ins.op == 245 && ins.wc >= 5) { // OpPhi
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
            } else if (ins.op == 169 && ins.wc >= 6) { // OpSelect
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
        if (pit == ptr_info.end() || pit->second.first != 2u) {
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
            insert_ptr_after[ptr_def_idx[old_ptid]].push_back({(4u << 16) | 32u, new_ptid, 12u, pointee});
        }
    }

    std::vector<uint32_t> add_nonwritable;
    for (const auto& kv : ubo_arr_dims) {
        if (!nonwritable_ids.count(kv.first)) add_nonwritable.push_back(kv.first);
    }
    std::sort(add_nonwritable.begin(), add_nonwritable.end());

    bool add_cap_sb_dyn = (has_cap_ubo_dyn || uses_dyn_idx) && !has_cap_sb_dyn;
    bool add_cap_sb_nu  = has_cap_ubo_nu && !has_cap_sb_nu;
    bool add_ext_sb_sc  = (spv[1] < 0x00010300u) && !has_ext_sb_sc;

    std::vector<uint32_t> out;
    out.reserve(spv.size() + insert_ptr_after.size() * 4 + add_nonwritable.size() * 3 + 24);
    for (size_t h = 0; h < 5; ++h) out.push_back(spv[h]);
    out[3] = id_bound;

    auto emit_caps = [&]() {
        if (add_cap_sb_dyn) { out.push_back((2u << 16) | 17u); out.push_back(30u); }
        if (add_cap_sb_nu)  { out.push_back((2u << 16) | 17u); out.push_back(5308u); }
    };
    auto emit_ext = [&]() {
        if (add_ext_sb_sc) {
            static const char kExt[] = "SPV_KHR_storage_buffer_storage_class"; // 36 + NUL = 37 -> 40B = 10 words
            uint32_t w[10] = {0};
            memcpy(w, kExt, sizeof(kExt));
            out.push_back((11u << 16) | 10u);
            for (uint32_t k = 0; k < 10; ++k) out.push_back(w[k]);
        }
    };
    auto emit_decs = [&]() {
        for (uint32_t vid : add_nonwritable) {
            out.push_back((3u << 16) | 71u);
            out.push_back(vid);
            out.push_back(24u); // Decoration NonWritable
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
                else if (is_var && k == 3) w = 12u; // StorageClass StorageBuffer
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
bool sm_sanitize_divergent_workgroup_barrier(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return false;

    std::unordered_set<uint32_t> int32_types;
    std::unordered_map<uint32_t, uint32_t> const_val; // id -> val
    std::unordered_map<uint32_t, uint32_t> ptr_sc;    // ptr_type_id -> storage class
    std::unordered_set<uint32_t> wg_ptr_vals;         // value ids pointing into StorageClass Workgroup (4)
    bool has_barrier = false, has_elect = false;
    bool has_local_size = false;
    uint64_t local_size_prod = 0;

    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return false;
        if (op == 16u && wc >= 6u && spv[p + 2] == 17u) { // OpExecutionMode LocalSize
            has_local_size = true;
            local_size_prod = (uint64_t)spv[p + 3] * (uint64_t)spv[p + 4] * (uint64_t)spv[p + 5];
        } else if (op == 21u && wc == 4u && spv[p + 2] == 32u) { // OpTypeInt 32
            int32_types.insert(spv[p + 1]);
        } else if (op == 32u && wc >= 4u) { // OpTypePointer
            ptr_sc[spv[p + 1]] = spv[p + 2];
        } else if (op == 59u && wc >= 4u && spv[p + 3] == 4u) { // OpVariable StorageClass Workgroup
            wg_ptr_vals.insert(spv[p + 2]);
        } else if (op == 43u && wc == 4u && int32_types.count(spv[p + 1])) { // OpConstant int32
            const_val[spv[p + 2]] = spv[p + 3];
        } else if (op == 224u) { // OpControlBarrier
            has_barrier = true;
        } else if (op == 333u) { // OpGroupNonUniformElect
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
        if (op != 54u) { p += wc; continue; } // OpFunction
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
            if (bop == 56u) { p += bwc; break; } // OpFunctionEnd
            if (bop == 248u && bwc >= 2u) { // OpLabel
                lbl_to_idx[spv[p + 1]] = blks.size();
                blks.push_back(Block{spv[p + 1]});
            } else if (!blks.empty()) {
                Block& cur = blks.back();
                if ((bop == 65u || bop == 66u || bop == 67u) && bwc >= 4u) { // Op*AccessChain
                    auto pit = ptr_sc.find(spv[p + 1]);
                    if (pit != ptr_sc.end() && pit->second == 4u) wg_ptr_vals.insert(spv[p + 2]);
                } else if (bop == 245u) { // OpPhi
                    cur.has_phi = true;
                } else if (bop == 62u && bwc >= 3u) { // OpStore
                    if (!wg_ptr_vals.count(spv[p + 1])) cur.pure_wg_init = false;
                } else if (bop == 99u || (bop >= 227u && bop <= 244u) || bop == 57u) { // OpImageWrite / OpAtomic* / OpFunctionCall
                    cur.pure_wg_init = false;
                } else if (bop == 247u && bwc >= 3u) { // OpSelectionMerge
                    cur.merge_lbl = spv[p + 1];
                    cur.sel_merge_pos = p;
                    cur.is_sel = true;
                } else if (bop == 246u && bwc >= 4u) { // OpLoopMerge
                    cur.merge_lbl = spv[p + 1];
                    cur.is_sel = false;
                } else if (bop == 249u && bwc >= 2u) { // OpBranch
                    cur.term_pos = p; cur.term_op = bop;
                    cur.succ_lbls.push_back(spv[p + 1]);
                } else if (bop == 250u && bwc >= 4u) { // OpBranchConditional
                    cur.term_pos = p; cur.term_op = bop;
                    cur.cond_id = spv[p + 1]; cur.true_lbl = spv[p + 2]; cur.false_lbl = spv[p + 3];
                    cur.succ_lbls.push_back(spv[p + 2]);
                    cur.succ_lbls.push_back(spv[p + 3]);
                } else if (bop == 251u && bwc >= 3u) { // OpSwitch
                    cur.term_pos = p; cur.term_op = bop;
                    cur.succ_lbls.push_back(spv[p + 2]);
                    for (uint32_t k = 3u; k < bwc; ++k) cur.succ_lbls.push_back(spv[p + k]);
                } else if (bop == 333u && bwc >= 4u) { // OpGroupNonUniformElect
                    cur.elect_res_id = spv[p + 2];
                    fn_has_elect = true;
                } else if (bop == 224u && bwc == 4u) { // OpControlBarrier
                    auto cit = const_val.find(spv[p + 1]);
                    if (cit != const_val.end() && cit->second == 2u) {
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
            if (!H.is_sel || H.term_op != 250u || H.elect_res_id == 0u || H.cond_id != H.elect_res_id) continue;
            if (H.false_lbl != H.merge_lbl || H.true_lbl == H.merge_lbl) continue;
            auto tit = lbl_to_idx.find(H.true_lbl);
            auto mit = lbl_to_idx.find(H.merge_lbl);
            if (tit == lbl_to_idx.end() || mit == lbl_to_idx.end()) continue;
            const Block& T = blks[tit->second];
            const Block& M = blks[mit->second];
            if (sel_depth[mit->second] == 0u || M.wg_barriers.empty() || M.has_phi) continue;
            if (!T.pure_wg_init || T.term_op != 249u || T.succ_lbls.size() != 1u || T.succ_lbls[0] != H.merge_lbl) continue;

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
            out.push_back((2u << 16) | 249u); // OpBranch %then_lbl
            out.push_back(branch_to_then[p]);
        } else if (bar_to_membar.count(p) && wc == 4u) {
            out.push_back((3u << 16) | 225u); // OpMemoryBarrier %mem %sem
            out.push_back(spv[p + 2]);
            out.push_back(spv[p + 3]);
        } else {
            out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        }
        p += wc;
    }
    spv.swap(out);

    // Round-trip the sanitized compute shader through SPIRV-Cross -> shaderc (cached in-memory + on-disk)
    // to emit clean structured Logical GLSL SPIR-V 1.6 free of dead OpGroupNonUniformElect and unstructured
    // frontier-PHI ladders that can still miscompile on Hopper 535 drivers after CFG rewrites.
    {
        SmCancelDisableGuard _cg;
        static const bool kSanNoMsaa4 = (getenv("SMRAST_NO_MSAA4") != nullptr);
        uint64_t h = fnv1a_64(spv.data(), spv.size() * 4) ^ (kSanNoMsaa4 ? 0x53414E4353313201ULL : 0x53414E4353313202ULL);
        {
            std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
            auto it = g_spv_mem_cache.find(h);
            if (it != g_spv_mem_cache.end()) {
                spv = it->second;
                return true;
            }
        }
        char spv_path[256];
        snprintf(spv_path, sizeof(spv_path), "/tmp/smrast_v12u_cache_san_%016llx.spv", (unsigned long long)h);
        {
            std::ifstream cached(spv_path, std::ios::binary | std::ios::ate);
            if (cached.good()) {
                size_t sz = (size_t)cached.tellg();
                if (sz >= 20 && (sz % 4) == 0) {
                    cached.seekg(0);
                    std::vector<uint32_t> cbuf(sz / 4);
                    cached.read((char*)cbuf.data(), sz);
                    if (cached.good() && cbuf[0] == 0x07230203u) {
                        std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
                        g_spv_mem_cache[h] = cbuf;
                        spv.swap(cbuf);
                        return true;
                    }
                }
            }
        }
        spvc_context ctx = nullptr;
        spvc_parsed_ir ir = nullptr;
        spvc_compiler comp = nullptr;
        const char* compiled_glsl = nullptr;
        if (spvc_context_create(&ctx) == SPVC_SUCCESS &&
            spvc_context_parse_spirv(ctx, spv.data(), spv.size(), &ir) == SPVC_SUCCESS &&
            spvc_context_create_compiler(ctx, SPVC_BACKEND_GLSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) == SPVC_SUCCESS) {
            spvc_compiler_options opts = nullptr;
            spvc_compiler_create_compiler_options(comp, &opts);
            spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_GLSL_VERSION, 460);
            spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_FALSE);
            spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_VULKAN_SEMANTICS, SPVC_TRUE);
            spvc_compiler_install_compiler_options(comp, opts);
            if (spvc_compiler_compile(comp, &compiled_glsl) == SPVC_SUCCESS && compiled_glsl && compiled_glsl[0]) {
                GlobalShaderc& sc = sm_get_shaderc();
                char fname[64];
                snprintf(fname, sizeof(fname), "smrast_san_%016llx.comp", (unsigned long long)h);
                shaderc_compilation_result_t res = shaderc_compile_into_spv(
                    sc.compiler, compiled_glsl, strlen(compiled_glsl), shaderc_compute_shader, fname, "main", sc.opts_zero);
                if (res && shaderc_result_get_compilation_status(res) == shaderc_compilation_status_success) {
                    size_t len = shaderc_result_get_length(res);
                    const char* bytes = shaderc_result_get_bytes(res);
                    if (len >= 20 && (len % 4) == 0) {
                        std::vector<uint32_t> rt(len / 4);
                        memcpy(rt.data(), bytes, len);
                        sm_strip_explicit_lod_bias(rt);
                        sm_sink_op_sampled_image(rt);
                        sm_promote_ubo_array_to_ssbo(rt);
                        sm_lower_msaa_image_to_1x(rt);
                        char tmp_path[300];
                        snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.%llu", spv_path, (int)getpid(), (unsigned long long)g_tmp_seq.fetch_add(1));
                        std::ofstream fout(tmp_path, std::ios::binary);
                        if (fout.good()) {
                            fout.write((const char*)rt.data(), rt.size() * 4);
                            fout.close();
                            rename(tmp_path, spv_path);
                        }
                        {
                            std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
                            g_spv_mem_cache[h] = rt;
                        }
                        spv.swap(rt);
                    }
                }
                if (res) shaderc_result_release(res);
            }
        }
        if (ctx) spvc_context_destroy(ctx);
    }
    return true;
}

// Lower multisampled OpTypeImage (MS=1) and all multisample image ops to single-sampled (MS=0).
// For 2D non-arrayed MSAA images, SmRast-VK spatially packs 4x (or 2x) samples into a (2W x 2H)
// single-sampled image where logical texel (x, y) sample s maps to physical ((x<<1)|(s&1), (y<<1)|((s>>1)&1)).
// Unless SMRAST_NO_MSAA4 is set, OpImageFetch/OpImageQuerySize/OpImageQuerySamples are remapped exactly.
bool sm_lower_msaa_image_to_1x(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return false;
    static const bool kNoMsaa4 = (getenv("SMRAST_NO_MSAA4") != nullptr);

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
        if (op == 25u && wc >= 9u && spv[p + 6] == 0u) {
            ms0_img_by_key[make_img_key(spv, p, wc)] = spv[p + 1];
        }
        p += wc;
    }

    // Pre-pass 2: collect MS=1 OpTypeImage (and deduplicate against MS=0), types, constants, value types.
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (op == 54u && first_func_pos == spv.size()) first_func_pos = p; // OpFunction
        if (op == 25u && wc >= 9u && spv[p + 6] == 1u) { // OpTypeImage with MS == 1
            uint32_t tid = spv[p + 1];
            ms_img_types.insert(tid);
            if (spv[p + 3] == 1u && spv[p + 5] == 0u) ms_2d_img_types.insert(tid); // Dim2D, non-arrayed
            if (spv[p + 7] == 1u) ms_sampled1_img_types.insert(tid);
            std::string key = make_img_key(spv, p, wc);
            auto it = ms0_img_by_key.find(key);
            if (it != ms0_img_by_key.end()) {
                img_type_remap[tid] = it->second;
            } else {
                ms0_img_by_key[key] = tid;
            }
        } else if (op == 21u && wc == 4u && spv[p + 2] == 32u) { // OpTypeInt 32
            if (spv[p + 3] == 1u && i32_type_id == 0) i32_type_id = spv[p + 1];
            if (spv[p + 3] == 0u && u32_type_id == 0) u32_type_id = spv[p + 1];
        } else if (op == 23u && wc == 4u) { // OpTypeVector %id %elem_ty %len
            vec_elem_type[spv[p + 1]] = spv[p + 2];
            vec_len[spv[p + 1]] = spv[p + 3];
        } else if (op == 32u && wc == 4u) { // OpTypePointer
            ptr_pointee[spv[p + 1]] = spv[p + 3];
        } else if (op == 43u && wc == 4u) { // OpConstant (32-bit)
            const_map[((uint64_t)spv[p + 1] << 32) | (uint64_t)spv[p + 3]] = spv[p + 2];
            val_type[spv[p + 2]] = spv[p + 1];
        } else if (wc >= 3u && (op == 1u || op == 12u || (op >= 44u && op <= 46u) ||
                                (op >= 50u && op <= 52u) || op == 55u || op == 57u || op == 59u || op == 61u ||
                                (op >= 65u && op <= 68u) || (op >= 77u && op <= 107u && op != 99u) ||
                                (op >= 109u && op <= 207u) || op == 245u || (op >= 305u && op <= 322u))) {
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
        extra_decls.push_back((4u << 16) | 21u); // OpTypeInt %id 32 1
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
        extra_decls.push_back((4u << 16) | 43u); // OpConstant %ty %cid val
        extra_decls.push_back(ty_id);
        extra_decls.push_back(cid);
        extra_decls.push_back(val);
        return cid;
    };
    auto img_op_bit_words = [](uint32_t bit) -> uint32_t {
        if (bit == 0x0004u) return 2u; // Grad
        if (bit == 0x0001u || bit == 0x0002u || bit == 0x0008u || bit == 0x0010u ||
            bit == 0x0020u || bit == 0x0040u || bit == 0x0080u || bit == 0x0100u ||
            bit == 0x0200u || bit == 0x10000u) return 1u;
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
        dst.push_back((5u << 16) | 81u); dst.push_back(elem_ty); dst.push_back(cx); dst.push_back(coord_id); dst.push_back(0u);
        dst.push_back((5u << 16) | 81u); dst.push_back(elem_ty); dst.push_back(cy); dst.push_back(coord_id); dst.push_back(1u);
        uint32_t cx2 = next_id++, cy2 = next_id++;
        dst.push_back((5u << 16) | 196u); dst.push_back(elem_ty); dst.push_back(cx2); dst.push_back(cx); dst.push_back(c1);
        dst.push_back((5u << 16) | 196u); dst.push_back(elem_ty); dst.push_back(cy2); dst.push_back(cy); dst.push_back(c1);

        uint32_t nx = cx2, ny = cy2;
        if (sample_id != 0u) {
            uint32_t s_val = sample_id;
            auto stit = val_type.find(sample_id);
            if (stit != val_type.end() && stit->second != elem_ty) {
                s_val = next_id++;
                dst.push_back((4u << 16) | 124u); dst.push_back(elem_ty); dst.push_back(s_val); dst.push_back(sample_id);
            }
            uint32_t sx = next_id++, s_hi = next_id++, sy = next_id++;
            dst.push_back((5u << 16) | 199u); dst.push_back(elem_ty); dst.push_back(sx);   dst.push_back(s_val); dst.push_back(c1);
            dst.push_back((5u << 16) | 194u); dst.push_back(elem_ty); dst.push_back(s_hi); dst.push_back(s_val); dst.push_back(c1);
            dst.push_back((5u << 16) | 199u); dst.push_back(elem_ty); dst.push_back(sy);   dst.push_back(s_hi);  dst.push_back(c1);
            nx = next_id++; ny = next_id++;
            dst.push_back((5u << 16) | 197u); dst.push_back(elem_ty); dst.push_back(nx); dst.push_back(cx2); dst.push_back(sx);
            dst.push_back((5u << 16) | 197u); dst.push_back(elem_ty); dst.push_back(ny); dst.push_back(cy2); dst.push_back(sy);
        }
        std::vector<uint32_t> comps = { nx, ny };
        for (uint32_t k = 2u; k < vlen; ++k) {
            uint32_t ck = next_id++;
            dst.push_back((5u << 16) | 81u); dst.push_back(elem_ty); dst.push_back(ck); dst.push_back(coord_id); dst.push_back(k);
            comps.push_back(ck);
        }
        uint32_t ncoord = next_id++;
        dst.push_back(((3u + vlen) << 16) | 80u); // OpCompositeConstruct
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

        if ((op == 5u || op == 71u || op == 332u || op == 5632u) && wc >= 2u && img_type_remap.count(spv[p + 1])) {
            // Drop OpName / OpDecorate targeting a deduplicated OpTypeImage
        } else if (op == 25u && wc >= 9u && spv[p + 6] == 1u) {
            if (!img_type_remap.count(spv[p + 1])) {
                size_t base = dst.size();
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
                dst[base + 6] = 0u; // Flip MS = 1 -> MS = 0
            }
        } else if ((op == 27u || op == 28u || op == 29u) && wc >= 3u) {
            size_t base = dst.size();
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            dst[base + 2] = remap_ty(dst[base + 2]);
        } else if ((op == 30u || op == 33u) && wc >= 3u) {
            size_t base = dst.size();
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            for (uint32_t k = 2; k < wc; ++k) dst[base + k] = remap_ty(dst[base + k]);
        } else if (op == 32u && wc == 4u) {
            size_t base = dst.size();
            dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            dst[base + 3] = remap_ty(dst[base + 3]);
        } else if (op == 104u && wc == 4u) { // OpImageQuerySize %rt %res %img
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
                        dst.push_back((5u << 16) | 103u); dst.push_back(rt); dst.push_back(raw_id); dst.push_back(spv[p + 3]); dst.push_back(z_id);
                    } else {
                        dst.push_back((4u << 16) | 104u); dst.push_back(rt); dst.push_back(raw_id); dst.push_back(spv[p + 3]);
                    }
                    uint32_t elem_ty = etit->second;
                    uint32_t c1 = get_or_make_const(elem_ty, 1u);
                    uint32_t rx = next_id++, ry = next_id++, sx = next_id++, sy = next_id++;
                    dst.push_back((5u << 16) | 81u);  dst.push_back(elem_ty); dst.push_back(rx); dst.push_back(raw_id); dst.push_back(0u);
                    dst.push_back((5u << 16) | 81u);  dst.push_back(elem_ty); dst.push_back(ry); dst.push_back(raw_id); dst.push_back(1u);
                    dst.push_back((5u << 16) | 194u); dst.push_back(elem_ty); dst.push_back(sx); dst.push_back(rx);     dst.push_back(c1);
                    dst.push_back((5u << 16) | 194u); dst.push_back(elem_ty); dst.push_back(sy); dst.push_back(ry);     dst.push_back(c1);
                    dst.push_back((5u << 16) | 80u);  dst.push_back(rt);      dst.push_back(res); dst.push_back(sx);    dst.push_back(sy);
                } else if (is_ms_s1) {
                    uint32_t z_id = get_or_make_const(get_or_make_int_type(), 0u);
                    dst.push_back((5u << 16) | 103u); dst.push_back(rt); dst.push_back(res); dst.push_back(spv[p + 3]); dst.push_back(z_id);
                } else {
                    dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
                }
            } else if (is_ms_s1) {
                uint32_t z_id = get_or_make_const(get_or_make_int_type(), 0u);
                dst.push_back((5u << 16) | 103u); // OpImageQuerySizeLod %rt %res %img %lod0
                dst.push_back(spv[p + 1]);
                dst.push_back(spv[p + 2]);
                dst.push_back(spv[p + 3]);
                dst.push_back(z_id);
            } else {
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            }
        } else if (op == 107u && wc == 4u) { // OpImageQuerySamples %rt %res %img
            auto it = val_type.find(spv[p + 3]);
            bool is_ms_2d = (!kNoMsaa4 && it != val_type.end() && ms_2d_img_types.count(it->second) != 0u);
            uint32_t cn = get_or_make_const(spv[p + 1], is_ms_2d ? 4u : 1u);
            dst.push_back((4u << 16) | 83u); // OpCopyObject %rt %res %cn
            dst.push_back(spv[p + 1]);
            dst.push_back(spv[p + 2]);
            dst.push_back(cn);
        } else if (op == 67u && wc == 6u) { // OpImageTexelPointer %rt %res %img_ptr %coord %sample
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
        } else if ((op == 95u || op == 313u) && wc >= 5u) { // OpImageFetch / OpImageSparseFetch
            auto it = val_type.find(spv[p + 3]);
            bool is_ms_2d = (!kNoMsaa4 && it != val_type.end() && ms_2d_img_types.count(it->second) != 0u);
            bool is_ms = (it != val_type.end() && ms_img_types.count(it->second)) ||
                         (wc > 5u && (spv[p + 5] & 0x40u) != 0u);
            if (is_ms) {
                uint32_t old_mask = (wc > 5u) ? spv[p + 5] : 0u;
                uint32_t new_mask = (old_mask & ~0x40u) | 0x02u; // Drop Sample, ensure Lod=0
                uint32_t z_id = get_or_make_const(get_or_make_int_type(), 0u);
                uint32_t sample_id = 0u;
                std::vector<uint32_t> ops;
                size_t cur = p + 6;
                for (uint32_t b = 0; b < 32; ++b) {
                    uint32_t bit = 1u << b;
                    if (old_mask & bit) {
                        uint32_t nw = img_op_bit_words(bit);
                        if (bit == 0x40u) {
                            if (nw >= 1u && cur < p + wc) sample_id = spv[cur];
                            cur += nw; // Strip Sample operand word
                        } else {
                            for (uint32_t k = 0; k < nw && cur < p + wc; ++k) ops.push_back(spv[cur++]);
                        }
                    } else if (bit == 0x02u) {
                        ops.push_back(z_id);
                    }
                }
                while (cur < p + wc) ops.push_back(spv[cur++]);
                uint32_t eff_coord = is_ms_2d ? emit_msaa4_coord(dst, spv[p + 4], sample_id) : spv[p + 4];
                uint32_t nwc = 6u + (uint32_t)ops.size();
                dst.push_back((nwc << 16) | op);
                dst.push_back(spv[p + 1]);
                dst.push_back(spv[p + 2]);
                dst.push_back(spv[p + 3]);
                dst.push_back(eff_coord);
                dst.push_back(new_mask);
                dst.insert(dst.end(), ops.begin(), ops.end());
            } else {
                dst.insert(dst.end(), spv.begin() + p, spv.begin() + p + wc);
            }
        } else if ((op == 98u || op == 320u || op == 99u) && wc >= 5u) { // OpImageRead / SparseRead / Write
            uint32_t midx = (op == 99u) ? 4u : 5u;
            uint32_t img_idx = (op == 99u) ? 1u : 3u;
            uint32_t coord_idx = (op == 99u) ? 2u : 4u;
            auto it = val_type.find(spv[p + img_idx]);
            bool is_ms_2d = (!kNoMsaa4 && it != val_type.end() && ms_2d_img_types.count(it->second) != 0u);
            if ((wc > midx && (spv[p + midx] & 0x40u) != 0u) || is_ms_2d) {
                uint32_t old_mask = (wc > midx) ? spv[p + midx] : 0u;
                uint32_t new_mask = old_mask & ~0x40u;
                uint32_t sample_id = 0u;
                std::vector<uint32_t> ops;
                size_t cur = p + midx + 1;
                for (uint32_t b = 0; b < 32; ++b) {
                    uint32_t bit = 1u << b;
                    if (old_mask & bit) {
                        uint32_t nw = img_op_bit_words(bit);
                        if (bit == 0x40u) {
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
                    dst.push_back((midx << 16) | op);
                    for (uint32_t k = 1; k < midx; ++k) dst.push_back((k == coord_idx) ? eff_coord : spv[p + k]);
                } else {
                    uint32_t nwc = midx + 1u + (uint32_t)ops.size();
                    dst.push_back((nwc << 16) | op);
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
            if (wc >= 3u && (op == 44u || op == 55u || op == 57u || op == 61u ||
                             op == 81u || op == 83u || op == 100u || op == 169u || op == 245u)) {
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
    if (lower_mask == 0u || spv.size() < 5u || spv[0] != 0x07230203u) return false;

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
    auto push_op = [](std::vector<uint32_t>& o, uint16_t op, std::initializer_list<uint32_t> args) {
        o.push_back((((uint32_t)args.size() + 1u) << 16) | (uint32_t)op);
        for (uint32_t a : args) o.push_back(a);
    };
    auto push_str_op = [](std::vector<uint32_t>& o, uint16_t op, const char* str) {
        size_t len = strlen(str) + 1u;
        uint32_t nw = (uint32_t)((len + 3u) / 4u);
        o.push_back(((nw + 1u) << 16) | (uint32_t)op);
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
        if (op == 17u && wc >= 2u) {
            uint32_t cap = spv[p + 1];
            if (cap == 61u) has_cap_gn = true;
            else if (cap == 64u) has_cap_ballot = true;
            else if (cap == 65u) has_cap_shuffle = true;
            else if (cap == 5087u && (lower_mask & SM_A4_LOWER_QUAD_CTRL)) need_quad = true;
            else if (cap == 6029u && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true;
            else if (cap == 6026u && (lower_mask & SM_A4_LOWER_SUBGRP_ROT)) need_rot = true;
            else if (cap == 5629u && (lower_mask & SM_A4_LOWER_EXPECT_ASSUME)) need_expect = true;
            else if (cap == 6022u && (lower_mask & SM_A4_LOWER_COOP_MAT)) need_coop = true;
        } else if (op == 10u && wc >= 2u) {
            std::string ext = read_spv_str(&spv[p + 1], wc - 1u);
            if (ext == "SPV_KHR_compute_shader_derivatives" && (lower_mask & SM_A4_LOWER_CS_DERIV)) need_cs_deriv = true;
            else if (ext == "SPV_KHR_quad_control" && (lower_mask & SM_A4_LOWER_QUAD_CTRL)) need_quad = true;
            else if (ext == "SPV_KHR_maximal_reconvergence" && (lower_mask & SM_A4_LOWER_MAX_RECONV)) need_max_reconv = true;
            else if (ext == "SPV_KHR_float_controls2" && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true;
            else if (ext == "SPV_KHR_subgroup_rotate" && (lower_mask & SM_A4_LOWER_SUBGRP_ROT)) need_rot = true;
            else if (ext == "SPV_KHR_expect_assume" && (lower_mask & SM_A4_LOWER_EXPECT_ASSUME)) need_expect = true;
            else if (ext == "SPV_KHR_cooperative_matrix" && (lower_mask & SM_A4_LOWER_COOP_MAT)) need_coop = true;
        } else if (op == 16u && wc >= 3u) {
            uint32_t m = spv[p + 2];
            if (m == 6023u && (lower_mask & SM_A4_LOWER_MAX_RECONV)) need_max_reconv = true;
            else if (m == 6028u && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true;
            else if ((m == 5088u || m == 5089u) && (lower_mask & SM_A4_LOWER_QUAD_CTRL)) need_quad = true;
        } else if (op == 71u && wc >= 3u) {
            if (spv[p + 2] == 11u && wc >= 4u) builtin_decs[spv[p + 1]] = spv[p + 3]; // BuiltIn
            if (spv[p + 2] == 40u && (lower_mask & SM_A4_LOWER_FLOAT_CTRL2)) need_fc2 = true; // FPFastMathMode
        } else if (op == 20u && wc == 2u) {
            if (bool_ty == 0u) bool_ty = spv[p + 1];
        } else if (op == 21u && wc == 4u) {
            if (spv[p + 2] == 32u && spv[p + 3] == 0u && u32_ty == 0u) u32_ty = spv[p + 1];
            else if (spv[p + 2] == 32u && spv[p + 3] == 1u && sint32_ty == 0u) sint32_ty = spv[p + 1];
        } else if (op == 23u && wc == 4u) {
            if (u32_ty && spv[p + 2] == u32_ty && spv[p + 3] == 4u && uvec4_ty == 0u) uvec4_ty = spv[p + 1];
        } else if (op == 32u && wc == 4u) {
            ptr_types[spv[p + 1]] = {spv[p + 2], spv[p + 3]};
            if (u32_ty && spv[p + 2] == 1u && spv[p + 3] == u32_ty && ptr_in_u32_ty == 0u) ptr_in_u32_ty = spv[p + 1];
        } else if (op == 41u && wc == 3u) {
            if (bool_ty && spv[p + 1] == bool_ty && true_id == 0u) true_id = spv[p + 2];
        } else if (op == 42u && wc == 3u) {
            if (bool_ty && spv[p + 1] == bool_ty && false_id == 0u) false_id = spv[p + 2];
        } else if (op == 43u && wc == 4u) {
            all_int_consts[spv[p + 2]] = spv[p + 3];
            if (u32_ty && spv[p + 1] == u32_ty && !u32_consts.count(spv[p + 3])) u32_consts[spv[p + 3]] = spv[p + 2];
            if (sint32_ty && spv[p + 1] == sint32_ty) sint32_ids.insert(spv[p + 2]);
        } else if (op == 59u && wc >= 4u) {
            if (spv[p + 3] == 1u) input_vars.insert(spv[p + 2]);
        } else if (op == 4456u && wc >= 7u && (lower_mask & SM_A4_LOWER_COOP_MAT)) {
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
        } else if ((op == 4457u || op == 4458u || op == 4459u || op == 4460u) && (lower_mask & SM_A4_LOWER_COOP_MAT)) {
            need_coop = true;
        } else if ((op == 5110u || op == 5111u) && (lower_mask & SM_A4_LOWER_QUAD_CTRL)) {
            need_quad = true;
            has_quad_ops = true;
        } else if (op == 4431u && (lower_mask & SM_A4_LOWER_SUBGRP_ROT)) {
            need_rot = true;
            has_rot_ops = true;
        } else if ((op == 5630u || op == 5631u) && (lower_mask & SM_A4_LOWER_EXPECT_ASSUME)) {
            need_expect = true;
        }
        // Track sint32 SSA results (for OpGroupNonUniformRotateKHR delta/cluster bitcast safety)
        if (sint32_ty && wc >= 3u && spv[p + 1] == sint32_ty &&
            op > 39u && !(op >= 71u && op <= 75u) && op != 62u && op != 4458u && op != 5360u && op != 5630u &&
            !(op >= 248u && op <= 255u)) {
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
            if (op == 32u && wc == 4u) {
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

    // Locate existing BuiltIn Input variables for SubgroupLocalInvocationId (41) and SubgroupSize (36)
    uint32_t var_sli = 0u, var_sgsz = 0u;
    for (uint32_t vid : input_vars) {
        auto it = builtin_decs.find(vid);
        if (it != builtin_decs.end()) {
            if (it->second == 41u) var_sli = vid;
            else if (it->second == 36u) var_sgsz = vid;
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
        c_u3  = ensure_u32_const(3u);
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
        if (add_cap_gn)      push_op(out, 17u, {61u});
        if (add_cap_ballot)  push_op(out, 17u, {64u});
        if (add_cap_shuffle) push_op(out, 17u, {65u});
    };
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        if (make_var_sli)  push_op(out, 71u, {var_sli, 11u, 41u});
        if (make_var_sgsz) push_op(out, 71u, {var_sgsz, 11u, 36u});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (make_bool)       push_op(out, 20u, {bool_ty});
        if (make_u32)        push_op(out, 21u, {u32_ty, 32u, 0u});
        if (make_uvec4)      push_op(out, 23u, {uvec4_ty, u32_ty, 4u});
        if (make_ptr_in_u32) push_op(out, 32u, {ptr_in_u32_ty, 1u, u32_ty});
        if (make_true)       push_op(out, 41u, {bool_ty, true_id});
        if (make_false)      push_op(out, 42u, {bool_ty, false_id});
        for (const auto& kv : new_u32_consts) push_op(out, 43u, {u32_ty, kv.first, kv.second});
        if (make_var_sli)    push_op(out, 59u, {ptr_in_u32_ty, var_sli, 1u});
        if (make_var_sgsz)   push_op(out, 59u, {ptr_in_u32_ty, var_sgsz, 1u});
    };

    bool in_func = false;
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) break;

        if (!caps_flushed && op != 17u) flush_caps();
        if (!decs_flushed && ((op >= 19u && op <= 59u) || op == 4456u || op == 5358u)) flush_decs();
        if (!decls_flushed && op == 54u) flush_decls();
        if (op == 54u) in_func = true;

        // 1. Capabilities
        if (op == 17u && wc >= 2u) {
            uint32_t cap = spv[p + 1];
            if ((cap == 5087u && need_quad) || (cap == 6029u && need_fc2) ||
                (cap == 6026u && need_rot)  || (cap == 5629u && need_expect)) {
                p += wc; continue;
            }
            if (cap == 6022u && need_coop) {
                push_op(out, 17u, {5357u}); // CooperativeMatrixNV
                p += wc; continue;
            }
        }
        // 2. Extensions
        if (op == 10u && wc >= 2u) {
            std::string ext = read_spv_str(&spv[p + 1], wc - 1u);
            if (ext == "SPV_KHR_compute_shader_derivatives" && need_cs_deriv) {
                push_str_op(out, 10u, "SPV_NV_compute_shader_derivatives");
                p += wc; continue;
            }
            if (ext == "SPV_KHR_cooperative_matrix" && need_coop) {
                push_str_op(out, 10u, "SPV_NV_cooperative_matrix");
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
        if (op == 15u && wc >= 4u && (make_var_sli || make_var_sgsz)) {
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
            ep[0] = (((uint32_t)ep.size()) << 16) | 15u;
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        // 4. ExecutionModes
        if (op == 16u && wc >= 3u) {
            uint32_t m = spv[p + 2];
            if ((m == 6023u && need_max_reconv) ||
                (m == 6028u && need_fc2) ||
                ((m == 5088u || m == 5089u) && need_quad)) {
                p += wc; continue;
            }
        }
        // 5. Debug / Annotations on dropped deduplicated CoopMat types or FloatControls2
        if ((op == 5u || op == 6u || op == 71u || op == 72u || op == 332u || op == 5632u) &&
            wc >= 2u && dropped_ids.count(spv[p + 1])) {
            p += wc; continue;
        }
        if (op == 71u && wc >= 4u && spv[p + 2] == 40u && need_fc2) { // OpDecorate %id FPFastMathMode %mask
            if (spv[p + 3] == 0u) {
                push_op(out, 71u, {spv[p + 1], 42u}); // OpDecorate %id NoContraction
            }
            p += wc; continue;
        }
        // 6. Cooperative Matrix KHR -> NV Type / Instruction lowering
        if (op == 4456u && wc >= 7u && need_coop) {
            if (!dropped_ids.count(spv[p + 1])) {
                push_op(out, 5358u, {spv[p + 1], spv[p + 2], spv[p + 3], spv[p + 4], spv[p + 5]});
            }
            p += wc; continue;
        }
        if (op == 32u && wc == 4u && need_coop) {
            if (!dropped_ids.count(spv[p + 1])) {
                push_op(out, 32u, {spv[p + 1], spv[p + 2], remap_ty(spv[p + 3])});
            }
            p += wc; continue;
        }
        if (op == 4457u && wc >= 5u && need_coop) { // OpCooperativeMatrixLoadKHR -> NV
            uint32_t rt = remap_ty(spv[p + 1]), rid = spv[p + 2], ptr = spv[p + 3], lay_id = spv[p + 4];
            uint32_t lay_val = all_int_consts.count(lay_id) ? all_int_consts[lay_id] : 0u;
            uint32_t col_maj = (lay_val != 0u) ? true_id : false_id;
            uint32_t stride = (wc >= 6u) ? spv[p + 5] : (coop_dims.count(spv[p + 1]) ?
                              (lay_val ? coop_dims[spv[p + 1]].first : coop_dims[spv[p + 1]].second) : spv[p + 4]);
            std::vector<uint32_t> ins = {0u, rt, rid, ptr, stride, col_maj};
            for (uint32_t k = 6u; k < wc; ++k) ins.push_back(spv[p + k]);
            ins[0] = (((uint32_t)ins.size()) << 16) | 5359u;
            out.insert(out.end(), ins.begin(), ins.end());
            p += wc; continue;
        }
        if (op == 4458u && wc >= 4u && need_coop) { // OpCooperativeMatrixStoreKHR -> NV
            uint32_t ptr = spv[p + 1], obj = spv[p + 2], lay_id = spv[p + 3];
            uint32_t lay_val = all_int_consts.count(lay_id) ? all_int_consts[lay_id] : 0u;
            uint32_t col_maj = (lay_val != 0u) ? true_id : false_id;
            uint32_t stride = (wc >= 5u) ? spv[p + 4] : lay_id;
            std::vector<uint32_t> ins = {0u, ptr, obj, stride, col_maj};
            for (uint32_t k = 5u; k < wc; ++k) ins.push_back(spv[p + k]);
            ins[0] = (((uint32_t)ins.size()) << 16) | 5360u;
            out.insert(out.end(), ins.begin(), ins.end());
            p += wc; continue;
        }
        if (op == 4459u && wc >= 6u && need_coop) { // OpCooperativeMatrixMulAddKHR -> NV
            push_op(out, 5361u, {remap_ty(spv[p + 1]), spv[p + 2], spv[p + 3], spv[p + 4], spv[p + 5]});
            p += wc; continue;
        }
        if (op == 4460u && wc == 4u && need_coop) { // OpCooperativeMatrixLengthKHR -> NV
            push_op(out, 5362u, {spv[p + 1], spv[p + 2], remap_ty(spv[p + 3])});
            p += wc; continue;
        }
        // 7. Expect / Assume lowering
        if (op == 5630u && need_expect) { // OpAssumeTrueKHR -> drop
            p += wc; continue;
        }
        if (op == 5631u && wc == 5u && need_expect) { // OpExpectKHR %ty %id %val %exp -> OpCopyObject
            push_op(out, 83u, {remap_ty(spv[p + 1]), spv[p + 2], spv[p + 3]});
            p += wc; continue;
        }
        // 8. Quad Control (QuadAll / QuadAny) -> active-lane SubgroupBallot quad mask
        if ((op == 5110u || op == 5111u) && wc == 4u && need_quad) {
            uint32_t rt = spv[p + 1], rid = spv[p + 2], pred = spv[p + 3];
            uint32_t id_lane = next_id++, id_widx = next_id++, id_base = next_id++, id_qmask = next_id++;
            uint32_t id_pb = next_id++, id_pw = next_id++, id_pq = next_id++;
            push_op(out, 61u,  {u32_ty, id_lane, var_sli});                   // lane = Load %var_sli
            push_op(out, 194u, {u32_ty, id_widx, id_lane, c_u5});             // widx = lane >> 5
            push_op(out, 199u, {u32_ty, id_base, id_lane, c_u28});            // base = lane & 28
            push_op(out, 196u, {u32_ty, id_qmask, c_u15, id_base});           // qmask = 15 << base
            push_op(out, 339u, {uvec4_ty, id_pb, c_u3, pred});                // pb = Ballot(Subgroup, pred)
            push_op(out, 77u,  {u32_ty, id_pw, id_pb, id_widx});              // pw = pb[widx]
            push_op(out, 199u, {u32_ty, id_pq, id_pw, id_qmask});             // pq = pw & qmask
            if (op == 5111u) { // QuadAny: (pw & qmask) != 0
                push_op(out, 171u, {rt, rid, id_pq, c_u0});
            } else {           // QuadAll: (pw & qmask) == (aw & qmask)
                uint32_t id_ab = next_id++, id_aw = next_id++, id_aq = next_id++;
                push_op(out, 339u, {uvec4_ty, id_ab, c_u3, true_id});         // ab = Ballot(Subgroup, true)
                push_op(out, 77u,  {u32_ty, id_aw, id_ab, id_widx});          // aw = ab[widx]
                push_op(out, 199u, {u32_ty, id_aq, id_aw, id_qmask});         // aq = aw & qmask
                push_op(out, 170u, {rt, rid, id_pq, id_aq});                  // pq == aq
            }
            p += wc; continue;
        }
        // 9. Subgroup Rotate (unclustered & clustered) -> OpGroupNonUniformShuffle
        if (op == 4431u && wc >= 6u && need_rot) {
            uint32_t rt = remap_ty(spv[p + 1]), rid = spv[p + 2], scope = spv[p + 3];
            uint32_t val = spv[p + 4], delta = spv[p + 5];
            uint32_t delta_u = delta;
            if (sint32_ids.count(delta)) {
                delta_u = next_id++;
                push_op(out, 124u, {u32_ty, delta_u, delta}); // Bitcast sint32 -> u32
            }
            uint32_t id_lane = next_id++, id_sum = next_id++, id_src = next_id++;
            push_op(out, 61u,  {u32_ty, id_lane, var_sli});
            push_op(out, 128u, {u32_ty, id_sum, id_lane, delta_u});           // lane + delta
            if (wc >= 7u) {
                uint32_t cl = spv[p + 6];
                uint32_t cl_u = cl;
                if (sint32_ids.count(cl)) {
                    cl_u = next_id++;
                    push_op(out, 124u, {u32_ty, cl_u, cl});
                }
                uint32_t id_mask = next_id++, id_nmask = next_id++, id_base = next_id++, id_off = next_id++;
                push_op(out, 130u, {u32_ty, id_mask, cl_u, c_u1});            // mask = cl - 1
                push_op(out, 200u, {u32_ty, id_nmask, id_mask});              // ~mask
                push_op(out, 199u, {u32_ty, id_base, id_lane, id_nmask});     // lane & ~mask
                push_op(out, 199u, {u32_ty, id_off, id_sum, id_mask});        // (lane + delta) & mask
                push_op(out, 197u, {u32_ty, id_src, id_base, id_off});        // base | off
            } else {
                uint32_t id_sz = next_id++, id_mask = next_id++;
                push_op(out, 61u,  {u32_ty, id_sz, var_sgsz});
                push_op(out, 130u, {u32_ty, id_mask, id_sz, c_u1});           // sgsz - 1
                push_op(out, 199u, {u32_ty, id_src, id_sum, id_mask});        // (lane + delta) & (sgsz - 1)
            }
            push_op(out, 345u, {rt, rid, scope, val, id_src});                // OpGroupNonUniformShuffle
            p += wc; continue;
        }

        // Default: copy instruction, remapping any deduplicated CoopMat / Pointer type IDs
        size_t base = out.size();
        out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
        if (!type_remap.empty()) {
            if ((op == 28u || op == 29u) && wc >= 3u) {
                out[base + 2] = remap_ty(out[base + 2]);
            } else if ((op == 30u || op == 33u) && wc >= 3u) {
                for (uint32_t k = 2u; k < wc; ++k) out[base + k] = remap_ty(out[base + k]);
            } else if (op == 54u && wc >= 5u) {
                out[base + 1] = remap_ty(out[base + 1]);
                out[base + 4] = remap_ty(out[base + 4]);
            } else if (in_func && wc >= 3u && op != 8u && op != 62u && op != 4458u && op != 5360u && !(op >= 248u && op <= 255u)) {
                out[base + 1] = remap_ty(out[base + 1]);
            } else if (!in_func && (op == 59u || op == 44u || op == 46u || op == 1u) && wc >= 3u) {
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

static bool compile_glsl_to_spv(const std::string& glsl, const char* tag,
                                std::vector<uint32_t>& out_spv, std::string& err,
                                bool quiet_on_fail = false) {
    static const bool kSpvNoMsaa4 = (getenv("SMRAST_NO_MSAA4") != nullptr);
    uint64_t h = fnv1a_64(glsl.data(), glsl.size()) ^ (kSpvNoMsaa4 ? 0x4D53414130000001ULL : 0x4D53414134000002ULL);

    // 1. Hot in-memory cache (<1 microsecond)
    {
        std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
        auto it = g_spv_mem_cache.find(h);
        if (it != g_spv_mem_cache.end()) {
            out_spv = it->second;
            return true;
        }
    }

    // 2. Warm disk cache (<0.1 ms, written atomically via rename so 16 threads never race!)
    char spv_path[256];
    snprintf(spv_path, sizeof(spv_path), "/tmp/smrast_v13m_cache_%s_%016llx.spv", tag, (unsigned long long)h);
    {
        std::ifstream cached(spv_path, std::ios::binary | std::ios::ate);
        if (cached.good()) {
            size_t sz = (size_t)cached.tellg();
            if (sz >= 20 && (sz % 4) == 0) {
                cached.seekg(0);
                out_spv.resize(sz / 4);
                cached.read((char*)out_spv.data(), sz);
                if (cached.good() && out_spv[0] == 0x07230203u) {
                    std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
                    g_spv_mem_cache[h] = out_spv;
                    return true;
                }
                out_spv.clear();
            }
        }
    }

    // 3. Fast in-process libshaderc compilation (zero fork/exec; auto-fallback to -O0 + sink + spirv-opt -O if
    //    glslang emitted a cross-block OpSampledImage before shaderc's internal optimizer could run!)
    GlobalShaderc& sc = sm_get_shaderc();
    char fname[64];
    snprintf(fname, sizeof(fname), "smrast_%s_%016llx.comp", tag, (unsigned long long)h);
    bool used_o0_fallback = false;
    shaderc_compilation_result_t res = shaderc_compile_into_spv(
        sc.compiler, glsl.data(), glsl.size(), shaderc_compute_shader, fname, "main", sc.opts);

    if (res && shaderc_result_get_compilation_status(res) != shaderc_compilation_status_success) {
        const char* msg = shaderc_result_get_error_message(res);
        if (msg && strstr(msg, "failed to optimize") != nullptr) {
            shaderc_result_release(res);
            used_o0_fallback = true;
            res = shaderc_compile_into_spv(
                sc.compiler, glsl.data(), glsl.size(), shaderc_compute_shader, fname, "main", sc.opts_zero);
        }
    }

    if (!res || shaderc_result_get_compilation_status(res) != shaderc_compilation_status_success) {
        const char* msg = res ? shaderc_result_get_error_message(res) : "null shaderc result";
        if (!quiet_on_fail) {
            char dump_path[256];
            snprintf(dump_path, sizeof(dump_path), "/tmp/smrast_fail_%s_%016llx.comp", tag, (unsigned long long)h);
            std::ofstream df(dump_path); df << glsl;
            err = std::string("shaderc failed for ") + dump_path + ":\n" + (msg ? msg : "");
            fprintf(stderr, "[SmRast] %s\n", err.c_str());
        } else {
            err = std::string("shaderc failed: ") + (msg ? msg : "");
        }
        if (res) shaderc_result_release(res);
        return false;
    }

    size_t len = shaderc_result_get_length(res);
    const char* bytes = shaderc_result_get_bytes(res);
    out_spv.resize(len / 4);
    memcpy(out_spv.data(), bytes, len);
    shaderc_result_release(res);

    // Sanitize any illegal ExplicitLod+Bias, sink cross-block OpSampledImage, promote UBO arrays -> SSBO, & lower MSAA images -> 1x
    sm_strip_explicit_lod_bias(out_spv);
    sm_sink_op_sampled_image(out_spv);
    sm_promote_ubo_array_to_ssbo(out_spv);
    sm_lower_msaa_image_to_1x(out_spv);

    // For the ~1% of shaders that fell back to -O0 due to pre-sink cross-block OpSampledImage,
    // run spirv-opt -O AFTER sinking so all helper functions (sm_user_fs_main) are inlined and
    // SSA-rewritten (avoids NVIDIA 535 libnvidia-glvkspirv.so _nv002nvvm crash on un-inlined bindless -O0 SPIR-V!).
    if (used_o0_fallback) {
        uint64_t seq = g_tmp_seq.fetch_add(1);
        char in_p[128], out_p[128];
        snprintf(in_p, sizeof(in_p), "/tmp/smrast_sopt_%d_%llu_in.spv", (int)getpid(), (unsigned long long)seq);
        snprintf(out_p, sizeof(out_p), "/tmp/smrast_sopt_%d_%llu_out.spv", (int)getpid(), (unsigned long long)seq);
        {
            std::ofstream fin(in_p, std::ios::binary);
            if (fin.good()) fin.write((const char*)out_spv.data(), out_spv.size() * 4);
        }
        char arg0[] = "spirv-opt";
        char arg1[] = "-O";
        char arg2[] = "-o";
        char* argv[] = { arg0, arg1, in_p, arg2, out_p, nullptr };
        pid_t child = -1;
        if (posix_spawnp(&child, "spirv-opt", nullptr, nullptr, argv, environ) == 0 && child > 0) {
            int st = 0;
            while (waitpid(child, &st, 0) < 0 && errno == EINTR) {}
            if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
                std::ifstream fout(out_p, std::ios::binary | std::ios::ate);
                if (fout.good()) {
                    size_t osz = (size_t)fout.tellg();
                    if (osz >= 20 && (osz % 4) == 0) {
                        fout.seekg(0);
                        std::vector<uint32_t> opt_spv(osz / 4);
                        fout.read((char*)opt_spv.data(), osz);
                        if (fout.good() && opt_spv[0] == 0x07230203u) {
                            sm_sink_op_sampled_image(opt_spv);
                            sm_promote_ubo_array_to_ssbo(opt_spv);
                            sm_lower_msaa_image_to_1x(opt_spv);
                            out_spv.swap(opt_spv);
                        }
                    }
                }
            }
        }
        unlink(in_p);
        unlink(out_p);
    }

    {
        char tmp_path[300];
        snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.%llu", spv_path, (int)getpid(), (unsigned long long)g_tmp_seq.fetch_add(1));
        std::ofstream out(tmp_path, std::ios::binary);
        if (out.good()) {
            out.write((const char*)out_spv.data(), out_spv.size() * 4);
            out.close();
            rename(tmp_path, spv_path);
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
        g_spv_mem_cache[h] = out_spv;
    }
    return true;
}

struct ReflectedIO {
    std::string name;
    uint32_t location = 0;
    uint32_t index = 0;
    uint32_t component = 0;
    uint32_t vecsize = 4;
    uint32_t columns = 1;
    uint32_t num_array_dims = 0;
    uint32_t array_size = 0;  // dim 0 (innermost; for 1D GS inputs this is input prim vertex count!)
    uint32_t array_size2 = 0; // dim 1 (outermost for 2D GS array inputs)
    spvc_basetype basetype = SPVC_BASETYPE_FP32;
    bool is_flat = false;
    bool is_noperspective = false;
    bool is_patch = false;
    bool is_pervertex = false;
    bool is_perprim = false;
    std::string glsl_type;
};

static std::string glsl_type_str(spvc_basetype bt, uint32_t vecsize) {
    if (bt == SPVC_BASETYPE_INT32)  return (vecsize == 1) ? "int"       : ("ivec"   + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_UINT32) return (vecsize == 1) ? "uint"      : ("uvec"   + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_FP64)   return (vecsize == 1) ? "double"    : ("dvec"   + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_FP16)   return (vecsize == 1) ? "float16_t" : ("f16vec" + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_INT16)  return (vecsize == 1) ? "int16_t"   : ("i16vec" + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_UINT16) return (vecsize == 1) ? "uint16_t"  : ("u16vec" + std::to_string(vecsize));
    return (vecsize == 1) ? "float" : ("vec" + std::to_string(vecsize));
}

static void emit_io_type_exts(std::ostringstream& ss, const std::string& user_exts,
                              const std::vector<ReflectedIO>& ins, const std::vector<ReflectedIO>& outs) {
    bool need_f16 = false, need_i16 = false;
    auto scan = [&](const std::vector<ReflectedIO>& v) {
        for (const auto& io : v) {
            if (io.basetype == SPVC_BASETYPE_FP16) need_f16 = true;
            if (io.basetype == SPVC_BASETYPE_INT16 || io.basetype == SPVC_BASETYPE_UINT16) need_i16 = true;
        }
    };
    scan(ins); scan(outs);
    if (need_f16 && user_exts.find("GL_EXT_shader_explicit_arithmetic_types_float16") == std::string::npos)
        ss << "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n";
    if (need_i16 && user_exts.find("GL_EXT_shader_explicit_arithmetic_types_int16") == std::string::npos)
        ss << "#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable\n";
}

struct ReflectedBlockMember {
    spvc_basetype basetype = SPVC_BASETYPE_FP32;
    uint32_t vecsize = 1;
    uint32_t cols = 1;
    uint32_t array_size = 0; // 0 = non-array
    uint32_t offset = 0;
    uint32_t array_stride = 0;
    uint32_t matrix_stride = 0;
};

struct ReflectedBlock {
    bool valid = false;
    bool batchable = false;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t dyn_slot = 0xFFFFFFFFu;
    size_t byte_size = 0;
    std::vector<ReflectedBlockMember> members;
};

static bool decompile_spirv(const std::vector<uint32_t>& spv,
                            std::string& out_glsl,
                            std::vector<ReflectedIO>& inputs,
                            std::vector<ReflectedIO>& outputs,
                            std::string& err,
                            const std::vector<SmDynUboDesc>* dyn_ubos = nullptr,
                            ReflectedBlock* out_push = nullptr,
                            ReflectedBlock* out_dyn_ubo = nullptr,
                            std::vector<ReflectedBlock>* out_all_ubos = nullptr,
                            uint32_t* out_used_sets = nullptr,
                            std::vector<uint64_t>* out_bindings = nullptr,
                            const char* name_prefix = nullptr) {
    // Wave A4 + RayQuery binary pre-lowering before SPIRV-Cross (handles VK 1.4 / SM 6.6-6.8 ops cleanly!)
    std::vector<uint32_t> rq_lowered_spv;
    const std::vector<uint32_t>* use_spv = &spv;
    {
        std::vector<uint32_t> tmp = spv;
        if (sm_lower_wave_a4_spirv(tmp, SM_A4_LOWER_ALL_NON_COOP)) {
            rq_lowered_spv = std::move(tmp);
            use_spv = &rq_lowered_spv;
        }
    }
    if (sm_spirv_uses_ray_query(use_spv->data(), use_spv->size())) {
        uint32_t stage_hint = 2u; // default Fragment
        for (size_t i = 5; i < use_spv->size(); ) {
            uint32_t w = (*use_spv)[i], op = w & 0xFFFFu, wc = w >> 16u;
            if (wc == 0 || i + wc > use_spv->size()) break;
            if (op == 15u && wc >= 2u) { // OpEntryPoint
                if ((*use_spv)[i + 1] == 0u) stage_hint = 1u;      // Vertex
                else if ((*use_spv)[i + 1] == 4u) stage_hint = 2u; // Fragment
                else if ((*use_spv)[i + 1] == 5u) stage_hint = 0u; // GLCompute
                break;
            }
            if (op == 54u) break;
            i += wc;
        }
        if (use_spv != &rq_lowered_spv) rq_lowered_spv = *use_spv;
        if (sm_lower_ray_query_spirv(rq_lowered_spv, stage_hint)) {
            use_spv = &rq_lowered_spv;
        }
    }
    spvc_context ctx = nullptr;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) { err = "spvc_context_create failed"; return false; }
    spvc_parsed_ir ir = nullptr;
    if (spvc_context_parse_spirv(ctx, use_spv->data(), use_spv->size(), &ir) != SPVC_SUCCESS) {
        err = "spvc_context_parse_spirv failed";
        spvc_context_destroy(ctx);
        return false;
    }
    spvc_compiler comp = nullptr;
    if (spvc_context_create_compiler(ctx, SPVC_BACKEND_GLSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) != SPVC_SUCCESS) {
        err = "spvc_context_create_compiler failed";
        spvc_context_destroy(ctx);
        return false;
    }

    spvc_compiler_options opts = nullptr;
    spvc_compiler_create_compiler_options(comp, &opts);
    spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_GLSL_VERSION, 460);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_FALSE);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_VULKAN_SEMANTICS, SPVC_TRUE);
    spvc_compiler_install_compiler_options(comp, opts);

    spvc_resources res = nullptr;
    spvc_compiler_create_shader_resources(comp, &res);

    auto collect = [&](spvc_resource_type rtype, const char* prefix, std::vector<ReflectedIO>& dst) {
        const spvc_reflected_resource* list = nullptr;
        size_t count = 0;
        spvc_resources_get_resource_list_for_type(res, rtype, &list, &count);
        for (size_t i = 0; i < count; ++i) {
            ReflectedIO io;
            spvc_type t = spvc_compiler_get_type_handle(comp, list[i].type_id);
            io.basetype = spvc_type_get_basetype(t);
            if (io.basetype != SPVC_BASETYPE_STRUCT) {
                std::string unm = std::string(prefix) + std::to_string(i);
                spvc_compiler_set_name(comp, list[i].id, unm.c_str());
                io.name = unm;
            } else {
                const char* nm = spvc_compiler_get_name(comp, list[i].id);
                io.name = (nm && nm[0]) ? nm : (std::string(prefix) + std::to_string(i));
            }
            io.location = spvc_compiler_get_decoration(comp, list[i].id, SpvDecorationLocation);
            io.index = spvc_compiler_get_decoration(comp, list[i].id, SpvDecorationIndex);
            io.component = spvc_compiler_get_decoration(comp, list[i].id, SpvDecorationComponent);
            io.is_flat = (spvc_compiler_has_decoration(comp, list[i].id, SpvDecorationFlat) == SPVC_TRUE);
            io.is_noperspective = (spvc_compiler_has_decoration(comp, list[i].id, SpvDecorationNoPerspective) == SPVC_TRUE);
            io.is_patch = (spvc_compiler_has_decoration(comp, list[i].id, SpvDecorationPatch) == SPVC_TRUE);
            io.is_pervertex = (spvc_compiler_has_decoration(comp, list[i].id, (SpvDecoration)5285) == SPVC_TRUE); // SpvDecorationPerVertexKHR/NV
            io.is_perprim = (spvc_compiler_has_decoration(comp, list[i].id, (SpvDecoration)5271) == SPVC_TRUE); // SpvDecorationPerPrimitiveEXT/NV
            if (io.is_perprim) io.is_flat = true;
            io.vecsize = spvc_type_get_vector_size(t);
            io.columns = std::max(1u, spvc_type_get_columns(t));
            unsigned ndims = spvc_type_get_num_array_dimensions(t);
            io.num_array_dims = ndims;
            if (ndims > 0) {
                io.array_size = spvc_type_get_array_dimension(t, 0);
            }
            if (ndims > 1) {
                io.array_size2 = spvc_type_get_array_dimension(t, 1);
            }
            io.glsl_type = (io.columns > 1u)
                ? (std::string(io.basetype == SPVC_BASETYPE_FP64 ? "dmat" : (io.basetype == SPVC_BASETYPE_FP16 ? "f16mat" : "mat")) + std::to_string(io.columns) + "x" + std::to_string(io.vecsize))
                : glsl_type_str(io.basetype, io.vecsize);
            dst.push_back(io);
        }
    };
    std::string in_pfx  = name_prefix ? (std::string(name_prefix) + "io_in_")  : std::string("sm_io_in_");
    std::string out_pfx = name_prefix ? (std::string(name_prefix) + "io_out_") : std::string("sm_io_out_");
    collect(SPVC_RESOURCE_TYPE_STAGE_INPUT,  in_pfx.c_str(),  inputs);
    collect(SPVC_RESOURCE_TYPE_STAGE_OUTPUT, out_pfx.c_str(), outputs);

    if (name_prefix && spv.size() >= 5u && spv[0] == 0x07230203u) {
        std::string pfx(name_prefix);
        uint32_t entry_fn_id = 0u;
        std::unordered_set<uint32_t> builtin_ids;
        std::unordered_map<uint32_t, uint32_t> ptr_pointee;
        std::vector<std::pair<uint32_t, uint32_t>> struct_ids;
        std::vector<uint32_t> func_ids;
        struct VarInfo { uint32_t ty, id, sc; };
        std::vector<VarInfo> vars;
        std::vector<uint32_t> const_ids;
        size_t p = 5;
        while (p < spv.size()) {
            uint32_t wc = spv[p] >> 16;
            uint32_t op = spv[p] & 0xFFFFu;
            if (wc == 0 || p + wc > spv.size()) break;
            if (op == 15u && wc >= 3u) { // OpEntryPoint
                entry_fn_id = spv[p + 2];
            } else if (op == 71u && wc >= 3u && spv[p + 2] == 11u) { // OpDecorate BuiltIn
                builtin_ids.insert(spv[p + 1]);
            } else if (op == 72u && wc >= 4u && spv[p + 3] == 11u) { // OpMemberDecorate BuiltIn
                builtin_ids.insert(spv[p + 1]);
            } else if (op == 32u && wc >= 4u) { // OpTypePointer
                ptr_pointee[spv[p + 1]] = spv[p + 3];
            } else if (op == 30u && wc >= 2u) { // OpTypeStruct
                struct_ids.push_back({spv[p + 1], wc - 2u});
            } else if (op == 54u && wc >= 3u) { // OpFunction
                func_ids.push_back(spv[p + 2]);
            } else if (op == 59u && wc >= 4u) { // OpVariable
                vars.push_back({spv[p + 1], spv[p + 2], spv[p + 3]});
            } else if ((op == 44u || (op >= 48u && op <= 52u)) && wc >= 3u) {
                const_ids.push_back(spv[p + 2]);
            }
            p += wc;
        }
        for (const auto& s : struct_ids) {
            if (builtin_ids.count(s.first)) continue;
            std::string sn = pfx + "s_" + std::to_string(s.first);
            spvc_compiler_set_name(comp, s.first, sn.c_str());
            for (uint32_t m = 0; m < s.second; ++m) {
                std::string mn = pfx + "m" + std::to_string(m);
                spvc_compiler_set_member_name(comp, s.first, m, mn.c_str());
            }
        }
        for (uint32_t fid : func_ids) {
            if (fid == entry_fn_id) continue;
            std::string fn = pfx + "f_" + std::to_string(fid);
            spvc_compiler_set_name(comp, fid, fn.c_str());
        }
        for (const auto& v : vars) {
            if (v.sc == 7u || v.sc == 1u || v.sc == 3u) continue; // skip Function, Input, Output
            if (builtin_ids.count(v.id)) continue;
            auto pit = ptr_pointee.find(v.ty);
            if (pit != ptr_pointee.end() && builtin_ids.count(pit->second)) continue;
            std::string vn = pfx + "v_" + std::to_string(v.id);
            spvc_compiler_set_name(comp, v.id, vn.c_str());
        }
        for (uint32_t cid : const_ids) {
            std::string cn = pfx + "c_" + std::to_string(cid);
            spvc_compiler_set_name(comp, cid, cn.c_str());
        }
    }

    auto reflect_block = [&](const spvc_reflected_resource& r, size_t max_bytes, ReflectedBlock& out) {
        spvc_type bt = spvc_compiler_get_type_handle(comp, r.base_type_id);
        if (!bt) return;
        size_t sz = 0;
        if (spvc_compiler_get_declared_struct_size(comp, bt, &sz) != SPVC_SUCCESS) return;
        unsigned nm = spvc_type_get_num_member_types(bt);
        out.valid = (nm > 0);
        out.byte_size = sz;
        out.batchable = (nm > 0 && sz > 0 && sz <= max_bytes);
        out.members.clear();
        for (unsigned m = 0; m < nm && out.batchable; ++m) {
            spvc_type_id mtid = spvc_type_get_member_type(bt, m);
            spvc_type mt = spvc_compiler_get_type_handle(comp, mtid);
            if (!mt) { out.batchable = false; break; }
            ReflectedBlockMember bm;
            bm.basetype = spvc_type_get_basetype(mt);
            bm.vecsize  = spvc_type_get_vector_size(mt);
            bm.cols     = spvc_type_get_columns(mt);
            unsigned ndims = spvc_type_get_num_array_dimensions(mt);
            bool is_16 = (bm.basetype == SPVC_BASETYPE_UINT16 || bm.basetype == SPVC_BASETYPE_INT16);
            bool is_32 = (bm.basetype == SPVC_BASETYPE_FP32 || bm.basetype == SPVC_BASETYPE_INT32 || bm.basetype == SPVC_BASETYPE_UINT32);
            if ((!is_32 && !is_16) || (is_16 && bm.cols > 1) ||
                bm.vecsize < 1 || bm.vecsize > 4 || bm.cols < 1 || bm.cols > 4 || ndims > 1) {
                out.batchable = false; break;
            }
            if (ndims == 1) {
                if (spvc_type_array_dimension_is_literal(mt, 0) != SPVC_TRUE) { out.batchable = false; break; }
                bm.array_size = spvc_type_get_array_dimension(mt, 0);
                if (bm.array_size == 0 || bm.array_size > 32) { out.batchable = false; break; }
                bm.array_stride = spvc_compiler_get_decoration(comp, mtid, SpvDecorationArrayStride);
                uint32_t min_st = is_16 ? 2u : 4u;
                if (bm.array_stride == 0 || (bm.array_stride % min_st) != 0) { out.batchable = false; break; }
            }
            bm.offset = spvc_compiler_get_member_decoration(comp, r.base_type_id, m, SpvDecorationOffset);
            if ((bm.offset % (is_16 ? 2u : 4u)) != 0) { out.batchable = false; break; }
            if (spvc_compiler_has_member_decoration(comp, r.base_type_id, m, SpvDecorationRowMajor) == SPVC_TRUE) {
                out.batchable = false; break;
            }
            if (bm.cols > 1) {
                bm.matrix_stride = spvc_compiler_get_member_decoration(comp, r.base_type_id, m, SpvDecorationMatrixStride);
                if (bm.matrix_stride == 0 || (bm.matrix_stride % 4) != 0) { out.batchable = false; break; }
            }
            out.members.push_back(bm);
        }
    };

    if (out_push) {
        const spvc_reflected_resource* plist = nullptr;
        size_t pcnt = 0;
        spvc_resources_get_resource_list_for_type(res, SPVC_RESOURCE_TYPE_PUSH_CONSTANT, &plist, &pcnt);
        if (pcnt == 1) reflect_block(plist[0], 128, *out_push);
    }
    if (out_used_sets || out_bindings) {
        uint32_t um = 0u;
        if (out_bindings) out_bindings->clear();
        spvc_resource_type rtypes[] = {
            SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, SPVC_RESOURCE_TYPE_STORAGE_BUFFER,
            SPVC_RESOURCE_TYPE_STORAGE_IMAGE,  SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
            SPVC_RESOURCE_TYPE_SEPARATE_IMAGE, SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS,
            SPVC_RESOURCE_TYPE_SUBPASS_INPUT
        };
        for (auto rt : rtypes) {
            const spvc_reflected_resource* rl = nullptr;
            size_t rc = 0;
            spvc_resources_get_resource_list_for_type(res, rt, &rl, &rc);
            for (size_t i = 0; i < rc; ++i) {
                uint32_t s = spvc_compiler_get_decoration(comp, rl[i].id, SpvDecorationDescriptorSet);
                uint32_t b = spvc_compiler_get_decoration(comp, rl[i].id, SpvDecorationBinding);
                if (s < 32u) um |= (1u << s);
                if (out_bindings) out_bindings->push_back(((uint64_t)s << 32) | (uint64_t)b);
            }
        }
        if (out_used_sets) *out_used_sets = um;
    }
    if (out_all_ubos) {
        out_all_ubos->clear();
        const spvc_reflected_resource* ulist = nullptr;
        size_t ucnt = 0;
        spvc_resources_get_resource_list_for_type(res, SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, &ulist, &ucnt);
        for (size_t i = 0; i < ucnt; ++i) {
            spvc_type ut = spvc_compiler_get_type_handle(comp, ulist[i].type_id);
            if (ut && spvc_type_get_num_array_dimensions(ut) > 0) continue; // skip UBO arrays
            ReflectedBlock ub;
            reflect_block(ulist[i], 4096, ub);
            ub.valid = true;
            ub.set = spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationDescriptorSet);
            ub.binding = spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationBinding);
            ub.dyn_slot = 0xFFFFFFFFu;
            if (dyn_ubos) {
                for (const auto& du : *dyn_ubos) {
                    if (du.set == ub.set && du.binding == ub.binding) { ub.dyn_slot = du.dyn_slot; break; }
                }
            }
            out_all_ubos->push_back(std::move(ub));
        }
    }
    if (dyn_ubos && !dyn_ubos->empty() && out_dyn_ubo) {
        const spvc_reflected_resource* ulist = nullptr;
        size_t ucnt = 0;
        spvc_resources_get_resource_list_for_type(res, SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, &ulist, &ucnt);
        int match_idx = -1, match_cnt = 0;
        SmDynUboDesc matched_desc{};
        for (size_t i = 0; i < ucnt; ++i) {
            uint32_t uset = spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationDescriptorSet);
            uint32_t ubind = spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationBinding);
            for (const auto& du : *dyn_ubos) {
                if (du.set == uset && du.binding == ubind) {
                    match_idx = (int)i;
                    matched_desc = du;
                    match_cnt++;
                    break;
                }
            }
        }
        if (match_cnt == 1 && match_idx >= 0) {
            reflect_block(ulist[match_idx], 4096, *out_dyn_ubo);
            out_dyn_ubo->set = matched_desc.set;
            out_dyn_ubo->binding = matched_desc.binding;
            out_dyn_ubo->dyn_slot = matched_desc.dyn_slot;
        }
    }

    const char* compiled = nullptr;
    if (spvc_compiler_compile(comp, &compiled) != SPVC_SUCCESS || !compiled) {
        err = "spvc_compiler_compile failed";
        spvc_context_destroy(ctx);
        return false;
    }
    // Sync final GLSL identifiers post-compile in case SPIRV-Cross disambiguated any name
    auto sync_names = [&](spvc_resource_type rtype, std::vector<ReflectedIO>& dst) {
        const spvc_reflected_resource* list = nullptr;
        size_t count = 0;
        spvc_resources_get_resource_list_for_type(res, rtype, &list, &count);
        for (size_t i = 0; i < count && i < dst.size(); ++i) {
            const char* nm = spvc_compiler_get_name(comp, list[i].id);
            if (nm && nm[0]) dst[i].name = nm;
        }
    };
    sync_names(SPVC_RESOURCE_TYPE_STAGE_INPUT,  inputs);
    sync_names(SPVC_RESOURCE_TYPE_STAGE_OUTPUT, outputs);
    out_glsl = compiled;
    spvc_context_destroy(ctx);
    return true;
}

static bool rewrite_block_to_ssbo_unpack(std::string& body,
                                         const ReflectedBlock& blk,
                                         bool is_push,
                                         const std::string& struct_name,
                                         const std::string& buf_var,
                                         const std::string& base_word_expr,
                                         std::string& out_init_code,
                                         const std::string& pre_init_decl = std::string()) {
    if (!blk.batchable || blk.members.empty()) return false;
    size_t main_pos = body.find("void sm_user_fs_main()");
    if (main_pos == std::string::npos) main_pos = body.find("void sm_user_vs_main()");
    size_t search_end = (main_pos == std::string::npos) ? body.size() : main_pos;

    auto has_exact_kv = [](const std::string& hdr, const std::string& key, uint32_t val) -> bool {
        std::regex re("\\b" + key + "\\s*=\\s*" + std::to_string(val) + "\\b");
        return std::regex_search(hdr, re);
    };

    size_t pos = 0;
    while (pos < search_end) {
        size_t lp = body.find("layout(", pos);
        if (lp == std::string::npos || lp >= search_end) return false;
        size_t rp = body.find(')', lp + 7);
        if (rp == std::string::npos || rp >= search_end) return false;
        std::string hdr = body.substr(lp + 7, rp - (lp + 7));
        bool match = is_push
            ? (hdr.find("push_constant") != std::string::npos)
            : (has_exact_kv(hdr, "set", blk.set) && has_exact_kv(hdr, "binding", blk.binding));
        if (!match) { pos = rp + 1; continue; }

        // Confirm `uniform` follows layout(...) before `{`
        size_t lb = body.find('{', rp + 1);
        if (lb == std::string::npos || lb >= search_end) { pos = rp + 1; continue; }
        std::string between = body.substr(rp + 1, lb - (rp + 1));
        if (between.find("uniform") == std::string::npos || between.find(';') != std::string::npos) {
            pos = rp + 1; continue;
        }
        size_t rb = body.find('}', lb + 1);
        if (rb == std::string::npos || rb >= search_end) return false;
        std::string inner = body.substr(lb + 1, rb - (lb + 1));
        if (inner.find('{') != std::string::npos) return false; // nested block/struct -> safe fallback

        size_t semi = body.find(';', rb + 1);
        if (semi == std::string::npos || semi >= search_end) return false;
        std::string inst = body.substr(rb + 1, semi - (rb + 1));
        auto trim = [](std::string s) {
            size_t a = s.find_first_not_of(" \t\r\n");
            size_t b = s.find_last_not_of(" \t\r\n");
            return (a == std::string::npos) ? std::string() : s.substr(a, b - a + 1);
        };
        inst = trim(inst);
        // Reject array of uniform blocks (e.g., `ubo[2]`)
        if (inst.find('[') != std::string::npos) return false;

        // Parse member statements inside `{ ... }` and strip `layout(...)` member qualifiers
        std::vector<std::string> member_names;
        std::ostringstream clean_inner;
        size_t mp = 0;
        while (mp < inner.size()) {
            size_t ms = inner.find(';', mp);
            if (ms == std::string::npos) break;
            std::string stmt = trim(inner.substr(mp, ms - mp));
            mp = ms + 1;
            if (stmt.empty()) continue;
            // Strip any layout(...) qualifiers on member
            while (true) {
                size_t mlp = stmt.find("layout(");
                if (mlp == std::string::npos) break;
                size_t mrp = stmt.find(')', mlp + 7);
                if (mrp == std::string::npos) return false;
                stmt.erase(mlp, mrp - mlp + 1);
                stmt = trim(stmt);
            }
            // Extract member identifier (token immediately before `[` or end of stmt)
            size_t br = stmt.find('[');
            std::string before_br = trim((br == std::string::npos) ? stmt : stmt.substr(0, br));
            size_t sp = before_br.find_last_of(" \t");
            if (sp == std::string::npos) return false;
            std::string mname = trim(before_br.substr(sp + 1));
            if (mname.empty()) return false;
            member_names.push_back(mname);
            clean_inner << "    " << stmt << ";\n";
        }
        if (member_names.size() != blk.members.size()) return false;

        // Replace `layout(...) uniform ... { ... } inst;` with local struct + global variable
        std::ostringstream repl;
        if (!inst.empty()) {
            repl << "struct " << struct_name << " {\n" << clean_inner.str() << "};\n"
                 << struct_name << " " << inst << ";";
        } else {
            repl << clean_inner.str();
        }
        body.replace(lp, semi - lp + 1, repl.str());

        // Emit exact word-level (and 16-bit halfword-level!) SSBO unpack code for main()
        auto emit_vec = [&](spvc_basetype bt, uint32_t vs, uint32_t boff) -> std::string {
            if (bt == SPVC_BASETYPE_UINT16 || bt == SPVC_BASETYPE_INT16) {
                auto rd16 = [&](uint32_t b) {
                    std::string raw = buf_var + "[_b + " + std::to_string(b >> 2) + "u]";
                    std::string u16 = ((b & 2u) != 0u) ? ("(" + raw + " >> 16u)") : ("(" + raw + " & 0xFFFFu)");
                    return (bt == SPVC_BASETYPE_INT16) ? ("int16_t(int(" + u16 + "))") : ("uint16_t(" + u16 + ")");
                };
                if (vs == 1) return rd16(boff);
                std::string ty = ((bt == SPVC_BASETYPE_INT16) ? "i16vec" : "u16vec") + std::to_string(vs);
                std::string r = ty + "(";
                for (uint32_t c = 0; c < vs; ++c) { if (c) r += ", "; r += rd16(boff + c * 2u); }
                return r + ")";
            }
            uint32_t woff = boff >> 2;
            auto rd = [&](uint32_t w) {
                std::string raw = buf_var + "[_b + " + std::to_string(w) + "u]";
                if (bt == SPVC_BASETYPE_INT32)  return "int(" + raw + ")";
                if (bt == SPVC_BASETYPE_UINT32) return raw;
                return "uintBitsToFloat(" + raw + ")";
            };
            if (vs == 1) return rd(woff);
            std::string r = glsl_type_str(bt, vs) + "(";
            for (uint32_t c = 0; c < vs; ++c) { if (c) r += ", "; r += rd(woff + c); }
            return r + ")";
        };

        std::ostringstream init;
        init << "    {\n";
        if (!pre_init_decl.empty()) init << "        " << pre_init_decl << "\n";
        init << "        uint _b = " << base_word_expr << ";\n";
        for (size_t m = 0; m < blk.members.size(); ++m) {
            const auto& bm = blk.members[m];
            std::string lhs = inst.empty() ? member_names[m] : (inst + "." + member_names[m]);
            uint32_t elems = (bm.array_size > 0) ? bm.array_size : 1u;
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t eo = bm.offset + a * bm.array_stride;
                std::string alhs = (bm.array_size > 0) ? (lhs + "[" + std::to_string(a) + "]") : lhs;
                if (bm.cols == 1) {
                    init << "        " << alhs << " = " << emit_vec(bm.basetype, bm.vecsize, eo) << ";\n";
                } else {
                    for (uint32_t c = 0; c < bm.cols; ++c) {
                        init << "        " << alhs << "[" << c << "] = "
                             << emit_vec(bm.basetype, bm.vecsize, eo + c * bm.matrix_stride) << ";\n";
                    }
                }
            }
        }
        init << "    }\n";
        out_init_code = init.str();
        return true;
    }
    return false;
}

// v1.3 Robust Bounds-Checked BDA UBO Lowering (100% VK_EXT_robustness2 safe, ZERO MMU Faults!):
//   - Fast Path A: DXVK-style single 16B-vector array UBO `layout(...) uniform Foo { vec4/uvec4/ivec4 m0[N]; } cb;`
//     Rewrites every `cb.m0[idx]` into `(uint(idx) < sm_bda_nK) ? sm_bda_pK.d[uint(idx)] : vec4(0.0)`!
//   - Fast Path B: Fixed-size non-array struct UBO (<= 4096B, verified in-bounds by sm_pack_bindless_mat_entry!).
static bool rewrite_ubo_to_bda_ref(std::string& body,
                                   const ReflectedBlock& blk,
                                   uint32_t ubo_slot,
                                   std::string& out_init_code,
                                   uint32_t& out_min_bytes,
                                   uint32_t mat_word_base = 16u) {
    out_min_bytes = 0u;
    size_t main_pos = body.find("void sm_user_fs_main()");
    if (main_pos == std::string::npos) main_pos = body.find("void sm_user_vs_main()");
    size_t search_end = (main_pos == std::string::npos) ? body.size() : main_pos;

    auto has_exact_kv = [](const std::string& hdr, const std::string& key, uint32_t val) -> bool {
        std::regex re("\\b" + key + "\\s*=\\s*" + std::to_string(val) + "\\b");
        return std::regex_search(hdr, re);
    };
    auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        size_t b = s.find_last_not_of(" \t\r\n");
        return (a == std::string::npos) ? std::string() : s.substr(a, b - a + 1);
    };
    auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };

    size_t pos = 0;
    while (pos < search_end) {
        size_t lp = body.find("layout(", pos);
        if (lp == std::string::npos || lp >= search_end) return false;
        size_t rp = body.find(')', lp + 7);
        if (rp == std::string::npos || rp >= search_end) return false;
        std::string hdr = body.substr(lp + 7, rp - (lp + 7));
        if (!has_exact_kv(hdr, "set", blk.set) || !has_exact_kv(hdr, "binding", blk.binding)) {
            pos = rp + 1; continue;
        }
        size_t lb = body.find('{', rp + 1);
        if (lb == std::string::npos || lb >= search_end) { pos = rp + 1; continue; }
        std::string between = body.substr(rp + 1, lb - (rp + 1));
        if (between.find("uniform") == std::string::npos || between.find(';') != std::string::npos) {
            pos = rp + 1; continue;
        }
        int depth = 1;
        size_t cur = lb + 1;
        while (cur < search_end && depth > 0) {
            if (body[cur] == '{') depth++;
            else if (body[cur] == '}') depth--;
            cur++;
        }
        if (depth != 0) return false;
        size_t rb = cur - 1;
        size_t semi = body.find(';', rb + 1);
        if (semi == std::string::npos || semi >= search_end) return false;
        std::string inst = trim(body.substr(rb + 1, semi - (rb + 1)));
        if (inst.empty() || inst.find('[') != std::string::npos) return false;

        std::string qual = "std140";
        if (hdr.find("scalar") != std::string::npos)      qual = "scalar";
        else if (hdr.find("std430") != std::string::npos) qual = "std430";
        std::string inner = body.substr(lb + 1, rb - (lb + 1));
        std::string inner_t = trim(inner);

        // Fast Path A: Single 16-byte vector array member (`vec4/uvec4/ivec4 m0[N];`) — 100% robustBufferAccess2 safe!
        std::smatch am;
        std::regex re_vec4_arr(R"(^(?:layout\s*\([^)]*\)\s*)?(vec4|uvec4|ivec4)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]\s*;\s*$)");
        if (std::regex_match(inner_t, am, re_vec4_arr)) {
            std::string vty = am[1].str();
            std::string mnm = am[2].str();
            std::string pat = inst + "." + mnm + "[";
            std::string rest = body.substr(semi + 1);
            // Verify every occurrence of `inst` in the shader body is `inst.mnm[` (no whole-array passing!)
            bool all_indexed = true;
            for (size_t sp = 0; sp < rest.size(); ) {
                size_t f = rest.find(inst, sp);
                if (f == std::string::npos) break;
                bool lb_ok = (f == 0) || (!is_id(rest[f - 1]) && rest[f - 1] != '.');
                bool rb_ok = (f + inst.size() == rest.size()) || !is_id(rest[f + inst.size()]);
                if (lb_ok && rb_ok) {
                    if (rest.compare(f, pat.size(), pat) != 0) { all_indexed = false; break; }
                    sp = f + pat.size();
                } else {
                    sp = f + 1;
                }
            }
            if (all_indexed) {
                std::string kstr = std::to_string(ubo_slot);
                std::string ref_ty = "SmBdaArr" + kstr;
                std::string pvar   = "sm_bda_p" + kstr;
                std::string nvar   = "sm_bda_n" + kstr;
                std::string rdfn   = "sm_bda_rd" + kstr;
                std::string zval   = (vty == "vec4") ? "vec4(0.0)" : ((vty == "uvec4") ? "uvec4(0u)" : "ivec4(0)");

                // Recursive balanced-bracket rewrite: `inst.mnm[expr]` -> `sm_bda_rdK(expr)`
                std::function<std::string(const std::string&)> rw_idx = [&](const std::string& s) -> std::string {
                    std::string out;
                    out.reserve(s.size() + 64);
                    size_t p = 0;
                    while (p < s.size()) {
                        size_t f = s.find(pat, p);
                        if (f == std::string::npos) { out.append(s, p, std::string::npos); break; }
                        bool lb_ok = (f == 0) || (!is_id(s[f - 1]) && s[f - 1] != '.');
                        if (!lb_ok) { out.append(s, p, f - p + 1); p = f + 1; continue; }
                        int bd = 1;
                        size_t c = f + pat.size();
                        while (c < s.size() && bd > 0) {
                            if (s[c] == '[') bd++;
                            else if (s[c] == ']') bd--;
                            c++;
                        }
                        if (bd != 0) { out.append(s, p, std::string::npos); break; }
                        std::string idx_expr = rw_idx(s.substr(f + pat.size(), c - 1 - (f + pat.size())));
                        out.append(s, p, f - p);
                        out.append(rdfn + "(" + idx_expr + ")");
                        p = c;
                    }
                    return out;
                };
                std::string new_rest = rw_idx(rest);
                std::ostringstream repl;
                repl << "layout(buffer_reference, " << qual << ", buffer_reference_align = 16) readonly buffer "
                     << ref_ty << " { " << vty << " d[]; };\n"
                     << ref_ty << " " << pvar << ";\n"
                     << "uint " << nvar << " = 0u;\n"
                     << vty << " " << rdfn << "(uint _u) { uint _c = min(_u, max(" << nvar << ", 1u) - 1u); return mix("
                     << zval << ", " << pvar << ".d[_c], bvec4(_u < " << nvar << ")); }\n"
                     << vty << " " << rdfn << "(int _i)  { return " << rdfn << "(uint(_i)); }\n";
                body = body.substr(0, lp) + repl.str() + new_rest;
                out_init_code = "        " + pvar + " = " + ref_ty +
                                "(packUint2x32(uvec2(sm_bl_mat[sm_bl_mat_base + " + std::to_string(mat_word_base + ubo_slot) +
                                "u], sm_bl_mat[sm_bl_mat_base + " + std::to_string(mat_word_base + 8u + ubo_slot) + "u])));\n"
                                "        " + nvar + " = " +
                                ((mat_word_base == 40u) ? "(sm_bl_mat[sm_bl_mat_base + " + std::to_string(mat_word_base + 16u + ubo_slot) + "u] & 0xFFFFu);\n"
                                                        : "sm_bl_mat[sm_bl_mat_base + " + std::to_string(mat_word_base + 16u + ubo_slot) + "u];\n");
                out_min_bytes = 0u;
                return true;
            }
        }

        // Fast Path B: Fixed-size struct UBO (no arrays, <= 65536B) — runtime-verified `avail >= byte_size`!
        static const bool kNoBlExtUbo = (getenv("SMRAST_NO_BL_EXT") != nullptr);
        const uint32_t max_struct_ubo = kNoBlExtUbo ? 4096u : 65536u;
        bool has_any_arr = false;
        for (const auto& bm : blk.members) if (bm.array_size > 0) { has_any_arr = true; break; }
        if (blk.batchable && !has_any_arr && blk.byte_size > 0 && blk.byte_size <= max_struct_ubo) {
            std::string ref_ty = "SmBdaUbo" + std::to_string(ubo_slot);
            std::ostringstream repl;
            uint32_t align = (blk.byte_size < 16u) ? 4u : 16u;
            repl << "layout(buffer_reference, " << qual << ", buffer_reference_align = " << align << ") readonly buffer "
                 << ref_ty << " {" << inner << "};\n"
                 << ref_ty << " " << inst << ";";
            body.replace(lp, semi - lp + 1, repl.str());
            out_init_code = "        " + inst + " = " + ref_ty +
                            "(packUint2x32(uvec2(sm_bl_mat[sm_bl_mat_base + " + std::to_string(mat_word_base + ubo_slot) +
                            "u], sm_bl_mat[sm_bl_mat_base + " + std::to_string(mat_word_base + 8u + ubo_slot) + "u])));\n";
            out_min_bytes = (uint32_t)blk.byte_size;
            return true;
        }
        return false;
    }
    return false;
}

// Wave 3I-1: Promote `layout(set = S, binding = B, std430|scalar|std140) readonly buffer ... inst;` to 64-bit BDA pointer!
static bool rewrite_readonly_ssbos_to_bda_ref(std::string& body,
                                              const std::vector<SmDynUboDesc>* dyn_ubos,
                                              const std::vector<SmBindlessSlot>* pinned_bl,
                                              uint32_t& io_ubo_cnt,
                                              std::vector<SmBindlessSlot>& io_slots,
                                              std::string& io_init_code) {
    if (body.find(".length()") != std::string::npos) return false;
    auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        size_t b = s.find_last_not_of(" \t\r\n");
        return (a == std::string::npos) ? std::string() : s.substr(a, b - a + 1);
    };
    auto extract_u32 = [](const std::string& hdr, const std::string& key, uint32_t& out) -> bool {
        std::smatch m;
        std::regex re("\\b" + key + "\\s*=\\s*(\\d+)\\b");
        if (!std::regex_search(hdr, m, re)) return false;
        out = (uint32_t)std::strtoul(m[1].str().c_str(), nullptr, 10);
        return true;
    };
    bool any = false;
    size_t pos = 0;
    while (true) {
        size_t main_pos = body.find("void sm_user_fs_main()");
        size_t search_end = (main_pos == std::string::npos) ? body.size() : main_pos;
        if (pos >= search_end) break;
        size_t lp = body.find("layout(", pos);
        if (lp == std::string::npos || lp >= search_end) break;
        size_t rp = body.find(')', lp + 7);
        if (rp == std::string::npos || rp >= search_end) break;
        std::string hdr = body.substr(lp + 7, rp - (lp + 7));
        uint32_t s = 0u, b = 0u;
        if (!extract_u32(hdr, "set", s) || !extract_u32(hdr, "binding", b) || s >= 8u) {
            pos = rp + 1; continue;
        }
        size_t lb = body.find('{', rp + 1);
        if (lb == std::string::npos || lb >= search_end) { pos = rp + 1; continue; }
        std::string between = body.substr(rp + 1, lb - (rp + 1));
        if (between.find(';') != std::string::npos ||
            between.find("readonly") == std::string::npos ||
            between.find("buffer") == std::string::npos ||
            between.find("writeonly") != std::string::npos ||
            between.find("coherent") != std::string::npos ||
            between.find("volatile") != std::string::npos) {
            pos = rp + 1; continue;
        }
        int depth = 1;
        size_t cur = lb + 1;
        while (cur < search_end && depth > 0) {
            if (body[cur] == '{') depth++;
            else if (body[cur] == '}') depth--;
            cur++;
        }
        if (depth != 0) { pos = rp + 1; continue; }
        size_t rb = cur - 1;
        size_t semi = body.find(';', rb + 1);
        if (semi == std::string::npos || semi >= search_end) { pos = rp + 1; continue; }
        std::string inst = trim(body.substr(rb + 1, semi - (rb + 1)));
        if (inst.empty() || inst.find('[') != std::string::npos || inst.find(' ') != std::string::npos) {
            pos = semi + 1; continue;
        }
        uint32_t slot = io_ubo_cnt;
        if (pinned_bl) {
            slot = 0xFFFFFFFFu;
            for (const auto& ps : *pinned_bl) {
                if (ps.kind == SM_BL_SSBO_BDA && ps.set == s && ps.binding == b) { slot = ps.slot_idx; break; }
            }
            if (slot == 0xFFFFFFFFu) { pos = semi + 1; continue; }
        } else if (io_ubo_cnt >= SM_BINDLESS_MAX_UBOS) {
            pos = semi + 1; continue;
        }
        if (hdr.find("scalar") != std::string::npos) { pos = semi + 1; continue; }
        std::string qual = "std430";
        if (hdr.find("std140") != std::string::npos) qual = "std140";
        std::string inner = body.substr(lb + 1, rb - (lb + 1));
        std::string ref_ty = "SmBdaSsbo" + std::to_string(slot);
        std::ostringstream repl;
        repl << "layout(buffer_reference, " << qual << ", buffer_reference_align = 4) readonly buffer "
             << ref_ty << " {" << inner << "};\n"
             << ref_ty << " " << inst << ";";
        std::string rstr = repl.str();
        body.replace(lp, semi - lp + 1, rstr);
        SmBindlessSlot sl;
        sl.kind = SM_BL_SSBO_BDA;
        sl.set = s; sl.binding = b; sl.slot_idx = slot; sl.min_bytes = 4u;
        sl.dyn_slot = 0xFFFFFFFFu;
        if (dyn_ubos) {
            for (const auto& du : *dyn_ubos) {
                if (du.set == s && du.binding == b) { sl.dyn_slot = du.dyn_slot; break; }
            }
        }
        if (!pinned_bl) io_ubo_cnt++;
        io_slots.push_back(sl);
        io_init_code += "        " + inst + " = " + ref_ty +
                        "(packUint2x32(uvec2(sm_bl_mat[sm_bl_mat_base + " + std::to_string(16u + slot) +
                        "u], sm_bl_mat[sm_bl_mat_base + " + std::to_string(24u + slot) + "u])));\n";
        any = true;
        pos = lp + rstr.size();
    }
    return any;
}

static std::string replace_ident(const std::string& src, const std::string& from, const std::string& to) {
    std::string out;
    out.reserve(src.size() + 64);
    auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    size_t pos = 0;
    while (pos < src.size()) {
        size_t f = src.find(from, pos);
        if (f == std::string::npos) { out.append(src, pos, std::string::npos); break; }
        bool left_ok = (f == 0) || !is_id(src[f - 1]);
        bool right_ok = (f + from.size() == src.size()) || !is_id(src[f + from.size()]);
        if (left_ok && right_ok) {
            out.append(src, pos, f - pos);
            out.append(to);
            pos = f + from.size();
        } else {
            out.append(src, pos, f - pos + 1);
            pos = f + 1;
        }
    }
    return out;
}

// Balanced-parenthesis call-site rewriter for Compute Shaders (Vulkan GLSL 460):
//   texture(S, P)             -> textureGrad(S, P, sm_dFdx(gc), sm_dFdy(gc)) [or textureLod for CubeArray/CubeShadow]
//   texture(S, P, bias)       -> textureGrad(S, P, sm_dFdx(gc)*exp2(bias), sm_dFdy(gc)*exp2(bias))
//   textureOffset(S, P, off)  -> textureGradOffset(S, P, sm_dFdx(gc), sm_dFdy(gc), off)
//   textureQueryLod(S, P)     -> vec2(0.0)
//   interpolateAt*(x, ...)    -> (x)
// Keeping S (e.g. DXVK's separate `sampler2D(t0, s0)`) directly at point of use satisfies Vulkan GLSL 460!
static std::string rewrite_texture_calls(const std::string& src) {
    auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return std::string();
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    auto split_args = [&](const std::string& s) {
        std::vector<std::string> args;
        int depth = 0;
        size_t start = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            char c = s[i];
            if (c == '(' || c == '[' || c == '{') depth++;
            else if (c == ')' || c == ']' || c == '}') depth--;
            else if (c == ',' && depth == 0) {
                args.push_back(trim(s.substr(start, i - start)));
                start = i + 1;
            }
        }
        args.push_back(trim(s.substr(start)));
        return args;
    };

    static const char* kNames[] = {
        "texture(", "textureOffset(", "textureProj(", "textureProjOffset(",
        "textureQueryLod(", "interpolateAtCentroid(", "interpolateAtSample(", "interpolateAtOffset(",
        "textureClampARB(", "textureOffsetClampARB(",
        "sparseTextureARB(", "sparseTextureClampARB(",
        "sparseTextureOffsetARB(", "sparseTextureOffsetClampARB("
    };
    static const size_t kLens[] = { 7, 13, 11, 17, 15, 21, 19, 19, 15, 21, 16, 21, 22, 27 };
    constexpr int kNumNames = 14;

    std::string out;
    out.reserve(src.size() + 256);
    size_t pos = 0;
    while (pos < src.size()) {
        size_t f = std::string::npos;
        int which = -1;
        for (int k = 0; k < kNumNames; ++k) {
            size_t fk = src.find(kNames[k], pos);
            if (fk < f) { f = fk; which = k; }
        }
        if (f == std::string::npos) { out.append(src, pos, std::string::npos); break; }
        bool left_ok = (f == 0) || !is_id(src[f - 1]);
        if (!left_ok) {
            out.append(src, pos, f - pos + 1);
            pos = f + 1;
            continue;
        }
        size_t open_p = f + kLens[which];
        int depth = 1;
        size_t cur = open_p + 1;
        while (cur < src.size() && depth > 0) {
            if (src[cur] == '(') depth++;
            else if (src[cur] == ')') depth--;
            cur++;
        }
        if (depth != 0) { out.append(src, pos, std::string::npos); break; }
        std::string inner = src.substr(open_p + 1, cur - open_p - 2);
        inner = rewrite_texture_calls(inner);
        auto args = split_args(inner);
        out.append(src, pos, f - pos);

        auto grad_coord = [&](const std::string& samp, const std::string& coord) {
            if (samp.find("2DArray") != std::string::npos || samp.find("2DShadow") != std::string::npos)
                return "(" + coord + ").xy";
            if (samp.find("1DArray") != std::string::npos || samp.find("1DShadow") != std::string::npos)
                return "(" + coord + ").x";
            if (samp.find("CubeArray") != std::string::npos || samp.find("CubeShadow") != std::string::npos)
                return "(" + coord + ").xyz";
            return "(" + coord + ")";
        };
        auto no_grad_sampler = [&](const std::string& samp) {
            return samp.find("CubeArray") != std::string::npos || samp.find("CubeShadow") != std::string::npos ||
                   samp.find("2DArrayShadow") != std::string::npos || samp.find("1DArrayShadow") != std::string::npos;
        };

        if (which == 4) { // textureQueryLod
            out += "vec2(0.0)";
        } else if (which >= 5 && which <= 7) { // interpolateAt*
            out += "(" + (args.empty() ? "0.0" : args[0]) + ")";
        } else if (which == 0 && (args.size() == 2 || args.size() == 3)) {
            if (no_grad_sampler(args[0])) {
                if (args[0].find("CubeArrayShadow") != std::string::npos) {
                    out += "0.5"; // CubeArrayShadow has no compute LOD sampling in core Vulkan 1.3
                } else {
                    out += "textureLod(" + args[0] + ", " + args[1] + ", " + (args.size() == 3 ? args[2] : std::string("0.0")) + ")";
                }
            } else {
                std::string gc = grad_coord(args[0], args[1]);
                if (args.size() == 2)
                    out += "textureGrad(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "))";
                else
                    out += "textureGrad(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[2] + "), sm_dFdy(" + gc + ") * exp2(" + args[2] + "))";
            }
        } else if (which == 1 && (args.size() == 3 || args.size() == 4)) {
            std::string gc = grad_coord(args[0], args[1]);
            if (args.size() == 3)
                out += "textureGradOffset(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ")";
            else
                out += "textureGradOffset(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[3] + "), sm_dFdy(" + gc + ") * exp2(" + args[3] + "), " + args[2] + ")";
        } else if (which == 2 && (args.size() == 2 || args.size() == 3)) {
            std::string gc = grad_coord(args[0], args[1]);
            if (args.size() == 2)
                out += "textureProjGrad(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "))";
            else
                out += "textureProjGrad(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[2] + "), sm_dFdy(" + gc + ") * exp2(" + args[2] + "))";
        } else if (which == 3 && (args.size() == 3 || args.size() == 4)) {
            std::string gc = grad_coord(args[0], args[1]);
            if (args.size() == 3)
                out += "textureProjGradOffset(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ")";
            else
                out += "textureProjGradOffset(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[3] + "), sm_dFdy(" + gc + ") * exp2(" + args[3] + "), " + args[2] + ")";
        } else if (which == 8 && (args.size() == 3 || args.size() == 4)) { // textureClampARB(S, P, minLod [, bias])
            if (no_grad_sampler(args[0])) {
                if (args[0].find("CubeArrayShadow") != std::string::npos) out += "0.5";
                else out += "textureLod(" + args[0] + ", " + args[1] + ", " + (args.size() == 4 ? ("max(" + args[2] + ", " + args[3] + ")") : args[2]) + ")";
            } else {
                std::string gc = grad_coord(args[0], args[1]);
                if (args.size() == 3)
                    out += "textureGradClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ")";
                else
                    out += "textureGradClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[3] + "), sm_dFdy(" + gc + ") * exp2(" + args[3] + "), " + args[2] + ")";
            }
        } else if (which == 9 && (args.size() == 4 || args.size() == 5)) { // textureOffsetClampARB(S, P, off, minLod [, bias])
            std::string gc = grad_coord(args[0], args[1]);
            if (args.size() == 4)
                out += "textureGradOffsetClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ", " + args[3] + ")";
            else
                out += "textureGradOffsetClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[4] + "), sm_dFdy(" + gc + ") * exp2(" + args[4] + "), " + args[2] + ", " + args[3] + ")";
        } else if (which == 10 && (args.size() == 3 || args.size() == 4)) { // sparseTextureARB(S, P, texel [, bias])
            std::string gc = grad_coord(args[0], args[1]);
            if (no_grad_sampler(args[0]))
                out += "sparseTextureLodARB(" + args[0] + ", " + args[1] + ", " + (args.size() == 4 ? args[3] : std::string("0.0")) + ", " + args[2] + ")";
            else if (args.size() == 3)
                out += "sparseTextureGradARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ")";
            else
                out += "sparseTextureGradARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[3] + "), sm_dFdy(" + gc + ") * exp2(" + args[3] + "), " + args[2] + ")";
        } else if (which == 11 && (args.size() == 4 || args.size() == 5)) { // sparseTextureClampARB(S, P, minLod, texel [, bias])
            std::string gc = grad_coord(args[0], args[1]);
            if (no_grad_sampler(args[0]))
                out += "sparseTextureLodARB(" + args[0] + ", " + args[1] + ", " + (args.size() == 5 ? ("max(" + args[2] + ", " + args[4] + ")") : args[2]) + ", " + args[3] + ")";
            else if (args.size() == 4)
                out += "sparseTextureGradClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ", " + args[3] + ")";
            else
                out += "sparseTextureGradClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[4] + "), sm_dFdy(" + gc + ") * exp2(" + args[4] + "), " + args[2] + ", " + args[3] + ")";
        } else if (which == 12 && (args.size() == 4 || args.size() == 5)) { // sparseTextureOffsetARB(S, P, off, texel [, bias])
            std::string gc = grad_coord(args[0], args[1]);
            if (args.size() == 4)
                out += "sparseTextureGradOffsetARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ", " + args[3] + ")";
            else
                out += "sparseTextureGradOffsetARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[4] + "), sm_dFdy(" + gc + ") * exp2(" + args[4] + "), " + args[2] + ", " + args[3] + ")";
        } else if (which == 13 && (args.size() == 5 || args.size() == 6)) { // sparseTextureOffsetClampARB(S, P, off, minLod, texel [, bias])
            std::string gc = grad_coord(args[0], args[1]);
            if (args.size() == 5)
                out += "sparseTextureGradOffsetClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + "), sm_dFdy(" + gc + "), " + args[2] + ", " + args[3] + ", " + args[4] + ")";
            else
                out += "sparseTextureGradOffsetClampARB(" + args[0] + ", " + args[1] + ", sm_dFdx(" + gc + ") * exp2(" + args[5] + "), sm_dFdy(" + gc + ") * exp2(" + args[5] + "), " + args[2] + ", " + args[3] + ", " + args[4] + ")";
        } else {
            out.append(src, f, cur - f);
        }
        pos = cur;
    }
    return out;
}

static std::string strip_version_and_stage_io(const std::string& glsl, std::string& out_exts,
                                              uint32_t gs_in_verts = 0, uint32_t out_arr_len = 0, bool shared_out = false) {
    std::istringstream iss(glsl);
    std::ostringstream oss;
    std::ostringstream ext_ss;
    std::string line;
    std::regex re_ver(R"(^\s*#version\b.*)");
    std::regex re_in(R"(^\s*(?:(?:patch|pervertexEXT|pervertexNV|perprimitiveEXT|perprimitiveNV)\s+)?layout\s*\([^)]*location\s*=\s*\d+[^)]*\)\s*(?:(?:flat|noperspective|smooth|centroid|sample|invariant|precise|patch|pervertexEXT|pervertexNV|perprimitiveEXT|perprimitiveNV)\s+)*in\s+(.+);)");
    std::regex re_out(R"(^\s*(?:(?:patch|perprimitiveEXT|perprimitiveNV)\s+)?layout\s*\([^)]*location\s*=\s*\d+[^)]*\)\s*(?:(?:flat|noperspective|smooth|centroid|sample|invariant|precise|patch|perprimitiveEXT|perprimitiveNV)\s+)*out\s+(.+);)");
    std::regex re_qual_line(R"(^\s*(?:invariant|precise)\s+[A-Za-z_][A-Za-z0-9_]*\s*;)");
    std::regex re_fs_layout(R"(^\s*layout\s*\([^)]*(?:early_fragment_tests|origin_upper_left|pixel_center_integer|depth_any|depth_greater|depth_less|depth_unchanged|post_depth_coverage|pixel_interlock_ordered|pixel_interlock_unordered|sample_interlock_ordered|sample_interlock_unordered|shading_rate_interlock_ordered|shading_rate_interlock_unordered|blend_support_[A-Za-z0-9_]+)[^)]*\)\s*(?:in|out)\b.*;)");
    std::regex re_gs_layout(R"(^\s*layout\s*\([^)]*(?:points|lines|lines_adjacency|triangles|triangles_adjacency|line_strip|triangle_strip|max_vertices|invocations|vertices|quads|isolines|equal_spacing|fractional_even_spacing|fractional_odd_spacing|cw|ccw|point_mode|xfb_buffer|xfb_stride)[^)]*\)\s*(?:in|out)\s*;)");
    std::regex re_xfb_out_stmt(R"(^\s*layout\s*\([^)]*(?:xfb_buffer|xfb_stride)[^)]*\)\s*out\s*;)");
    std::regex re_perv(R"(^\s*(?:in|out)\s+gl_PerVertex\b.*)");
    // Strip bare built-in stage I/O redeclarations (e.g. `out float gl_ClipDistance[8];`, `in float gl_CullDistance[4];`)
    std::regex re_builtin_io(R"(^\s*(?:layout\s*\([^)]*\)\s*)?(?:(?:flat|noperspective|smooth|centroid|sample|invariant|precise|patch)\s+)*(?:in|out)\s+[^;{]*\bgl_[A-Za-z0-9_]+\b[^;{]*;)");
    std::regex re_ext_fs(R"(^\s*#extension\s+(?:GL_ARB_fragment_shader_interlock|GL_INTEL_fragment_shader_ordering|GL_EXT_demote_to_helper_invocation|GL_ARB_derivative_control|GL_EXT_fragment_shader_barycentric|GL_NV_fragment_shader_barycentric|GL_EXT_post_depth_coverage|GL_EXT_fragment_shading_rate|GL_EXT_mesh_shader|GL_NV_mesh_shader|GL_NV_conservative_rasterization|GL_NV_conservative_raster_underestimation|GL_EXT_conservative_rasterization|GL_EXT_fragment_fully_covered|GL_KHR_blend_equation_advanced|GL_NV_blend_equation_advanced|GL_EXT_blend_equation_advanced)\b.*)");
    std::regex re_ext_any(R"(^\s*#extension\b.*)");
    bool skip_perv_block = false;
    int  skip_interlock_if = 0;

    while (std::getline(iss, line)) {
        if (skip_interlock_if > 0) {
            if (line.find("#if") != std::string::npos && line.find("#elif") == std::string::npos) skip_interlock_if++;
            else if (line.find("#endif") != std::string::npos) skip_interlock_if--;
            continue;
        }
        if (line.find("#if") != std::string::npos &&
            (line.find("GL_ARB_fragment_shader_interlock") != std::string::npos ||
             line.find("GL_INTEL_fragment_shader_ordering") != std::string::npos)) {
            skip_interlock_if = 1;
            continue;
        }
        if (skip_perv_block) {
            if (line.find('}') != std::string::npos && line.find(';') != std::string::npos) skip_perv_block = false;
            continue;
        }
        if (std::regex_match(line, re_ver)) continue;
        if (std::regex_match(line, re_qual_line)) continue;
        if (std::regex_match(line, re_fs_layout)) continue;
        if (std::regex_match(line, re_xfb_out_stmt)) continue;
        if ((gs_in_verts > 0 || out_arr_len > 0) && std::regex_match(line, re_gs_layout)) continue;
        if (std::regex_match(line, re_ext_fs)) continue;
        if (std::regex_match(line, re_ext_any)) {
            ext_ss << line << "\n";
            continue;
        }
        if (std::regex_match(line, re_perv)) {
            if (!(line.find('}') != std::string::npos && line.find(';') != std::string::npos)) skip_perv_block = true;
            continue;
        }
        if (std::regex_match(line, re_builtin_io)) continue;
        std::smatch m;
        if (std::regex_match(line, m, re_in)) {
            std::string decl = m[1].str();
            if (gs_in_verts > 0) {
                size_t ub = decl.find("[]");
                if (ub != std::string::npos) decl.replace(ub, 2, "[" + std::to_string(gs_in_verts) + "]");
            } else if (line.find("pervertex") != std::string::npos) {
                size_t ub = decl.find("[]");
                if (ub != std::string::npos) decl.replace(ub, 2, "[3]");
            }
            oss << decl << "; // lowered stage input\n";
            continue;
        }
        if (std::regex_match(line, m, re_out)) {
            std::string decl = m[1].str();
            if (out_arr_len > 0) {
                size_t ub = decl.find("[]");
                if (ub != std::string::npos) decl.replace(ub, 2, "[" + std::to_string(out_arr_len) + "]");
            }
            oss << (shared_out ? "shared " : "") << decl << "; // lowered stage output\n";
            continue;
        }
        oss << line << "\n";
    }
    out_exts = ext_ss.str();
    return oss.str();
}

static std::string swiz(uint32_t vecsize) {
    if (vecsize == 1) return ".x";
    if (vecsize == 2) return ".xy";
    if (vecsize == 3) return ".xyz";
    return "";
}

static std::string emit_attr_unpack(const ReflectedIO& io, const VkVertexInputAttributeDescription* attr, uint32_t divisor,
                                    const std::string& bda_arr = std::string(),
                                    const std::string& bda_off_expr = std::string(),
                                    const std::string& bda_stride_expr = std::string(),
                                    const std::string& bda_inst_cond = std::string(),
                                    const std::string& bda_inst_expr = std::string()) {
    std::ostringstream ss;
    uint32_t b = attr->binding;
    if (b >= SM_MAX_VTX_BINDINGS) b = 0;
    const bool use_bda = !bda_arr.empty();
    std::string vb_off = use_bda ? bda_off_expr
                       : ((b < 4) ? ("sm_cur_vs.vtx_offsets[" + std::to_string(b) + "]")
                                  : ("sm_cur_vs.vtx_offsets_hi[" + std::to_string(b - 4) + "]"));
    std::string vb_str = use_bda ? bda_stride_expr
                       : ((b < 4) ? ("sm_cur_vs.vtx_strides[" + std::to_string(b) + "]")
                                  : ("sm_cur_vs.vtx_strides_hi[" + std::to_string(b - 4) + "]"));
    std::string inst_expr = use_bda ? bda_inst_expr
                          : ((divisor == 0u) ? "sm_cur_vs.instance_idx"
                          : ((divisor > 1u) ? ("(sm_cur_vs.instance_idx + inst_local / " + std::to_string(divisor) + "u)")
                                            : "uint(sm_iidx)"));
    std::string inst_cond = use_bda ? bda_inst_cond
                          : ("(sm_cur_vs.vtx_inst_rate_mask & (1u << " + std::to_string(b) + "u)) != 0u");
    std::string arr_name = use_bda ? bda_arr : ("sm_vb" + std::to_string(b));
    ss << "    {\n";
    ss << "        uint elem_i = (" << inst_cond << ") ? " << inst_expr << " : uint(sm_vidx);\n";
    ss << "        uint byte_off = " << vb_off << " + elem_i * " << vb_str << " + " << attr->offset << "u;\n";
    ss << "        uint w0 = byte_off >> 2u;\n";
    ss << "        uint bsh = (byte_off & 3u) << 3u;\n";
    auto load_u = [&](int k) {
        std::string cur = arr_name + "[w0 + " + std::to_string(k) + "u]";
        std::string nxt = arr_name + "[w0 + " + std::to_string(k + 1) + "u]";
        return "((bsh == 0u) ? " + cur + " : ((" + cur + " >> bsh) | (" + nxt + " << (32u - bsh))))";
    };
    auto load_u_raw = [&](int k) { return arr_name + "[w0 + " + std::to_string(k) + "u]"; };
    auto load_f = [&](int k) { return "uintBitsToFloat(" + load_u(k) + ")"; };
    auto load_d = [&](int k) { return "packDouble2x32(uvec2(" + load_u(k * 2) + ", " + load_u(k * 2 + 1) + "))"; };
    auto assign_d4 = [&](const std::string& expr) {
        std::string s = swiz(io.vecsize);
        if (io.basetype == SPVC_BASETYPE_FP64)
            ss << "        " << io.name << " = (" << expr << ")" << s << ";\n";
        else
            ss << "        " << io.name << " = " << io.glsl_type << "((" << expr << ")" << s << ");\n";
    };

    auto assign_f4 = [&](const std::string& expr) {
        std::string s = swiz(io.vecsize);
        if (io.basetype != SPVC_BASETYPE_FP32)
            ss << "        " << io.name << " = " << io.glsl_type << "((" << expr << ")" << s << ");\n";
        else
            ss << "        " << io.name << " = (" << expr << ")" << s << ";\n";
    };
    auto assign_u4 = [&](const std::string& expr) {
        std::string s = swiz(io.vecsize);
        if (io.basetype == SPVC_BASETYPE_UINT32)
            ss << "        " << io.name << " = (" << expr << ")" << s << ";\n";
        else
            ss << "        " << io.name << " = " << io.glsl_type << "((" << expr << ")" << s << ");\n";
    };
    auto assign_i4 = [&](const std::string& expr) {
        std::string s = swiz(io.vecsize);
        if (io.basetype == SPVC_BASETYPE_INT32)
            ss << "        " << io.name << " = (" << expr << ")" << s << ";\n";
        else
            ss << "        " << io.name << " = " << io.glsl_type << "((" << expr << ")" << s << ");\n";
    };

    switch (attr->format) {
        case VK_FORMAT_R32_SFLOAT:
            assign_f4("vec4(" + load_f(0) + ", 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R32G32_SFLOAT:
            assign_f4("vec4(" + load_f(0) + ", " + load_f(1) + ", 0.0, 1.0)"); break;
        case VK_FORMAT_R32G32B32_SFLOAT:
            assign_f4("vec4(" + load_f(0) + ", " + load_f(1) + ", " + load_f(2) + ", 1.0)"); break;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            assign_f4("vec4(" + load_f(0) + ", " + load_f(1) + ", " + load_f(2) + ", " + load_f(3) + ")"); break;
        case VK_FORMAT_R16_SFLOAT:
            ss << "        uint p16 = (" << load_u(0) << ") & 0xFFFFu;\n";
            assign_f4("vec4(unpackHalf2x16(p16).x, 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16_SFLOAT:
            assign_f4("vec4(unpackHalf2x16(" + load_u(0) + "), 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            assign_f4("vec4(unpackHalf2x16(" + load_u(0) + "), unpackHalf2x16(" + load_u(1) + "))"); break;
        case VK_FORMAT_R16_UNORM:
            ss << "        uint p16 = (" << load_u(0) << ") & 0xFFFFu;\n";
            assign_f4("vec4(float(p16) / 65535.0, 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16_UNORM:
            assign_f4("vec4(unpackUnorm2x16(" + load_u(0) + "), 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16B16A16_UNORM:
            assign_f4("vec4(unpackUnorm2x16(" + load_u(0) + "), unpackUnorm2x16(" + load_u(1) + "))"); break;
        case VK_FORMAT_R16_SNORM:
            ss << "        int s16 = bitfieldExtract(int(" << load_u(0) << "), 0, 16);\n";
            assign_f4("vec4(max(float(s16) / 32767.0, -1.0), 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16_SNORM:
            assign_f4("vec4(unpackSnorm2x16(" + load_u(0) + "), 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16B16A16_SNORM:
            assign_f4("vec4(unpackSnorm2x16(" + load_u(0) + "), unpackSnorm2x16(" + load_u(1) + "))"); break;
        case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_R8_UNORM:
            assign_f4("vec4(float((" + load_u_raw(0) + " >> bsh) & 255u) / 255.0, 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R8_SNORM:
            ss << "        int s8 = bitfieldExtract(int(" << load_u_raw(0) << "), int(bsh), 8);\n";
            assign_f4("vec4(max(float(s8) / 127.0, -1.0), 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R8G8_UNORM:
            ss << "        uint p82 = (" << load_u(0) << ") & 0xFFFFu;\n";
            assign_f4("vec4(float(p82 & 255u) / 255.0, float((p82 >> 8u) & 255u) / 255.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R8G8_SNORM:
            ss << "        int s82 = int(" << load_u(0) << ");\n";
            assign_f4("vec4(max(float(bitfieldExtract(s82,0,8))/127.0,-1.0), max(float(bitfieldExtract(s82,8,8))/127.0,-1.0), 0.0, 1.0)"); break;
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_UNORM:
            assign_f4("unpackUnorm4x8(" + load_u(0) + ")"); break;
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
            assign_f4("unpackUnorm4x8(" + load_u(0) + ").bgra"); break;
        case VK_FORMAT_R8G8B8A8_SNORM:
            assign_f4("unpackSnorm4x8(" + load_u(0) + ")"); break;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            ss << "        uint p10 = " << load_u(0) << ";\n";
            assign_f4("vec4(float(p10&1023u)/1023.0, float((p10>>10u)&1023u)/1023.0, float((p10>>20u)&1023u)/1023.0, float((p10>>30u)&3u)/3.0)");
            break;
        case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
            ss << "        int p10 = int(" << load_u(0) << ");\n";
            assign_f4("vec4(max(float(bitfieldExtract(p10,0,10))/511.0,-1.0), max(float(bitfieldExtract(p10,10,10))/511.0,-1.0), max(float(bitfieldExtract(p10,20,10))/511.0,-1.0), max(float(bitfieldExtract(p10,30,2))/1.0,-1.0))");
            break;
        case VK_FORMAT_R8_UINT:
            assign_u4("uvec4((" + load_u_raw(0) + " >> bsh) & 255u, 0u, 0u, 1u)"); break;
        case VK_FORMAT_R8_SINT:
            assign_i4("ivec4(bitfieldExtract(int(" + load_u_raw(0) + "), int(bsh), 8), 0, 0, 1)"); break;
        case VK_FORMAT_R8G8_UINT:
            ss << "        uint pu8 = " << load_u(0) << ";\n";
            assign_u4("uvec4(pu8 & 255u, (pu8 >> 8u) & 255u, 0u, 1u)"); break;
        case VK_FORMAT_R8G8_SINT:
            ss << "        int pi82 = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pi82,0,8), bitfieldExtract(pi82,8,8), 0, 1)"); break;
        case VK_FORMAT_R8G8B8A8_UINT:
            ss << "        uint pu8 = " << load_u(0) << ";\n";
            assign_u4("uvec4(pu8 & 255u, (pu8>>8u)&255u, (pu8>>16u)&255u, (pu8>>24u)&255u)"); break;
        case VK_FORMAT_R8G8B8A8_SINT:
            ss << "        int pi8 = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pi8,0,8), bitfieldExtract(pi8,8,8), bitfieldExtract(pi8,16,8), bitfieldExtract(pi8,24,8))"); break;
        case VK_FORMAT_R16_UINT:
            assign_u4("uvec4((" + load_u(0) + ") & 65535u, 0u, 0u, 1u)"); break;
        case VK_FORMAT_R16_SINT:
            assign_i4("ivec4(bitfieldExtract(int(" + load_u(0) + "), 0, 16), 0, 0, 1)"); break;
        case VK_FORMAT_R16G16_UINT:
            ss << "        uint pu16 = " << load_u(0) << ";\n";
            assign_u4("uvec4(pu16 & 65535u, pu16 >> 16u, 0u, 1u)"); break;
        case VK_FORMAT_R16G16B16A16_UINT:
            ss << "        uint pu16a = " << load_u(0) << ", pu16b = " << load_u(1) << ";\n";
            assign_u4("uvec4(pu16a & 65535u, pu16a >> 16u, pu16b & 65535u, pu16b >> 16u)"); break;
        case VK_FORMAT_R16G16_SINT:
            ss << "        int pi16 = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pi16,0,16), bitfieldExtract(pi16,16,16), 0, 1)"); break;
        case VK_FORMAT_R16G16B16A16_SINT:
            ss << "        int pi16a = int(" << load_u(0) << "), pi16b = int(" << load_u(1) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pi16a,0,16), bitfieldExtract(pi16a,16,16), bitfieldExtract(pi16b,0,16), bitfieldExtract(pi16b,16,16))"); break;
        case VK_FORMAT_R32_UINT:
            assign_u4("uvec4(" + load_u(0) + ", 0u, 0u, 1u)"); break;
        case VK_FORMAT_R32G32_UINT:
            assign_u4("uvec4(" + load_u(0) + ", " + load_u(1) + ", 0u, 1u)"); break;
        case VK_FORMAT_R32G32B32_UINT:
            assign_u4("uvec4(" + load_u(0) + ", " + load_u(1) + ", " + load_u(2) + ", 1u)"); break;
        case VK_FORMAT_R32G32B32A32_UINT:
            assign_u4("uvec4(" + load_u(0) + ", " + load_u(1) + ", " + load_u(2) + ", " + load_u(3) + ")"); break;
        case VK_FORMAT_R32_SINT:
            assign_i4("ivec4(int(" + load_u(0) + "), 0, 0, 1)"); break;
        case VK_FORMAT_R32G32_SINT:
            assign_i4("ivec4(int(" + load_u(0) + "), int(" + load_u(1) + "), 0, 1)"); break;
        case VK_FORMAT_R32G32B32_SINT:
            assign_i4("ivec4(int(" + load_u(0) + "), int(" + load_u(1) + "), int(" + load_u(2) + "), 1)"); break;
        case VK_FORMAT_R32G32B32A32_SINT:
            assign_i4("ivec4(int(" + load_u(0) + "), int(" + load_u(1) + "), int(" + load_u(2) + "), int(" + load_u(3) + "))"); break;
        case VK_FORMAT_R8G8B8A8_USCALED:
        case VK_FORMAT_A8B8G8R8_USCALED_PACK32:
            ss << "        uint pu8s = " << load_u(0) << ";\n";
            assign_f4("vec4(float(pu8s&255u), float((pu8s>>8u)&255u), float((pu8s>>16u)&255u), float((pu8s>>24u)&255u))"); break;
        case VK_FORMAT_R8G8B8A8_SSCALED:
        case VK_FORMAT_A8B8G8R8_SSCALED_PACK32:
            ss << "        int pi8s = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pi8s,0,8)), float(bitfieldExtract(pi8s,8,8)), float(bitfieldExtract(pi8s,16,8)), float(bitfieldExtract(pi8s,24,8)))"); break;
        case VK_FORMAT_R8_USCALED:
            assign_f4("vec4(float((" + load_u_raw(0) + " >> bsh) & 255u), 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R8_SSCALED:
            assign_f4("vec4(float(bitfieldExtract(int(" + load_u_raw(0) + "), int(bsh), 8)), 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R8G8_USCALED:
            ss << "        uint pu82s = " << load_u(0) << ";\n";
            assign_f4("vec4(float(pu82s&255u), float((pu82s>>8u)&255u), 0.0, 1.0)"); break;
        case VK_FORMAT_R8G8_SSCALED:
            ss << "        int pi82s = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pi82s,0,8)), float(bitfieldExtract(pi82s,8,8)), 0.0, 1.0)"); break;
        case VK_FORMAT_R8G8B8_SRGB:
        case VK_FORMAT_R8G8B8_UNORM:
            ss << "        uint pu83 = " << load_u(0) << ";\n";
            assign_f4("vec4(float(pu83&255u)/255.0, float((pu83>>8u)&255u)/255.0, float((pu83>>16u)&255u)/255.0, 1.0)"); break;
        case VK_FORMAT_B8G8R8_SRGB:
        case VK_FORMAT_B8G8R8_UNORM:
            ss << "        uint pb83 = " << load_u(0) << ";\n";
            assign_f4("vec4(float((pb83>>16u)&255u)/255.0, float((pb83>>8u)&255u)/255.0, float(pb83&255u)/255.0, 1.0)"); break;
        case VK_FORMAT_R8G8B8_SNORM:
            ss << "        int pi83 = int(" << load_u(0) << ");\n";
            assign_f4("vec4(max(float(bitfieldExtract(pi83,0,8))/127.0,-1.0), max(float(bitfieldExtract(pi83,8,8))/127.0,-1.0), max(float(bitfieldExtract(pi83,16,8))/127.0,-1.0), 1.0)"); break;
        case VK_FORMAT_B8G8R8_SNORM:
            ss << "        int pb83s = int(" << load_u(0) << ");\n";
            assign_f4("vec4(max(float(bitfieldExtract(pb83s,16,8))/127.0,-1.0), max(float(bitfieldExtract(pb83s,8,8))/127.0,-1.0), max(float(bitfieldExtract(pb83s,0,8))/127.0,-1.0), 1.0)"); break;
        case VK_FORMAT_R8G8B8_USCALED:
            ss << "        uint pu83s = " << load_u(0) << ";\n";
            assign_f4("vec4(float(pu83s&255u), float((pu83s>>8u)&255u), float((pu83s>>16u)&255u), 1.0)"); break;
        case VK_FORMAT_B8G8R8_USCALED:
            ss << "        uint pb83u = " << load_u(0) << ";\n";
            assign_f4("vec4(float((pb83u>>16u)&255u), float((pb83u>>8u)&255u), float(pb83u&255u), 1.0)"); break;
        case VK_FORMAT_R8G8B8_SSCALED:
            ss << "        int pi83s = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pi83s,0,8)), float(bitfieldExtract(pi83s,8,8)), float(bitfieldExtract(pi83s,16,8)), 1.0)"); break;
        case VK_FORMAT_B8G8R8_SSCALED:
            ss << "        int pb83ss = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pb83ss,16,8)), float(bitfieldExtract(pb83ss,8,8)), float(bitfieldExtract(pb83ss,0,8)), 1.0)"); break;
        case VK_FORMAT_R8G8B8_UINT:
            ss << "        uint pu83i = " << load_u(0) << ";\n";
            assign_u4("uvec4(pu83i&255u, (pu83i>>8u)&255u, (pu83i>>16u)&255u, 1u)"); break;
        case VK_FORMAT_B8G8R8_UINT:
            ss << "        uint pb83ui = " << load_u(0) << ";\n";
            assign_u4("uvec4((pb83ui>>16u)&255u, (pb83ui>>8u)&255u, pb83ui&255u, 1u)"); break;
        case VK_FORMAT_R8G8B8_SINT:
            ss << "        int pi83i = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pi83i,0,8), bitfieldExtract(pi83i,8,8), bitfieldExtract(pi83i,16,8), 1)"); break;
        case VK_FORMAT_B8G8R8_SINT:
            ss << "        int pb83si = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pb83si,16,8), bitfieldExtract(pb83si,8,8), bitfieldExtract(pb83si,0,8), 1)"); break;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
            assign_f4("unpackUnorm4x8(" + load_u(0) + ")"); break;
        case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
            assign_f4("unpackSnorm4x8(" + load_u(0) + ")"); break;
        case VK_FORMAT_A8B8G8R8_UINT_PACK32:
            ss << "        uint pab8u = " << load_u(0) << ";\n";
            assign_u4("uvec4(pab8u&255u, (pab8u>>8u)&255u, (pab8u>>16u)&255u, (pab8u>>24u)&255u)"); break;
        case VK_FORMAT_A8B8G8R8_SINT_PACK32:
            ss << "        int pab8i = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pab8i,0,8), bitfieldExtract(pab8i,8,8), bitfieldExtract(pab8i,16,8), bitfieldExtract(pab8i,24,8))"); break;
        case VK_FORMAT_B8G8R8A8_SNORM:
            assign_f4("unpackSnorm4x8(" + load_u(0) + ").bgra"); break;
        case VK_FORMAT_B8G8R8A8_USCALED:
            ss << "        uint pb84u = " << load_u(0) << ";\n";
            assign_f4("vec4(float((pb84u>>16u)&255u), float((pb84u>>8u)&255u), float(pb84u&255u), float((pb84u>>24u)&255u))"); break;
        case VK_FORMAT_B8G8R8A8_SSCALED:
            ss << "        int pb84s = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pb84s,16,8)), float(bitfieldExtract(pb84s,8,8)), float(bitfieldExtract(pb84s,0,8)), float(bitfieldExtract(pb84s,24,8)))"); break;
        case VK_FORMAT_B8G8R8A8_UINT:
            ss << "        uint pb84ui = " << load_u(0) << ";\n";
            assign_u4("uvec4((pb84ui>>16u)&255u, (pb84ui>>8u)&255u, pb84ui&255u, (pb84ui>>24u)&255u)"); break;
        case VK_FORMAT_B8G8R8A8_SINT:
            ss << "        int pb84si = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pb84si,16,8), bitfieldExtract(pb84si,8,8), bitfieldExtract(pb84si,0,8), bitfieldExtract(pb84si,24,8))"); break;
        case VK_FORMAT_R16_USCALED:
            assign_f4("vec4(float((" + load_u(0) + ") & 65535u), 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R16_SSCALED:
            assign_f4("vec4(float(bitfieldExtract(int(" + load_u(0) + "), 0, 16)), 0.0, 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16_USCALED:
            ss << "        uint pu16s = " << load_u(0) << ";\n";
            assign_f4("vec4(float(pu16s&65535u), float(pu16s>>16u), 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16_SSCALED:
            ss << "        int pi16s = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pi16s,0,16)), float(bitfieldExtract(pi16s,16,16)), 0.0, 1.0)"); break;
        case VK_FORMAT_R16G16B16_UNORM:
            assign_f4("vec4(unpackUnorm2x16(" + load_u(0) + "), unpackUnorm2x16(" + load_u(1) + ").x, 1.0)"); break;
        case VK_FORMAT_R16G16B16_SNORM:
            assign_f4("vec4(unpackSnorm2x16(" + load_u(0) + "), unpackSnorm2x16(" + load_u(1) + ").x, 1.0)"); break;
        case VK_FORMAT_R16G16B16_SFLOAT:
            assign_f4("vec4(unpackHalf2x16(" + load_u(0) + "), unpackHalf2x16(" + load_u(1) + ").x, 1.0)"); break;
        case VK_FORMAT_R16G16B16_USCALED:
            ss << "        uint pu163a = " << load_u(0) << ", pu163b = " << load_u(1) << ";\n";
            assign_f4("vec4(float(pu163a&65535u), float(pu163a>>16u), float(pu163b&65535u), 1.0)"); break;
        case VK_FORMAT_R16G16B16_SSCALED:
            ss << "        int pi163a = int(" << load_u(0) << "), pi163b = int(" << load_u(1) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pi163a,0,16)), float(bitfieldExtract(pi163a,16,16)), float(bitfieldExtract(pi163b,0,16)), 1.0)"); break;
        case VK_FORMAT_R16G16B16_UINT:
            ss << "        uint pu163ua = " << load_u(0) << ", pu163ub = " << load_u(1) << ";\n";
            assign_u4("uvec4(pu163ua&65535u, pu163ua>>16u, pu163ub&65535u, 1u)"); break;
        case VK_FORMAT_R16G16B16_SINT:
            ss << "        int pi163ia = int(" << load_u(0) << "), pi163ib = int(" << load_u(1) << ");\n";
            assign_i4("ivec4(bitfieldExtract(pi163ia,0,16), bitfieldExtract(pi163ia,16,16), bitfieldExtract(pi163ib,0,16), 1)"); break;
        case VK_FORMAT_R16G16B16A16_USCALED:
            ss << "        uint pu16sa = " << load_u(0) << ", pu16sb = " << load_u(1) << ";\n";
            assign_f4("vec4(float(pu16sa&65535u), float(pu16sa>>16u), float(pu16sb&65535u), float(pu16sb>>16u))"); break;
        case VK_FORMAT_R16G16B16A16_SSCALED:
            ss << "        int pi16sa = int(" << load_u(0) << "), pi16sb = int(" << load_u(1) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(pi16sa,0,16)), float(bitfieldExtract(pi16sa,16,16)), float(bitfieldExtract(pi16sb,0,16)), float(bitfieldExtract(pi16sb,16,16)))"); break;
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
            ss << "        uint p10r = " << load_u(0) << ";\n";
            assign_f4("vec4(float((p10r>>20u)&1023u)/1023.0, float((p10r>>10u)&1023u)/1023.0, float(p10r&1023u)/1023.0, float((p10r>>30u)&3u)/3.0)"); break;
        case VK_FORMAT_A2R10G10B10_SNORM_PACK32:
            ss << "        int p10rs = int(" << load_u(0) << ");\n";
            assign_f4("vec4(max(float(bitfieldExtract(p10rs,20,10))/511.0,-1.0), max(float(bitfieldExtract(p10rs,10,10))/511.0,-1.0), max(float(bitfieldExtract(p10rs,0,10))/511.0,-1.0), max(float(bitfieldExtract(p10rs,30,2))/1.0,-1.0))"); break;
        case VK_FORMAT_A2R10G10B10_USCALED_PACK32:
            ss << "        uint p10ru = " << load_u(0) << ";\n";
            assign_f4("vec4(float((p10ru>>20u)&1023u), float((p10ru>>10u)&1023u), float(p10ru&1023u), float((p10ru>>30u)&3u))"); break;
        case VK_FORMAT_A2R10G10B10_SSCALED_PACK32:
            ss << "        int p10rss = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(p10rss,20,10)), float(bitfieldExtract(p10rss,10,10)), float(bitfieldExtract(p10rss,0,10)), float(bitfieldExtract(p10rss,30,2)))"); break;
        case VK_FORMAT_A2R10G10B10_UINT_PACK32:
            ss << "        uint p10rui = " << load_u(0) << ";\n";
            assign_u4("uvec4((p10rui>>20u)&1023u, (p10rui>>10u)&1023u, p10rui&1023u, (p10rui>>30u)&3u)"); break;
        case VK_FORMAT_A2R10G10B10_SINT_PACK32:
            ss << "        int p10rsi = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(p10rsi,20,10), bitfieldExtract(p10rsi,10,10), bitfieldExtract(p10rsi,0,10), bitfieldExtract(p10rsi,30,2))"); break;
        case VK_FORMAT_A2B10G10R10_USCALED_PACK32:
            ss << "        uint p10bu = " << load_u(0) << ";\n";
            assign_f4("vec4(float(p10bu&1023u), float((p10bu>>10u)&1023u), float((p10bu>>20u)&1023u), float((p10bu>>30u)&3u))"); break;
        case VK_FORMAT_A2B10G10R10_SSCALED_PACK32:
            ss << "        int p10bss = int(" << load_u(0) << ");\n";
            assign_f4("vec4(float(bitfieldExtract(p10bss,0,10)), float(bitfieldExtract(p10bss,10,10)), float(bitfieldExtract(p10bss,20,10)), float(bitfieldExtract(p10bss,30,2)))"); break;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            ss << "        uint p10bui = " << load_u(0) << ";\n";
            assign_u4("uvec4(p10bui&1023u, (p10bui>>10u)&1023u, (p10bui>>20u)&1023u, (p10bui>>30u)&3u)"); break;
        case VK_FORMAT_A2B10G10R10_SINT_PACK32:
            ss << "        int p10bsi = int(" << load_u(0) << ");\n";
            assign_i4("ivec4(bitfieldExtract(p10bsi,0,10), bitfieldExtract(p10bsi,10,10), bitfieldExtract(p10bsi,20,10), bitfieldExtract(p10bsi,30,2))"); break;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            ss << "        uint pf11 = " << load_u(0) << ";\n"
               << "        uint er = (pf11>>6u)&31u, mr = pf11&63u;\n"
               << "        uint eg = (pf11>>17u)&31u, mg = (pf11>>11u)&63u;\n"
               << "        uint eb = (pf11>>27u)&31u, mb = (pf11>>22u)&31u;\n"
               << "        float fr = (er==0u) ? (float(mr)/float(1<<20)) : uintBitsToFloat(((er+112u)<<23u)|(mr<<17u));\n"
               << "        float fg = (eg==0u) ? (float(mg)/float(1<<20)) : uintBitsToFloat(((eg+112u)<<23u)|(mg<<17u));\n"
               << "        float fb = (eb==0u) ? (float(mb)/float(1<<19)) : uintBitsToFloat(((eb+112u)<<23u)|(mb<<18u));\n";
            assign_f4("vec4(fr, fg, fb, 1.0)"); break;
        case VK_FORMAT_R64_SFLOAT:
            assign_d4("dvec4(" + load_d(0) + ", 0.0lf, 0.0lf, 1.0lf)"); break;
        case VK_FORMAT_R64G64_SFLOAT:
            assign_d4("dvec4(" + load_d(0) + ", " + load_d(1) + ", 0.0lf, 1.0lf)"); break;
        case VK_FORMAT_R64G64B64_SFLOAT:
            assign_d4("dvec4(" + load_d(0) + ", " + load_d(1) + ", " + load_d(2) + ", 1.0lf)"); break;
        case VK_FORMAT_R64G64B64A64_SFLOAT:
            assign_d4("dvec4(" + load_d(0) + ", " + load_d(1) + ", " + load_d(2) + ", " + load_d(3) + ")"); break;
        default:
            fprintf(stderr, "[SmRast] WARN: unhandled vertex format=%d (binding=%u off=%u loc=%u)\n",
                    (int)attr->format, attr->binding, attr->offset, io.location);
            assign_f4("vec4(" + load_f(0) + ", " + load_f(1) + ", " + load_f(2) + ", " + load_f(3) + ")"); break;
    }
    ss << "    }\n";
    return ss.str();
}

static std::string pack_varying_to_vec4(const std::string& expr, spvc_basetype bt, uint32_t vecsize) {
    std::string e = expr;
    if (bt == SPVC_BASETYPE_INT32)  e = "intBitsToFloat(" + expr + ")";
    else if (bt == SPVC_BASETYPE_UINT32) e = "uintBitsToFloat(" + expr + ")";
    else if (bt == SPVC_BASETYPE_FP16)   e = (vecsize == 1 ? std::string("float(") : ("vec" + std::to_string(vecsize) + "(")) + expr + ")";
    else if (bt == SPVC_BASETYPE_INT16)  e = "intBitsToFloat(" + (vecsize == 1 ? std::string("int(") : ("ivec" + std::to_string(vecsize) + "(")) + expr + "))";
    else if (bt == SPVC_BASETYPE_UINT16) e = "uintBitsToFloat(" + (vecsize == 1 ? std::string("uint(") : ("uvec" + std::to_string(vecsize) + "(")) + expr + "))";
    if (vecsize == 4) return "vec4(" + e + ")";
    if (vecsize == 3) return "vec4(" + e + ", 0.0)";
    if (vecsize == 2) return "vec4(" + e + ", 0.0, 0.0)";
    return "vec4(float(" + e + "), 0.0, 0.0, 0.0)";
}

static void sm_detect_clip_cull_counts(const std::string& raw_glsl, const std::string& stripped_body,
                                       bool& out_clip, bool& out_cull, uint32_t& out_clip_cnt, uint32_t& out_cull_cnt) {
    out_clip = (stripped_body.find("gl_ClipDistance") != std::string::npos);
    out_cull = (stripped_body.find("gl_CullDistance") != std::string::npos);
    out_clip_cnt = 0;
    out_cull_cnt = 0;
    if (out_clip) {
        std::smatch m;
        if (std::regex_search(raw_glsl, m, std::regex(R"(float\s+gl_ClipDistance\s*\[\s*(\d+)\s*\])"))) {
            uint32_t n = (uint32_t)std::strtoul(m[1].str().c_str(), nullptr, 10);
            out_clip_cnt = std::max(1u, std::min(8u, n));
        } else {
            out_clip_cnt = 8u;
        }
    }
    if (out_cull) {
        std::smatch m;
        if (std::regex_search(raw_glsl, m, std::regex(R"(float\s+gl_CullDistance\s*\[\s*(\d+)\s*\])"))) {
            uint32_t n = (uint32_t)std::strtoul(m[1].str().c_str(), nullptr, 10);
            out_cull_cnt = std::max(1u, std::min(8u - out_clip_cnt, n));
        } else {
            out_cull_cnt = std::max(1u, std::min(8u, 8u - out_clip_cnt));
        }
    }
}

static void sm_emit_pack_clip_cull(std::ostringstream& ss, const char* ind,
                                   const std::string& dst13, const std::string& dst14,
                                   const std::string& clip_arr, const std::string& cull_arr,
                                   uint32_t clip_cnt, uint32_t cull_cnt) {
    if (clip_cnt == 0u && cull_cnt == 0u) return;
    ss << ind << "{\n"
       << ind << "    float _sm_pk[8];\n"
       << ind << "    for (uint _i = 0u; _i < 8u; ++_i) _sm_pk[_i] = 0.0;\n";
    for (uint32_t i = 0u; i < clip_cnt && i < 8u; ++i)
        ss << ind << "    _sm_pk[" << i << "u] = " << clip_arr << "[" << i << "u];\n";
    for (uint32_t j = 0u; j < cull_cnt && (clip_cnt + j) < 8u; ++j)
        ss << ind << "    _sm_pk[" << (clip_cnt + j) << "u] = " << cull_arr << "[" << j << "u];\n";
    ss << ind << "    " << dst13 << " = vec4(_sm_pk[0u], _sm_pk[1u], _sm_pk[2u], _sm_pk[3u]);\n"
       << ind << "    " << dst14 << " = vec4(_sm_pk[4u], _sm_pk[5u], _sm_pk[6u], _sm_pk[7u]);\n"
       << ind << "}\n";
}

static void sm_emit_unpack_clip_cull(std::ostringstream& ss, const char* ind,
                                     const std::string& src13, const std::string& src14,
                                     const std::string& in_cc_expr,
                                     const std::string& clip_arr, const std::string& cull_arr) {
    ss << ind << "{\n"
       << ind << "    vec4 _ca = " << src13 << ", _cb = " << src14 << ";\n"
       << ind << "    float _pk[8] = float[8](_ca.x, _ca.y, _ca.z, _ca.w, _cb.x, _cb.y, _cb.z, _cb.w);\n"
       << ind << "    uint _cc = " << in_cc_expr << ";\n"
       << ind << "    for (uint _i = 0u; _i < 8u; ++_i) {\n"
       << ind << "        " << clip_arr << "[_i] = _pk[_i];\n"
       << ind << "        " << cull_arr << "[_i] = (_cc + _i < 8u) ? _pk[_cc + _i] : 0.0;\n"
       << ind << "    }\n"
       << ind << "}\n";
}

bool sm_lower_vertex_spirv(const std::vector<uint32_t>& in_spv,
                           const SmVertexInputState& vtx_in,
                           const VkSpecializationInfo*,
                           uint32_t sm_set_idx,
                           std::vector<uint32_t>& out_comp_spv,
                           std::string& err,
                           SmVsLowerMeta* out_meta,
                           const std::vector<SmDynUboDesc>* dyn_ubos,
                           bool enable_vs_bda,
                           bool enable_vs_tbuf) {
    SmCancelDisableGuard _cancel_guard;
    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    ReflectedBlock push_blk, dyn_ubo_blk;
    std::vector<ReflectedBlock> all_ubos;
    uint32_t used_sets = 0u;
    if (!decompile_spirv(in_spv, glsl, inputs, outputs, err, dyn_ubos, &push_blk, &dyn_ubo_blk, &all_ubos, &used_sets)) return false;

    std::string user_exts;
    std::string body = strip_version_and_stage_io(glsl, user_exts);

    bool writes_ps = (body.find("gl_PointSize") != std::string::npos);
    bool writes_prim_vrs = (body.find("gl_PrimitiveShadingRateEXT") != std::string::npos);
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_detect_clip_cull_counts(glsl, body, writes_clip, writes_cull, clip_cnt, cull_cnt);

    uint32_t stride_v4 = 2u;
    if (writes_ps || writes_prim_vrs || writes_clip || writes_cull) {
        stride_v4 = SM_VERT_STRIDE_VEC4;
    } else {
        uint32_t max_slot = 1u; // slot 0 = gl_Position
        for (const auto& io : outputs) {
            uint32_t elems = (io.array_size > 0) ? io.array_size : 1u;
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc < SM_MAX_VARYINGS) max_slot = std::max(max_slot, 2u + loc);
            }
        }
        stride_v4 = std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, max_slot));
    }

    body = replace_ident(body, "gl_Position", "sm_gl_Position");
    body = replace_ident(body, "gl_PointSize", "sm_gl_PointSize");
    body = replace_ident(body, "gl_PrimitiveShadingRateEXT", "sm_gl_PrimitiveShadingRate");
    body = replace_ident(body, "gl_ClipDistance", "sm_gl_ClipDistance");
    body = replace_ident(body, "gl_CullDistance", "sm_gl_CullDistance");
    body = replace_ident(body, "gl_Layer", "sm_gl_Layer");
    body = replace_ident(body, "gl_ViewportIndex", "sm_gl_ViewportIndex");
    body = replace_ident(body, "gl_VertexIndex", "sm_vidx");
    body = replace_ident(body, "gl_VertexID", "sm_vidx");
    body = replace_ident(body, "gl_InstanceIndex", "sm_iidx");
    body = replace_ident(body, "gl_InstanceID", "sm_iidx");
    body = replace_ident(body, "gl_BaseVertex", "sm_base_vertex");
    body = replace_ident(body, "gl_BaseVertexARB", "sm_base_vertex");
    body = replace_ident(body, "gl_BaseInstance", "sm_base_instance");
    body = replace_ident(body, "gl_BaseInstanceARB", "sm_base_instance");
    body = replace_ident(body, "gl_DrawID", "int(sm_cur_vs.draw_id)");
    body = replace_ident(body, "gl_DrawIDARB", "int(sm_cur_vs.draw_id)");
    body = replace_ident(body, "gl_ViewIndex", "int(sm_cur_vs.view_index)");
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_vs_main()");

    // v1.3 Cross-Push-Constant & Dynamic-UBO + v1.9 Bindless/BDA UBO Persistent Mega-VS Lowering!
    std::string push_init_code, dyn_ubo_init_code, vs_bda_ubo_init_code;
    bool batched_push = rewrite_block_to_ssbo_unpack(
        body, push_blk, true, "SmVsBatchPushStruct", "sm_bp_raw",
        "sm_cur_mat_slot * 32u", push_init_code);

    bool use_vs_bda = false;
    uint32_t vs_bl_ubo_cnt = 0u;
    uint32_t vs_bl_mru_mask = 0u;
    std::vector<SmBindlessSlot> vs_bl_slots;
    if (enable_vs_bda && !all_ubos.empty()) {
        for (const auto& ub : all_ubos) {
            if (vs_bl_ubo_cnt >= SM_BINDLESS_MAX_UBOS || ub.set >= 8u) continue;
            std::string uinit;
            uint32_t min_bytes = 0u;
            bool ok = rewrite_ubo_to_bda_ref(body, ub, vs_bl_ubo_cnt, uinit, min_bytes, 40u);
            if (!ok && ub.batchable) {
                min_bytes = (uint32_t)ub.byte_size;
                std::string pre = "SmBdaU32 _ub" + std::to_string(vs_bl_ubo_cnt) +
                                  " = SmBdaU32(packUint2x32(uvec2(sm_bl_mat[sm_bl_mat_base + " + std::to_string(40u + vs_bl_ubo_cnt) +
                                  "u], sm_bl_mat[sm_bl_mat_base + " + std::to_string(48u + vs_bl_ubo_cnt) + "u])));";
                ok = rewrite_block_to_ssbo_unpack(body, ub, false,
                                                  "SmVsBlUboStruct" + std::to_string(vs_bl_ubo_cnt),
                                                  "_ub" + std::to_string(vs_bl_ubo_cnt) + ".w",
                                                  "0u", uinit, pre);
            }
            if (ok) {
                SmBindlessSlot sl;
                sl.kind = SM_BL_UBO_BDA;
                sl.set = ub.set; sl.binding = ub.binding; sl.dyn_slot = ub.dyn_slot;
                sl.slot_idx = vs_bl_ubo_cnt++;
                sl.min_bytes = min_bytes;
                vs_bl_slots.push_back(sl);
                vs_bl_mru_mask |= (1u << ub.set);
                vs_bda_ubo_init_code += uinit;
                use_vs_bda = true;
            }
        }
    }

    bool use_vs_bl_heap = false;
    bool use_vs_tbuf_k[3] = {false, false, false};
    uint32_t vs_bl_tbuf_cnt = 0u;
    if (enable_vs_tbuf && sm_set_idx < 15u) {
        size_t main_pos = body.find("void sm_user_vs_main()");
        std::string hdr_part = (main_pos != std::string::npos) ? body.substr(0, main_pos) : body;
        std::string fn_part  = (main_pos != std::string::npos) ? body.substr(main_pos) : std::string();
        // Only lower if no helper function takes samplerBuffer as a formal parameter
        if (fn_part.find("samplerBuffer") == std::string::npos) {
            std::regex re_tb(R"(\blayout\s*\(([^)]*)\)\s*uniform\s+(?:(?:highp|mediump|lowp)\s+)?(samplerBuffer|usamplerBuffer|isamplerBuffer)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;)");
            std::smatch m;
            struct TbMatch { size_t pos, len; uint32_t set, binding, kind; std::string name; };
            std::vector<TbMatch> matches;
            std::string::const_iterator s_it = hdr_part.cbegin();
            while (std::regex_search(s_it, hdr_part.cend(), m, re_tb)) {
                std::string lq = m[1].str();
                std::smatch ms, mb;
                if (std::regex_search(lq, ms, std::regex(R"(\bset\s*=\s*(\d+)\b)")) &&
                    std::regex_search(lq, mb, std::regex(R"(\bbinding\s*=\s*(\d+)\b)"))) {
                    uint32_t s = (uint32_t)std::strtoul(ms[1].str().c_str(), nullptr, 10);
                    uint32_t b = (uint32_t)std::strtoul(mb[1].str().c_str(), nullptr, 10);
                    if (s < 8u && matches.size() < SM_BINDLESS_MAX_UBOS) {
                        std::string ty = m[2].str();
                        uint32_t kd = (ty[0] == 'u') ? 1u : ((ty[0] == 'i') ? 2u : 0u);
                        size_t off = (size_t)(m[0].first - hdr_part.cbegin());
                        matches.push_back({off, (size_t)m[0].length(), s, b, kd, m[3].str()});
                    }
                }
                s_it = m.suffix().first;
            }
            if (!matches.empty()) {
                // Erase declarations back-to-front in hdr_part
                for (auto it = matches.rbegin(); it != matches.rend(); ++it) {
                    hdr_part.erase(it->pos, it->len);
                }
                body = hdr_part + fn_part;
                for (const auto& tm : matches) {
                    const char* arr_name = (tm.kind == 1u) ? "sm_bl_utbuf" : ((tm.kind == 2u) ? "sm_bl_itbuf" : "sm_bl_ftbuf");
                    uint32_t k = vs_bl_tbuf_cnt++;
                    std::string expr = std::string(arr_name) + "[nonuniformEXT(sm_bl_mat[sm_bl_mat_base + " +
                                       std::to_string(56u + k) + "u] >> 16u)]";
                    body = replace_ident(body, tm.name, expr);
                    SmBindlessSlot sl;
                    sl.kind = (tm.kind == 1u) ? SM_BL_TBUF_U : ((tm.kind == 2u) ? SM_BL_TBUF_I : SM_BL_TBUF_F);
                    sl.set = tm.set; sl.binding = tm.binding; sl.slot_idx = k;
                    vs_bl_slots.push_back(sl);
                    vs_bl_mru_mask |= (1u << tm.set);
                    use_vs_tbuf_k[tm.kind] = true;
                    use_vs_bda = true;
                    use_vs_bl_heap = true;
                }
            }
        }
    }

    bool batched_dyn_ubo = false;
    if (dyn_ubo_blk.batchable) {
        bool already_bda = false;
        for (const auto& sl : vs_bl_slots)
            if (sl.set == dyn_ubo_blk.set && sl.binding == dyn_ubo_blk.binding) already_bda = true;
        if (!already_bda) {
            batched_dyn_ubo = rewrite_block_to_ssbo_unpack(
                body, dyn_ubo_blk, false, "SmVsBatchDynUboStruct", "sm_dyn_raw",
                "sm_cur_vs.vs_dyn_ubo_off >> 2u", dyn_ubo_init_code);
        }
    }

    uint32_t eff_used_sets = used_sets;
    if (use_vs_bda) {
        uint32_t rem_sets = 0u;
        std::regex re_rem_set(R"(\blayout\s*\([^)]*\bset\s*=\s*(\d+)\b)");
        auto beg = std::sregex_iterator(body.begin(), body.end(), re_rem_set);
        auto end = std::sregex_iterator();
        for (auto it = beg; it != end; ++it) {
            uint32_t s = (uint32_t)std::strtoul((*it)[1].str().c_str(), nullptr, 10);
            if (s < 32u) rem_sets |= (1u << s);
        }
        eff_used_sets = rem_sets;
    }

    if (out_meta) {
        bool vs_reads_img = false;
        bool vs_side_fx   = false;
        {
            std::unordered_set<uint32_t> non_writable_ids, buf_block_ids;
            std::unordered_map<uint32_t, uint32_t> ptr_pointee;
            for (size_t i = 5; i < in_spv.size(); ) {
                uint32_t wc = in_spv[i] >> 16;
                uint32_t op = in_spv[i] & 0xFFFFu;
                if (wc == 0 || i + wc > in_spv.size()) break;
                if (op == 71u && wc >= 3u) { // OpDecorate
                    uint32_t tid = in_spv[i + 1], dec = in_spv[i + 2];
                    if (dec == 24u) non_writable_ids.insert(tid); // NonWritable
                    else if (dec == 3u) buf_block_ids.insert(tid); // BufferBlock
                } else if (op == 32u && wc >= 4u) { // OpTypePointer
                    ptr_pointee[in_spv[i + 1]] = in_spv[i + 3];
                } else if (op == 25u && wc >= 8u) { // OpTypeImage
                    uint32_t dim = in_spv[i + 3];
                    uint32_t sampled = in_spv[i + 7];
                    if (dim != 5u) vs_reads_img = true;
                    if (sampled == 2u) vs_side_fx = true;
                } else if (op == 99u || (op >= 228u && op <= 242u) || op == 318u || op == 319u) {
                    vs_side_fx = true; // OpImageWrite or mutating OpAtomic*
                }
                i += wc;
            }
            if (!vs_side_fx) {
                for (size_t i = 5; i < in_spv.size(); ) {
                    uint32_t wc = in_spv[i] >> 16;
                    uint32_t op = in_spv[i] & 0xFFFFu;
                    if (wc == 0 || i + wc > in_spv.size()) break;
                    if (op == 59u && wc >= 4u) { // OpVariable
                        uint32_t pty = in_spv[i + 1], vid = in_spv[i + 2], sc = in_spv[i + 3];
                        auto pit = ptr_pointee.find(pty);
                        uint32_t base_ty = (pit != ptr_pointee.end()) ? pit->second : 0u;
                        bool is_ssbo = (sc == 12u) || (sc == 2u && buf_block_ids.count(base_ty) > 0u);
                        if (is_ssbo && !non_writable_ids.count(vid) && !non_writable_ids.count(base_ty)) {
                            vs_side_fx = true;
                            break;
                        }
                    }
                    i += wc;
                }
            }
        }
        out_meta->writes_point_size   = writes_ps;
        out_meta->writes_prim_vrs     = writes_prim_vrs;
        out_meta->writes_clip_dist    = writes_clip;
        out_meta->writes_cull_dist    = writes_cull;
        out_meta->clip_count          = clip_cnt;
        out_meta->cull_count          = cull_cnt;
        out_meta->stride_vec4         = stride_v4;
        out_meta->uses_push_constants = (glsl.find("push_constant") != std::string::npos);
        out_meta->batched_push_ok     = batched_push;
        out_meta->batched_dyn_ubo_ok  = batched_dyn_ubo;
        out_meta->dyn_ubo_set         = dyn_ubo_blk.set;
        out_meta->dyn_ubo_binding     = dyn_ubo_blk.binding;
        out_meta->dyn_ubo_slot        = dyn_ubo_blk.dyn_slot;
        out_meta->used_set_mask        = eff_used_sets;
        out_meta->vs_bindless_ok       = use_vs_bda;
        out_meta->vs_uses_bindless_heap= use_vs_bl_heap;
        out_meta->vs_reads_img         = vs_reads_img;
        out_meta->vs_has_side_effects  = vs_side_fx;
        out_meta->vs_bindless_set_mask = vs_bl_mru_mask;
        out_meta->vs_bindless_slots    = std::move(vs_bl_slots);
    }

    std::ostringstream ss;
    ss << "#version 460\n";
    if (use_vs_bda) {
        ss << "#extension GL_ARB_gpu_shader_int64 : require\n";
        ss << "#extension GL_EXT_buffer_reference : require\n";
    }
    if (use_vs_bl_heap) {
        ss << "#extension GL_EXT_nonuniform_qualifier : require\n";
    }
    if (!user_exts.empty()) ss << user_exts;
    emit_io_type_exts(ss, user_exts, inputs, outputs);
    ss << "layout(local_size_x = 128) in;\n"
       << "layout(constant_id = " << SM_VS_QUAD_FUSE_SPEC_ID << ") const uint SM_VS_QUAD_FUSE = 0u;\n\n";
    if (use_vs_bda) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SmBdaU32 { uint w[]; };\n";
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 17) readonly buffer SmVsBlMatBuf { uint sm_bl_mat[]; };\n";
        ss << "uint sm_bl_mat_base = 0u;\n";
    }
    if (use_vs_bl_heap) {
        uint32_t bl_set = sm_set_idx + 1u;
        if (use_vs_tbuf_k[0]) ss << "layout(set = " << bl_set << ", binding = 7) uniform samplerBuffer sm_bl_ftbuf[];\n";
        if (use_vs_tbuf_k[1]) ss << "layout(set = " << bl_set << ", binding = 8) uniform usamplerBuffer sm_bl_utbuf[];\n";
        if (use_vs_tbuf_k[2]) ss << "layout(set = " << bl_set << ", binding = 9) uniform isamplerBuffer sm_bl_itbuf[];\n";
    }
    ss << "struct SmVsParamsData {\n"
       << "    uint vertex_count;\n"
       << "    uint first_vertex;\n"
       << "    uint instance_idx;\n"
       << "    uint indexed;\n"
       << "    uint first_index;\n"
       << "    int  vertex_offset;\n"
       << "    uint vert_stride_vec4;\n"
       << "    uint idx_buf_offset;\n"
       << "    uvec4 vtx_offsets;\n"
       << "    uvec4 vtx_strides;\n"
       << "    uint verts_per_instance;\n"
       << "    uint vtx_inst_rate_mask;\n"
       << "    uint prim_restart_en;\n"
       << "    uint clip_vert_base;\n"
       << "    uvec4 vtx_offsets_hi;\n"
       << "    uvec4 vtx_strides_hi;\n"
       << "    uint view_index;\n"
       << "    uint draw_id;\n"
       << "    uvec2 vs_pad;\n"
       << "    uint vs_dyn_ubo_off;\n"
       << "    uint _p0; uint q_meta; uint q_wh;\n"
       << "    vec4 q_vp;\n"
       << "    ivec4 q_sc;\n"
       << "    vec4 q_z;\n"
       << "    uvec4 _pad_tail[4];\n"
       << "};\n";
    ss << "struct SmVsTriSetup { vec4 v0; vec4 v1; vec4 v2; vec4 area; uvec4 idx; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 0) buffer SmClipVertBuf { vec4 sm_clip_verts[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 1) readonly buffer SmIdxBuf { uint sm_idx_raw[]; };\n";
    for (uint32_t b = 0; b < SM_MAX_VTX_BINDINGS; ++b) {
        ss << "layout(std430, set = " << sm_set_idx << ", binding = " << (2u + b) << ") readonly buffer SmVB" << b << " { uint sm_vb" << b << "[]; };\n";
    }
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 10) readonly buffer SmVsParams { SmVsParamsData sm_vs; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 11) readonly buffer SmVsParamsAll { SmVsParamsData sm_vs_all[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 12) readonly buffer SmMegaMetaBuf { uint sm_mega_meta[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 13) buffer SmDispCmdBuf { uint sm_disp_cmds[]; };\n";
    if (batched_push)
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 14) readonly buffer SmBatchPushBuf { uint sm_bp_raw[]; };\n";
    if (batched_dyn_ubo)
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 15) readonly buffer SmBatchDynUboBuf { uint sm_dyn_raw[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 16) writeonly buffer SmVsTriSetupBuf { SmVsTriSetup sm_vs_tris[]; };\n";
    ss << "shared uint s_vs_chunk;\n"
       << "shared uint s_vs_lo;\n"
       << "shared uint s_vs_same;\n\n";

    ss << "uint sm_cur_vs_slot = 0u;\n"
       << "#define sm_cur_vs sm_vs_all[sm_cur_vs_slot]\n";
    ss << "vec4 sm_gl_Position;\n";
    ss << "float sm_gl_PointSize = 1.0;\n";
    ss << "float sm_gl_ClipDistance[8];\n";
    ss << "float sm_gl_CullDistance[8];\n";
    ss << "int sm_gl_Layer = 0;\n";
    ss << "int sm_gl_ViewportIndex = 0;\n";
    ss << "int sm_gl_PrimitiveShadingRate = 0;\n";
    ss << "int sm_vidx;\n";
    ss << "int sm_iidx;\n";
    ss << "int sm_base_vertex;\n";
    ss << "int sm_base_instance;\n\n";
    ss << body << "\n\n";

    ss << "void sm_run_one_vert(uint gid, uint sm_cur_mat_slot) {\n";
    if (batched_push)    ss << push_init_code;
    if (batched_dyn_ubo) ss << dyn_ubo_init_code;
    if (use_vs_bda) {
        ss << "    sm_bl_mat_base = sm_cur_mat_slot * 64u;\n";
        ss << vs_bda_ubo_init_code;
    }
    ss << "    uint vpi = max(sm_cur_vs.verts_per_instance, 1u);\n";
    ss << "    uint inst_local = gid / vpi;\n";
    ss << "    uint vert_local = gid - inst_local * vpi;\n";
    ss << "    sm_base_instance = int(sm_cur_vs.instance_idx);\n";
    ss << "    sm_base_vertex   = (sm_cur_vs.indexed != 0u) ? sm_cur_vs.vertex_offset : int(sm_cur_vs.first_vertex);\n";
    ss << "    sm_iidx = int(sm_cur_vs.instance_idx + inst_local);\n";
    ss << "    uint base_slot = (sm_cur_vs.clip_vert_base + gid) * sm_cur_vs.vert_stride_vec4;\n";
    ss << "    if (sm_cur_vs.indexed == 0u) {\n";
    ss << "        sm_vidx = int(sm_cur_vs.first_vertex + vert_local);\n";
    ss << "    } else if (sm_cur_vs.indexed == 4u) {\n";
    ss << "        sm_vidx = int(sm_cur_vs.first_index + vert_local) + sm_cur_vs.vertex_offset;\n";
    ss << "    } else if (sm_cur_vs.indexed == 1u) {\n";
    ss << "        uint ii = (sm_cur_vs.idx_buf_offset >> 1u) + sm_cur_vs.first_index + vert_local;\n";
    ss << "        uint w = sm_idx_raw[ii >> 1u];\n";
    ss << "        uint idx16 = ((ii & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);\n";
    ss << "        if (sm_cur_vs.prim_restart_en != 0u && idx16 == 0xFFFFu) { sm_clip_verts[base_slot] = vec4(0.0, 0.0, 0.0, uintBitsToFloat(0x7FC0DEADu)); return; }\n";
    ss << "        sm_vidx = int(idx16) + sm_cur_vs.vertex_offset;\n";
    ss << "    } else if (sm_cur_vs.indexed == 3u) {\n";
    ss << "        uint ii = sm_cur_vs.idx_buf_offset + sm_cur_vs.first_index + vert_local;\n";
    ss << "        uint w = sm_idx_raw[ii >> 2u];\n";
    ss << "        uint idx8 = (w >> ((ii & 3u) << 3u)) & 0xFFu;\n";
    ss << "        if (sm_cur_vs.prim_restart_en != 0u && idx8 == 0xFFu) { sm_clip_verts[base_slot] = vec4(0.0, 0.0, 0.0, uintBitsToFloat(0x7FC0DEADu)); return; }\n";
    ss << "        sm_vidx = int(idx8) + sm_cur_vs.vertex_offset;\n";
    ss << "    } else {\n";
    ss << "        uint ii = (sm_cur_vs.idx_buf_offset >> 2u) + sm_cur_vs.first_index + vert_local;\n";
    ss << "        uint idx32 = sm_idx_raw[ii];\n";
    ss << "        if (sm_cur_vs.prim_restart_en != 0u && idx32 == 0xFFFFFFFFu) { sm_clip_verts[base_slot] = vec4(0.0, 0.0, 0.0, uintBitsToFloat(0x7FC0DEADu)); return; }\n";
    ss << "        sm_vidx = int(idx32) + sm_cur_vs.vertex_offset;\n";
    ss << "    }\n";

    if (writes_clip) {
        ss << "    for (int ci = 0; ci < 8; ++ci) sm_gl_ClipDistance[ci] = 0.0;\n";
    }
    if (writes_cull) {
        ss << "    for (int ci = 0; ci < 8; ++ci) sm_gl_CullDistance[ci] = 0.0;\n";
    }

    for (const auto& io : inputs) {
        if (io.array_size > 0) continue;
        uint32_t ncols = std::max(1u, io.columns);
        uint32_t loc_step = (io.basetype == SPVC_BASETYPE_FP64 && io.vecsize >= 3u) ? 2u : 1u;
        for (uint32_t col = 0; col < ncols; ++col) {
            uint32_t target_loc = io.location + col * loc_step;
            const VkVertexInputAttributeDescription* found = nullptr;
            for (const auto& a : vtx_in.attrs) {
                if (a.location == target_loc) { found = &a; break; }
            }
            if (found) {
                ReflectedIO col_io = io;
                col_io.location = target_loc;
                col_io.columns = 1;
                if (ncols > 1u) {
                    col_io.name = io.name + "[" + std::to_string(col) + "]";
                    col_io.glsl_type = glsl_type_str(io.basetype, io.vecsize);
                }
                uint32_t div = (found->binding < SM_MAX_VTX_BINDINGS) ? vtx_in.divisors[found->binding] : 1u;
                ss << emit_attr_unpack(col_io, found, div);
            }
        }
    }

    ss << "    sm_user_vs_main();\n";
    ss << "    sm_clip_verts[base_slot] = sm_gl_Position;\n";
    {
        const char* comps = "xyzw";
        std::unordered_map<uint32_t, std::vector<const ReflectedIO*>> loc_map;
        for (const auto& io : outputs) {
            if (io.array_size == 0 && io.columns <= 1u) {
                if (io.location < SM_MAX_VARYINGS) loc_map[io.location].push_back(&io);
            } else {
                uint32_t n = (io.array_size > 0) ? io.array_size : io.columns;
                for (uint32_t a = 0; a < n; ++a) {
                    uint32_t loc = io.location + a;
                    if (loc >= SM_MAX_VARYINGS) continue;
                    std::string expr = io.name + "[" + std::to_string(a) + "]";
                    ss << "    sm_clip_verts[base_slot + " << (1u + loc) << "u] = "
                       << pack_varying_to_vec4(expr, io.basetype, io.vecsize) << ";\n";
                }
            }
        }
        for (const auto& kv : loc_map) {
            uint32_t loc = kv.first;
            if (kv.second.size() == 1 && kv.second[0]->component == 0) {
                const ReflectedIO* p = kv.second[0];
                ss << "    sm_clip_verts[base_slot + " << (1u + loc) << "u] = "
                   << pack_varying_to_vec4(p->name, p->basetype, p->vecsize) << ";\n";
            } else {
                ss << "    {\n        vec4 _v = vec4(0.0);\n";
                for (const ReflectedIO* p : kv.second) {
                    std::string expr = p->name;
                    if (p->basetype == SPVC_BASETYPE_INT32) expr = "intBitsToFloat(" + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_UINT32) expr = "uintBitsToFloat(" + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_FP16) expr = (p->vecsize == 1 ? std::string("float(") : ("vec" + std::to_string(p->vecsize) + "(")) + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_INT16) expr = "intBitsToFloat(" + (p->vecsize == 1 ? std::string("int(") : ("ivec" + std::to_string(p->vecsize) + "(")) + expr + "))";
                    else if (p->basetype == SPVC_BASETYPE_UINT16) expr = "uintBitsToFloat(" + (p->vecsize == 1 ? std::string("uint(") : ("uvec" + std::to_string(p->vecsize) + "(")) + expr + "))";
                    std::string s = ".";
                    for (uint32_t c = 0; c < p->vecsize && (p->component + c) < 4; ++c) s += comps[p->component + c];
                    ss << "        _v" << s << " = " << expr << ";\n";
                }
                ss << "        sm_clip_verts[base_slot + " << (1u + loc) << "u] = _v;\n    }\n";
            }
        }
    }
    if (writes_clip || writes_cull) {
        sm_emit_pack_clip_cull(ss, "    ", "sm_clip_verts[base_slot + 13u]", "sm_clip_verts[base_slot + 14u]",
                               "sm_gl_ClipDistance", "sm_gl_CullDistance", clip_cnt, cull_cnt);
    }
    if (writes_ps) {
        ss << "    sm_clip_verts[base_slot + 15u].w = clamp(sm_gl_PointSize, 1.0, 2048.0);\n";
    }
    if (writes_prim_vrs) {
        ss << "    sm_clip_verts[base_slot + 15u].y = uintBitsToFloat(uint(sm_gl_PrimitiveShadingRate));\n";
    }
    ss << "}\n\n";

    ss << "float sm_vs_rcp_rn(float x) {\n"
       << "    precise float r = 1.0 / x;\n"
       << "    precise float e0 = fma(-x, r, 1.0); r = fma(r, e0, r);\n"
       << "    precise float e1 = fma(-x, r, 1.0); r = fma(r, e1, r);\n"
       << "    return r;\n"
       << "}\n"
       << "float sm_vs_div_rn(float a, float b) {\n"
       << "    precise float r = sm_vs_rcp_rn(b);\n"
       << "    precise float q = a * r;\n"
       << "    return fma(r, fma(-b, q, a), q);\n"
       << "}\n"
       << "vec4 sm_vs_make_edge(vec2 a, vec2 b) {\n"
       << "    if (a.y < b.y || (a.y == b.y && a.x < b.x)) { vec2 d = b - a; return vec4(a.x, a.y, d.x, d.y); }\n"
       << "    vec2 d = a - b; return vec4(b.x, b.y, -d.x, -d.y);\n"
       << "}\n"
       << "bool sm_vs_is_tl(vec2 d) { return (d.y < 0.0) || (d.y == 0.0 && d.x > 0.0); }\n"
       << "void sm_vs_emit_fused_quad() {\n"
       << "    uint qm = sm_vs.q_meta;\n"
       << "    uint ntri_in = min(qm & 15u, 2u);\n"
       << "    uint qtopo   = (qm >> 4u) & 7u;\n"
       << "    bool q_cull_b = (qm & 256u) != 0u;\n"
       << "    bool q_cull_f = (qm & 512u) != 0u;\n"
       << "    bool q_fcw    = (qm & 1024u) != 0u;\n"
       << "    bool q_dclamp = (qm & 2048u) != 0u;\n"
       << "    bool q_lpv    = (qm & 4096u) != 0u;\n"
       << "    bool q_pre    = (qm & 8192u) != 0u;\n"
       << "    bool q_no_fc2 = (qm & 16384u) != 0u;\n"
       << "    uint W = sm_vs.q_wh & 0xFFFFu;\n"
       << "    uint H = sm_vs.q_wh >> 16u;\n"
       << "    uint st = sm_vs.vert_stride_vec4;\n"
       << "    int scx0 = max(sm_vs.q_sc.x, 0), scy0 = max(sm_vs.q_sc.y, 0);\n"
       << "    int scx1 = min(sm_vs.q_sc.z, int(W)), scy1 = min(sm_vs.q_sc.w, int(H));\n"
       << "    uint out_n = 0u;\n"
       << "    uint clip_v_next = 6u;\n"
       << "    SmVsTriSetup t_loc[2];\n"
       << "    SmVsTriSetup p_loc[2];\n"
       << "    if (scx0 < scx1 && scy0 < scy1) {\n"
       << "        for (uint tk = 0u; tk < ntri_in; ++tk) {\n"
       << "            uint bi0, bi1, bi2;\n"
       << "            if (qtopo == 0u) {\n"
       << "                if (!q_lpv) { bi0 = tk * 3u;      bi1 = tk * 3u + 1u; bi2 = tk * 3u + 2u; }\n"
       << "                else        { bi0 = tk * 3u + 2u; bi1 = tk * 3u;      bi2 = tk * 3u + 1u; }\n"
       << "            } else if (qtopo == 1u) {\n"
       << "                uint par = tk & 1u;\n"
       << "                if (q_pre && tk == 1u && floatBitsToUint(sm_clip_verts[0u].w) == 0x7FC0DEADu) par = 0u;\n"
       << "                if (par == 0u) {\n"
       << "                    if (!q_lpv) { bi0 = tk;      bi1 = tk + 1u; bi2 = tk + 2u; }\n"
       << "                    else        { bi0 = tk + 2u; bi1 = tk;      bi2 = tk + 1u; }\n"
       << "                } else {\n"
       << "                    if (!q_lpv) { bi0 = tk;      bi1 = tk + 2u; bi2 = tk + 1u; }\n"
       << "                    else        { bi0 = tk + 2u; bi1 = tk + 1u; bi2 = tk;      }\n"
       << "                }\n"
       << "            } else {\n"
       << "                if (!q_lpv) { bi0 = tk + 1u; bi1 = tk + 2u; bi2 = 0u; }\n"
       << "                else        { bi0 = tk + 2u; bi1 = 0u;      bi2 = tk + 1u; }\n"
       << "            }\n"
       << "            vec4 bc0 = sm_clip_verts[bi0 * st];\n"
       << "            vec4 bc1 = sm_clip_verts[bi1 * st];\n"
       << "            vec4 bc2 = sm_clip_verts[bi2 * st];\n"
       << "            if (q_pre && (floatBitsToUint(bc0.w) == 0x7FC0DEADu || floatBitsToUint(bc1.w) == 0x7FC0DEADu || floatBitsToUint(bc2.w) == 0x7FC0DEADu)) continue;\n"
       << "            if (any(isnan(bc0)) || any(isnan(bc1)) || any(isnan(bc2)) || any(isinf(bc0)) || any(isinf(bc1)) || any(isinf(bc2))) continue;\n"
       << "            if (bc0.w <= 1e-5 && bc1.w <= 1e-5 && bc2.w <= 1e-5) continue;\n"
       << "            if ((bc0.x + bc0.w < 0.0 && bc1.x + bc1.w < 0.0 && bc2.x + bc2.w < 0.0) ||\n"
       << "                (bc0.w - bc0.x < 0.0 && bc1.w - bc1.x < 0.0 && bc2.w - bc2.x < 0.0) ||\n"
       << "                (bc0.y + bc0.w < 0.0 && bc1.y + bc1.w < 0.0 && bc2.y + bc2.w < 0.0) ||\n"
       << "                (bc0.w - bc0.y < 0.0 && bc1.w - bc1.y < 0.0 && bc2.w - bc2.y < 0.0)) continue;\n"
       << "            if (!q_dclamp && ((bc0.z < 0.0 && bc1.z < 0.0 && bc2.z < 0.0) || (bc0.z > bc0.w && bc1.z > bc1.w && bc2.z > bc2.w))) continue;\n"
       << "            uint poly_vi[12];\n"
       << "            vec4 poly_c[12];\n"
       << "            poly_vi[0] = bi0; poly_vi[1] = bi1; poly_vi[2] = bi2;\n"
       << "            poly_c[0]  = bc0; poly_c[1]  = bc1; poly_c[2]  = bc2;\n"
       << "            uint poly_n = 3u;\n"
       << "            bool in0 = (bc0.w > 1e-4) && (abs(bc0.x) <= 4.0 * bc0.w) && (abs(bc0.y) <= 4.0 * bc0.w) && (q_dclamp || (bc0.z >= 0.0 && bc0.z <= bc0.w));\n"
       << "            bool in1 = (bc1.w > 1e-4) && (abs(bc1.x) <= 4.0 * bc1.w) && (abs(bc1.y) <= 4.0 * bc1.w) && (q_dclamp || (bc1.z >= 0.0 && bc1.z <= bc1.w));\n"
       << "            bool in2 = (bc2.w > 1e-4) && (abs(bc2.x) <= 4.0 * bc2.w) && (abs(bc2.y) <= 4.0 * bc2.w) && (q_dclamp || (bc2.z >= 0.0 && bc2.z <= bc2.w));\n"
       << "            if (!(in0 && in1 && in2)) {\n"
       << "                for (uint pl = 0u; pl < 7u && poly_n >= 3u; ++pl) {\n"
       << "                    if (q_dclamp && (pl == 1u || pl == 2u)) continue;\n"
       << "                    bool all_in = true, any_in = false;\n"
       << "                    float dists[12];\n"
       << "                    for (uint e = 0u; e < poly_n; ++e) {\n"
       << "                        vec4 p = poly_c[e];\n"
       << "                        float d;\n"
       << "                        if (pl == 0u)      d = p.w - 1e-4;\n"
       << "                        else if (pl == 1u) d = p.z;\n"
       << "                        else if (pl == 2u) d = p.w - p.z;\n"
       << "                        else if (pl == 3u) d = p.x + 4.0 * p.w;\n"
       << "                        else if (pl == 4u) d = 4.0 * p.w - p.x;\n"
       << "                        else if (pl == 5u) d = p.y + 4.0 * p.w;\n"
       << "                        else               d = 4.0 * p.w - p.y;\n"
       << "                        dists[e] = d;\n"
       << "                        if (d < 0.0) all_in = false; else any_in = true;\n"
       << "                    }\n"
       << "                    if (all_in) continue;\n"
       << "                    if (!any_in) { poly_n = 0u; break; }\n"
       << "                    uint out_vi[12];\n"
       << "                    vec4 out_c[12];\n"
       << "                    uint n_out = 0u;\n"
       << "                    for (uint e = 0u; e < poly_n; ++e) {\n"
       << "                        uint ne = (e + 1u == poly_n) ? 0u : (e + 1u);\n"
       << "                        float da = dists[e], db = dists[ne];\n"
       << "                        bool a_in = (da >= 0.0), b_in = (db >= 0.0);\n"
       << "                        if (a_in && n_out < 12u) { out_vi[n_out] = poly_vi[e]; out_c[n_out] = poly_c[e]; n_out++; }\n"
       << "                        if (a_in != b_in && n_out < 12u && clip_v_next < 64u) {\n"
       << "                            precise float denom = da - db;\n"
       << "                            precise float t = (abs(denom) > 1e-12) ? clamp(sm_vs_div_rn(da, denom), 0.0, 1.0) : 0.5;\n"
       << "                            uint nv = clip_v_next++;\n"
       << "                            uint ia = poly_vi[e], ib = poly_vi[ne];\n"
       << "                            for (uint vk = 1u; vk < st; ++vk)\n"
       << "                                sm_clip_verts[nv * st + vk] = mix(sm_clip_verts[ia * st + vk], sm_clip_verts[ib * st + vk], t);\n"
       << "                            vec4 np = mix(poly_c[e], poly_c[ne], t);\n"
       << "                            if (pl == 0u)      np.w = max(np.w, 1e-4);\n"
       << "                            else if (pl == 1u) np.z = max(np.z, 0.0);\n"
       << "                            else if (pl == 2u) { np.w = max(np.w, 1e-4); np.z = min(np.z, np.w); }\n"
       << "                            sm_clip_verts[nv * st] = np;\n"
       << "                            out_vi[n_out] = nv; out_c[n_out] = np; n_out++;\n"
       << "                        }\n"
       << "                    }\n"
       << "                    for (uint k = 0u; k < n_out; ++k) { poly_vi[k] = out_vi[k]; poly_c[k] = out_c[k]; }\n"
       << "                    poly_n = n_out;\n"
       << "                }\n"
       << "            }\n"
       << "            for (uint ft = 1u; ft + 1u < poly_n && out_n < 16u; ++ft) {\n"
       << "                uint i0 = poly_vi[0], i1 = poly_vi[ft], i2 = poly_vi[ft + 1u];\n"
       << "                vec4 c0 = poly_c[0],  c1 = poly_c[ft],  c2 = poly_c[ft + 1u];\n"
       << "                if (!(c0.w > 1e-6 && c1.w > 1e-6 && c2.w > 1e-6)) continue;\n"
       << "                if ((c0.x < -c0.w && c1.x < -c1.w && c2.x < -c2.w) || (c0.x > c0.w && c1.x > c1.w && c2.x > c2.w) ||\n"
       << "                    (c0.y < -c0.w && c1.y < -c1.w && c2.y < -c2.w) || (c0.y > c0.w && c1.y > c1.w && c2.y > c2.w) ||\n"
       << "                    (!q_dclamp && c0.z > c0.w && c1.z > c1.w && c2.z > c2.w)) continue;\n"
       << "                precise float iw0 = sm_vs_rcp_rn(c0.w), iw1 = sm_vs_rcp_rn(c1.w), iw2 = sm_vs_rcp_rn(c2.w);\n"
       << "                float q_snap = ((qm & 32768u) != 0u) ? 128.0 : 256.0;\n"
       << "                float q_isnap = ((qm & 32768u) != 0u) ? 0.0078125 : 0.00390625;\n"
       << "                precise vec2 s0 = roundEven(vec2(fma(fma(c0.x * iw0, 0.5, 0.5), sm_vs.q_vp.z, sm_vs.q_vp.x), fma(fma(c0.y * iw0, 0.5, 0.5), sm_vs.q_vp.w, sm_vs.q_vp.y)) * q_snap) * q_isnap;\n"
       << "                precise vec2 s1 = roundEven(vec2(fma(fma(c1.x * iw1, 0.5, 0.5), sm_vs.q_vp.z, sm_vs.q_vp.x), fma(fma(c1.y * iw1, 0.5, 0.5), sm_vs.q_vp.w, sm_vs.q_vp.y)) * q_snap) * q_isnap;\n"
       << "                precise vec2 s2 = roundEven(vec2(fma(fma(c2.x * iw2, 0.5, 0.5), sm_vs.q_vp.z, sm_vs.q_vp.x), fma(fma(c2.y * iw2, 0.5, 0.5), sm_vs.q_vp.w, sm_vs.q_vp.y)) * q_snap) * q_isnap;\n"
       << "                precise float _adx1 = s1.x - s0.x, _ady2 = s2.y - s0.y, _ady1 = s1.y - s0.y, _adx2 = s2.x - s0.x;\n"
       << "                precise float _acd = _ady1 * _adx2;\n"
       << "                precise float area = fma(_adx1, _ady2, -_acd) + fma(-_ady1, _adx2, _acd);\n"
       << "                if (!(abs(area) >= 1e-6)) continue;\n"
       << "                bool is_f = q_fcw ? (area > 0.0) : (area < 0.0);\n"
       << "                if ((q_cull_b && !is_f) || (q_cull_f && is_f)) continue;\n"
       << "                precise float nz0 = c0.z * iw0, nz1 = c1.z * iw1, nz2 = c2.z * iw2;\n"
       << "                if (area < 0.0) {\n"
       << "                    vec2 tp = s1; s1 = s2; s2 = tp;\n"
       << "                    float tz = nz1; nz1 = nz2; nz2 = tz;\n"
       << "                    float tw = iw1; iw1 = iw2; iw2 = tw;\n"
       << "                    uint ti = i1; i1 = i2; i2 = ti;\n"
       << "                    area = -area;\n"
       << "                }\n"
       << "                int mnx = max(scx0, int(floor(clamp(min(s0.x, min(s1.x, s2.x)), -1e6, 1e6))));\n"
       << "                int mny = max(scy0, int(floor(clamp(min(s0.y, min(s1.y, s2.y)), -1e6, 1e6))));\n"
       << "                int mxx = min(scx1 - 1, int(ceil(clamp(max(s0.x, max(s1.x, s2.x)), -1e6, 1e6))));\n"
       << "                int mxy = min(scy1 - 1, int(ceil(clamp(max(s0.y, max(s1.y, s2.y)), -1e6, 1e6))));\n"
       << "                if (mnx > mxx || mny > mxy) continue;\n"
       << "                precise float q_zs = sm_vs.q_z.y - sm_vs.q_z.x;\n"
       << "                precise float z0 = fma(nz0, q_zs, sm_vs.q_z.x);\n"
       << "                precise float z1 = fma(nz1, q_zs, sm_vs.q_z.x);\n"
       << "                precise float z2 = fma(nz2, q_zs, sm_vs.q_z.x);\n"
       << "                precise float inv_a = sm_vs_rcp_rn(area);\n"
       << "                SmVsTriSetup ts;\n"
       << "                ts.v0 = vec4(s0, z0, iw0); ts.v1 = vec4(s1, z1, iw1); ts.v2 = vec4(s2, z2, iw2);\n"
       << "                ts.area = vec4(inv_a, float(mnx), float(mny), float(mxx));\n"
       << "                ts.idx  = uvec4((i0 & 0x7FFFFFu) | ((tk & 0x1FFu) << 23u),\n"
       << "                                (i1 & 0x7FFFFFu),\n"
       << "                                (i2 & 0x7FFFFFu),\n"
       << "                                (uint(mxy) & 0xFFFFu) | ((tk & 0x7Fu) << 24u) | (is_f ? 0x80000000u : 0u));\n"
       << "                SmVsTriSetup pe;\n"
       << "                pe.v0 = sm_vs_make_edge(s1, s2); pe.v1 = sm_vs_make_edge(s2, s0); pe.v2 = sm_vs_make_edge(s0, s1);\n"
       << "                pe.area = ts.area;\n"
       << "                uint tlm = (sm_vs_is_tl(s2 - s1) ? 1u : 0u) | (sm_vs_is_tl(s0 - s2) ? 2u : 0u) | (sm_vs_is_tl(s1 - s0) ? 4u : 0u);\n"
       << "                pe.idx = uvec4(tlm, uint(mxy), ts.idx.w, 0u);\n"
       << "                sm_vs_tris[out_n] = ts;\n"
       << "                sm_vs_tris[17u + out_n] = pe;\n"
       << "                if (out_n < 2u) { t_loc[out_n] = ts; p_loc[out_n] = pe; }\n"
       << "                out_n++;\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "    uint full_cov = 0u;\n"
       << "    bool sc_full = (W > 0u && H > 0u && sm_vs.q_sc.x <= 0 && sm_vs.q_sc.y <= 0 && sm_vs.q_sc.z >= int(W) && sm_vs.q_sc.w >= int(H));\n"
       << "    float cx0 = 0.5, cy0 = 0.5, cx1 = float(W) - 0.5, cy1 = float(H) - 0.5;\n"
       << "    if (out_n == 1u && sc_full) {\n"
       << "        SmVsTriSetup pe = p_loc[0];\n"
       << "        if (pe.area.y <= 0.0 && pe.area.z <= 0.0 && pe.area.w >= float(W - 1u) && pe.idx.y >= (H - 1u)) {\n"
       << "            vec4 e0 = pe.v0, e1 = pe.v1, e2 = pe.v2;\n"
       << "            float c00 = min(min(e0.z*(cy0-e0.y)-e0.w*(cx0-e0.x), e1.z*(cy0-e1.y)-e1.w*(cx0-e1.x)), e2.z*(cy0-e2.y)-e2.w*(cx0-e2.x));\n"
       << "            float c10 = min(min(e0.z*(cy0-e0.y)-e0.w*(cx1-e0.x), e1.z*(cy0-e1.y)-e1.w*(cx1-e1.x)), e2.z*(cy0-e2.y)-e2.w*(cx1-e2.x));\n"
       << "            float c01 = min(min(e0.z*(cy1-e0.y)-e0.w*(cx0-e0.x), e1.z*(cy1-e1.y)-e1.w*(cx0-e1.x)), e2.z*(cy1-e2.y)-e2.w*(cx0-e2.x));\n"
       << "            float c11 = min(min(e0.z*(cy1-e0.y)-e0.w*(cx1-e0.x), e1.z*(cy1-e1.y)-e1.w*(cx1-e1.x)), e2.z*(cy1-e2.y)-e2.w*(cx1-e2.x));\n"
       << "            if (min(min(c00, c10), min(c01, c11)) > 0.0) full_cov = 1u;\n"
       << "        }\n"
       << "    } else if (out_n == 2u && sc_full && !q_no_fc2) {\n"
       << "        SmVsTriSetup t0 = t_loc[0], t1 = t_loc[1], p0 = p_loc[0], p1 = p_loc[1];\n"
       << "        float w0 = t0.v0.w, weps = 1e-6 * max(1.0, abs(w0));\n"
       << "        bool w_eq = ((t0.idx.w ^ t1.idx.w) & 0x80000000u) == 0u &&\n"
       << "                    abs(t0.v1.w - w0) <= weps && abs(t0.v2.w - w0) <= weps &&\n"
       << "                    abs(t1.v0.w - w0) <= weps && abs(t1.v1.w - w0) <= weps && abs(t1.v2.w - w0) <= weps;\n"
       << "        if (w_eq) {\n"
       << "            vec3 a_pos[3] = vec3[3](t0.v0.xyz, t0.v1.xyz, t0.v2.xyz);\n"
       << "            vec3 b_pos[3] = vec3[3](t1.v0.xyz, t1.v1.xyz, t1.v2.xyz);\n"
       << "            uint a_vi[3]  = uint[3](t0.idx.x & 0x7FFFFFu, t0.idx.y & 0x7FFFFFu, t0.idx.z & 0x7FFFFFu);\n"
       << "            uint b_vi[3]  = uint[3](t1.idx.x & 0x7FFFFFu, t1.idx.y & 0x7FFFFFu, t1.idx.z & 0x7FFFFFu);\n"
       << "            uint sh_a = 0u, sh_b = 0u, sh_cnt = 0u;\n"
       << "            vec2 sd0 = vec2(0.0), sd1 = vec2(0.0);\n"
       << "            for (uint ia = 0u; ia < 3u; ++ia) {\n"
       << "                for (uint ib = 0u; ib < 3u; ++ib) {\n"
       << "                    if ((sh_b & (1u << ib)) != 0u) continue;\n"
       << "                    vec3 d = abs(a_pos[ia] - b_pos[ib]);\n"
       << "                    if (d.x < 1e-4 && d.y < 1e-4 && d.z < 1e-5) {\n"
       << "                        bool vmatch = true;\n"
       << "                        if (a_vi[ia] != b_vi[ib]) {\n"
       << "                            uint ba = a_vi[ia] * st, bb = b_vi[ib] * st;\n"
       << "                            for (uint k = 1u; k < st; ++k)\n"
       << "                                if (any(greaterThan(abs(sm_clip_verts[ba + k] - sm_clip_verts[bb + k]), vec4(1e-5)))) { vmatch = false; break; }\n"
       << "                        }\n"
       << "                        if (vmatch) {\n"
       << "                            sh_a |= (1u << ia); sh_b |= (1u << ib);\n"
       << "                            if (sh_cnt == 0u) sd0 = a_pos[ia].xy; else sd1 = a_pos[ia].xy;\n"
       << "                            sh_cnt++; break;\n"
       << "                        }\n"
       << "                    }\n"
       << "                }\n"
       << "            }\n"
       << "            if (sh_cnt == 2u) {\n"
       << "                uint ia_o = ((sh_a & 1u) == 0u) ? 0u : (((sh_a & 2u) == 0u) ? 1u : 2u);\n"
       << "                uint ib_o = ((sh_b & 1u) == 0u) ? 0u : (((sh_b & 2u) == 0u) ? 1u : 2u);\n"
       << "                vec2 q0 = sd0, q1 = a_pos[ia_o].xy, q2 = sd1, q3 = b_pos[ib_o].xy;\n"
       << "                vec2 d0 = q1 - q0, d1 = q2 - q1, d2 = q3 - q2, d3 = q0 - q3;\n"
       << "                float cr0 = d0.x*d1.y-d0.y*d1.x, cr1 = d1.x*d2.y-d1.y*d2.x, cr2 = d2.x*d3.y-d2.y*d3.x, cr3 = d3.x*d0.y-d3.y*d0.x;\n"
       << "                if ((cr0 > 1e-4 && cr1 > 1e-4 && cr2 > 1e-4 && cr3 > 1e-4) || (cr0 < -1e-4 && cr1 < -1e-4 && cr2 < -1e-4 && cr3 < -1e-4)) {\n"
       << "                    vec2 corners[4] = vec2[4](vec2(cx0, cy0), vec2(cx1, cy0), vec2(cx0, cy1), vec2(cx1, cy1));\n"
       << "                    bool all_cov = true;\n"
       << "                    for (uint ci = 0u; ci < 4u; ++ci) {\n"
       << "                        float x = corners[ci].x, y = corners[ci].y;\n"
       << "                        uint m0 = p0.idx.x, m1 = p1.idx.x;\n"
       << "                        float e00 = p0.v0.z*(y-p0.v0.y)-p0.v0.w*(x-p0.v0.x);\n"
       << "                        float e01 = p0.v1.z*(y-p0.v1.y)-p0.v1.w*(x-p0.v1.x);\n"
       << "                        float e02 = p0.v2.z*(y-p0.v2.y)-p0.v2.w*(x-p0.v2.x);\n"
       << "                        bool in0 = (((m0&1u)!=0u)?(e00>=0.0):(e00>0.0)) && (((m0&2u)!=0u)?(e01>=0.0):(e01>0.0)) && (((m0&4u)!=0u)?(e02>=0.0):(e02>0.0));\n"
       << "                        float e10 = p1.v0.z*(y-p1.v0.y)-p1.v0.w*(x-p1.v0.x);\n"
       << "                        float e11 = p1.v1.z*(y-p1.v1.y)-p1.v1.w*(x-p1.v1.x);\n"
       << "                        float e12 = p1.v2.z*(y-p1.v2.y)-p1.v2.w*(x-p1.v2.x);\n"
       << "                        bool in1 = (((m1&1u)!=0u)?(e10>=0.0):(e10>0.0)) && (((m1&2u)!=0u)?(e11>=0.0):(e11>0.0)) && (((m1&4u)!=0u)?(e12>=0.0):(e12>0.0));\n"
       << "                        if (!in0 && !in1) { all_cov = false; break; }\n"
       << "                    }\n"
       << "                    if (all_cov) {\n"
       << "                        float fx = q3.x, fy = q3.y;\n"
       << "                        float l0 = (p0.v0.z*(fy-p0.v0.y) - p0.v0.w*(fx-p0.v0.x)) * t0.area.x;\n"
       << "                        float l1 = (p0.v1.z*(fy-p0.v1.y) - p0.v1.w*(fx-p0.v1.x)) * t0.area.x;\n"
       << "                        float l2 = 1.0 - l0 - l1;\n"
       << "                        float pred_z = t0.v0.z + (t0.v1.z - t0.v0.z)*l1 + (t0.v2.z - t0.v0.z)*l2;\n"
       << "                        bool affine_ok = abs(pred_z - b_pos[ib_o].z) < 1e-5;\n"
       << "                        uint b0 = a_vi[0]*st, b1 = a_vi[1]*st, b2 = a_vi[2]*st, bo = b_vi[ib_o]*st;\n"
       << "                        for (uint k = 1u; affine_ok && k < st; ++k) {\n"
       << "                            vec4 v0k = sm_clip_verts[b0 + k];\n"
       << "                            vec4 pv = v0k + (sm_clip_verts[b1 + k] - v0k)*l1 + (sm_clip_verts[b2 + k] - v0k)*l2;\n"
       << "                            if (any(greaterThan(abs(pv - sm_clip_verts[bo + k]), vec4(1e-5)))) affine_ok = false;\n"
       << "                        }\n"
       << "                        if (affine_ok) full_cov = 1u;\n"
       << "                    }\n"
       << "                }\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "    sm_vs_tris[16u].idx = uvec4(out_n, full_cov, 0u, 0u);\n"
       << "}\n\n"
       << "void main() {\n";
    ss << "    if (sm_vs.vs_pad.x == 0u) {\n";
    ss << "        uint gid = gl_GlobalInvocationID.x;\n";
    ss << "        if (gid < sm_vs.vertex_count) {\n";
    ss << "            sm_cur_vs_slot = sm_vs._p0;\n";
    ss << "            sm_run_one_vert(gid, sm_vs.vs_pad.y);\n";
    ss << "        }\n";
    ss << "        if (SM_VS_QUAD_FUSE != 0u) {\n";
    ss << "            memoryBarrierBuffer();\n";
    ss << "            barrier();\n";
    ss << "            if (gl_LocalInvocationIndex == 0u) sm_vs_emit_fused_quad();\n";
    ss << "        }\n";
    ss << "        return;\n";
    ss << "    }\n";
    ss << "    // v1.3f Persistent Work-Stealing Mega-VS (0-copy direct SSBO slot + WG-uniform binary search!)\n";
    ss << "    uint run_cnt    = sm_vs.vs_pad.x & 0xFFFFu;\n";
    ss << "    uint vs_cur_idx = 4256u + (sm_vs.vs_pad.x >> 16u);\n";
    ss << "    uint meta_base  = sm_vs.vs_pad.y;\n";
    ss << "    uint run_v0     = sm_mega_meta[meta_base * 32u + 27u];\n";
    ss << "    uint run_v1     = sm_mega_meta[(meta_base + run_cnt - 1u) * 32u + 30u];\n";
    ss << "    uint run_tot_v  = (run_v1 > run_v0) ? min(run_v1 - run_v0, 7000000u) : 0u;\n";
    ss << "    if (run_tot_v == 0u) return;\n";
    ss << "    for (uint ws_it = 0u; ws_it < 131072u; ++ws_it) {\n";
    ss << "        if (gl_LocalInvocationIndex == 0u) {\n";
    ss << "            uint cb0 = atomicAdd(sm_disp_cmds[vs_cur_idx], 128u);\n";
    ss << "            s_vs_chunk = cb0;\n";
    ss << "            if (cb0 < run_tot_v) {\n";
    ss << "                uint gv0 = run_v0 + cb0;\n";
    ss << "                uint lo0 = 0u, hi0 = run_cnt - 1u;\n";
    ss << "                while (lo0 < hi0) {\n";
    ss << "                    uint mid = (lo0 + hi0) >> 1u;\n";
    ss << "                    if (sm_mega_meta[(meta_base + mid) * 32u + 30u] <= gv0) lo0 = mid + 1u;\n";
    ss << "                    else hi0 = mid;\n";
    ss << "                }\n";
    ss << "                s_vs_lo = lo0;\n";
    ss << "                s_vs_same = (run_cnt == 1u || sm_mega_meta[(meta_base + lo0) * 32u + 30u] >= gv0 + 128u) ? 1u : 0u;\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        barrier();\n";
    ss << "        uint cb = s_vs_chunk;\n";
    ss << "        if (cb >= run_tot_v) break;\n";
    ss << "        uint g_v = run_v0 + cb + gl_LocalInvocationIndex;\n";
    ss << "        if (g_v < run_v1) {\n";
    ss << "            uint lo = s_vs_lo;\n";
    ss << "            if (s_vs_same == 0u) {\n";
    ss << "                uint hi = run_cnt - 1u;\n";
    ss << "                while (lo < hi) {\n";
    ss << "                    uint mid = (lo + hi) >> 1u;\n";
    ss << "                    if (sm_mega_meta[(meta_base + mid) * 32u + 30u] <= g_v) lo = mid + 1u;\n";
    ss << "                    else hi = mid;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            uint mm = (meta_base + lo) * 32u;\n";
    ss << "            uint d_vb = sm_mega_meta[mm + 27u];\n";
    ss << "            uint d_tv = sm_mega_meta[mm + 23u];\n";
    ss << "            if (g_v >= d_vb && g_v < d_vb + d_tv) {\n";
    ss << "                sm_cur_vs_slot = sm_mega_meta[mm + 3u];\n";
    ss << "                sm_run_one_vert(g_v - d_vb, sm_mega_meta[mm + 31u]);\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        barrier();\n";
    ss << "    }\n";
    ss << "}\n";

    return compile_glsl_to_spv(ss.str(), "vs", out_comp_spv, err);
}

// =================================================================================================
// SmRast-VK v1.2: Full Compute-Emulated Geometry Shader Lowerer (VK_SHADER_STAGE_GEOMETRY_BIT)
// Supports: points/lines/triangles/lines_adjacency/triangles_adjacency inputs,
//           points/line_strip/triangle_strip outputs, EmitVertex/EndPrimitive, invocations,
//           gl_PrimitiveIDIn, gl_InvocationID, flat/integer outputs, Clip/CullDistance, PointSize!
// =================================================================================================
bool sm_lower_geometry_spirv(const std::vector<uint32_t>& in_spv,
                             const VkSpecializationInfo*,
                             uint32_t sm_set_idx,
                             std::vector<uint32_t>& out_comp_spv,
                             std::string& err,
                             SmGsLowerMeta* out_meta) {
    SmCancelDisableGuard _cancel_guard;
    // 1. Parse SPIR-V OpExecutionMode (opcode 16) for GS input/output topology, max_vertices, invocations
    SmGsLowerMeta meta{};
    meta.in_verts = 3;
    meta.out_topo = 0; // TRIANGLE_LIST
    meta.invocations = 1;
    meta.max_verts = 3;
    if (in_spv.size() >= 5 && in_spv[0] == 0x07230203u) {
        for (size_t p = 5; p < in_spv.size(); ) {
            uint32_t w0 = in_spv[p];
            uint32_t wc = w0 >> 16;
            uint32_t op = w0 & 0xFFFFu;
            if (wc == 0 || p + wc > in_spv.size()) break;
            if (op == 16u && wc >= 3u) { // OpExecutionMode
                uint32_t mode = in_spv[p + 2];
                if (mode == 0u && wc >= 4u)       meta.invocations = std::max(1u, in_spv[p + 3]);
                else if (mode == 19u)             meta.in_verts = 1u; // InputPoints
                else if (mode == 20u)             meta.in_verts = 2u; // InputLines
                else if (mode == 21u)             meta.in_verts = 4u; // InputLinesAdjacency
                else if (mode == 22u)             meta.in_verts = 3u; // Triangles
                else if (mode == 23u)             meta.in_verts = 6u; // InputTrianglesAdjacency
                else if (mode == 26u && wc >= 4u) meta.max_verts = std::max(1u, in_spv[p + 3]);
                else if (mode == 27u)             meta.out_topo = 5u; // OutputPoints -> POINT_LIST
                else if (mode == 28u)             meta.out_topo = 3u; // OutputLineStrip -> LINE_LIST
                else if (mode == 29u)             meta.out_topo = 0u; // OutputTriangleStrip -> TRIANGLE_LIST
            }
            p += wc;
        }
    }

    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    if (!decompile_spirv(in_spv, glsl, inputs, outputs, err)) return false;

    std::string user_exts;
    std::string body = strip_version_and_stage_io(glsl, user_exts, meta.in_verts);

    bool writes_ps = (body.find("gl_PointSize") != std::string::npos);
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_detect_clip_cull_counts(glsl, body, writes_clip, writes_cull, clip_cnt, cull_cnt);

    body = replace_ident(body, "gl_in", "sm_gl_in");
    body = replace_ident(body, "gl_Position", "sm_gl_Position");
    body = replace_ident(body, "gl_PointSize", "sm_gl_PointSize");
    body = replace_ident(body, "gl_PrimitiveShadingRateEXT", "sm_gl_PrimitiveShadingRate");
    body = replace_ident(body, "gl_ClipDistance", "sm_gl_ClipDistance");
    body = replace_ident(body, "gl_CullDistance", "sm_gl_CullDistance");
    body = replace_ident(body, "gl_Layer", "sm_gl_Layer");
    body = replace_ident(body, "gl_ViewportIndex", "sm_gl_ViewportIndex");
    body = replace_ident(body, "gl_PrimitiveIDIn", "sm_prim_id_in");
    body = replace_ident(body, "gl_InvocationID", "sm_invoc_id");
    body = replace_ident(body, "gl_PrimitiveID", "sm_gl_PrimitiveID");
    bool writes_prim_id = (body.find("sm_gl_PrimitiveID") != std::string::npos);
    bool writes_layer   = (body.find("sm_gl_Layer") != std::string::npos);

    uint32_t out_stride = 2u;
    if (writes_ps || writes_clip || writes_cull || writes_prim_id) {
        out_stride = SM_VERT_STRIDE_VEC4;
    } else {
        uint32_t max_slot = 1u;
        for (const auto& io : outputs) {
            uint32_t elems = (io.array_size > 0) ? io.array_size : 1u;
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc < SM_MAX_VARYINGS) max_slot = std::max(max_slot, 2u + loc);
            }
        }
        out_stride = std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, max_slot));
    }
    meta.out_stride_vec4   = out_stride;
    meta.writes_point_size = writes_ps;
    meta.writes_clip_dist  = writes_clip;
    meta.writes_cull_dist  = writes_cull;
    meta.writes_prim_id    = writes_prim_id;
    meta.writes_layer      = writes_layer;
    meta.clip_count        = clip_cnt;
    meta.cull_count        = cull_cnt;
    if (out_meta) *out_meta = meta;
    body = std::regex_replace(body, std::regex(R"(\bEmitStreamVertex\s*\(\s*\d+\s*\))"), "sm_emit_vertex()");
    body = std::regex_replace(body, std::regex(R"(\bEndStreamPrimitive\s*\(\s*\d+\s*\))"), "sm_end_primitive()");
    body = replace_ident(body, "EmitVertex", "sm_emit_vertex");
    body = replace_ident(body, "EndPrimitive", "sm_end_primitive");
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_gs_main()");

    std::ostringstream ss;
    ss << "#version 460\n";
    if (!user_exts.empty()) ss << user_exts;
    emit_io_type_exts(ss, user_exts, inputs, outputs);
    ss << "layout(local_size_x = 64) in;\n\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 0) readonly buffer SmVsVertBuf    { vec4 sm_vs_verts[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 1) writeonly buffer SmGsVertBuf   { vec4 sm_gs_verts[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 2) buffer SmDispCmdBuf            { uint sm_disp_cmds[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 3) readonly buffer SmGsParams {\n"
       << "    uint prim_count;\n"
       << "    uint prims_per_inst;\n"
       << "    uint verts_per_inst;\n"
       << "    uint topo_code;\n"
       << "    uint vs_stride_vec4;\n"
       << "    uint gs_stride_vec4;\n"
       << "    uint max_out_prims;\n"
       << "    uint invocations;\n"
       << "    uint meta_idx;\n"
       << "    uint clip_vert_base;\n"
       << "    uint last_pv;\n"
       << "    uint flags;\n"
       << "} sm_gs;\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 4) readonly buffer SmTileCountBuf { uint sm_tile_counts[]; };\n\n";

    ss << "struct SmGsPerVertex {\n"
       << "    vec4 sm_gl_Position;\n"
       << "    float sm_gl_PointSize;\n"
       << "    float sm_gl_ClipDistance[8];\n"
       << "    float sm_gl_CullDistance[8];\n"
       << "};\n";
    ss << "SmGsPerVertex sm_gl_in[" << meta.in_verts << "];\n";
    ss << "vec4 sm_gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n";
    ss << "float sm_gl_PointSize = 1.0;\n";
    ss << "float sm_gl_ClipDistance[8];\n";
    ss << "float sm_gl_CullDistance[8];\n";
    ss << "int sm_gl_Layer = 0;\n";
    ss << "int sm_gl_ViewportIndex = 0;\n";
    ss << "int sm_gl_PrimitiveShadingRate = 0;\n";
    ss << "int sm_prim_id_in = 0;\n";
    ss << "int sm_invoc_id = 0;\n";
    ss << "int sm_gl_PrimitiveID = 0;\n";
    ss << "const uint SM_GS_STRIDE = " << out_stride << "u;\n";
    if (meta.out_topo == 0u) {
        ss << "vec4 sm_strip_v0[SM_GS_STRIDE];\n";
        ss << "vec4 sm_strip_v1[SM_GS_STRIDE];\n";
        ss << "int  sm_strip_l0 = 0;\n";
        ss << "int  sm_strip_l1 = 0;\n";
    } else if (meta.out_topo == 3u) {
        ss << "vec4 sm_strip_v0[SM_GS_STRIDE];\n";
        ss << "int  sm_strip_l0 = 0;\n";
    }
    ss << "uint sm_strip_cnt = 0u;\n";
    ss << "void sm_emit_vertex();\n";
    ss << "void sm_end_primitive();\n\n";

    ss << body << "\n\n";

    // Emit sm_emit_vertex() & sm_end_primitive() AFTER body so all lowered output globals are in scope!
    ss << "void sm_end_primitive() { sm_strip_cnt = 0u; }\n";
    ss << "void sm_emit_vertex() {\n";
    ss << "    vec4 cur[SM_GS_STRIDE];\n";
    ss << "    for (uint k = 0u; k < SM_GS_STRIDE; ++k) cur[k] = vec4(0.0);\n";
    ss << "    cur[0u] = sm_gl_Position;\n";
    for (const auto& io : outputs) {
        uint32_t elems = (io.array_size > 0) ? io.array_size : 1u;
        for (uint32_t a = 0; a < elems; ++a) {
            uint32_t loc = io.location + a;
            if (loc >= SM_MAX_VARYINGS || (1u + loc) >= out_stride) continue;
            std::string expr = (io.array_size > 0) ? (io.name + "[" + std::to_string(a) + "]") : io.name;
            if (io.component == 0 && io.vecsize == 4) {
                ss << "    cur[" << (1u + loc) << "u] = "
                   << pack_varying_to_vec4(expr, io.basetype, io.vecsize) << ";\n";
            } else {
                const char* comps = "xyzw";
                for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) {
                    std::string comp_e = (io.vecsize == 1) ? expr : (expr + "." + comps[c]);
                    if (io.basetype == SPVC_BASETYPE_INT32) comp_e = "intBitsToFloat(" + comp_e + ")";
                    else if (io.basetype == SPVC_BASETYPE_UINT32) comp_e = "uintBitsToFloat(" + comp_e + ")";
                    ss << "    cur[" << (1u + loc) << "u]." << comps[io.component + c] << " = " << comp_e << ";\n";
                }
            }
        }
    }
    if (writes_clip || writes_cull) {
        sm_emit_pack_clip_cull(ss, "    ", "cur[13u]", "cur[14u]",
                               "sm_gl_ClipDistance", "sm_gl_CullDistance", clip_cnt, cull_cnt);
    }
    if (writes_ps) {
        ss << "    cur[15u].w = clamp(sm_gl_PointSize, 1.0, 2048.0);\n";
    }
    if (writes_prim_id) {
        ss << "    cur[15u].z = intBitsToFloat(sm_gl_PrimitiveID);\n";
    }

    auto emit_write_vert = [&](const std::string& vslot_expr, const std::string& arr_name) {
        ss << "            uint _b = (" << vslot_expr << ") * sm_gs.gs_stride_vec4;\n";
        ss << "            for (uint k = 0u; k < SM_GS_STRIDE; ++k) sm_gs_verts[_b + k] = " << arr_name << "[k];\n";
        ss << "            for (uint k = SM_GS_STRIDE; k < sm_gs.gs_stride_vec4; ++k) sm_gs_verts[_b + k] = vec4(0.0);\n";
    };

    if (meta.out_topo == 5u) { // OutputPoints -> POINT_LIST
        ss << "    bool _sm_lok = ((sm_gs.flags & 0x100u) == 0u) || (sm_gl_Layer == int((sm_gs.flags >> 16u) & 0xFFFFu));\n";
        ss << "    if (_sm_lok) {\n";
        ss << "        uint pslot = atomicAdd(sm_disp_cmds[14u], 1u);\n";
        ss << "        if (pslot < sm_gs.max_out_prims) {\n";
        emit_write_vert("pslot", "cur");
        ss << "        }\n";
        ss << "    }\n";
    } else if (meta.out_topo == 3u) { // OutputLineStrip -> LINE_LIST
        ss << "    if (sm_strip_cnt >= 1u) {\n";
        ss << "        int _sm_pl = (sm_gs.last_pv == 0u) ? sm_strip_l0 : sm_gl_Layer;\n";
        ss << "        if (((sm_gs.flags & 0x100u) == 0u) || (_sm_pl == int((sm_gs.flags >> 16u) & 0xFFFFu))) {\n";
        ss << "            uint pslot = atomicAdd(sm_disp_cmds[14u], 1u);\n";
        ss << "            if (pslot < sm_gs.max_out_prims) {\n";
        ss << "                { "; emit_write_vert("pslot * 2u", "sm_strip_v0"); ss << " }\n";
        ss << "                { "; emit_write_vert("pslot * 2u + 1u", "cur"); ss << " }\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    for (uint k = 0u; k < SM_GS_STRIDE; ++k) sm_strip_v0[k] = cur[k];\n";
        ss << "    sm_strip_l0 = sm_gl_Layer;\n";
        ss << "    sm_strip_cnt++;\n";
    } else { // OutputTriangleStrip -> TRIANGLE_LIST (exact Vulkan strip winding & provoking vertex!)
        ss << "    if (sm_strip_cnt >= 2u) {\n";
        ss << "        int _sm_pl = (sm_gs.last_pv == 0u) ? sm_strip_l0 : sm_gl_Layer;\n";
        ss << "        if (((sm_gs.flags & 0x100u) == 0u) || (_sm_pl == int((sm_gs.flags >> 16u) & 0xFFFFu))) {\n";
        ss << "            uint pslot = atomicAdd(sm_disp_cmds[14u], 1u);\n";
        ss << "            if (pslot < sm_gs.max_out_prims) {\n";
        ss << "                bool odd = ((sm_strip_cnt & 1u) != 0u);\n";
        ss << "                if (!odd) {\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 0u", "sm_strip_v0"); ss << " }\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 1u", "sm_strip_v1"); ss << " }\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 2u", "cur");         ss << " }\n";
        ss << "                } else if (sm_gs.last_pv == 0u) {\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 0u", "sm_strip_v0"); ss << " }\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 1u", "cur");         ss << " }\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 2u", "sm_strip_v1"); ss << " }\n";
        ss << "                } else {\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 0u", "sm_strip_v1"); ss << " }\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 1u", "sm_strip_v0"); ss << " }\n";
        ss << "                    { "; emit_write_vert("pslot * 3u + 2u", "cur");         ss << " }\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    if (sm_strip_cnt == 0u) {\n";
        ss << "        for (uint k = 0u; k < SM_GS_STRIDE; ++k) sm_strip_v0[k] = cur[k];\n";
        ss << "        sm_strip_l0 = sm_gl_Layer;\n";
        ss << "    } else if (sm_strip_cnt == 1u) {\n";
        ss << "        for (uint k = 0u; k < SM_GS_STRIDE; ++k) sm_strip_v1[k] = cur[k];\n";
        ss << "        sm_strip_l1 = sm_gl_Layer;\n";
        ss << "    } else {\n";
        ss << "        for (uint k = 0u; k < SM_GS_STRIDE; ++k) { sm_strip_v0[k] = sm_strip_v1[k]; sm_strip_v1[k] = cur[k]; }\n";
        ss << "        sm_strip_l0 = sm_strip_l1; sm_strip_l1 = sm_gl_Layer;\n";
        ss << "    }\n";
        ss << "    sm_strip_cnt++;\n";
    }
    ss << "}\n\n";

    ss << "void main() {\n";
    ss << "    uint gid = gl_GlobalInvocationID.x;\n";
    ss << "    uint n_prims = (sm_gs.prim_count == 0xFFFFFFFFu) ? sm_tile_counts[sm_gs.meta_idx + 2u] : sm_gs.prim_count;\n";
    ss << "    uint inv = max(sm_gs.invocations, 1u);\n";
    ss << "    if (gid >= n_prims * inv) return;\n";
    ss << "    uint ppi = (sm_gs.prim_count == 0xFFFFFFFFu) ? max(sm_tile_counts[sm_gs.meta_idx + 3u], 1u) : max(sm_gs.prims_per_inst, 1u);\n";
    ss << "    uint vpi = (sm_gs.prim_count == 0xFFFFFFFFu) ? max(sm_tile_counts[sm_gs.meta_idx + 4u], 1u) : max(sm_gs.verts_per_inst, 1u);\n";
    ss << "    uint prim_gid   = gid / inv;\n";
    ss << "    sm_invoc_id     = int(gid - prim_gid * inv);\n";
    ss << "    uint inst_local = prim_gid / ppi;\n";
    ss << "    uint prim_local = prim_gid - inst_local * ppi;\n";
    ss << "    sm_prim_id_in   = int(prim_local);\n";
    ss << "    sm_gl_PrimitiveID = int(prim_local);\n";
    ss << "    uint vbase      = sm_gs.clip_vert_base + inst_local * vpi;\n";
    ss << "    uint vi[6];\n";
    ss << "    for (uint k = 0u; k < 6u; ++k) vi[k] = vbase;\n";
    ss << "    uint tc = sm_gs.topo_code;\n";
    ss << "    uint eff_parity = prim_local & 1u;\n";
    ss << "    uint fan_center = vbase;\n";
    ss << "    if ((sm_gs.flags & 1u) != 0u) {\n";
    ss << "        if (tc == 1u) {\n";
    ss << "            uint strip_start = 0u;\n";
    ss << "            for (uint bk = 1u; bk <= prim_local; ++bk) {\n";
    ss << "                if (floatBitsToUint(sm_vs_verts[(vbase + prim_local - bk) * sm_gs.vs_stride_vec4].w) == 0x7FC0DEADu) {\n";
    ss << "                    strip_start = prim_local - bk + 1u; break;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            eff_parity = (prim_local - strip_start) & 1u;\n";
    ss << "        } else if (tc == 2u) {\n";
    ss << "            for (uint bk = 1u; bk <= prim_local + 1u; ++bk) {\n";
    ss << "                if (floatBitsToUint(sm_vs_verts[(vbase + prim_local + 1u - bk) * sm_gs.vs_stride_vec4].w) == 0x7FC0DEADu) {\n";
    ss << "                    fan_center = vbase + prim_local + 2u - bk; break;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "    }\n";
    ss << "    if (tc == 0u)      { vi[0]=vbase+prim_local*3u; vi[1]=vi[0]+1u; vi[2]=vi[0]+2u; }\n";
    ss << "    else if (tc == 1u) { if (eff_parity == 0u) { vi[0]=vbase+prim_local; vi[1]=vi[0]+1u; vi[2]=vi[0]+2u; } else { vi[0]=vbase+prim_local+1u; vi[1]=vbase+prim_local; vi[2]=vbase+prim_local+2u; } }\n";
    ss << "    else if (tc == 2u) { vi[0]=fan_center; vi[1]=vbase+prim_local+1u; vi[2]=vbase+prim_local+2u; if (vi[1] == fan_center || vi[2] == fan_center) return; }\n";
    ss << "    else if (tc == 3u) { vi[0]=vbase+prim_local*2u; vi[1]=vi[0]+1u; }\n";
    ss << "    else if (tc == 4u) { vi[0]=vbase+prim_local; vi[1]=vi[0]+1u; }\n";
    ss << "    else if (tc == 5u) { vi[0]=vbase+prim_local; }\n";
    ss << "    else if (tc == 6u) { for (uint k=0u; k<4u; ++k) vi[k]=vbase+prim_local*4u+k; }\n";
    ss << "    else if (tc == 7u) { for (uint k=0u; k<4u; ++k) vi[k]=vbase+prim_local+k; }\n";
    ss << "    else if (tc == 8u) { for (uint k=0u; k<6u; ++k) vi[k]=vbase+prim_local*6u+k; }\n";
    ss << "    else               { for (uint k=0u; k<6u; ++k) vi[k]=vbase+prim_local*2u+k; }\n";

    ss << "    for (uint k = 0u; k < " << meta.in_verts << "u; ++k) {\n";
    ss << "        uint vb = vi[k] * sm_gs.vs_stride_vec4;\n";
    ss << "        vec4 pos = sm_vs_verts[vb];\n";
    ss << "        if (floatBitsToUint(pos.w) == 0x7FC0DEADu) return;\n";
    ss << "        sm_gl_in[k].sm_gl_Position = pos;\n";
    ss << "        sm_gl_in[k].sm_gl_PointSize = (sm_gs.vs_stride_vec4 >= 16u) ? sm_vs_verts[vb + 15u].w : 1.0;\n";
    ss << "        if (sm_gs.vs_stride_vec4 >= 15u) {\n";
    sm_emit_unpack_clip_cull(ss, "            ", "sm_vs_verts[vb + 13u]", "sm_vs_verts[vb + 14u]",
                             "((sm_gs.flags >> 4u) & 15u)",
                             "sm_gl_in[k].sm_gl_ClipDistance", "sm_gl_in[k].sm_gl_CullDistance");
    ss << "        }\n";
    ss << "    }\n";
    ss << "    if ((sm_gs.flags & 1u) != 0u) {\n";
    ss << "        uint valid_p = 0u, run_v = 0u;\n";
    ss << "        uint scan_end = (tc == 4u) ? (prim_local + 1u) : ((tc == 1u || tc == 2u) ? (prim_local + 2u) : ((tc == 7u) ? (prim_local + 3u) : ((tc == 9u) ? (prim_local * 2u + 5u) : prim_local)));\n";
    ss << "        if (tc == 1u || tc == 2u || tc == 4u || tc == 7u || tc == 9u) {\n";
    ss << "            uint need_v = (tc == 4u) ? 2u : ((tc == 1u || tc == 2u) ? 3u : ((tc == 7u) ? 4u : 6u));\n";
    ss << "            for (uint s = 0u; s < scan_end; ++s) {\n";
    ss << "                if (floatBitsToUint(sm_vs_verts[(vbase + s) * sm_gs.vs_stride_vec4].w) == 0x7FC0DEADu) { run_v = 0u; }\n";
    ss << "                else { run_v++; if (run_v >= need_v && (tc != 9u || ((run_v - 6u) & 1u) == 0u)) valid_p++; }\n";
    ss << "            }\n";
    ss << "            sm_prim_id_in = int(valid_p);\n";
    ss << "            sm_gl_PrimitiveID = int(valid_p);\n";
    ss << "        }\n";
    ss << "    }\n";

    const char* comps = "xyzw";
    for (const auto& io : inputs) {
        // 1D GS input: io.name[v] at io.location; 2D GS input: io.name[v][a] at io.location + a
        uint32_t inner_elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
        bool is_2d = (io.num_array_dims >= 2);
        std::string s;
        if (io.component == 0) {
            s = swiz(io.vecsize);
        } else {
            s = ".";
            for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c];
        }
        for (uint32_t v = 0; v < meta.in_verts; ++v) {
            for (uint32_t a = 0; a < inner_elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc >= SM_MAX_VARYINGS) continue;
                uint32_t off = 1u + loc;
                std::string dst = is_2d ? (io.name + "[" + std::to_string(v) + "][" + std::to_string(a) + "]")
                                        : (io.name + "[" + std::to_string(v) + "]");
                std::string raw = "((" + std::to_string(off) + "u < sm_gs.vs_stride_vec4) ? sm_vs_verts[vi[" + std::to_string(v) + "u] * sm_gs.vs_stride_vec4 + " + std::to_string(off) + "u] : vec4(0.0))";
                if (io.basetype == SPVC_BASETYPE_INT32)
                    ss << "    " << dst << " = floatBitsToInt(" << raw << s << ");\n";
                else if (io.basetype == SPVC_BASETYPE_UINT32)
                    ss << "    " << dst << " = floatBitsToUint(" << raw << s << ");\n";
                else
                    ss << "    " << dst << " = " << raw << s << ";\n";
            }
        }
    }

    if (writes_clip) ss << "    for (int ci = 0; ci < 8; ++ci) sm_gl_ClipDistance[ci] = 0.0;\n";
    if (writes_cull) ss << "    for (int ci = 0; ci < 8; ++ci) sm_gl_CullDistance[ci] = 0.0;\n";
    ss << "    sm_strip_cnt = 0u;\n";
    ss << "    sm_user_gs_main();\n";
    ss << "}\n";

    return compile_glsl_to_spv(ss.str(), "gs", out_comp_spv, err);
}

// =================================================================================================
// v1.2 Compute-Emulated Tessellation Control Shader (TCS -> H20 Compute Shader)
// 1 workgroup per patch, local_size_x = out_cp (1..32), native workgroup shared memory & barrier()!
// =================================================================================================
bool sm_lower_tess_ctrl_spirv(const std::vector<uint32_t>& in_spv,
                              const VkSpecializationInfo*,
                              uint32_t sm_set_idx,
                              std::vector<uint32_t>& out_comp_spv,
                              std::string& err,
                              SmTessCtrlLowerMeta* out_meta) {
    SmCancelDisableGuard _cancel_guard;
    SmTessCtrlLowerMeta meta{};
    meta.out_cp = 3;
    if (in_spv.size() >= 5 && in_spv[0] == 0x07230203u) {
        for (size_t p = 5; p < in_spv.size(); ) {
            uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
            if (wc == 0 || p + wc > in_spv.size()) break;
            if (op == 16u && wc >= 4u && in_spv[p + 2] == SpvExecutionModeOutputVertices)
                meta.out_cp = std::clamp(in_spv[p + 3], 1u, 32u);
            p += wc;
        }
    }

    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    if (!decompile_spirv(in_spv, glsl, inputs, outputs, err)) return false;

    std::string user_exts;
    std::string body = strip_version_and_stage_io(glsl, user_exts, 32u, meta.out_cp, true);

    bool writes_ps = (body.find("gl_PointSize") != std::string::npos);
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_detect_clip_cull_counts(glsl, body, writes_clip, writes_cull, clip_cnt, cull_cnt);

    uint32_t max_vslot = 2u, max_pslot = 2u;
    for (const auto& io : outputs) {
        if (io.is_patch) {
            uint32_t elems = (io.array_size > 0) ? io.array_size : 1u;
            max_pslot = std::max(max_pslot, 2u + io.location + elems);
        } else {
            uint32_t elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
            max_vslot = std::max(max_vslot, 2u + io.location + elems);
        }
    }
    if (writes_ps || writes_clip || writes_cull) max_vslot = SM_VERT_STRIDE_VEC4;
    meta.out_stride_vec4   = std::min<uint32_t>(SM_VERT_STRIDE_VEC4, max_vslot);
    meta.patch_stride_vec4 = std::min<uint32_t>(34u, max_pslot);
    meta.writes_point_size = writes_ps;
    meta.writes_clip_dist  = writes_clip;
    meta.writes_cull_dist  = writes_cull;
    meta.clip_count        = clip_cnt;
    meta.cull_count        = cull_cnt;
    if (out_meta) *out_meta = meta;

    body = replace_ident(body, "gl_in", "sm_gl_in");
    body = replace_ident(body, "gl_out", "sm_gl_out");
    body = replace_ident(body, "gl_Position", "sm_gl_Position");
    body = replace_ident(body, "gl_PointSize", "sm_gl_PointSize");
    body = replace_ident(body, "gl_PrimitiveShadingRateEXT", "sm_gl_PrimitiveShadingRate");
    body = replace_ident(body, "gl_ClipDistance", "sm_gl_ClipDistance");
    body = replace_ident(body, "gl_CullDistance", "sm_gl_CullDistance");
    body = replace_ident(body, "gl_TessLevelOuter", "sm_tess_outer");
    body = replace_ident(body, "gl_TessLevelInner", "sm_tess_inner");
    body = replace_ident(body, "gl_InvocationID", "int(gl_LocalInvocationID.x)");
    body = replace_ident(body, "gl_PrimitiveID", "int(gl_WorkGroupID.x)");
    body = replace_ident(body, "gl_PatchVerticesIn", "int(sm_ts.in_cp)");
    body = replace_ident(body, "gl_MaxPatchVertices", "32");
    body = replace_ident(body, "gl_ViewIndex", "int(sm_ts.view_index)");
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_tcs_main()");

    std::ostringstream ss;
    ss << "#version 460\n";
    if (!user_exts.empty()) ss << user_exts;
    ss << "layout(local_size_x = " << meta.out_cp << ") in;\n\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 0) readonly buffer SmVsVertBuf { vec4 sm_vs_verts[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 2) readonly buffer SmDispCmdBuf { uint sm_disp_cmds[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 3) readonly buffer SmTessParams {\n"
       << "    uint num_patches; uint in_cp; uint out_cp; uint vs_stride_vec4;\n"
       << "    uint tcs_vert_stride_vec4; uint tcs_patch_stride_vec4; uint tes_out_stride_vec4; uint max_out_prims;\n"
       << "    uint clip_vert_base; uint domain; uint spacing; uint flags;\n"
       << "    uint view_index; uint max_patch_slots; uint pad0; uint pad1;\n"
       << "} sm_ts;\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 4) writeonly buffer SmTessPatchBuf { vec4 sm_tess_patch[]; };\n\n";

    ss << "struct SmTsPerVertex { vec4 sm_gl_Position; float sm_gl_PointSize; float sm_gl_ClipDistance[8]; float sm_gl_CullDistance[8]; };\n";
    ss << "SmTsPerVertex sm_gl_in[32];\n";
    ss << "shared SmTsPerVertex sm_gl_out[" << meta.out_cp << "];\n";
    ss << "shared float sm_tess_outer[4];\n";
    ss << "shared float sm_tess_inner[2];\n\n";

    ss << body << "\n\n";

    const char* comps = "xyzw";
    auto pack_vec4_expr = [&](const ReflectedIO& io, const std::string& expr) -> std::string {
        std::string fexpr = expr;
        if (io.basetype == SPVC_BASETYPE_INT32) fexpr = "intBitsToFloat(" + expr + ")";
        else if (io.basetype == SPVC_BASETYPE_UINT32) fexpr = "uintBitsToFloat(" + expr + ")";
        if (io.vecsize == 4) return fexpr;
        if (io.vecsize == 3) return "vec4(" + fexpr + ", 0.0)";
        if (io.vecsize == 2) return "vec4(" + fexpr + ", 0.0, 0.0)";
        return "vec4(" + fexpr + ", 0.0, 0.0, 0.0)";
    };

    ss << "void main() {\n";
    ss << "    uint pid = gl_WorkGroupID.x;\n";
    ss << "    uint iid = gl_LocalInvocationID.x;\n";
    ss << "    uint sm_num_patches = (sm_ts.num_patches == 0xFFFFFFFFu) ? sm_disp_cmds[16u] : sm_ts.num_patches;\n";
    ss << "    if (pid >= sm_num_patches || pid >= sm_ts.max_patch_slots) return;\n";
    ss << "    if (iid == 0u) {\n";
    ss << "        sm_tess_outer[0]=1.0; sm_tess_outer[1]=1.0; sm_tess_outer[2]=1.0; sm_tess_outer[3]=1.0;\n";
    ss << "        sm_tess_inner[0]=1.0; sm_tess_inner[1]=1.0;\n";
    ss << "    }\n";
    ss << "    uint icp = min(sm_ts.in_cp, 32u);\n";
    ss << "    uint vbase = sm_ts.clip_vert_base + pid * sm_ts.in_cp;\n";
    ss << "    for (uint k = 0u; k < icp; ++k) {\n";
    ss << "        uint vb = (vbase + k) * sm_ts.vs_stride_vec4;\n";
    ss << "        sm_gl_in[k].sm_gl_Position = sm_vs_verts[vb];\n";
    ss << "        sm_gl_in[k].sm_gl_PointSize = (sm_ts.vs_stride_vec4 >= 16u) ? sm_vs_verts[vb + 15u].w : 1.0;\n";
    ss << "        if (sm_ts.vs_stride_vec4 >= 15u) {\n";
    sm_emit_unpack_clip_cull(ss, "            ", "sm_vs_verts[vb + 13u]", "sm_vs_verts[vb + 14u]",
                             "(sm_ts.pad0 & 15u)",
                             "sm_gl_in[k].sm_gl_ClipDistance", "sm_gl_in[k].sm_gl_CullDistance");
    ss << "        }\n";
    for (const auto& io : inputs) {
        uint32_t inner_elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
        bool is_2d = (io.num_array_dims >= 2);
        std::string s;
        if (io.component == 0) s = swiz(io.vecsize);
        else { s = "."; for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c]; }
        for (uint32_t a = 0; a < inner_elems; ++a) {
            uint32_t loc = io.location + a;
            if (loc >= SM_MAX_VARYINGS) continue;
            uint32_t off = 1u + loc;
            std::string dst = is_2d ? (io.name + "[k][" + std::to_string(a) + "]") : (io.name + "[k]");
            std::string raw = "((" + std::to_string(off) + "u < sm_ts.vs_stride_vec4) ? sm_vs_verts[vb + " + std::to_string(off) + "u] : vec4(0.0))";
            if (io.basetype == SPVC_BASETYPE_INT32) ss << "        " << dst << " = floatBitsToInt(" << raw << s << ");\n";
            else if (io.basetype == SPVC_BASETYPE_UINT32) ss << "        " << dst << " = floatBitsToUint(" << raw << s << ");\n";
            else ss << "        " << dst << " = " << raw << s << ";\n";
        }
    }
    ss << "    }\n";
    ss << "    sm_gl_out[iid].sm_gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n";
    ss << "    sm_gl_out[iid].sm_gl_PointSize = 1.0;\n";
    if (writes_clip || writes_cull) {
        ss << "    for (int ci = 0; ci < 8; ++ci) { sm_gl_out[iid].sm_gl_ClipDistance[ci] = 0.0; sm_gl_out[iid].sm_gl_CullDistance[ci] = 0.0; }\n";
    }
    ss << "    barrier();\n";
    ss << "    sm_user_tcs_main();\n";
    ss << "    barrier();\n";
    ss << "    uint patch_sz = sm_ts.tcs_patch_stride_vec4 + sm_ts.out_cp * sm_ts.tcs_vert_stride_vec4;\n";
    ss << "    uint pbase = pid * patch_sz;\n";
    ss << "    if (iid == 0u) {\n";
    ss << "        sm_tess_patch[pbase + 0u] = vec4(sm_tess_outer[0], sm_tess_outer[1], sm_tess_outer[2], sm_tess_outer[3]);\n";
    ss << "        sm_tess_patch[pbase + 1u] = vec4(sm_tess_inner[0], sm_tess_inner[1], 0.0, 0.0);\n";
    {
        struct TcsOutElem { const ReflectedIO* io; std::string expr; };
        std::map<uint32_t, std::vector<TcsOutElem>> patch_slots;
        for (const auto& io : outputs) {
            if (!io.is_patch) continue;
            uint32_t elems = (io.array_size > 0) ? io.array_size : 1u;
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t slot = 2u + io.location + a;
                if (slot >= meta.patch_stride_vec4) continue;
                std::string expr = (io.array_size > 0) ? (io.name + "[" + std::to_string(a) + "]") : io.name;
                patch_slots[slot].push_back({&io, expr});
            }
        }
        for (const auto& kv : patch_slots) {
            if (kv.second.size() == 1 && kv.second[0].io->component == 0) {
                ss << "        sm_tess_patch[pbase + " << kv.first << "u] = "
                   << pack_vec4_expr(*kv.second[0].io, kv.second[0].expr) << ";\n";
            } else {
                ss << "        {\n            vec4 _v = vec4(0.0);\n";
                for (const auto& e : kv.second) {
                    std::string fexpr = e.expr;
                    if (e.io->basetype == SPVC_BASETYPE_INT32) fexpr = "intBitsToFloat(" + fexpr + ")";
                    else if (e.io->basetype == SPVC_BASETYPE_UINT32) fexpr = "uintBitsToFloat(" + fexpr + ")";
                    else if (e.io->basetype == SPVC_BASETYPE_FP16) fexpr = (e.io->vecsize == 1 ? std::string("float(") : ("vec" + std::to_string(e.io->vecsize) + "(")) + fexpr + ")";
                    std::string s = ".";
                    for (uint32_t c = 0; c < e.io->vecsize && (e.io->component + c) < 4; ++c) s += comps[e.io->component + c];
                    ss << "            _v" << s << " = " << fexpr << ";\n";
                }
                ss << "            sm_tess_patch[pbase + " << kv.first << "u] = _v;\n        }\n";
            }
        }
    }
    ss << "    }\n";
    ss << "    uint obase = pbase + sm_ts.tcs_patch_stride_vec4 + iid * sm_ts.tcs_vert_stride_vec4;\n";
    ss << "    sm_tess_patch[obase + 0u] = sm_gl_out[iid].sm_gl_Position;\n";
    {
        struct TcsOutElem { const ReflectedIO* io; std::string expr; };
        std::map<uint32_t, std::vector<TcsOutElem>> vert_slots;
        for (const auto& io : outputs) {
            if (io.is_patch) continue;
            uint32_t inner_elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
            bool is_2d = (io.num_array_dims >= 2);
            for (uint32_t a = 0; a < inner_elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc >= SM_MAX_VARYINGS || (1u + loc) >= meta.out_stride_vec4) continue;
                std::string expr = is_2d ? (io.name + "[iid][" + std::to_string(a) + "]") : (io.name + "[iid]");
                vert_slots[1u + loc].push_back({&io, expr});
            }
        }
        for (const auto& kv : vert_slots) {
            if (kv.second.size() == 1 && kv.second[0].io->component == 0) {
                ss << "    sm_tess_patch[obase + " << kv.first << "u] = "
                   << pack_vec4_expr(*kv.second[0].io, kv.second[0].expr) << ";\n";
            } else {
                ss << "    {\n        vec4 _v = vec4(0.0);\n";
                for (const auto& e : kv.second) {
                    std::string fexpr = e.expr;
                    if (e.io->basetype == SPVC_BASETYPE_INT32) fexpr = "intBitsToFloat(" + fexpr + ")";
                    else if (e.io->basetype == SPVC_BASETYPE_UINT32) fexpr = "uintBitsToFloat(" + fexpr + ")";
                    else if (e.io->basetype == SPVC_BASETYPE_FP16) fexpr = (e.io->vecsize == 1 ? std::string("float(") : ("vec" + std::to_string(e.io->vecsize) + "(")) + fexpr + ")";
                    std::string s = ".";
                    for (uint32_t c = 0; c < e.io->vecsize && (e.io->component + c) < 4; ++c) s += comps[e.io->component + c];
                    ss << "        _v" << s << " = " << fexpr << ";\n";
                }
                ss << "        sm_tess_patch[obase + " << kv.first << "u] = _v;\n    }\n";
            }
        }
    }
    if (writes_clip || writes_cull) {
        ss << "    if (sm_ts.tcs_vert_stride_vec4 >= 15u) {\n";
        sm_emit_pack_clip_cull(ss, "        ", "sm_tess_patch[obase + 13u]", "sm_tess_patch[obase + 14u]",
                               "sm_gl_out[iid].sm_gl_ClipDistance", "sm_gl_out[iid].sm_gl_CullDistance",
                               clip_cnt, cull_cnt);
        ss << "    }\n";
    }
    if (writes_ps) {
        ss << "    if (sm_ts.tcs_vert_stride_vec4 >= 16u) sm_tess_patch[obase + 15u] = vec4(0.0, 0.0, 0.0, clamp(sm_gl_out[iid].sm_gl_PointSize, 1.0, 2048.0));\n";
    }
    ss << "}\n";

    return compile_glsl_to_spv(ss.str(), "tcs", out_comp_spv, err);
}

// =================================================================================================
// v1.2 Compute-Emulated Tessellation Evaluation Shader + Fixed-Function GPU Patch Tessellator!
// Supports Triangles / Quads / Isolines, Equal / FractionalEven / FractionalOdd, CW / CCW, PointMode.
// Emits flat primitives into gs_vert_buf + atomicAdd(disp_cmds[14], 1) -> existing GS Finalize -> Bin!
// =================================================================================================
bool sm_lower_tess_eval_spirv(const std::vector<uint32_t>& in_spv,
                              const VkSpecializationInfo*,
                              uint32_t sm_set_idx,
                              std::vector<uint32_t>& out_comp_spv,
                              std::string& err,
                              SmTessEvalLowerMeta* out_meta) {
    SmCancelDisableGuard _cancel_guard;
    SmTessEvalLowerMeta meta{};
    meta.domain = 0; meta.spacing = 0; meta.ccw = 1; meta.point_mode = 0; meta.out_topo = 0;
    if (in_spv.size() >= 5 && in_spv[0] == 0x07230203u) {
        for (size_t p = 5; p < in_spv.size(); ) {
            uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
            if (wc == 0 || p + wc > in_spv.size()) break;
            if (op == 16u && wc >= 3u) {
                uint32_t mode = in_spv[p + 2];
                if (mode == SpvExecutionModeTriangles)               meta.domain = 0u;
                else if (mode == SpvExecutionModeQuads)              meta.domain = 1u;
                else if (mode == SpvExecutionModeIsolines)           meta.domain = 2u;
                else if (mode == SpvExecutionModeSpacingEqual)       meta.spacing = 0u;
                else if (mode == SpvExecutionModeSpacingFractionalEven) meta.spacing = 1u;
                else if (mode == SpvExecutionModeSpacingFractionalOdd)  meta.spacing = 2u;
                else if (mode == SpvExecutionModeVertexOrderCw)      meta.ccw = 0u;
                else if (mode == SpvExecutionModeVertexOrderCcw)     meta.ccw = 1u;
                else if (mode == SpvExecutionModePointMode)          meta.point_mode = 1u;
            }
            p += wc;
        }
    }
    if (meta.point_mode) meta.out_topo = 5u; // POINT_LIST
    else if (meta.domain == 2u) meta.out_topo = 3u; // LINE_LIST
    else meta.out_topo = 0u; // TRIANGLE_LIST

    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    if (!decompile_spirv(in_spv, glsl, inputs, outputs, err)) return false;

    std::string user_exts;
    std::string body = strip_version_and_stage_io(glsl, user_exts, 32u, 0u, false);

    bool writes_ps = (body.find("gl_PointSize") != std::string::npos);
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_detect_clip_cull_counts(glsl, body, writes_clip, writes_cull, clip_cnt, cull_cnt);

    uint32_t out_stride = 2u;
    if (writes_ps || writes_clip || writes_cull) {
        out_stride = SM_VERT_STRIDE_VEC4;
    } else {
        uint32_t max_slot = 1u;
        for (const auto& io : outputs) {
            uint32_t elems = (io.array_size > 0) ? io.array_size : 1u;
            for (uint32_t a = 0; a < elems; ++a)
                if (io.location + a < SM_MAX_VARYINGS) max_slot = std::max(max_slot, 2u + io.location + a);
        }
        out_stride = std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, max_slot));
    }
    meta.out_stride_vec4   = out_stride;
    meta.writes_point_size = writes_ps;
    meta.writes_clip_dist  = writes_clip;
    meta.writes_cull_dist  = writes_cull;
    meta.clip_count        = clip_cnt;
    meta.cull_count        = cull_cnt;
    if (out_meta) *out_meta = meta;

    body = replace_ident(body, "gl_in", "sm_gl_in");
    body = replace_ident(body, "gl_Position", "sm_gl_Position");
    body = replace_ident(body, "gl_PointSize", "sm_gl_PointSize");
    body = replace_ident(body, "gl_PrimitiveShadingRateEXT", "sm_gl_PrimitiveShadingRate");
    body = replace_ident(body, "gl_ClipDistance", "sm_gl_ClipDistance");
    body = replace_ident(body, "gl_CullDistance", "sm_gl_CullDistance");
    body = replace_ident(body, "gl_TessCoord", "sm_gl_TessCoord");
    body = replace_ident(body, "gl_TessLevelOuter", "sm_tess_outer");
    body = replace_ident(body, "gl_TessLevelInner", "sm_tess_inner");
    body = replace_ident(body, "gl_PrimitiveID", "sm_prim_id");
    body = replace_ident(body, "gl_PatchVerticesIn", "int(sm_ts.out_cp)");
    body = replace_ident(body, "gl_MaxPatchVertices", "32");
    body = replace_ident(body, "gl_ViewIndex", "int(sm_ts.view_index)");
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_tes_main()");

    std::ostringstream ss;
    ss << "#version 460\n";
    if (!user_exts.empty()) ss << user_exts;
    emit_io_type_exts(ss, user_exts, inputs, outputs);
    ss << "layout(local_size_x = 64) in;\n\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 0) readonly buffer SmVsVertBuf { vec4 sm_vs_verts[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 1) writeonly buffer SmGsVertBuf { vec4 sm_out_verts[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 2) buffer SmDispCmdBuf { uint sm_disp_cmds[]; };\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 3) readonly buffer SmTessParams {\n"
       << "    uint num_patches; uint in_cp; uint out_cp; uint vs_stride_vec4;\n"
       << "    uint tcs_vert_stride_vec4; uint tcs_patch_stride_vec4; uint tes_out_stride_vec4; uint max_out_prims;\n"
       << "    uint clip_vert_base; uint domain; uint spacing; uint flags;\n"
       << "    uint view_index; uint max_patch_slots; uint pad0; uint pad1;\n"
       << "} sm_ts;\n";
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 4) readonly buffer SmTessPatchBuf { vec4 sm_tess_patch[]; };\n\n";

    const bool wg_per_patch_tri  = (!meta.point_mode && meta.domain == 0u && meta.out_topo == 0u);
    const bool wg_per_patch_quad = (!meta.point_mode && meta.domain == 1u && meta.out_topo == 0u);
    const bool wg_row_cached     = (wg_per_patch_tri || wg_per_patch_quad);

    ss << "struct SmTsPerVertex { vec4 sm_gl_Position; float sm_gl_PointSize; float sm_gl_ClipDistance[8]; float sm_gl_CullDistance[8]; };\n";
    ss << "SmTsPerVertex sm_gl_in[32];\n";
    ss << "float sm_tess_outer[4];\n";
    ss << "float sm_tess_inner[2];\n";
    ss << "vec3 sm_gl_TessCoord = vec3(0.0);\n";
    ss << "vec4 sm_gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n";
    ss << "float sm_gl_PointSize = 1.0;\n";
    ss << "float sm_gl_ClipDistance[8];\n";
    ss << "float sm_gl_CullDistance[8];\n";
    ss << "int sm_gl_PrimitiveShadingRate = 0;\n";
    ss << "int sm_prim_id = 0;\n";
    if (wg_row_cached) {
        ss << "shared uint sm_sbase_prim;\n";
        ss << "shared vec4 sm_srow[" << (2u * 17u * out_stride) << "u];\n";
    }
    ss << "\n";

    ss << body << "\n\n";

    const char* comps = "xyzw";
    auto emit_tes_eval_body = [&](const char* dst_arr, const char* dst_base_expr, bool use_const_stride) {
        ss << "    sm_gl_TessCoord = tc;\n";
        ss << "    sm_gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n";
        ss << "    sm_gl_PointSize = 1.0;\n";
        if (writes_clip) ss << "    for (int ci = 0; ci < 8; ++ci) sm_gl_ClipDistance[ci] = 0.0;\n";
        if (writes_cull) ss << "    for (int ci = 0; ci < 8; ++ci) sm_gl_CullDistance[ci] = 0.0;\n";
        ss << "    sm_user_tes_main();\n";
        ss << "    uint ob = " << dst_base_expr << ";\n";
        ss << "    " << dst_arr << "[ob + 0u] = sm_gl_Position;\n";
        std::unordered_map<uint32_t, std::vector<const ReflectedIO*>> loc_map;
        for (const auto& io : outputs) {
            if (io.array_size == 0) {
                if (io.location < SM_MAX_VARYINGS) loc_map[io.location].push_back(&io);
            } else {
                for (uint32_t a = 0; a < io.array_size; ++a) {
                    uint32_t loc = io.location + a;
                    if (loc >= SM_MAX_VARYINGS || (1u + loc) >= out_stride) continue;
                    std::string expr = io.name + "[" + std::to_string(a) + "]";
                    if (io.basetype == SPVC_BASETYPE_INT32) expr = "intBitsToFloat(" + expr + ")";
                    else if (io.basetype == SPVC_BASETYPE_UINT32) expr = "uintBitsToFloat(" + expr + ")";
                    if (io.vecsize == 4)      ss << "    " << dst_arr << "[ob + " << (1u + loc) << "u] = " << expr << ";\n";
                    else if (io.vecsize == 3) ss << "    " << dst_arr << "[ob + " << (1u + loc) << "u] = vec4(" << expr << ", 0.0);\n";
                    else if (io.vecsize == 2) ss << "    " << dst_arr << "[ob + " << (1u + loc) << "u] = vec4(" << expr << ", 0.0, 0.0);\n";
                    else                      ss << "    " << dst_arr << "[ob + " << (1u + loc) << "u] = vec4(" << expr << ", 0.0, 0.0, 0.0);\n";
                }
            }
        }
        for (const auto& kv : loc_map) {
            uint32_t loc = kv.first;
            if ((1u + loc) >= out_stride) continue;
            ss << "    {\n        vec4 _v = vec4(0.0);\n";
            for (const ReflectedIO* p : kv.second) {
                std::string expr = p->name;
                if (p->basetype == SPVC_BASETYPE_INT32) expr = "intBitsToFloat(" + expr + ")";
                else if (p->basetype == SPVC_BASETYPE_UINT32) expr = "uintBitsToFloat(" + expr + ")";
                std::string s = ".";
                for (uint32_t c = 0; c < p->vecsize && (p->component + c) < 4; ++c) s += comps[p->component + c];
                ss << "        _v" << s << " = " << expr << ";\n";
            }
            ss << "        " << dst_arr << "[ob + " << (1u + loc) << "u] = _v;\n    }\n";
        }
        if (writes_clip || writes_cull) {
            if (!use_const_stride) ss << "    if (sm_ts.tes_out_stride_vec4 >= 15u) {\n";
            else if (out_stride >= 15u) ss << "    {\n";
            if (!use_const_stride || out_stride >= 15u) {
                std::string a13 = std::string(dst_arr) + "[ob + 13u]";
                std::string a14 = std::string(dst_arr) + "[ob + 14u]";
                sm_emit_pack_clip_cull(ss, "        ", a13.c_str(), a14.c_str(),
                                       "sm_gl_ClipDistance", "sm_gl_CullDistance", clip_cnt, cull_cnt);
                ss << "    }\n";
            }
        }
        if (writes_ps) {
            if (!use_const_stride) ss << "    if (sm_ts.tes_out_stride_vec4 >= 16u) {\n";
            else if (out_stride >= 16u) ss << "    {\n";
            if (!use_const_stride || out_stride >= 16u) {
                ss << "        " << dst_arr << "[ob + 15u] = vec4(0.0, 0.0, 0.0, clamp(sm_gl_PointSize, 1.0, 2048.0));\n";
                ss << "    }\n";
            }
        }
    };

    if (wg_row_cached) {
        std::string srow_base = "rslot * " + std::to_string(out_stride) + "u";
        ss << "void sm_eval_to_srow(vec3 tc, uint rslot) {\n";
        emit_tes_eval_body("sm_srow", srow_base.c_str(), true);
        ss << "}\n\n";
        ss << "void sm_copy_srow_vert(uint rslot, uint dst_v) {\n";
        ss << "    uint sb = rslot * " << out_stride << "u;\n";
        ss << "    uint ob = dst_v * sm_ts.tes_out_stride_vec4;\n";
        ss << "    uint n  = min(" << out_stride << "u, sm_ts.tes_out_stride_vec4);\n";
        ss << "    for (uint c = 0u; c < n; ++c) sm_out_verts[ob + c] = sm_srow[sb + c];\n";
        ss << "}\n\n";
    } else {
        ss << "void sm_eval_and_store(vec3 tc, uint dst_v) {\n";
        emit_tes_eval_body("sm_out_verts", "dst_v * sm_ts.tes_out_stride_vec4", false);
        ss << "}\n\n";
    }

    ss << "int sm_quant_tess(float lvl) {\n";
    ss << "    float c = clamp(lvl, 1.0, 16.0);\n";
    ss << "    if (sm_ts.spacing == 1u) { int n = int(ceil(c)); if (n > 1 && (n & 1) != 0) n++; return min(n, 16); }\n";
    ss << "    if (sm_ts.spacing == 2u) { int n = int(ceil(c)); if ((n & 1) == 0) n++; return min(n, 15); }\n";
    ss << "    return clamp(int(ceil(c)), 1, 16);\n";
    ss << "}\n";

    if (!wg_row_cached) {
        if (meta.out_topo == 0u) {
            ss << "void sm_emit_tri(vec3 a, vec3 b, vec3 c) {\n";
            ss << "    uint pslot = atomicAdd(sm_disp_cmds[14u], 1u);\n";
            ss << "    if (pslot >= sm_ts.max_out_prims) return;\n";
            ss << "    vec3 pts[3];\n";
            ss << "    pts[0] = a;\n";
            ss << "    if ((sm_ts.flags & 1u) != 0u) { pts[1] = b; pts[2] = c; }\n";
            ss << "    else { pts[1] = c; pts[2] = b; }\n";
            ss << "    for (uint sm_vk = 0u; sm_vk < 3u; ++sm_vk) {\n";
            ss << "        sm_eval_and_store(pts[sm_vk], pslot * 3u + sm_vk);\n";
            ss << "    }\n";
            ss << "}\n";
        } else if (meta.out_topo == 3u) {
            ss << "void sm_emit_line(vec3 a, vec3 b) {\n";
            ss << "    uint pslot = atomicAdd(sm_disp_cmds[14u], 1u);\n";
            ss << "    if (pslot >= sm_ts.max_out_prims) return;\n";
            ss << "    vec3 pts[2]; pts[0] = a; pts[1] = b;\n";
            ss << "    for (uint sm_vk = 0u; sm_vk < 2u; ++sm_vk) {\n";
            ss << "        sm_eval_and_store(pts[sm_vk], pslot * 2u + sm_vk);\n";
            ss << "    }\n";
            ss << "}\n";
        } else {
            ss << "void sm_emit_pt(vec3 a) {\n";
            ss << "    uint pslot = atomicAdd(sm_disp_cmds[14u], 1u);\n";
            ss << "    if (pslot >= sm_ts.max_out_prims) return;\n";
            ss << "    sm_eval_and_store(a, pslot);\n";
            ss << "}\n";
        }
    }

    ss << "void main() {\n";
    ss << "    uint pid = gl_WorkGroupID.x;\n";
    ss << "    uint lid = gl_LocalInvocationID.x;\n";
    if (!wg_row_cached) ss << "    if (lid != 0u) return;\n";
    ss << "    uint sm_num_patches = (sm_ts.num_patches == 0xFFFFFFFFu) ? sm_disp_cmds[16u] : sm_ts.num_patches;\n";
    ss << "    if (pid >= sm_num_patches || pid >= sm_ts.max_patch_slots) return;\n";
    ss << "    sm_prim_id = int(pid);\n";
    ss << "    bool has_tcs = ((sm_ts.flags & 4u) != 0u);\n";
    ss << "    uint ocp = min(sm_ts.out_cp, 32u);\n";
    ss << "    uint patch_sz = sm_ts.tcs_patch_stride_vec4 + sm_ts.out_cp * sm_ts.tcs_vert_stride_vec4;\n";
    ss << "    uint pbase = pid * patch_sz;\n";
    ss << "    if (has_tcs) {\n";
    ss << "        vec4 ol = sm_tess_patch[pbase + 0u];\n";
    ss << "        vec4 il = sm_tess_patch[pbase + 1u];\n";
    ss << "        sm_tess_outer[0]=ol.x; sm_tess_outer[1]=ol.y; sm_tess_outer[2]=ol.z; sm_tess_outer[3]=ol.w;\n";
    ss << "        sm_tess_inner[0]=il.x; sm_tess_inner[1]=il.y;\n";
    // Early patch cull BEFORE loading control points & attributes (skips culled patches in 2 cycles!)
    if (meta.domain == 0u)      ss << "        if (!(ol.x > 0.0 && ol.y > 0.0 && ol.z > 0.0)) return;\n";
    else if (meta.domain == 1u) ss << "        if (!(ol.x > 0.0 && ol.y > 0.0 && ol.z > 0.0 && ol.w > 0.0)) return;\n";
    else                        ss << "        if (!(ol.x > 0.0 && ol.y > 0.0)) return;\n";
    for (const auto& io : inputs) {
        if (!io.is_patch) continue;
        uint32_t elems = (io.array_size > 0) ? io.array_size : 1u;
        std::string s;
        if (io.component == 0) s = swiz(io.vecsize);
        else { s = "."; for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c]; }
        for (uint32_t a = 0; a < elems; ++a) {
            uint32_t slot = 2u + io.location + a;
            std::string dst = (io.array_size > 0) ? (io.name + "[" + std::to_string(a) + "]") : io.name;
            std::string raw = "((" + std::to_string(slot) + "u < sm_ts.tcs_patch_stride_vec4) ? sm_tess_patch[pbase + " + std::to_string(slot) + "u] : vec4(0.0))";
            if (io.basetype == SPVC_BASETYPE_INT32) ss << "        " << dst << " = floatBitsToInt(" << raw << s << ");\n";
            else if (io.basetype == SPVC_BASETYPE_UINT32) ss << "        " << dst << " = floatBitsToUint(" << raw << s << ");\n";
            else ss << "        " << dst << " = " << raw << s << ";\n";
        }
    }
    ss << "        for (uint k = 0u; k < ocp; ++k) {\n";
    ss << "            uint vb = pbase + sm_ts.tcs_patch_stride_vec4 + k * sm_ts.tcs_vert_stride_vec4;\n";
    ss << "            sm_gl_in[k].sm_gl_Position = sm_tess_patch[vb];\n";
    ss << "            sm_gl_in[k].sm_gl_PointSize = (sm_ts.tcs_vert_stride_vec4 >= 16u) ? sm_tess_patch[vb + 15u].w : 1.0;\n";
    ss << "            if (sm_ts.tcs_vert_stride_vec4 >= 15u) {\n";
    sm_emit_unpack_clip_cull(ss, "                ", "sm_tess_patch[vb + 13u]", "sm_tess_patch[vb + 14u]",
                             "((sm_ts.pad0 >> 4u) & 15u)",
                             "sm_gl_in[k].sm_gl_ClipDistance", "sm_gl_in[k].sm_gl_CullDistance");
    ss << "            }\n";
    for (const auto& io : inputs) {
        if (io.is_patch) continue;
        uint32_t inner_elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
        bool is_2d = (io.num_array_dims >= 2);
        std::string s;
        if (io.component == 0) s = swiz(io.vecsize);
        else { s = "."; for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c]; }
        for (uint32_t a = 0; a < inner_elems; ++a) {
            uint32_t off = 1u + io.location + a;
            std::string dst = is_2d ? (io.name + "[k][" + std::to_string(a) + "]") : (io.name + "[k]");
            std::string raw = "((" + std::to_string(off) + "u < sm_ts.tcs_vert_stride_vec4) ? sm_tess_patch[vb + " + std::to_string(off) + "u] : vec4(0.0))";
            if (io.basetype == SPVC_BASETYPE_INT32) ss << "            " << dst << " = floatBitsToInt(" << raw << s << ");\n";
            else if (io.basetype == SPVC_BASETYPE_UINT32) ss << "            " << dst << " = floatBitsToUint(" << raw << s << ");\n";
            else ss << "            " << dst << " = " << raw << s << ";\n";
        }
    }
    ss << "        }\n";
    ss << "    } else {\n";
    ss << "        sm_tess_outer[0]=1.0; sm_tess_outer[1]=1.0; sm_tess_outer[2]=1.0; sm_tess_outer[3]=1.0;\n";
    ss << "        sm_tess_inner[0]=1.0; sm_tess_inner[1]=1.0;\n";
    ss << "        uint vbase = sm_ts.clip_vert_base + pid * sm_ts.in_cp;\n";
    ss << "        for (uint k = 0u; k < ocp; ++k) {\n";
    ss << "            uint vb = (vbase + k) * sm_ts.vs_stride_vec4;\n";
    ss << "            sm_gl_in[k].sm_gl_Position = sm_vs_verts[vb];\n";
    ss << "            sm_gl_in[k].sm_gl_PointSize = (sm_ts.vs_stride_vec4 >= 16u) ? sm_vs_verts[vb + 15u].w : 1.0;\n";
    ss << "            if (sm_ts.vs_stride_vec4 >= 15u) {\n";
    sm_emit_unpack_clip_cull(ss, "                ", "sm_vs_verts[vb + 13u]", "sm_vs_verts[vb + 14u]",
                             "(sm_ts.pad0 & 15u)",
                             "sm_gl_in[k].sm_gl_ClipDistance", "sm_gl_in[k].sm_gl_CullDistance");
    ss << "            }\n";
    for (const auto& io : inputs) {
        if (io.is_patch) continue;
        uint32_t inner_elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
        bool is_2d = (io.num_array_dims >= 2);
        std::string s;
        if (io.component == 0) s = swiz(io.vecsize);
        else { s = "."; for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c]; }
        for (uint32_t a = 0; a < inner_elems; ++a) {
            uint32_t off = 1u + io.location + a;
            std::string dst = is_2d ? (io.name + "[k][" + std::to_string(a) + "]") : (io.name + "[k]");
            std::string raw = "((" + std::to_string(off) + "u < sm_ts.vs_stride_vec4) ? sm_vs_verts[vb + " + std::to_string(off) + "u] : vec4(0.0))";
            if (io.basetype == SPVC_BASETYPE_INT32) ss << "            " << dst << " = floatBitsToInt(" << raw << s << ");\n";
            else if (io.basetype == SPVC_BASETYPE_UINT32) ss << "            " << dst << " = floatBitsToUint(" << raw << s << ");\n";
            else ss << "            " << dst << " = " << raw << s << ";\n";
        }
    }
    ss << "        }\n";
    ss << "    }\n";

    // Fixed-function patch domain subdivision (Triangles / Quads / Isolines)
    if (meta.domain == 0u) { // Triangles
        ss << "    if (!(sm_tess_outer[0] > 0.0 && sm_tess_outer[1] > 0.0 && sm_tess_outer[2] > 0.0)) return;\n";
        ss << "    int N = sm_quant_tess(max(max(sm_tess_outer[0], sm_tess_outer[1]), max(sm_tess_outer[2], sm_tess_inner[0])));\n";
        ss << "    float invN = 1.0 / float(N);\n";
        if (meta.point_mode) {
            ss << "    for (int i = 0; i <= N; ++i) for (int j = 0; j <= N - i; ++j) {\n";
            ss << "        float u = float(i) * invN, v = float(j) * invN;\n";
            ss << "        sm_emit_pt(vec3(u, v, max(0.0, 1.0 - u - v)));\n";
            ss << "    }\n";
        } else if (wg_per_patch_tri) {
            // Opt 14.1: 64-thread workgroup-per-patch + 1 atomicAdd/patch + 2-row SMEM vertex reuse!
            ss << "    if (lid == 0u) sm_sbase_prim = atomicAdd(sm_disp_cmds[14u], uint(N * N));\n";
            ss << "    barrier();\n";
            ss << "    uint base_p = sm_sbase_prim;\n";
            ss << "    if (base_p >= sm_ts.max_out_prims) return;\n";
            ss << "    bool ccw = (sm_ts.flags & 1u) != 0u;\n";
            ss << "    if (lid <= uint(N)) {\n";
            ss << "        float v0 = float(lid) * invN;\n";
            ss << "        sm_eval_to_srow(vec3(0.0, v0, max(0.0, 1.0 - v0)), lid);\n";
            ss << "    }\n";
            ss << "    barrier();\n";
            ss << "    for (int i = 0; i < N; ++i) {\n";
            ss << "        uint prv = uint(i & 1) * 17u;\n";
            ss << "        uint cur = uint((i + 1) & 1) * 17u;\n";
            ss << "        int rem = N - i;\n";
            ss << "        if (lid <= uint(rem - 1)) {\n";
            ss << "            float u1 = float(i + 1) * invN, v1 = float(lid) * invN;\n";
            ss << "            sm_eval_to_srow(vec3(u1, v1, max(0.0, 1.0 - float(i + 1 + int(lid)) * invN)), cur + lid);\n";
            ss << "        }\n";
            ss << "        barrier();\n";
            ss << "        if (lid < uint(rem)) {\n";
            ss << "            uint r00 = prv + lid, r10 = cur + lid, r01 = prv + lid + 1u, r11 = cur + lid + 1u;\n";
            ss << "            uint p0 = base_p + uint(i * (2 * N - i)) + lid * 2u;\n";
            ss << "            if (p0 < sm_ts.max_out_prims) {\n";
            ss << "                sm_copy_srow_vert(r00, p0 * 3u + 0u);\n";
            ss << "                sm_copy_srow_vert(ccw ? r10 : r01, p0 * 3u + 1u);\n";
            ss << "                sm_copy_srow_vert(ccw ? r01 : r10, p0 * 3u + 2u);\n";
            ss << "            }\n";
            ss << "            if (int(lid) + 1 < rem) {\n";
            ss << "                uint p1 = p0 + 1u;\n";
            ss << "                if (p1 < sm_ts.max_out_prims) {\n";
            ss << "                    sm_copy_srow_vert(r10, p1 * 3u + 0u);\n";
            ss << "                    sm_copy_srow_vert(ccw ? r11 : r01, p1 * 3u + 1u);\n";
            ss << "                    sm_copy_srow_vert(ccw ? r01 : r11, p1 * 3u + 2u);\n";
            ss << "                }\n";
            ss << "            }\n";
            ss << "        }\n";
            ss << "        barrier();\n";
            ss << "    }\n";
        } else {
            ss << "    for (int i = 0; i < N; ++i) {\n";
            ss << "        for (int j = 0; j < N - i; ++j) {\n";
            ss << "            vec3 p00 = vec3(float(i)*invN, float(j)*invN, max(0.0, 1.0 - float(i+j)*invN));\n";
            ss << "            vec3 p10 = vec3(float(i+1)*invN, float(j)*invN, max(0.0, 1.0 - float(i+1+j)*invN));\n";
            ss << "            vec3 p01 = vec3(float(i)*invN, float(j+1)*invN, max(0.0, 1.0 - float(i+j+1)*invN));\n";
            ss << "            vec3 p11 = vec3(float(i+1)*invN, float(j+1)*invN, max(0.0, 1.0 - float(i+j+2)*invN));\n";
            ss << "            int ntri = (i + j + 2 <= N) ? 2 : 1;\n";
            ss << "            for (int st = 0; st < ntri; ++st) {\n";
            ss << "                sm_emit_tri((st == 0) ? p00 : p10, (st == 0) ? p10 : p11, p01);\n";
            ss << "            }\n";
            ss << "        }\n";
            ss << "    }\n";
        }
    } else if (meta.domain == 1u) { // Quads
        ss << "    if (!(sm_tess_outer[0] > 0.0 && sm_tess_outer[1] > 0.0 && sm_tess_outer[2] > 0.0 && sm_tess_outer[3] > 0.0)) return;\n";
        ss << "    int Nu = sm_quant_tess(max(max(sm_tess_outer[1], sm_tess_outer[3]), sm_tess_inner[0]));\n";
        ss << "    int Nv = sm_quant_tess(max(max(sm_tess_outer[0], sm_tess_outer[2]), sm_tess_inner[1]));\n";
        ss << "    float iu = 1.0 / float(Nu), iv = 1.0 / float(Nv);\n";
        if (meta.point_mode) {
            ss << "    for (int j = 0; j <= Nv; ++j) for (int i = 0; i <= Nu; ++i) sm_emit_pt(vec3(float(i)*iu, float(j)*iv, 0.0));\n";
        } else if (wg_per_patch_quad) {
            // Opt 14.1: 64-thread workgroup-per-patch + 1 atomicAdd/patch + 2-row SMEM vertex reuse (6x fewer TES evals!)
            ss << "    if (lid == 0u) sm_sbase_prim = atomicAdd(sm_disp_cmds[14u], uint(Nu * Nv * 2));\n";
            ss << "    barrier();\n";
            ss << "    uint base_p = sm_sbase_prim;\n";
            ss << "    if (base_p >= sm_ts.max_out_prims) return;\n";
            ss << "    bool ccw = (sm_ts.flags & 1u) != 0u;\n";
            ss << "    if (lid <= uint(Nu)) sm_eval_to_srow(vec3(float(lid) * iu, 0.0, 0.0), lid);\n";
            ss << "    barrier();\n";
            ss << "    for (int j = 0; j < Nv; ++j) {\n";
            ss << "        uint prv = uint(j & 1) * 17u;\n";
            ss << "        uint cur = uint((j + 1) & 1) * 17u;\n";
            ss << "        if (lid <= uint(Nu)) sm_eval_to_srow(vec3(float(lid) * iu, float(j + 1) * iv, 0.0), cur + lid);\n";
            ss << "        barrier();\n";
            ss << "        if (lid < uint(Nu)) {\n";
            ss << "            uint r00 = prv + lid, r10 = prv + lid + 1u, r01 = cur + lid, r11 = cur + lid + 1u;\n";
            ss << "            uint p0 = base_p + uint(j * Nu + int(lid)) * 2u;\n";
            ss << "            if (p0 < sm_ts.max_out_prims) {\n";
            ss << "                sm_copy_srow_vert(r00, p0 * 3u + 0u);\n";
            ss << "                sm_copy_srow_vert(ccw ? r10 : r11, p0 * 3u + 1u);\n";
            ss << "                sm_copy_srow_vert(ccw ? r11 : r10, p0 * 3u + 2u);\n";
            ss << "            }\n";
            ss << "            uint p1 = p0 + 1u;\n";
            ss << "            if (p1 < sm_ts.max_out_prims) {\n";
            ss << "                sm_copy_srow_vert(r00, p1 * 3u + 0u);\n";
            ss << "                sm_copy_srow_vert(ccw ? r11 : r01, p1 * 3u + 1u);\n";
            ss << "                sm_copy_srow_vert(ccw ? r01 : r11, p1 * 3u + 2u);\n";
            ss << "            }\n";
            ss << "        }\n";
            ss << "        barrier();\n";
            ss << "    }\n";
        } else {
            ss << "    for (int j = 0; j < Nv; ++j) for (int i = 0; i < Nu; ++i) {\n";
            ss << "        vec3 p00 = vec3(float(i)*iu,   float(j)*iv,   0.0);\n";
            ss << "        vec3 p10 = vec3(float(i+1)*iu, float(j)*iv,   0.0);\n";
            ss << "        vec3 p01 = vec3(float(i)*iu,   float(j+1)*iv, 0.0);\n";
            ss << "        vec3 p11 = vec3(float(i+1)*iu, float(j+1)*iv, 0.0);\n";
            ss << "        for (int st = 0; st < 2; ++st) {\n";
            ss << "            sm_emit_tri(p00, (st == 0) ? p10 : p11, (st == 0) ? p11 : p01);\n";
            ss << "        }\n";
            ss << "    }\n";
        }
    } else { // Isolines
        ss << "    if (!(sm_tess_outer[0] > 0.0 && sm_tess_outer[1] > 0.0)) return;\n";
        ss << "    int Nl = sm_quant_tess(sm_tess_outer[0]);\n";
        ss << "    int Ns = sm_quant_tess(sm_tess_outer[1]);\n";
        ss << "    float il = 1.0 / float(Nl), iseg = 1.0 / float(Ns);\n";
        ss << "    for (int j = 0; j < Nl; ++j) {\n";
        ss << "        float v = float(j) * il;\n";
        if (meta.point_mode) {
            ss << "        for (int i = 0; i <= Ns; ++i) sm_emit_pt(vec3(float(i)*iseg, v, 0.0));\n";
        } else {
            ss << "        for (int i = 0; i < Ns; ++i) sm_emit_line(vec3(float(i)*iseg, v, 0.0), vec3(float(i+1)*iseg, v, 0.0));\n";
        }
        ss << "    }\n";
    }
    ss << "}\n";

    return compile_glsl_to_spv(ss.str(), "tes", out_comp_spv, err);
}

static uint32_t sm_vk_vtx_attr_words(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_R8_USCALED: case VK_FORMAT_R8_SSCALED: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R8G8_USCALED: case VK_FORMAT_R8G8_SSCALED: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8_UNORM: case VK_FORMAT_R8G8B8_SNORM: case VK_FORMAT_R8G8B8_SRGB:
        case VK_FORMAT_R8G8B8_USCALED: case VK_FORMAT_R8G8B8_SSCALED: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_R8G8B8_SINT:
        case VK_FORMAT_B8G8R8_UNORM: case VK_FORMAT_B8G8R8_SNORM: case VK_FORMAT_B8G8R8_SRGB:
        case VK_FORMAT_B8G8R8_USCALED: case VK_FORMAT_B8G8R8_SSCALED: case VK_FORMAT_B8G8R8_UINT: case VK_FORMAT_B8G8R8_SINT:
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_USCALED: case VK_FORMAT_R8G8B8A8_SSCALED: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SNORM: case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_USCALED: case VK_FORMAT_B8G8R8A8_SSCALED: case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_B8G8R8A8_SINT:
        case VK_FORMAT_A8B8G8R8_UNORM_PACK32: case VK_FORMAT_A8B8G8R8_SNORM_PACK32: case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        case VK_FORMAT_A8B8G8R8_USCALED_PACK32: case VK_FORMAT_A8B8G8R8_SSCALED_PACK32:
        case VK_FORMAT_A8B8G8R8_UINT_PACK32: case VK_FORMAT_A8B8G8R8_SINT_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_SNORM_PACK32:
        case VK_FORMAT_A2R10G10B10_USCALED_PACK32: case VK_FORMAT_A2R10G10B10_SSCALED_PACK32:
        case VK_FORMAT_A2R10G10B10_UINT_PACK32: case VK_FORMAT_A2R10G10B10_SINT_PACK32:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
        case VK_FORMAT_A2B10G10R10_USCALED_PACK32: case VK_FORMAT_A2B10G10R10_SSCALED_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_USCALED: case VK_FORMAT_R16_SSCALED:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_USCALED: case VK_FORMAT_R16G16_SSCALED:
        case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT:
            return 1u;
        case VK_FORMAT_R16G16B16_UNORM: case VK_FORMAT_R16G16B16_SNORM:
        case VK_FORMAT_R16G16B16_USCALED: case VK_FORMAT_R16G16B16_SSCALED:
        case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_USCALED: case VK_FORMAT_R16G16B16A16_SSCALED:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R64_SFLOAT:
            return 2u;
        case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32_SFLOAT:
            return 3u;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R64G64_SFLOAT:
            return 4u;
        case VK_FORMAT_R64G64B64_SFLOAT:
            return 6u;
        case VK_FORMAT_R64G64B64A64_SFLOAT:
            return 8u;
        default:
            return 4u;
    }
}

static bool sm_spirv_vs_fused_quad_safe(const std::vector<uint32_t>& spv) {
    if (spv.size() < 5u || spv.size() > 2048u || spv[0] != 0x07230203u) return false;
    // Full interprocedural side-effect analysis (SSBO/BDA/image writes, atomics): NEVER duplicate side effects per tile!
    if (sm_analyze_fragment_spirv(spv).has_side_effects()) return false;
    size_t p = 5;
    while (p < spv.size()) {
        uint32_t wc = spv[p] >> 16;
        uint32_t op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) return false;
        // Reject texture/image reads in VS so we never multiply VS texture samples across screen tiles
        if ((op >= 87u && op <= 99u) || (op >= 305u && op <= 320u)) return false;
        p += wc;
    }
    return true;
}

// ============================================================================
// Wave A3: VK_EXT_mesh_shader (Task + Mesh -> gs_vert_buf -> Bin/Fine/Mode4/FS)
// ============================================================================
static std::string sm_extract_task_payload_decl(const std::string& glsl, std::string& out_type, std::string& out_name, std::string& out_arr) {
    std::istringstream iss(glsl);
    std::ostringstream oss;
    std::string line;
    std::regex re_pay(R"(^\s*taskPayloadSharedEXT\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)(\s*\[[^\]]*\])?\s*;)");
    while (std::getline(iss, line)) {
        std::smatch m;
        if (std::regex_match(line, m, re_pay)) {
            out_type = m[1].str();
            out_name = m[2].str();
            out_arr  = m[3].matched ? m[3].str() : "";
            oss << "shared " << out_type << " " << out_name << out_arr << ";\n";
            oss << "layout(buffer_reference, std430, buffer_reference_align = 16) buffer _SmTaskPayRef { "
                << out_type << " val" << out_arr << "; };\n";
        } else {
            oss << line << "\n";
        }
    }
    return oss.str();
}

static void sm_parse_spv_local_size(const std::vector<uint32_t>& in_spv,
                                    const VkSpecializationInfo* spec_info,
                                    uint32_t& local_x, uint32_t& local_y, uint32_t& local_z) {
    if (in_spv.size() < 5 || in_spv[0] != 0x07230203u) return;
    std::unordered_map<uint32_t, uint32_t> const_u32;
    std::unordered_map<uint32_t, uint32_t> id_to_spec_id;
    uint32_t ls_id_x = 0u, ls_id_y = 0u, ls_id_z = 0u;
    for (size_t p = 5; p < in_spv.size(); ) {
        uint32_t wc = in_spv[p] >> 16, op = in_spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > in_spv.size()) break;
        if (op == 16u && wc >= 6u && in_spv[p + 2] == 17u) { // OpExecutionMode LocalSize
            local_x = std::max(1u, in_spv[p + 3]);
            local_y = std::max(1u, in_spv[p + 4]);
            local_z = std::max(1u, in_spv[p + 5]);
        } else if (op == 331u && wc >= 6u && in_spv[p + 2] == 38u) { // OpExecutionModeId LocalSizeId
            ls_id_x = in_spv[p + 3];
            ls_id_y = in_spv[p + 4];
            ls_id_z = in_spv[p + 5];
        } else if (op == 71u && wc >= 4u && in_spv[p + 2] == 1u) { // OpDecorate SpecId
            id_to_spec_id[in_spv[p + 1]] = in_spv[p + 3];
        } else if ((op == 43u || op == 50u) && wc >= 4u) { // OpConstant / OpSpecConstant
            uint32_t cid = in_spv[p + 2];
            uint32_t val = in_spv[p + 3];
            if (op == 50u && spec_info && spec_info->pMapEntries && spec_info->pData) {
                auto sit = id_to_spec_id.find(cid);
                if (sit != id_to_spec_id.end()) {
                    for (uint32_t e = 0; e < spec_info->mapEntryCount; ++e) {
                        const auto& me = spec_info->pMapEntries[e];
                        if (me.constantID == sit->second && me.size == 4u && me.offset + 4u <= spec_info->dataSize) {
                            memcpy(&val, (const uint8_t*)spec_info->pData + me.offset, 4u);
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

bool sm_lower_task_spirv(const std::vector<uint32_t>& in_spv,
                         const VkSpecializationInfo* spec_info,
                         uint32_t sm_set_idx,
                         std::vector<uint32_t>& out_comp_spv,
                         std::string& err,
                         SmTaskLowerMeta* out_meta) {
    SmCancelDisableGuard _cancel_guard;
    SmTaskLowerMeta meta{};
    sm_parse_spv_local_size(in_spv, spec_info, meta.local_x, meta.local_y, meta.local_z);
    uint32_t deriv_mode = 0u; // 1=quads, 2=linear
    for (size_t p = 5; p < in_spv.size(); ) {
        uint32_t wc = in_spv[p] >> 16, op = in_spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > in_spv.size()) break;
        if (op == 16u && wc >= 3u) {
            if (in_spv[p + 2] == 5289u) deriv_mode = 1u;
            else if (in_spv[p + 2] == 5290u) deriv_mode = 2u;
        }
        p += wc;
    }

    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    if (!decompile_spirv(in_spv, glsl, inputs, outputs, err)) return false;

    std::string user_exts;
    std::string body;
    {
        std::istringstream iss(glsl);
        std::ostringstream oss, exts;
        std::string line;
        std::regex re_ver(R"(^\s*#version\b.*)");
        std::regex re_lsize(R"(^\s*layout\s*\([^)]*(?:local_size_[xyz]\s*=|derivative_group_)[^)]*\)\s*in\s*;)");
        std::regex re_ext_drop(R"(^\s*#extension\s+(?:GL_EXT_mesh_shader|GL_NV_mesh_shader|GL_EXT_fragment_shading_rate|GL_KHR_compute_shader_derivatives|GL_NV_compute_shader_derivatives)\b.*)");
        std::regex re_ext_any(R"(^\s*#extension\b.*)");
        std::regex re_qual_line(R"(^\s*(?:invariant|precise)\s+[A-Za-z_][A-Za-z0-9_]*\s*;)");
        while (std::getline(iss, line)) {
            if (std::regex_match(line, re_ver)) continue;
            if (std::regex_match(line, re_lsize)) continue;
            if (std::regex_match(line, re_ext_drop)) continue;
            if (std::regex_match(line, re_ext_any)) { exts << line << "\n"; continue; }
            if (std::regex_match(line, re_qual_line)) continue;
            oss << line << "\n";
        }
        if (deriv_mode != 0u) exts << "#extension GL_NV_compute_shader_derivatives : require\n";
        user_exts = exts.str();
        body = oss.str();
    }

    std::string pay_type, pay_name, pay_arr;
    body = sm_extract_task_payload_decl(body, pay_type, pay_name, pay_arr);
    meta.has_task_payload = !pay_name.empty();
    if (out_meta) *out_meta = meta;

    body = replace_ident(body, "EmitMeshTasksEXT", "sm_emit_mesh_tasks");
    body = replace_ident(body, "gl_DrawID", "int(sm_gs.draw_id)");
    body = replace_ident(body, "gl_ViewIndex", "int(sm_gs.view_index)");
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_task_main()");

    // Insert sm_emit_mesh_tasks right before sm_user_task_main() so payload struct & _SmTaskPayRef are in scope!
    std::ostringstream emit_fn;
    emit_fn << "void sm_emit_mesh_tasks(uint gx, uint gy, uint gz) {\n"
            << "    barrier();\n"
            << "    if (gl_LocalInvocationIndex == 0u) {\n"
            << "        uint total = gx * gy * gz;\n"
            << "        if (total > 0u) {\n"
            << "            uint slot = atomicAdd(sm_mt_words[3u], 1u);\n"
            << "            if (slot < sm_gs.max_tasks) {\n"
            << "                uint mbase = atomicAdd(sm_mt_words[0u], total);\n"
            << "                uint eo = 16u + slot * 8u;\n"
            << "                sm_mt_words[eo + 0u] = gx;\n"
            << "                sm_mt_words[eo + 1u] = gy;\n"
            << "                sm_mt_words[eo + 2u] = gz;\n"
            << "                sm_mt_words[eo + 3u] = mbase;\n"
            << "                sm_mt_words[eo + 4u] = slot;\n"
            << "                sm_mt_words[eo + 5u] = total;\n";
    if (meta.has_task_payload) {
        emit_fn << "                uint64_t pay_addr = packUint2x32(uvec2(sm_gs.task_pay_bda_lo, sm_gs.task_pay_bda_hi)) + 65536ul + uint64_t(slot) * 16384ul;\n"
                << "                _SmTaskPayRef(pay_addr).val = " << pay_name << ";\n";
    }
    emit_fn << "            }\n"
            << "        }\n"
            << "    }\n"
            << "    barrier();\n"
            << "}\n\n";
    size_t mpos = body.find("void sm_user_task_main()");
    if (mpos != std::string::npos) body.insert(mpos, emit_fn.str());
    else body = emit_fn.str() + body;

    std::ostringstream ss;
    ss << "#version 460\n"
       << "#extension GL_ARB_gpu_shader_int64 : require\n"
       << "#extension GL_EXT_buffer_reference : require\n"
       << "#extension GL_EXT_shader_atomic_int64 : require\n";
    if (!user_exts.empty()) ss << user_exts;
    ss << "layout(local_size_x = " << meta.local_x << ", local_size_y = " << meta.local_y << ", local_size_z = " << meta.local_z
       << (deriv_mode == 1u ? ", derivative_group_quadsNV" : (deriv_mode == 2u ? ", derivative_group_linearNV" : "")) << ") in;\n\n"
       << "layout(buffer_reference, std430, buffer_reference_align = 8) buffer SmQ64Buf { uint64_t v[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 0) buffer SmMeshTaskBuf { uint sm_mt_words[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 1) writeonly buffer SmGsVertBuf { vec4 sm_gs_verts[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 2) buffer SmDispCmdBuf { uint sm_disp_cmds[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 3) readonly buffer SmGsParams {\n"
       << "    uint prim_count, prims_per_inst, verts_per_inst, topo_code;\n"
       << "    uint vs_stride_vec4, gs_stride_vec4, max_out_prims, invocations;\n"
       << "    uint meta_idx, clip_vert_base, last_pv, flags;\n"
       << "    uint task_pay_bda_lo, task_pay_bda_hi;\n"
       << "    uint pstats_bda_lo, pstats_bda_hi;\n"
       << "    uint pgen_bda_lo, pgen_bda_hi;\n"
       << "    uint mesh_pgen_bda_lo, mesh_pgen_bda_hi;\n"
       << "    uint draw_id, view_index, max_tasks, pad_mesh;\n"
       << "} sm_gs;\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 4) readonly buffer SmTileCountBuf { uint sm_tile_counts[]; };\n\n"
       << body << "\n"
       << "void main() {\n"
       << "    if (gl_LocalInvocationIndex == 0u && (sm_gs.flags & 2u) != 0u) {\n"
       << "        SmQ64Buf _pq = SmQ64Buf(packUint2x32(uvec2(sm_gs.pstats_bda_lo, sm_gs.pstats_bda_hi)));\n"
       << "        atomicAdd(_pq.v[11u], " << (meta.local_x * meta.local_y * meta.local_z) << "ul);\n"
       << "    }\n"
       << "    sm_user_task_main();\n"
       << "}\n";
    return compile_glsl_to_spv(ss.str(), "task", out_comp_spv, err);
}

bool sm_lower_mesh_spirv(const std::vector<uint32_t>& in_spv,
                         const VkSpecializationInfo* spec_info,
                         uint32_t sm_set_idx,
                         bool has_task_shader,
                         std::vector<uint32_t>& out_comp_spv,
                         std::string& err,
                         SmMeshLowerMeta* out_meta) {
    SmCancelDisableGuard _cancel_guard;
    SmMeshLowerMeta meta{};
    sm_parse_spv_local_size(in_spv, spec_info, meta.local_x, meta.local_y, meta.local_z);
    uint32_t deriv_mode = 0u;
    if (in_spv.size() >= 5 && in_spv[0] == 0x07230203u) {
        for (size_t p = 5; p < in_spv.size(); ) {
            uint32_t wc = in_spv[p] >> 16, op = in_spv[p] & 0xFFFFu;
            if (wc == 0 || p + wc > in_spv.size()) break;
            if (op == 16u && wc >= 3u) { // OpExecutionMode
                uint32_t mode = in_spv[p + 2];
                if (mode == 26u && wc >= 4u) { // OutputVertices
                    meta.max_verts = std::max(1u, in_spv[p + 3]);
                } else if (mode == 5270u && wc >= 4u) { // OutputPrimitivesEXT / NV
                    meta.max_prims = std::max(1u, in_spv[p + 3]);
                } else if (mode == 27u) { // OutputPoints
                    meta.out_topo = 5u;
                } else if (mode == 5269u || mode == 28u) { // OutputLinesEXT
                    meta.out_topo = 3u;
                } else if (mode == 5272u || mode == 5298u || mode == 29u) { // OutputTrianglesEXT
                    meta.out_topo = 0u;
                } else if (mode == 5289u) {
                    deriv_mode = 1u;
                } else if (mode == 5290u) {
                    deriv_mode = 2u;
                }
            }
            p += wc;
        }
    }

    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    if (!decompile_spirv(in_spv, glsl, inputs, outputs, err)) return false;

    std::string user_exts;
    std::string body;
    {
        std::istringstream iss(glsl);
        std::ostringstream oss, exts;
        std::string line;
        std::regex re_ver(R"(^\s*#version\b.*)");
        std::regex re_lsize(R"(^\s*layout\s*\([^)]*(?:local_size_[xyz]\s*=|derivative_group_)[^)]*\)\s*in\s*;)");
        std::regex re_mout(R"(^\s*layout\s*\([^)]*(?:max_vertices|max_primitives|triangles|lines|points)[^)]*\)\s*out\s*;)");
        std::regex re_out_var(R"(^\s*(?:(?:perprimitiveEXT|perprimitiveNV)\s+)?layout\s*\([^)]*location\s*=\s*\d+[^)]*\)\s*(?:(?:flat|noperspective|smooth|centroid|sample|invariant|precise|perprimitiveEXT|perprimitiveNV)\s+)*out\s+(.+);)");
        std::regex re_ext_drop(R"(^\s*#extension\s+(?:GL_EXT_mesh_shader|GL_NV_mesh_shader|GL_EXT_fragment_shading_rate|GL_KHR_compute_shader_derivatives|GL_NV_compute_shader_derivatives)\b.*)");
        std::regex re_ext_any(R"(^\s*#extension\b.*)");
        std::regex re_qual_line(R"(^\s*(?:invariant|precise)\s+[A-Za-z_][A-Za-z0-9_]*\s*;)");
        std::regex re_builtin_io(R"(^\s*(?:layout\s*\([^)]*\)\s*)?(?:(?:flat|noperspective|smooth|centroid|sample|invariant|precise|perprimitiveEXT|perprimitiveNV)\s+)*(?:in|out)\s+[^;{]*\bgl_[A-Za-z0-9_]+\b[^;{]*;)");
        std::regex re_builtin_blk(R"(^\s*(?:layout\s*\([^)]*\)\s*)?(?:(?:perprimitiveEXT|perprimitiveNV)\s+)*(?:in|out)\s+gl_(?:MeshPerVertexEXT|MeshPerVertexNV|MeshPerPrimitiveEXT|MeshPerPrimitiveNV|PerVertex)\b.*)");
        bool skip_builtin_blk = false;
        while (std::getline(iss, line)) {
            if (skip_builtin_blk) {
                if (line.find('}') != std::string::npos && line.find(';') != std::string::npos) skip_builtin_blk = false;
                continue;
            }
            if (std::regex_match(line, re_ver)) continue;
            if (std::regex_match(line, re_lsize)) continue;
            if (std::regex_match(line, re_mout)) continue;
            if (std::regex_match(line, re_ext_drop)) continue;
            if (std::regex_match(line, re_ext_any)) { exts << line << "\n"; continue; }
            if (std::regex_match(line, re_qual_line)) continue;
            if (std::regex_match(line, re_builtin_blk)) {
                if (!(line.find('}') != std::string::npos && line.find(';') != std::string::npos))
                    skip_builtin_blk = true;
                continue;
            }
            if (std::regex_match(line, re_builtin_io)) continue;
            std::smatch m;
            if (std::regex_match(line, m, re_out_var)) {
                std::string decl = m[1].str();
                bool is_pp = (line.find("perprimitive") != std::string::npos);
                size_t ub = decl.find("[]");
                if (ub != std::string::npos) {
                    decl.replace(ub, 2, "[" + std::to_string(is_pp ? meta.max_prims : meta.max_verts) + "]");
                }
                oss << "shared " << decl << ";\n";
                continue;
            }
            oss << line << "\n";
        }
        if (deriv_mode != 0u) exts << "#extension GL_NV_compute_shader_derivatives : require\n";
        user_exts = exts.str();
        body = oss.str();
    }

    std::string pay_type, pay_name, pay_arr;
    body = sm_extract_task_payload_decl(body, pay_type, pay_name, pay_arr);
    meta.has_task_payload = !pay_name.empty();

    bool writes_ps = (body.find("gl_PointSize") != std::string::npos);
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_detect_clip_cull_counts(glsl, body, writes_clip, writes_cull, clip_cnt, cull_cnt);
    bool writes_prim_id = (body.find("gl_PrimitiveID") != std::string::npos);
    bool writes_layer   = (body.find("gl_Layer") != std::string::npos);
    bool writes_vrs     = (body.find("gl_PrimitiveShadingRateEXT") != std::string::npos);

    uint32_t out_stride = 2u;
    if (writes_ps || writes_clip || writes_cull || writes_prim_id || writes_vrs) {
        out_stride = SM_VERT_STRIDE_VEC4;
    } else {
        uint32_t max_slot = 1u;
        for (const auto& io : outputs) {
            uint32_t elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc < SM_MAX_VARYINGS) max_slot = std::max(max_slot, 2u + loc);
            }
        }
        out_stride = std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, max_slot));
    }
    meta.out_stride_vec4   = out_stride;
    meta.writes_point_size = writes_ps;
    meta.writes_clip_dist  = writes_clip;
    meta.writes_cull_dist  = writes_cull;
    meta.writes_prim_id    = writes_prim_id;
    meta.writes_layer      = writes_layer;
    meta.writes_vrs        = writes_vrs;
    meta.clip_count        = clip_cnt;
    meta.cull_count        = cull_cnt;
    if (out_meta) *out_meta = meta;

    body = replace_ident(body, "gl_MeshVerticesEXT", "sm_mv");
    body = replace_ident(body, "gl_MeshPrimitivesEXT", "sm_mp");
    body = replace_ident(body, "gl_PrimitiveTriangleIndicesEXT", "sm_mp_tri");
    body = replace_ident(body, "gl_PrimitiveLineIndicesEXT", "sm_mp_line");
    body = replace_ident(body, "gl_PrimitivePointIndicesEXT", "sm_mp_pt");
    body = replace_ident(body, "SetMeshOutputsEXT", "sm_set_mesh_outputs");
    body = replace_ident(body, "gl_Position", "sm_gl_Position");
    body = replace_ident(body, "gl_PointSize", "sm_gl_PointSize");
    body = replace_ident(body, "gl_ClipDistance", "sm_gl_ClipDistance");
    body = replace_ident(body, "gl_CullDistance", "sm_gl_CullDistance");
    body = replace_ident(body, "gl_PrimitiveID", "sm_gl_PrimitiveID");
    body = replace_ident(body, "gl_Layer", "sm_gl_Layer");
    body = replace_ident(body, "gl_ViewportIndex", "sm_gl_ViewportIndex");
    body = replace_ident(body, "gl_CullPrimitiveEXT", "sm_gl_CullPrimitive");
    body = replace_ident(body, "gl_PrimitiveShadingRateEXT", "sm_gl_PrimitiveShadingRate");
    body = replace_ident(body, "gl_DrawID", "int(sm_gs.draw_id)");
    body = replace_ident(body, "gl_ViewIndex", "int(sm_gs.view_index)");
    if (has_task_shader) {
        body = replace_ident(body, "gl_WorkGroupID", "sm_gl_WorkGroupID");
        body = replace_ident(body, "gl_NumWorkGroups", "sm_gl_NumWorkGroups");
        body = replace_ident(body, "gl_GlobalInvocationID", "sm_gl_GlobalInvocationID");
    }
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_mesh_main()");

    uint32_t wg_threads = meta.local_x * meta.local_y * meta.local_z;
    uint32_t vpp = (meta.out_topo == 5u) ? 1u : ((meta.out_topo == 3u) ? 2u : 3u);

    std::ostringstream ss;
    ss << "#version 460\n"
       << "#extension GL_ARB_gpu_shader_int64 : require\n"
       << "#extension GL_EXT_buffer_reference : require\n"
       << "#extension GL_EXT_shader_atomic_int64 : require\n";
    if (!user_exts.empty()) ss << user_exts;
    emit_io_type_exts(ss, user_exts, inputs, outputs);
    ss << "layout(local_size_x = " << meta.local_x << ", local_size_y = " << meta.local_y << ", local_size_z = " << meta.local_z
       << (deriv_mode == 1u ? ", derivative_group_quadsNV" : (deriv_mode == 2u ? ", derivative_group_linearNV" : "")) << ") in;\n\n"
       << "layout(buffer_reference, std430, buffer_reference_align = 8) buffer SmQ64Buf { uint64_t v[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 0) readonly buffer SmMeshTaskBuf { uint sm_mt_words[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 1) writeonly buffer SmGsVertBuf { vec4 sm_gs_verts[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 2) buffer SmDispCmdBuf { uint sm_disp_cmds[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 3) readonly buffer SmGsParams {\n"
       << "    uint prim_count, prims_per_inst, verts_per_inst, topo_code;\n"
       << "    uint vs_stride_vec4, gs_stride_vec4, max_out_prims, invocations;\n"
       << "    uint meta_idx, clip_vert_base, last_pv, flags;\n"
       << "    uint task_pay_bda_lo, task_pay_bda_hi;\n"
       << "    uint pstats_bda_lo, pstats_bda_hi;\n"
       << "    uint pgen_bda_lo, pgen_bda_hi;\n"
       << "    uint mesh_pgen_bda_lo, mesh_pgen_bda_hi;\n"
       << "    uint draw_id, view_index, max_tasks, pad_mesh;\n"
       << "} sm_gs;\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 4) readonly buffer SmTileCountBuf { uint sm_tile_counts[]; };\n\n";

    ss << "struct SmMeshVertBuiltin {\n"
       << "    vec4 sm_gl_Position;\n";
    if (writes_ps)   ss << "    float sm_gl_PointSize;\n";
    if (writes_clip) ss << "    float sm_gl_ClipDistance[8];\n";
    if (writes_cull) ss << "    float sm_gl_CullDistance[8];\n";
    ss << "};\n"
       << "shared SmMeshVertBuiltin sm_mv[" << meta.max_verts << "];\n"
       << "struct SmMeshPrimBuiltin {\n"
       << "    int sm_gl_PrimitiveID;\n"
       << "    int sm_gl_Layer;\n"
       << "    int sm_gl_ViewportIndex;\n"
       << "    bool sm_gl_CullPrimitive;\n"
       << "    int sm_gl_PrimitiveShadingRate;\n"
       << "};\n"
       << "shared SmMeshPrimBuiltin sm_mp[" << meta.max_prims << "];\n";
    if (meta.out_topo == 0u)      ss << "shared uvec3 sm_mp_tri[" << meta.max_prims << "];\n";
    else if (meta.out_topo == 3u) ss << "shared uvec2 sm_mp_line[" << meta.max_prims << "];\n";
    else                          ss << "shared uint sm_mp_pt[" << meta.max_prims << "];\n";
    ss << "shared uint sm_mesh_vc, sm_mesh_pc, sm_mesh_base_prim, sm_mesh_live_cnt;\n"
       << "shared uint sm_mesh_live_idx[" << meta.max_prims << "];\n";
    if (has_task_shader) {
        ss << "uvec3 sm_gl_WorkGroupID;\n"
           << "uvec3 sm_gl_NumWorkGroups;\n"
           << "uvec3 sm_gl_GlobalInvocationID;\n"
           << "shared uint sm_task_slot;\n";
    }
    ss << "void sm_set_mesh_outputs(uint vc, uint pc) {\n"
       << "    if (gl_LocalInvocationIndex == 0u) {\n"
       << "        sm_mesh_vc = min(vc, " << meta.max_verts << "u);\n"
       << "        sm_mesh_pc = min(pc, " << meta.max_prims << "u);\n"
       << "    }\n"
       << "}\n\n"
       << body << "\n";

    ss << "void main() {\n"
       << "    uint lid = gl_LocalInvocationIndex;\n";
    if (has_task_shader) {
        ss << "    if (lid == 0u) sm_task_slot = 0xFFFFFFFFu;\n"
           << "    barrier();\n"
           << "    {\n"
           << "        uint ntasks = min(sm_mt_words[3u], sm_gs.max_tasks);\n"
           << "        uint fwg = gl_WorkGroupID.x;\n"
           << "        for (uint s = lid; s < ntasks; s += " << wg_threads << "u) {\n"
           << "            uint eo = 16u + s * 8u;\n"
           << "            uint mb = sm_mt_words[eo + 3u];\n"
           << "            uint tot = sm_mt_words[eo + 5u];\n"
           << "            if (fwg >= mb && fwg < mb + tot) sm_task_slot = s;\n"
           << "        }\n"
           << "    }\n"
           << "    barrier();\n"
           << "    if (sm_task_slot == 0xFFFFFFFFu) return;\n";
        if (meta.has_task_payload) {
            ss << "    if (lid == 0u) {\n"
               << "        uint pslot = sm_mt_words[16u + sm_task_slot * 8u + 4u];\n"
               << "        uint64_t pay_addr = packUint2x32(uvec2(sm_gs.task_pay_bda_lo, sm_gs.task_pay_bda_hi)) + 65536ul + uint64_t(pslot) * 16384ul;\n"
               << "        " << pay_name << " = _SmTaskPayRef(pay_addr).val;\n"
               << "    }\n"
               << "    barrier();\n";
        }
        ss << "    {\n"
           << "        uint eo = 16u + sm_task_slot * 8u;\n"
           << "        uint gx = max(sm_mt_words[eo + 0u], 1u);\n"
           << "        uint gy = max(sm_mt_words[eo + 1u], 1u);\n"
           << "        uint gz = max(sm_mt_words[eo + 2u], 1u);\n"
           << "        uint rem = gl_WorkGroupID.x - sm_mt_words[eo + 3u];\n"
           << "        sm_gl_NumWorkGroups = uvec3(gx, gy, gz);\n"
           << "        sm_gl_WorkGroupID = uvec3(rem % gx, (rem / gx) % gy, rem / (gx * gy));\n"
           << "        sm_gl_GlobalInvocationID = sm_gl_WorkGroupID * uvec3(" << meta.local_x << "u, " << meta.local_y << "u, " << meta.local_z << "u) + gl_LocalInvocationID;\n"
           << "    }\n";
    }
    ss << "    if (lid == 0u) {\n"
       << "        sm_mesh_vc = 0u; sm_mesh_pc = 0u; sm_mesh_live_cnt = 0u;\n"
       << "        if ((sm_gs.flags & 2u) != 0u) {\n"
       << "            SmQ64Buf _pq = SmQ64Buf(packUint2x32(uvec2(sm_gs.pstats_bda_lo, sm_gs.pstats_bda_hi)));\n"
       << "            atomicAdd(_pq.v[12u], " << wg_threads << "ul);\n"
       << "        }\n"
       << "    }\n"
       << "    for (uint pi = lid; pi < " << meta.max_prims << "u; pi += " << wg_threads << "u) {\n"
       << "        sm_mp[pi].sm_gl_PrimitiveID = int(pi);\n"
       << "        sm_mp[pi].sm_gl_Layer = 0;\n"
       << "        sm_mp[pi].sm_gl_ViewportIndex = 0;\n"
       << "        sm_mp[pi].sm_gl_CullPrimitive = false;\n"
       << "        sm_mp[pi].sm_gl_PrimitiveShadingRate = 0;\n"
       << "    }\n";
    if (writes_ps) {
        ss << "    for (uint vi = lid; vi < " << meta.max_verts << "u; vi += " << wg_threads << "u) sm_mv[vi].sm_gl_PointSize = 1.0;\n";
    }
    ss << "    barrier();\n"
       << "    sm_user_mesh_main();\n"
       << "    barrier();\n"
       << "    if (lid == 0u) {\n"
       << "        uint live = 0u;\n"
       << "        bool lfilt = (sm_gs.flags & 0x100u) != 0u;\n"
       << "        uint tlay = sm_gs.flags >> 16u;\n"
       << "        for (uint p = 0u; p < sm_mesh_pc; ++p) {\n"
       << "            if (sm_mp[p].sm_gl_CullPrimitive) continue;\n"
       << "            if (lfilt && uint(sm_mp[p].sm_gl_Layer) != tlay) continue;\n"
       << "            sm_mesh_live_idx[live++] = p;\n"
       << "        }\n"
       << "        sm_mesh_live_cnt = live;\n"
       << "        sm_mesh_base_prim = (live > 0u) ? atomicAdd(sm_disp_cmds[14u], live) : 0u;\n"
       << "        if (sm_mesh_pc > 0u && (sm_gs.flags & 8u) != 0u) {\n"
       << "            SmQ64Buf _mp = SmQ64Buf(packUint2x32(uvec2(sm_gs.mesh_pgen_bda_lo, sm_gs.mesh_pgen_bda_hi)));\n"
       << "            atomicAdd(_mp.v[0u], uint64_t(sm_mesh_pc));\n"
       << "        }\n"
       << "        if (live > 0u) {\n"
       << "            if ((sm_gs.flags & 2u) != 0u && (sm_gs.flags & 16u) == 0u) {\n"
       << "                SmQ64Buf _pq = SmQ64Buf(packUint2x32(uvec2(sm_gs.pstats_bda_lo, sm_gs.pstats_bda_hi)));\n"
       << "                atomicAdd(_pq.v[5u], uint64_t(live));\n"
       << "                atomicAdd(_pq.v[6u], uint64_t(live));\n"
       << "            }\n"
       << "            if ((sm_gs.flags & 4u) != 0u) {\n"
       << "                SmQ64Buf _pg = SmQ64Buf(packUint2x32(uvec2(sm_gs.pgen_bda_lo, sm_gs.pgen_bda_hi)));\n"
       << "                atomicAdd(_pg.v[0u], uint64_t(live));\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "    barrier();\n"
       << "    for (uint k = lid; k < sm_mesh_live_cnt; k += " << wg_threads << "u) {\n"
       << "        uint out_p = sm_mesh_base_prim + k;\n"
       << "        if (out_p >= sm_gs.max_out_prims) continue;\n"
       << "        uint p = sm_mesh_live_idx[k];\n";
    if (meta.out_topo == 0u) {
        ss << "        uvec3 idx = min(sm_mp_tri[p], uvec3(" << (meta.max_verts - 1u) << "u));\n"
           << "        uint vi_arr[3] = uint[3](idx.x, idx.y, idx.z);\n";
    } else if (meta.out_topo == 3u) {
        ss << "        uvec2 idx = min(sm_mp_line[p], uvec2(" << (meta.max_verts - 1u) << "u));\n"
           << "        uint vi_arr[2] = uint[2](idx.x, idx.y);\n";
    } else {
        ss << "        uint idx = min(sm_mp_pt[p], " << (meta.max_verts - 1u) << "u);\n"
           << "        uint vi_arr[1] = uint[1](idx);\n";
    }
    ss << "        for (uint c = 0u; c < " << vpp << "u; ++c) {\n"
       << "            uint vi = vi_arr[c];\n"
       << "            uint base = (out_p * " << vpp << "u + c) * sm_gs.gs_stride_vec4;\n"
       << "            sm_gs_verts[base + 0u] = sm_mv[vi].sm_gl_Position;\n";
    if (out_stride > 1u) {
        ss << "            for (uint s = 1u; s < sm_gs.gs_stride_vec4; ++s) sm_gs_verts[base + s] = vec4(0.0);\n";
    }
    const char* comps_m = "xyzw";
    for (const auto& io : outputs) {
        uint32_t elems = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
        bool is_2d = (io.num_array_dims >= 2);
        std::string idx_expr = io.is_perprim ? "p" : "vi";
        for (uint32_t a = 0; a < elems; ++a) {
            uint32_t loc = io.location + a;
            if (loc >= SM_MAX_VARYINGS) continue;
            uint32_t off = 1u + loc;
            std::string src = is_2d ? (io.name + "[" + idx_expr + "][" + std::to_string(a) + "]")
                                    : (io.name + "[" + idx_expr + "]");
            if (io.component == 0 && io.vecsize == 4) {
                ss << "            sm_gs_verts[base + " << off << "u] = " << pack_varying_to_vec4(src, io.basetype, io.vecsize) << ";\n";
            } else {
                std::string sw = ".";
                for (uint32_t ci = 0; ci < io.vecsize && (io.component + ci) < 4; ++ci) sw += comps_m[io.component + ci];
                ss << "            sm_gs_verts[base + " << off << "u]" << sw << " = " << pack_varying_to_vec4(src, io.basetype, io.vecsize) << swiz(io.vecsize) << ";\n";
            }
        }
    }
    if (writes_clip || writes_cull) {
        sm_emit_pack_clip_cull(ss, "            ", "sm_gs_verts[base + 13u]", "sm_gs_verts[base + 14u]",
                               "sm_mv[vi].sm_gl_ClipDistance", "sm_mv[vi].sm_gl_CullDistance", clip_cnt, cull_cnt);
    }
    if (writes_ps)      ss << "            sm_gs_verts[base + 15u].w = clamp(sm_mv[vi].sm_gl_PointSize, 1.0, 2048.0);\n";
    if (writes_prim_id) ss << "            sm_gs_verts[base + 15u].z = intBitsToFloat(sm_mp[p].sm_gl_PrimitiveID);\n";
    if (writes_vrs)     ss << "            sm_gs_verts[base + 15u].y = uintBitsToFloat(uint(sm_mp[p].sm_gl_PrimitiveShadingRate));\n";
    ss << "        }\n"
       << "    }\n"
       << "}\n";
    return compile_glsl_to_spv(ss.str(), "mesh", out_comp_spv, err);
}

struct SmFusedVsQuadInput {
    const std::vector<uint32_t>* vs_spv = nullptr;
    const SmVertexInputState*    vtx_in = nullptr;
    bool                         enable_direct_storage = false;
};

struct SmMode5LowerInput {
    const std::vector<SmBindlessSlot>* pinned_bl_slots = nullptr;
    bool                               pinned_batched_push = false;
    const SmDynUboDesc*                pinned_dyn_ubo = nullptr;
    uint32_t                           target_mode = 5u; // 4u = dedicated Mode-4, 5u = dedicated Mode-5
};

// Wave 2B-2: Exact In-Process SPIR-V Dead-Output Backward Slicing for Mode 5 Alpha-Test!
// Strips OpStore instructions targeting write-only color Output variables (keeping BuiltIn FragDepth,
// OpKill, OpDemoteToHelperInvocation, OpTerminateInvocation, and all control flow 100% intact),
// then runs spvtools::Optimizer (Inline + SSA + AggressiveDCE + DeadBranchElim) BEFORE SPIRV-Cross.
// Because OpImageSampleImplicitLod is pure in SPIR-V (unlike post-lowered subgroupQuadBroadcast!),
// spirv-opt provably deletes 100% of dead G-Buffer normal/roughness/detail textures, PBR math, and
// unused varying loads while preserving bit-exact alpha-test discard predicates!
static bool sm_slice_spirv_for_alpha_test(const std::vector<uint32_t>& in_spv,
                                          std::vector<uint32_t>& out_spv) {
#if SM_HAS_SPV_OPT
    if (in_spv.size() < 5 || in_spv[0] != 0x07230203u) return false;
    std::unordered_set<uint32_t> builtin_vars;
    std::unordered_set<uint32_t> out_vars;
    std::unordered_map<uint32_t, uint32_t> ptr_root;
    bool has_kill_op = false;
    for (size_t p = 5; p < in_spv.size(); ) {
        uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > in_spv.size()) return false;
        if (op == 71u && wc >= 4 && in_spv[p + 2] == 11u) { // OpDecorate BuiltIn
            builtin_vars.insert(in_spv[p + 1]);
        } else if (op == 59u && wc >= 4 && in_spv[p + 3] == 3u) { // OpVariable StorageClassOutput
            out_vars.insert(in_spv[p + 2]);
        } else if (op == 252u || op == 5380u || op == 4416u) { // OpKill / OpDemoteToHelperInvocation(EXT) / OpTerminateInvocation
            has_kill_op = true;
        }
        p += wc;
    }
    if (!has_kill_op) return false;
    for (uint32_t bv : builtin_vars) out_vars.erase(bv);
    if (out_vars.empty()) return false;
    for (uint32_t ov : out_vars) ptr_root[ov] = ov;

    // Fixed-point pointer alias propagation (AccessChain / CopyObject)
    bool changed = true;
    for (int iter = 0; iter < 8 && changed; ++iter) {
        changed = false;
        for (size_t p = 5; p < in_spv.size(); ) {
            uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
            if ((op == 65u || op == 66u || op == 67u || op == 70u || op == 83u) && wc >= 4) {
                uint32_t res = in_spv[p + 2];
                uint32_t base = in_spv[p + 3];
                auto it = ptr_root.find(base);
                if (it != ptr_root.end() && ptr_root.find(res) == ptr_root.end()) {
                    ptr_root[res] = it->second;
                    changed = true;
                }
            }
            p += wc;
        }
    }

    // Fail-closed safety check: never strip an Output var that is ever loaded or passed to a function/phi/select/copy
    std::unordered_set<uint32_t> unsafe_out;
    for (size_t p = 5; p < in_spv.size(); ) {
        uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == 61u && wc >= 4) { // OpLoad
            auto it = ptr_root.find(in_spv[p + 3]);
            if (it != ptr_root.end()) unsafe_out.insert(it->second);
        } else if (op == 57u && wc >= 5) { // OpFunctionCall args
            for (uint32_t k = 4; k < wc; ++k) {
                auto it = ptr_root.find(in_spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        } else if ((op == 63u || op == 64u) && wc >= 3) { // OpCopyMemory / Sized
            for (uint32_t k = 1; k <= 2; ++k) {
                auto it = ptr_root.find(in_spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        } else if ((op == 245u || op == 169u) && wc >= 4) { // OpPhi / OpSelect
            for (uint32_t k = 3; k < wc; ++k) {
                auto it = ptr_root.find(in_spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        }
        p += wc;
    }

    std::vector<uint32_t> stripped = in_spv;
    uint32_t n_noped = 0u;
    for (size_t p = 5; p < stripped.size(); ) {
        uint32_t w0 = stripped[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == 62u && wc >= 3) { // OpStore %ptr %obj
            auto it = ptr_root.find(stripped[p + 1]);
            if (it != ptr_root.end() && unsafe_out.find(it->second) == unsafe_out.end()) {
                for (uint32_t k = 0; k < wc; ++k) stripped[p + k] = 0x00010000u; // OpNop (1 word)
                n_noped++;
            }
        }
        p += wc;
    }
    if (n_noped == 0u) return false;

    spvtools::Optimizer opt((in_spv[1] >= 0x00010600u) ? SPV_ENV_VULKAN_1_3 : SPV_ENV_VULKAN_1_2);
    opt.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char*) {});
    opt.RegisterPass(spvtools::CreateInlineExhaustivePass());
    opt.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
    opt.RegisterPass(spvtools::CreateLocalAccessChainConvertPass());
    opt.RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    opt.RegisterPass(spvtools::CreateLocalSingleStoreElimPass());
    opt.RegisterPass(spvtools::CreateSSARewritePass());
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass());
    opt.RegisterPass(spvtools::CreateDeadBranchElimPass());
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass());

    spvtools::OptimizerOptions opt_opts;
    opt_opts.set_run_validator(false); // DXVK hoists OpSampledImage across blocks; spirv-val rejects it, spirv-opt handles it cleanly
    std::vector<uint32_t> sliced;
    if (!opt.Run(stripped.data(), stripped.size(), &sliced, opt_opts) || sliced.size() < 5 || sliced[0] != 0x07230203u)
        return false;
    bool still_has_kill = false;
    for (size_t p = 5; p < sliced.size(); ) {
        uint32_t w0 = sliced[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > sliced.size()) return false;
        if (op == 252u || op == 5380u || op == 4416u) { still_has_kill = true; break; }
        p += wc;
    }
    if (!still_has_kill) return false;
    static const bool kSliceDiag = (getenv("SMRAST_PERF_DIAG") != nullptr);
    if (kSliceDiag) {
        fprintf(stderr, "[SmSliceM5] sliced %zu -> %zu words (noped=%u)\n", in_spv.size(), sliced.size(), n_noped);
    }
    out_spv.swap(sliced);
    return true;
#else
    (void)in_spv; (void)out_spv;
    return false;
#endif
}

// Wave 3B-0: Exact In-Process SPIR-V Dead-MRT Output Slicing!
// Strips OpStore instructions targeting write-only color Output variables whose pipeline colorWriteMask == 0
// (or attachment slot >= colorAttachmentCount / VK_FORMAT_UNDEFINED), then runs spvtools::Optimizer DCE BEFORE
// SPIRV-Cross. Eliminates dead texture samples, dead subgroupQuadBroadcast derivatives, dead PBR math, AND dead
// need_dyn_fmt (33 formats + sRGB LUT) -> slashes 255-reg / 156 KB / 24 KB SMEM spills with 100% bit-exactness!
static bool sm_slice_spirv_dead_mrt(const std::vector<uint32_t>& in_spv,
                                    const SmFsCompileHints& hints,
                                    std::vector<uint32_t>& out_spv) {
#if SM_HAS_SPV_OPT
    static const bool kNoDeadMrtSlice = (getenv("SMRAST_NO_DEAD_MRT_SLICE") != nullptr);
    if (kNoDeadMrtSlice || in_spv.size() < 5 || in_spv[0] != 0x07230203u) return false;
    bool any_zero_wm = false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
        if ((hints.write_mask[r] & 0xFu) == 0u) { any_zero_wm = true; break; }
    }
    if (!any_zero_wm) return false;

    std::unordered_set<uint32_t> builtin_vars;
    std::unordered_set<uint32_t> scalar_or_vec_types;
    std::unordered_map<uint32_t, uint32_t> ptr_pointee;
    std::unordered_map<uint32_t, uint32_t> var_loc;
    std::unordered_map<uint32_t, uint32_t> out_var_type;
    for (size_t p = 5; p < in_spv.size(); ) {
        uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > in_spv.size()) return false;
        if (op == 21u || op == 22u || op == 23u) { // OpTypeInt / OpTypeFloat / OpTypeVector
            scalar_or_vec_types.insert(in_spv[p + 1]);
        } else if (op == 32u && wc >= 4) { // OpTypePointer
            ptr_pointee[in_spv[p + 1]] = in_spv[p + 3];
        } else if (op == 71u && wc >= 4 && in_spv[p + 2] == 11u) { // OpDecorate BuiltIn
            builtin_vars.insert(in_spv[p + 1]);
        } else if (op == 71u && wc >= 4 && in_spv[p + 2] == 30u) { // OpDecorate Location
            var_loc[in_spv[p + 1]] = in_spv[p + 3];
        } else if (op == 59u && wc >= 4 && in_spv[p + 3] == 3u) { // OpVariable StorageClassOutput
            out_var_type[in_spv[p + 2]] = in_spv[p + 1];
        }
        p += wc;
    }

    std::unordered_map<uint32_t, uint32_t> ptr_root;
    for (const auto& kv : out_var_type) {
        uint32_t vid = kv.first;
        if (builtin_vars.count(vid)) continue;
        auto lit = var_loc.find(vid);
        if (lit == var_loc.end() || lit->second >= SM_MAX_MRT) continue;
        if ((hints.write_mask[lit->second] & 0xFu) != 0u) continue;
        auto pit = ptr_pointee.find(kv.second);
        if (pit == ptr_pointee.end() || !scalar_or_vec_types.count(pit->second)) continue; // fail-closed on array/struct outputs
        ptr_root[vid] = vid;
    }
    if (ptr_root.empty()) return false;

    bool changed = true;
    for (int iter = 0; iter < 8 && changed; ++iter) {
        changed = false;
        for (size_t p = 5; p < in_spv.size(); ) {
            uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
            if ((op == 65u || op == 66u || op == 67u || op == 70u || op == 83u) && wc >= 4) {
                uint32_t res = in_spv[p + 2];
                uint32_t base = in_spv[p + 3];
                auto it = ptr_root.find(base);
                if (it != ptr_root.end() && ptr_root.find(res) == ptr_root.end()) {
                    ptr_root[res] = it->second;
                    changed = true;
                }
            }
            p += wc;
        }
    }

    std::unordered_set<uint32_t> unsafe_out;
    for (size_t p = 5; p < in_spv.size(); ) {
        uint32_t w0 = in_spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == 61u && wc >= 4) {
            auto it = ptr_root.find(in_spv[p + 3]);
            if (it != ptr_root.end()) unsafe_out.insert(it->second);
        } else if (op == 57u && wc >= 5) {
            for (uint32_t k = 4; k < wc; ++k) {
                auto it = ptr_root.find(in_spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        } else if ((op == 63u || op == 64u) && wc >= 3) {
            for (uint32_t k = 1; k <= 2; ++k) {
                auto it = ptr_root.find(in_spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        } else if ((op == 245u || op == 169u) && wc >= 4) {
            for (uint32_t k = 3; k < wc; ++k) {
                auto it = ptr_root.find(in_spv[p + k]);
                if (it != ptr_root.end()) unsafe_out.insert(it->second);
            }
        }
        p += wc;
    }

    std::vector<uint32_t> stripped = in_spv;
    uint32_t n_noped = 0u;
    for (size_t p = 5; p < stripped.size(); ) {
        uint32_t w0 = stripped[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (op == 62u && wc >= 3) {
            auto it = ptr_root.find(stripped[p + 1]);
            if (it != ptr_root.end() && unsafe_out.find(it->second) == unsafe_out.end()) {
                for (uint32_t k = 0; k < wc; ++k) stripped[p + k] = 0x00010000u;
                n_noped++;
            }
        }
        p += wc;
    }
    if (n_noped == 0u) return false;

    spvtools::Optimizer opt((in_spv[1] >= 0x00010600u) ? SPV_ENV_VULKAN_1_3 : SPV_ENV_VULKAN_1_2);
    opt.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char*) {});
    opt.RegisterPass(spvtools::CreateInlineExhaustivePass());
    opt.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
    opt.RegisterPass(spvtools::CreateLocalAccessChainConvertPass());
    opt.RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    opt.RegisterPass(spvtools::CreateLocalSingleStoreElimPass());
    opt.RegisterPass(spvtools::CreateSSARewritePass());
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass());
    opt.RegisterPass(spvtools::CreateDeadBranchElimPass());
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass());

    spvtools::OptimizerOptions opt_opts;
    opt_opts.set_run_validator(false);
    std::vector<uint32_t> sliced;
    if (!opt.Run(stripped.data(), stripped.size(), &sliced, opt_opts) || sliced.size() < 5 || sliced[0] != 0x07230203u)
        return false;
    out_spv.swap(sliced);
    return true;
#else
    (void)in_spv; (void)hints; (void)out_spv;
    return false;
#endif
}

static bool sm_lower_fragment_spirv_impl(const std::vector<uint32_t>& in_spv,
                                         const VkSpecializationInfo*,
                                         uint32_t sm_set_idx,
                                         const SmFsCompileHints& hints,
                                         std::vector<uint32_t>& out_comp_spv,
                                         std::string& err,
                                         bool* out_fs_uses_push,
                                         bool* out_fs_has_discard,
                                         bool* out_fs_writes_depth,
                                         const std::vector<SmDynUboDesc>* dyn_ubos,
                                         bool* out_fs_batched_push_ok,
                                         SmDynUboDesc* out_batched_dyn_ubo,
                                         uint32_t* out_stride_vec4,
                                         bool enable_bindless,
                                         SmFsBindlessMeta* out_bindless,
                                         bool* out_uses_flat_or_primid,
                                         const SmFusedVsQuadInput* fused_vs,
                                         SmFusedVsQuadMeta* out_fused_meta,
                                         const SmMode5LowerInput* m5_in = nullptr) {
    SmCancelDisableGuard _cancel_guard;
    const bool is_fused_vsfs = (fused_vs != nullptr && fused_vs->vs_spv != nullptr && fused_vs->vtx_in != nullptr);
    const bool is_mode4_only = (m5_in != nullptr && !is_fused_vsfs && m5_in->target_mode == 4u);
    const bool is_mode5_only = (m5_in != nullptr && !is_fused_vsfs && m5_in->target_mode == 5u);
    const bool is_ded_mode   = (is_mode4_only || is_mode5_only);
    std::vector<uint32_t> m5_sliced_spv;
    bool m5_was_sliced = false;
    if (is_mode5_only) {
        m5_was_sliced = sm_slice_spirv_for_alpha_test(in_spv, m5_sliced_spv);
    } else {
        m5_was_sliced = sm_slice_spirv_dead_mrt(in_spv, hints, m5_sliced_spv);
    }
    const std::vector<uint32_t>& eff_in_spv = m5_was_sliced ? m5_sliced_spv : in_spv;
    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    ReflectedBlock push_blk, dyn_ubo_blk;
    std::vector<ReflectedBlock> all_ubos;
    uint32_t used_sets = 0u;
    std::vector<uint64_t> fs_bindings;
    if (!decompile_spirv(eff_in_spv, glsl, inputs, outputs, err, dyn_ubos, &push_blk, &dyn_ubo_blk,
                         enable_bindless ? &all_ubos : nullptr, &used_sets,
                         &fs_bindings, nullptr)) return false;

    std::string user_exts;
    std::string body = strip_version_and_stage_io(glsl, user_exts);
    bool reads_clip_dist = (body.find("gl_ClipDistance") != std::string::npos);
    bool reads_cull_dist = (body.find("gl_CullDistance") != std::string::npos);
    bool uses_frag_depth = (body.find("gl_FragDepth") != std::string::npos);

    uint32_t fs_req_stride = 2u;
    if (reads_clip_dist || reads_cull_dist) {
        fs_req_stride = SM_VERT_STRIDE_VEC4;
    } else {
        uint32_t max_slot = 1u;
        for (const auto& io : inputs) {
            uint32_t elems = io.is_pervertex
                ? ((io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : std::max(1u, io.columns))
                : ((io.array_size > 0) ? io.array_size : std::max(1u, io.columns));
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc < SM_MAX_VARYINGS) max_slot = std::max(max_slot, 2u + loc);
            }
        }
        fs_req_stride = std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, max_slot));
    }
    if (out_stride_vec4) *out_stride_vec4 = fs_req_stride;

    // v1.8 1-Dispatch Fused VS+FS Quad: decompile & validate VS with guaranteed 0 symbol/binding collisions!
    std::string vs_user_exts, vs_body;
    std::vector<ReflectedIO> vs_inputs, vs_outputs;
    SmFusedVsQuadMeta fmeta{};
    uint32_t fused_stride = fs_req_stride;
    if (is_fused_vsfs) {
        if (reads_clip_dist || reads_cull_dist || hints.alpha_to_one || hints.has_discard_rects ||
            hints.has_adv_blend || hints.has_wave_a2_m4 || hints.has_vrs) return false;
        if (body.find("gl_BaryCoord") != std::string::npos || body.find("gl_FullyCovered") != std::string::npos ||
            body.find("gl_ShadingRate") != std::string::npos || body.find("InvocationInterlock") != std::string::npos) return false;
        if (!sm_spirv_vs_fused_quad_safe(*fused_vs->vs_spv)) return false;
        for (const auto& io : inputs)  if (io.basetype == SPVC_BASETYPE_STRUCT || io.is_pervertex) return false;
        for (const auto& io : outputs) if (io.basetype == SPVC_BASETYPE_STRUCT) return false;
        std::string vs_glsl;
        std::vector<uint64_t> vs_bindings;
        if (!decompile_spirv(*fused_vs->vs_spv, vs_glsl, vs_inputs, vs_outputs, err,
                             nullptr, nullptr, nullptr, nullptr, nullptr, &vs_bindings, "smv_")) return false;
        for (const auto& io : vs_inputs)  if (io.basetype == SPVC_BASETYPE_STRUCT || io.array_size > 0u) return false;
        for (const auto& io : vs_outputs) if (io.basetype == SPVC_BASETYPE_STRUCT) return false;
        // Reject overlapping push constants or overlapping (set, binding) between VS and FS
        bool fs_has_push = (glsl.find("push_constant") != std::string::npos);
        bool vs_has_push = (vs_glsl.find("push_constant") != std::string::npos);
        if (fs_has_push && vs_has_push) return false;
        for (uint64_t vb : vs_bindings) {
            for (uint64_t fb : fs_bindings) {
                if (vb == fb) return false;
            }
        }
        vs_body = strip_version_and_stage_io(vs_glsl, vs_user_exts);
        if (vs_body.find("gl_PointSize") != std::string::npos ||
            vs_body.find("gl_ClipDistance") != std::string::npos ||
            vs_body.find("gl_CullDistance") != std::string::npos ||
            vs_body.find("gl_Layer") != std::string::npos ||
            vs_body.find("gl_ViewportIndex") != std::string::npos) return false;
        // Map distinct vertex bindings used by VS inputs -> slots 0..1 (bail if > 2 VBs)
        for (const auto& io : vs_inputs) {
            uint32_t ncols = std::max(1u, io.columns);
            uint32_t loc_step = (io.basetype == SPVC_BASETYPE_FP64 && io.vecsize >= 3u) ? 2u : 1u;
            for (uint32_t col = 0; col < ncols; ++col) {
                uint32_t target_loc = io.location + col * loc_step;
                const VkVertexInputAttributeDescription* found = nullptr;
                for (const auto& a : fused_vs->vtx_in->attrs) {
                    if (a.location == target_loc) { found = &a; break; }
                }
                if (!found) continue;
                if (found->binding >= SM_MAX_VTX_BINDINGS) return false;
                int slot = -1;
                for (uint8_t k = 0; k < fmeta.vb_count; ++k) {
                    if (fmeta.vb_binds[k] == (uint8_t)found->binding) { slot = k; break; }
                }
                if (slot < 0) {
                    if (fmeta.vb_count >= 2u) return false;
                    slot = fmeta.vb_count++;
                    fmeta.vb_binds[slot] = (uint8_t)found->binding;
                }
                uint32_t attr_end = (found->offset & ~3u) + sm_vk_vtx_attr_words(found->format) * 4u + ((found->offset & 3u) ? 4u : 0u);
                if (attr_end > fmeta.vb_min_elem_bytes[slot]) fmeta.vb_min_elem_bytes[slot] = attr_end;
            }
        }
        vs_body = replace_ident(vs_body, "gl_Position", "sm_gl_Position");
        vs_body = replace_ident(vs_body, "gl_VertexIndex", "sm_vidx");
        vs_body = replace_ident(vs_body, "gl_VertexID", "sm_vidx");
        vs_body = replace_ident(vs_body, "gl_InstanceIndex", "sm_iidx");
        vs_body = replace_ident(vs_body, "gl_InstanceID", "sm_iidx");
        vs_body = replace_ident(vs_body, "gl_BaseVertex", "sm_base_vertex");
        vs_body = replace_ident(vs_body, "gl_BaseVertexARB", "sm_base_vertex");
        vs_body = replace_ident(vs_body, "gl_BaseInstance", "sm_base_instance");
        vs_body = replace_ident(vs_body, "gl_BaseInstanceARB", "sm_base_instance");
        vs_body = replace_ident(vs_body, "gl_DrawID", "int(sm_fs.qv_draw_id)");
        vs_body = replace_ident(vs_body, "gl_DrawIDARB", "int(sm_fs.qv_draw_id)");
        vs_body = replace_ident(vs_body, "gl_ViewIndex", "int(sm_fs.view_index)");
        vs_body = std::regex_replace(vs_body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_vs_main()");
        fmeta.stride_vec4 = fused_stride;
        if (out_fused_meta) *out_fused_meta = fmeta;
    }

    if (out_fs_uses_push) *out_fs_uses_push = (glsl.find("push_constant") != std::string::npos);
    if (out_fs_batched_push_ok) *out_fs_batched_push_ok = false;
    if (out_batched_dyn_ubo) out_batched_dyn_ubo->dyn_slot = 0xFFFFFFFFu;
    if (out_bindless) {
        out_bindless->bindless_ok = false;
        out_bindless->used_set_mask = used_sets;
        out_bindless->bindless_set_mask = 0u;
        out_bindless->used_bindings = fs_bindings;
        std::sort(out_bindless->used_bindings.begin(), out_bindless->used_bindings.end());
        out_bindless->used_bindings.erase(
            std::unique(out_bindless->used_bindings.begin(), out_bindless->used_bindings.end()),
            out_bindless->used_bindings.end());
        out_bindless->has_used_bindings = true;
        out_bindless->slots.clear();
    }

    body = replace_ident(body, "gl_FragCoord", "sm_gl_FragCoord");
    body = replace_ident(body, "gl_FrontFacing", "sm_gl_FrontFacing");
    body = replace_ident(body, "gl_FragDepth", "sm_gl_FragDepth");
    body = replace_ident(body, "gl_HelperInvocation", "sm_gl_HelperInvocation");
    body = std::regex_replace(body, std::regex(R"(\bhelperInvocationEXT\s*\(\s*\))"), "sm_gl_HelperInvocation");
    body = replace_ident(body, "gl_SampleMask", "sm_gl_SampleMask");
    body = replace_ident(body, "gl_SampleMaskIn", "sm_gl_SampleMaskIn");
    body = replace_ident(body, "gl_SampleID", "sm_gl_SampleID");
    body = replace_ident(body, "gl_SamplePosition", "sm_gl_SamplePosition");
    body = replace_ident(body, "gl_Layer", "sm_gl_Layer");
    body = replace_ident(body, "gl_ViewportIndex", "sm_gl_ViewportIndex");
    body = replace_ident(body, "gl_PrimitiveID", "sm_gl_PrimitiveID");
    body = replace_ident(body, "gl_ClipDistance", "sm_gl_ClipDistance");
    body = replace_ident(body, "gl_CullDistance", "sm_gl_CullDistance");
    body = replace_ident(body, "gl_PointCoord", "vec2(0.5)");
    body = replace_ident(body, "gl_ViewIndex", "int(sm_fs.view_index)");
    body = replace_ident(body, "gl_BaryCoordKHR", "sm_gl_BaryCoord");
    body = replace_ident(body, "gl_BaryCoordEXT", "sm_gl_BaryCoord");
    body = replace_ident(body, "gl_BaryCoordNV", "sm_gl_BaryCoord");
    body = replace_ident(body, "gl_BaryCoordNoPerspKHR", "sm_gl_BaryCoordNoPersp");
    body = replace_ident(body, "gl_BaryCoordNoPerspEXT", "sm_gl_BaryCoordNoPersp");
    body = replace_ident(body, "gl_BaryCoordNoPerspNV", "sm_gl_BaryCoordNoPersp");
    body = replace_ident(body, "gl_FullyCoveredEXT", "sm_gl_FullyCoveredEXT");
    body = replace_ident(body, "gl_FragFullyCoveredNV", "sm_gl_FullyCoveredEXT");
    body = replace_ident(body, "gl_ShadingRateEXT", "sm_gl_ShadingRateEXT");
    body = std::regex_replace(body, std::regex(R"(\b(?:SPIRV_Cross_)?beginInvocationInterlock(?:ARB|NV)?\s*\(\s*\)\s*;)"),
                              "{ memoryBarrierBuffer(); memoryBarrierImage(); }");
    body = std::regex_replace(body, std::regex(R"(\b(?:SPIRV_Cross_)?endInvocationInterlock(?:ARB|NV)?\s*\(\s*\)\s*;)"),
                              "{ memoryBarrierBuffer(); memoryBarrierImage(); }");
    body = std::regex_replace(body, std::regex(R"(\bbeginFragmentShaderOrderingINTEL\s*\(\s*\)\s*;)"),
                              "{ memoryBarrierBuffer(); memoryBarrierImage(); }");
    body = replace_ident(body, "dFdx", "sm_dFdx");
    body = replace_ident(body, "dFdy", "sm_dFdy");
    body = replace_ident(body, "dFdxFine", "sm_dFdxFine");
    body = replace_ident(body, "dFdyFine", "sm_dFdyFine");
    body = replace_ident(body, "dFdxCoarse", "sm_dFdx");
    body = replace_ident(body, "dFdyCoarse", "sm_dFdy");
    body = replace_ident(body, "fwidth", "sm_fwidth");
    body = replace_ident(body, "fwidthFine", "sm_fwidthFine");
    body = replace_ident(body, "fwidthCoarse", "sm_fwidth");
    body = rewrite_texture_calls(body);
    body = std::regex_replace(body, std::regex(R"(\bdemote\s*;)"), "{ sm_discarded = true; sm_gl_HelperInvocation = true; }");
    body = std::regex_replace(body, std::regex(R"(\bdiscard\s*;)"), "{ sm_discarded = true; sm_gl_HelperInvocation = true; }");
    bool has_discard = (body.find("sm_discarded = true;") != std::string::npos) || hints.line_stipple || hints.has_discard_rects;
    if (out_fs_has_discard)  *out_fs_has_discard  = has_discard;
    if (out_fs_writes_depth) *out_fs_writes_depth = uses_frag_depth;
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_fs_main()");

    // v0.8/v1.3 Per-Draw Push-Constant, Dynamic-UBO, and Cross-Material Bindless + BDA Lowering!
    std::string push_init_code, dyn_ubo_init_code, bindless_ubo_init_code;
    bool allow_bpush = !is_fused_vsfs && (!is_ded_mode || m5_in->pinned_batched_push);
    bool batched_push = allow_bpush ? rewrite_block_to_ssbo_unpack(
        body, push_blk, true, "SmBatchPushStruct", "sm_bp_raw",
        "(sm_fs.batch_push_base + sm_draw_id) * 32u", push_init_code) : false;
    if (out_fs_batched_push_ok) *out_fs_batched_push_ok = batched_push;

    bool use_bindless_set = false;
    bool use_bindless_bda = false;
    bool use_bl_img3d = false;
    bool use_bl_cube = false;
    bool use_bl_cubearr = false;
    bool use_bl_uimg3d = false;
    bool use_bl_uimg2d = false;
    bool use_bl_img2darr = false;
    bool use_bl_tbuf_k[3] = {false, false, false};
    static const bool kNoBlExtFs = (getenv("SMRAST_NO_BL_EXT") != nullptr);
    uint32_t bl_res_cnt = 0u, bl_ubo_cnt = 0u;
    std::vector<SmBindlessSlot> bl_slots;
    const std::vector<SmBindlessSlot>* pinned_bl = (is_ded_mode && m5_in->pinned_bl_slots) ? m5_in->pinned_bl_slots : nullptr;
    if (enable_bindless && sm_set_idx < 15u) {
        // 1. Check if any user-defined function takes a sampler/texture/texelBuffer formal parameter (safe guard!)
        bool has_fn_sampler_param = std::regex_search(body, std::regex(R"(\([^)]*\b(?:sampler2D|texture2DArray|texture2D|utexture2D|texture3D|utexture3D|textureCubeArray|textureCube|sampler|samplerBuffer|usamplerBuffer|isamplerBuffer)\s+[A-Za-z_])"));
        if (!has_fn_sampler_param) {
            std::regex re_res_decl(R"(^\s*layout\s*\(\s*set\s*=\s*(\d+)\s*,\s*binding\s*=\s*(\d+)\s*\)\s*uniform\s+(?:(?:highp|mediump|lowp)\s+)?(sampler2D|texture2DArray|texture2D|utexture2D|texture3D|utexture3D|textureCubeArray|textureCube|sampler|samplerBuffer|usamplerBuffer|isamplerBuffer)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;\s*$)");
            std::istringstream iss_bl(body);
            std::ostringstream oss_bl;
            std::string ln;
            std::vector<std::pair<std::string, std::string>> replacements;
            while (std::getline(iss_bl, ln)) {
                std::smatch m;
                if ((pinned_bl != nullptr || bl_res_cnt < SM_BINDLESS_MAX_RES) && std::regex_match(ln, m, re_res_decl)) {
                    uint32_t s = (uint32_t)std::strtoul(m[1].str().c_str(), nullptr, 10);
                    uint32_t b = (uint32_t)std::strtoul(m[2].str().c_str(), nullptr, 10);
                    std::string ty = m[3].str();
                    std::string nm = m[4].str();
                    bool is_tb = (ty == "samplerBuffer" || ty == "usamplerBuffer" || ty == "isamplerBuffer");
                    bool is_ext_tex = (ty == "utexture3D" || ty == "utexture2D" || ty == "texture2DArray");
                    if (s < 8u && (!is_tb || hints.enable_tbuf) && (!is_ext_tex || !kNoBlExtFs)) {
                        uint32_t assigned_slot = 0xFFFFFFFFu;
                        if (pinned_bl) {
                            for (const auto& ps : *pinned_bl) {
                                if (ps.kind != SM_BL_UBO_BDA && ps.kind != SM_BL_SSBO_BDA && ps.set == s && ps.binding == b) {
                                    assigned_slot = ps.slot_idx;
                                    break;
                                }
                            }
                        } else {
                            assigned_slot = bl_res_cnt++;
                        }
                        if (assigned_slot != 0xFFFFFFFFu) {
                            SmBindlessSlot sl;
                            sl.set = s; sl.binding = b; sl.slot_idx = assigned_slot;
                            std::string arr;
                            if (ty == "sampler2D")             { sl.kind = SM_BL_COMBINED_2D; arr = "sm_bl_tex2d"; }
                            else if (ty == "texture2D")        { sl.kind = SM_BL_IMG_2D;      arr = "sm_bl_img2d"; }
                            else if (ty == "utexture2D")       { sl.kind = SM_BL_UIMG_2D;     arr = "sm_bl_uimg2d"; use_bl_uimg2d = true; }
                            else if (ty == "texture3D")        { sl.kind = SM_BL_IMG_3D;      arr = "sm_bl_img3d"; use_bl_img3d = true; }
                            else if (ty == "utexture3D")       { sl.kind = SM_BL_UIMG_3D;     arr = "sm_bl_uimg3d"; use_bl_uimg3d = true; }
                            else if (ty == "texture2DArray")   { sl.kind = SM_BL_IMG_2DARR;   arr = "sm_bl_img2darr"; use_bl_img2darr = true; }
                            else if (ty == "textureCubeArray") { sl.kind = SM_BL_IMG_CUBEARR; arr = "sm_bl_cubearr"; use_bl_cubearr = true; }
                            else if (ty == "textureCube")      { sl.kind = SM_BL_IMG_CUBE;    arr = "sm_bl_cube";  use_bl_cube = true; }
                            else if (ty == "samplerBuffer")    { sl.kind = SM_BL_TBUF_F;      arr = "sm_bl_ftbuf"; use_bl_tbuf_k[0] = true; }
                            else if (ty == "usamplerBuffer")   { sl.kind = SM_BL_TBUF_U;      arr = "sm_bl_utbuf"; use_bl_tbuf_k[1] = true; }
                            else if (ty == "isamplerBuffer")   { sl.kind = SM_BL_TBUF_I;      arr = "sm_bl_itbuf"; use_bl_tbuf_k[2] = true; }
                            else                               { sl.kind = SM_BL_SAMPLER;     arr = "sm_bl_samp";  }
                            bl_slots.push_back(sl);
                            replacements.push_back({nm, arr + "[nonuniformEXT(sm_bl_mat[sm_bl_mat_base + " + std::to_string(sl.slot_idx) + "u])]"});
                            oss_bl << "// bindless promoted: " << ty << " " << nm << " (set=" << s << ", binding=" << b << ")\n";
                            continue;
                        }
                    }
                }
                oss_bl << ln << "\n";
            }
            if (!replacements.empty()) {
                body = oss_bl.str();
                auto replace_var_ident = [](const std::string& src, const std::string& id, const std::string& rep) {
                    auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
                    std::string out; out.reserve(src.size() + 256);
                    size_t pos = 0;
                    while (pos < src.size()) {
                        size_t f = src.find(id, pos);
                        if (f == std::string::npos) { out.append(src, pos, std::string::npos); break; }
                        bool lb = (f == 0) || (!is_id(src[f - 1]) && src[f - 1] != '.');
                        bool rb = (f + id.size() == src.size()) || !is_id(src[f + id.size()]);
                        if (lb && rb) { out.append(src, pos, f - pos); out.append(rep); pos = f + id.size(); }
                        else          { out.append(src, pos, f - pos + 1); pos = f + 1; }
                    }
                    return out;
                };
                for (const auto& kv : replacements) body = replace_var_ident(body, kv.first, kv.second);
                use_bindless_set = true;
            }
        }
        // 2. Promote up to SM_BINDLESS_MAX_UBOS (8) UBOs (static OR dynamic, bounds-checked!) to 64-bit BDA pointers!
        for (const auto& ub : all_ubos) {
            if (ub.set >= 8u) continue;
            uint32_t ubo_slot = bl_ubo_cnt;
            if (pinned_bl) {
                ubo_slot = 0xFFFFFFFFu;
                for (const auto& ps : *pinned_bl) {
                    if (ps.kind == SM_BL_UBO_BDA && ps.set == ub.set && ps.binding == ub.binding) {
                        ubo_slot = ps.slot_idx;
                        break;
                    }
                }
                if (ubo_slot == 0xFFFFFFFFu) continue;
            } else if (bl_ubo_cnt >= SM_BINDLESS_MAX_UBOS) {
                continue;
            }
            std::string uinit;
            uint32_t min_bytes = 0u;
            bool ok = rewrite_ubo_to_bda_ref(body, ub, ubo_slot, uinit, min_bytes);
            if (!ok && ub.batchable) {
                min_bytes = (uint32_t)ub.byte_size;
                std::string pre = "SmBdaU32 _ub" + std::to_string(ubo_slot) +
                                  " = SmBdaU32(packUint2x32(uvec2(sm_bl_mat[sm_bl_mat_base + " + std::to_string(16u + ubo_slot) +
                                  "u], sm_bl_mat[sm_bl_mat_base + " + std::to_string(24u + ubo_slot) + "u])));";
                ok = rewrite_block_to_ssbo_unpack(body, ub, false,
                                                  "SmBlUboStruct" + std::to_string(ubo_slot),
                                                  "_ub" + std::to_string(ubo_slot) + ".w",
                                                  "0u", uinit, pre);
            }
            if (ok) {
                SmBindlessSlot sl;
                sl.kind = SM_BL_UBO_BDA;
                sl.set = ub.set; sl.binding = ub.binding; sl.dyn_slot = ub.dyn_slot;
                sl.slot_idx = ubo_slot;
                if (!pinned_bl) bl_ubo_cnt++;
                sl.min_bytes = min_bytes;
                bl_slots.push_back(sl);
                bindless_ubo_init_code += uinit;
                use_bindless_set = true;
                use_bindless_bda = true;
            }
        }
        // 2b. Wave 3I-1: Promote readonly SSBOs (e.g. DXVK StructuredBuffer `t15`) to 64-bit BDA pointers!
        if (!kNoBlExtFs &&
            rewrite_readonly_ssbos_to_bda_ref(body, dyn_ubos, pinned_bl, bl_ubo_cnt, bl_slots, bindless_ubo_init_code)) {
            use_bindless_set = true;
            use_bindless_bda = true;
        }
        // 3. Determine which descriptor sets are now 100% eliminated from body (zero remaining `layout(set = S, ...)`!)
        uint32_t rem_sets = 0u;
        {
            std::regex re_rem_set(R"(\blayout\s*\([^)]*\bset\s*=\s*(\d+)\b)");
            auto beg = std::sregex_iterator(body.begin(), body.end(), re_rem_set);
            auto end = std::sregex_iterator();
            for (auto it = beg; it != end; ++it) {
                uint32_t s = (uint32_t)std::strtoul((*it)[1].str().c_str(), nullptr, 10);
                if (s < 32u) rem_sets |= (1u << s);
            }
            if (g_sm_diag_en && rem_sets != 0u) {
                static std::atomic<int> diag_rem_cnt{0};
                if (diag_rem_cnt.fetch_add(1, std::memory_order_relaxed) < 24) {
                    std::istringstream iss_d(body);
                    std::string dl, summary;
                    while (std::getline(iss_d, dl)) {
                        if (dl.find("set =") != std::string::npos && dl.find("//") == std::string::npos) {
                            summary += " | " + dl;
                            if (summary.size() > 360) break;
                        }
                    }
                    fprintf(stderr, "[SmRast-DIAG-FS] used=0x%x bl=0x%x rem=0x%x (res=%u ubo=%u fn_param=%d)%s\n",
                            used_sets, used_sets & ~rem_sets, rem_sets, bl_res_cnt, bl_ubo_cnt,
                            has_fn_sampler_param ? 1 : 0, summary.c_str());
                    fflush(stderr);
                }
            }
        }
        if (out_bindless) {
            out_bindless->bindless_ok       = use_bindless_set;
            out_bindless->used_set_mask     = used_sets;
            out_bindless->bindless_set_mask = used_sets & ~rem_sets;
            out_bindless->slots             = bl_slots;
        }
    }

    bool batched_dyn_ubo = false;
    // Fallback to legacy single-buffer batched_dyn_ubo only if the dynamic UBO wasn't already promoted to BDA
    bool allow_dyn_ubo = dyn_ubo_blk.batchable &&
                         (!is_ded_mode || (m5_in->pinned_dyn_ubo && m5_in->pinned_dyn_ubo->dyn_slot != 0xFFFFFFFFu &&
                                             dyn_ubo_blk.set == m5_in->pinned_dyn_ubo->set &&
                                             dyn_ubo_blk.binding == m5_in->pinned_dyn_ubo->binding));
    if (allow_dyn_ubo) {
        bool already_bda = false;
        for (const auto& sl : bl_slots)
            if (sl.kind == SM_BL_UBO_BDA && sl.set == dyn_ubo_blk.set && sl.binding == dyn_ubo_blk.binding) already_bda = true;
        if (!already_bda) {
            batched_dyn_ubo = rewrite_block_to_ssbo_unpack(
                body, dyn_ubo_blk, false, "SmBatchDynUboStruct", "sm_dyn_raw",
                "sm_dyn_off[sm_fs.batch_push_base + sm_draw_id] >> 2u", dyn_ubo_init_code);
        }
    }
    if (batched_dyn_ubo && out_batched_dyn_ubo) {
        out_batched_dyn_ubo->set      = dyn_ubo_blk.set;
        out_batched_dyn_ubo->binding  = dyn_ubo_blk.binding;
        out_batched_dyn_ubo->dyn_slot = dyn_ubo_blk.dyn_slot;
    }

    bool uses_subpass_input = (body.find("subpassInput") != std::string::npos) ||
                              (body.find("subpassLoad") != std::string::npos);
    if (uses_subpass_input) {
        body = std::regex_replace(body, std::regex(R"(,\s*input_attachment_index\s*=\s*\d+)"), "");
        body = std::regex_replace(body, std::regex(R"(\binput_attachment_index\s*=\s*\d+\s*,\s*)"), "");
        body = std::regex_replace(body, std::regex(R"(\binput_attachment_index\s*=\s*\d+\s*)"), "");
        body = std::regex_replace(body, std::regex(R"(\bsubpassInputMS\b)"), "texture2D");
        body = std::regex_replace(body, std::regex(R"(\bisubpassInputMS\b)"), "itexture2D");
        body = std::regex_replace(body, std::regex(R"(\busubpassInputMS\b)"), "utexture2D");
        body = std::regex_replace(body, std::regex(R"(\bsubpassInput\b)"), "texture2D");
        body = std::regex_replace(body, std::regex(R"(\bisubpassInput\b)"), "itexture2D");
        body = std::regex_replace(body, std::regex(R"(\busubpassInput\b)"), "utexture2D");
        body = std::regex_replace(body, std::regex(R"(\bsubpassLoad\s*\(\s*([^,\)]+?)\s*,\s*[^\)]+\))"),
                                  "texelFetch($1, ivec2(sm_gl_FragCoord.xy), 0)");
        body = std::regex_replace(body, std::regex(R"(\bsubpassLoad\s*\(\s*([^\)]+?)\s*\))"),
                                  "texelFetch($1, ivec2(sm_gl_FragCoord.xy), 0)");
    }

    const SmShaderSemantics fs_sem = sm_analyze_fragment_spirv(in_spv);
    const bool fs_has_side_effects = fs_sem.has_side_effects();
    bool early_any_blend = false;
    std::vector<int> bacc_rts;
    if (!is_fused_vsfs && !hints.logic_op_en) {
        bool seen_rt[SM_MAX_MRT] = {};
        for (const auto& io : outputs) {
            if (io.array_size != 0 || io.index != 0 || io.location >= SM_MAX_MRT) continue;
            int rti = (int)io.location;
            if (seen_rt[rti]) continue;
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            if (kwm == 0u) continue;
            bool ben = hints.blend_en[rti];
            if (ben) early_any_blend = true;
            bool is_int_io = (io.basetype == SPVC_BASETYPE_UINT32 || io.basetype == SPVC_BASETYPE_INT32 ||
                              kfc == 11 || (kfc >= 24 && kfc <= 30));
            if (ben && !is_int_io) {
                seen_rt[rti] = true;
                bacc_rts.push_back(rti);
            }
        }
    }
    const bool fs_needs_quad_helpers =
        (body.find("sm_dFdx(") != std::string::npos) ||
        (body.find("sm_dFdy(") != std::string::npos) ||
        (body.find("sm_fwidth(") != std::string::npos) ||
        (body.find("sm_dFdxFine(") != std::string::npos) ||
        (body.find("sm_dFdyFine(") != std::string::npos) ||
        (body.find("sm_fwidthFine(") != std::string::npos) ||
        (body.find("subgroup") != std::string::npos);
    const bool is_wave_a2_shader = (hints.has_wave_a2_m4 || hints.has_adv_blend || hints.has_vrs ||
                                    fs_sem.has_fragment_interlock || fs_sem.has_post_depth_coverage);
    const bool enable_wave_a2_m4 = (!is_fused_vsfs && !is_mode5_only && !is_mode4_only && is_wave_a2_shader);
    const bool can_fused_blend_m4 = (!is_fused_vsfs && !is_mode5_only && !is_wave_a2_shader && hints.enable_fused_blend &&
                                     early_any_blend && !bacc_rts.empty() && !uses_frag_depth && !fs_has_side_effects &&
                                     !hints.logic_op_en);
    const bool can_fused_depth_m4 = (!is_fused_vsfs && !is_mode5_only && !is_wave_a2_shader && hints.enable_fused_blend &&
                                     uses_frag_depth && !fs_has_side_effects && !hints.logic_op_en);
    const bool enable_fused_blend_m4 = is_mode4_only && can_fused_blend_m4;
    const bool enable_fused_depth_m4 = is_mode4_only && can_fused_depth_m4;
    const bool enable_m4 = enable_fused_blend_m4 || enable_fused_depth_m4 || enable_wave_a2_m4;
    if (is_mode4_only && !enable_m4) {
        err = "shader not eligible for dedicated Mode-4 module";
        return false;
    }
    const bool mode5_eligible = (!is_fused_vsfs && !is_wave_a2_shader && hints.enable_fused_blend && has_discard &&
                                 !early_any_blend && !uses_frag_depth && !fs_has_side_effects &&
                                 !hints.logic_op_en && hints.depth_write_en);
    const bool enable_m5 = is_mode5_only;
    if (out_bindless) {
        out_bindless->fused_blend_ok = can_fused_blend_m4;
        out_bindless->fused_depth_ok = can_fused_depth_m4;
        out_bindless->mode5_atest_ok = mode5_eligible;
    }

    std::ostringstream ss;
    ss << "#version 460\n";
    ss << "#extension GL_ARB_gpu_shader_int64 : require\n";
    if (enable_m5) ss << "#extension GL_EXT_shader_atomic_int64 : require\n";
    ss << "#extension GL_KHR_shader_subgroup_quad : require\n";
    ss << "#extension GL_KHR_shader_subgroup_vote : require\n";
    ss << "#extension GL_KHR_shader_subgroup_ballot : require\n";
    ss << "#extension GL_KHR_shader_subgroup_arithmetic : require\n";
    if (is_mode4_only)
        ss << "#extension GL_KHR_shader_subgroup_shuffle : require\n";
    ss << "#extension GL_EXT_texture_shadow_lod : enable\n";
    if (uses_subpass_input) ss << "#extension GL_EXT_samplerless_texture_functions : require\n";
    if (use_bindless_set) ss << "#extension GL_EXT_nonuniform_qualifier : require\n";
    const bool need_qvb_bda = is_fused_vsfs && (fmeta.vb_count > 0u);
    const bool enable_pstats_bda = (!is_fused_vsfs && !is_mode4_only && !is_mode5_only && hints.enable_pstats_bda);
    if (use_bindless_bda || need_qvb_bda || enable_m4 || enable_m5 || enable_pstats_bda) ss << "#extension GL_EXT_buffer_reference : require\n";
    if (enable_pstats_bda && !enable_m5) ss << "#extension GL_EXT_shader_atomic_int64 : require\n";
    std::string combined_exts = user_exts;
    if (is_fused_vsfs && !vs_user_exts.empty()) {
        std::istringstream iss_e(vs_user_exts);
        std::string el;
        while (std::getline(iss_e, el)) {
            if (el.empty()) continue;
            if (combined_exts.find(el) == std::string::npos) combined_exts += el + "\n";
        }
    }
    if (!combined_exts.empty()) ss << combined_exts;
    emit_io_type_exts(ss, combined_exts, inputs, outputs);
    if (is_fused_vsfs) {
        std::string cur_hdr = ss.str();
        emit_io_type_exts(ss, cur_hdr, vs_inputs, vs_outputs);
    }
    if (is_mode4_only) {
        ss << "layout(local_size_x_id = " << SM_M4_WG_SIZE_SPEC_ID << ") in;\n";
    } else {
        ss << "layout(local_size_x = 256) in;\n";
    }
    if (!is_fused_vsfs && !is_ded_mode)
        ss << "layout(constant_id = " << SM_FS_MODE_SPEC_ID << ") const uint SM_FS_MODE = 0u;\n";
    if (is_mode4_only) {
        ss << "layout(constant_id = " << SM_M4_STENCIL_SPEC_ID << ") const bool SM_M4_STENCIL = true;\n";
        ss << "layout(constant_id = " << SM_M4_DWRITE_SPEC_ID  << ") const bool SM_M4_DWRITE  = true;\n";
        ss << "layout(constant_id = " << SM_M4_DTEST_SPEC_ID   << ") const bool SM_M4_DTEST   = true;\n";
        ss << "layout(constant_id = " << SM_M4_MSAA_SPEC_ID    << ") const uint SM_M4_MSAA    = 3u;\n";
    }
    ss << "\n";
    if (use_bindless_bda) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SmBdaU32 { uint w[]; };\n";
    }
    if (need_qvb_bda) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SmQuadVbU32 { uint w[]; };\n";
    }
    if (enable_m4 || enable_m5) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) buffer SmFbU32RW { uint w[]; };\n";
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SmFbU32RO { uint w[]; };\n";
    }
    if (enable_pstats_bda) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 8) buffer SmQ64Buf { uint64_t v[]; };\n";
    }
    if (use_bindless_set) {
        uint32_t bl_set = sm_set_idx + 1u;
        ss << "layout(set = " << bl_set << ", binding = 0) uniform sampler2D sm_bl_tex2d[];\n";
        ss << "layout(set = " << bl_set << ", binding = 1) uniform texture2D sm_bl_img2d[];\n";
        ss << "layout(set = " << bl_set << ", binding = 2) uniform sampler   sm_bl_samp[];\n";
        ss << "layout(std430, set = " << bl_set << ", binding = 3) readonly buffer SmBlMatBuf { uint sm_bl_mat[]; };\n";
        if (use_bl_img3d)     ss << "layout(set = " << bl_set << ", binding = 4) uniform texture3D sm_bl_img3d[];\n";
        if (use_bl_cube)      ss << "layout(set = " << bl_set << ", binding = 5) uniform textureCube sm_bl_cube[];\n";
        if (use_bl_cubearr)   ss << "layout(set = " << bl_set << ", binding = 6) uniform textureCubeArray sm_bl_cubearr[];\n";
        if (use_bl_tbuf_k[0]) ss << "layout(set = " << bl_set << ", binding = 7) uniform samplerBuffer sm_bl_ftbuf[];\n";
        if (use_bl_tbuf_k[1]) ss << "layout(set = " << bl_set << ", binding = 8) uniform usamplerBuffer sm_bl_utbuf[];\n";
        if (use_bl_tbuf_k[2]) ss << "layout(set = " << bl_set << ", binding = 9) uniform isamplerBuffer sm_bl_itbuf[];\n";
        if (use_bl_uimg3d)    ss << "layout(set = " << bl_set << ", binding = 10) uniform utexture3D sm_bl_uimg3d[];\n";
        if (use_bl_uimg2d)    ss << "layout(set = " << bl_set << ", binding = 11) uniform utexture2D sm_bl_uimg2d[];\n";
        if (use_bl_img2darr)  ss << "layout(set = " << bl_set << ", binding = 12) uniform texture2DArray sm_bl_img2darr[];\n";
        ss << "uint sm_bl_mat_base = 0u;\n";
    }

    ss << "struct SmTriSetup {\n"
       << "    vec4 v0; vec4 v1; vec4 v2; vec4 area; uvec4 idx;\n"
       << "};\n";

    // SmRast v1.2 Full 8-MRT + Depth + Stencil + Active-Tile + GPU Depth-Peeling + Occlusion Queries!
    if (!is_fused_vsfs) {
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 0)  readonly buffer SmClipVertBuf    { vec4 sm_clip_verts[]; };\n";
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 1)  readonly buffer SmTriSetupBuf    { SmTriSetup sm_tris[]; };\n";
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 2)  buffer SmVisBuf                  { uint64_t sm_vis_px[]; };\n";
    }
    if (!is_mode5_only) {
        for (uint32_t m = 0; m < SM_MAX_MRT; ++m) {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = " << (3u + m) << ") buffer SmColor" << m << "Buf { uint sm_col" << m << "[]; };\n";
        }
    }
    const bool fs_direct_rt0_en = is_fused_vsfs
        ? fused_vs->enable_direct_storage
        : (!is_mode4_only && !is_mode5_only && hints.enable_direct_storage);
    if (fs_direct_rt0_en) {
        ss << "layout(set = " << sm_set_idx << ", binding = 20) writeonly uniform image2D sm_direct_rt0;\n";
    }
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 11) buffer SmDepthBuf                { uint sm_depth_px[]; };\n";
    if (!is_mode5_only) {
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 12) buffer SmStencilBuf              { uint sm_stencil_px[]; };\n";
    }
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 13) readonly buffer SmFsParams {\n"
       << "    uint width;\n"
       << "    uint height;\n"
       << "    uint vert_stride_vec4;\n"
       << "    uint depth_write;\n"
       << "    uint rt_active_mask;\n"
       << "    uint stencil_enable;\n"
       << "    uint stencil_front_cfg;\n"
       << "    uint stencil_back_cfg;\n"
       << "    uint stencil_refs;\n"
       << "    uint tiles_x; uint direct_2d; uint batch_push_base;\n"
       << "    vec4 blend_const;\n"
       << "    uvec4 rt_fmt[2];\n"
       << "    uvec4 rt_blend_en[2];\n"
       << "    uvec4 rt_src_blend[2];\n"
       << "    uvec4 rt_dst_blend[2];\n"
       << "    uvec4 rt_blend_op[2];\n"
       << "    uvec4 rt_src_alpha[2];\n"
       << "    uvec4 rt_dst_alpha[2];\n"
       << "    uvec4 rt_alpha_op[2];\n"
       << "    uvec4 rt_write_mask[2];\n"
       << "    uvec4 rt_stride[2];\n"
       << "    vec4  quad_vp;\n"
       << "    ivec4 quad_sc;\n"
       << "    vec2  quad_z;\n"
       << "    uint  quad_meta;\n"
       << "    uint  peel_in_base;\n"
       << "    uint  peel_out_base;\n"
       << "    uint  peel_out_hdr;\n"
       << "    uint  extra_cfg;\n"
       << "    uint  occ_query_idx;\n"
       << "    vec2  depth_bounds;\n"
       << "    uint  view_index;\n"
       << "    uint  ws_cursor_idx;\n"
       << "    uint  mat_filter_id;\n"
       << "    uint  line_stipple_cfg;\n"
       << "    uint  qv_vb0_lo;\n"
       << "    uint  qv_vb0_hi;\n"
       << "    uint  qv_vb1_lo;\n"
       << "    uint  qv_vb1_hi;\n"
       << "    uint  qv_vb0_stride;\n"
       << "    uint  qv_vb1_stride;\n"
       << "    uint  qv_vcount;\n"
       << "    uint  qv_fvert;\n"
       << "    uint  qv_finst;\n"
       << "    uint  qv_draw_id;\n"
       << "    uint  extra_cfg2;\n"
       << "    uint  pstats_query_slot;\n"
       << "    uint  pstats_bda_lo;\n"
       << "    uint  pstats_bda_hi;\n"
       << "    ivec4 discard_rects[8];\n"
       << "    vec2  sample_locs[4];\n"
       << "    float cons_over_extra;\n"
       << "    uint  vrs_comb_ops;\n"
       << "    uint  vrs_img_bda_lo;\n"
       << "    uint  vrs_img_bda_hi;\n"
       << "    uint  vrs_texel_w;\n"
       << "    uint  vrs_texel_h;\n"
       << "    uint  vrs_stride;\n"
       << "    uint  adv_blend_cfg;\n"
       << "    uvec4 dyn_rt_loc_map[2];\n"
       << "    uvec4 fs_ext_pad;\n"
       << "} sm_fs;\n";
    if (!is_fused_vsfs && !is_ded_mode) ss << "shared uint sm_ws_idx;\n";
    if (!is_ded_mode) {
        ss << "shared SmTriSetup sm_qt[2];\n";
        ss << "shared SmTriSetup sm_qe[2];\n";
        ss << "shared vec4 sm_qhom_c0[2];\n";
        ss << "shared vec4 sm_qhom_c1[2];\n";
        ss << "shared vec4 sm_qhom_c2[2];\n";
        ss << "shared uint sm_q_full;\n";
        ss << "shared uint sm_q_ftri;\n";
    }
    ss << "shared uint sm_q_ntri;\n";
    if (enable_m4) {
        ss << "shared uint sm_fb_tids[2048];\n";
        ss << "shared uint sm_fb_wmin;\n";
        ss << "shared uint sm_fb_wmax;\n";
    }
    if (enable_m5) {
        ss << "shared uint sm_m5_filt[256];\n";
        ss << "shared uint sm_m5_lo;\n";
        ss << "shared uint sm_m5_hi;\n";
        ss << "shared uint sm_m5_sl_idx;\n";
        ss << "shared uint sm_m5_sl_cnt;\n";
    }
    if (enable_m4 || enable_m5) {
        ss << "shared uint sm_fb_chunk_tids[64];\n";
        if (is_mode4_only || enable_m5) {
            ss << "shared uvec4 sm_fb_idx[64];\n";
            ss << "shared vec4 sm_fb_invw[64];\n";
        }
        ss << "shared vec4 sm_fb_e0[64];\n";
        ss << "shared vec4 sm_fb_e1[64];\n";
        ss << "shared vec4 sm_fb_e2[64];\n";
        ss << "shared vec4 sm_fb_zinv[64];\n";
        ss << "shared vec4 sm_fb_bb[64];\n";
        ss << "shared vec2 sm_fb_zmm[64];\n";
        ss << "shared uint sm_fb_tl[64];\n";
        if (enable_wave_a2_m4 && hints.has_vrs) {
            ss << "shared uint sm_vrs_any;\n";
            ss << "shared uint sm_vrs_ldr[256];\n";
            if (uses_frag_depth) ss << "shared float sm_vrs_dep[256];\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    ss << "shared vec4 sm_vrs_out_" << io.location << "[256];\n";
                }
            }
        }
        if (is_mode4_only || enable_m5) {
            ss << "shared uint sm_fb_sub[8][2];\n";
            ss << "shared float sm_fb_wzmin[8];\n";
            ss << "shared float sm_fb_wzmax[8];\n";
            ss << "shared float sm_fb_tzmin;\n";
            ss << "shared float sm_fb_tzmax;\n";
            ss << "shared uint sm_fb_wcnt;\n";
        }
    }
    if (is_fused_vsfs) {
        ss << "shared vec4 sm_qv_smem[" << (6u * fused_stride) << "u];\n";
    } else if (is_mode5_only) {
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 14) readonly buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n";
        if (batched_push)
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 15) readonly buffer SmBatchPushBuf   { uint sm_bp_raw[]; };\n";
        if (batched_dyn_ubo) {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 16) readonly buffer SmBatchDynUboBuf { uint sm_dyn_raw[]; };\n";
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 17) readonly buffer SmBatchDynOffBuf { uint sm_dyn_off[]; };\n";
        }
    } else {
        if (has_discard && !is_mode4_only) {
            ss << "shared uint sm_peel_any;\n";
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 14) buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n";
        } else {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 14) readonly buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n";
        }
        if (batched_push)
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 15) readonly buffer SmBatchPushBuf   { uint sm_bp_raw[]; };\n";
        if (batched_dyn_ubo) {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 16) readonly buffer SmBatchDynUboBuf { uint sm_dyn_raw[]; };\n";
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 17) readonly buffer SmBatchDynOffBuf { uint sm_dyn_off[]; };\n";
        }
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 18) buffer SmDispCmdBuf              { uint sm_disp_cmds[]; };\n";
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 19) buffer SmOccQueryBuf             { uint sm_occ_counts[]; };\n";
    }
    ss << "\n";

    ss << "uint sm_quad_lane;\n";
    ss << "vec4 sm_gl_FragCoord;\n";
    ss << "bool sm_gl_FrontFacing = true;\n";
    ss << "float sm_gl_FragDepth = 0.0;\n";
    ss << "bool sm_gl_HelperInvocation = false;\n";
    ss << "int sm_gl_SampleMask[1];\n";
    ss << "int sm_gl_SampleMaskIn[1] = int[1](1);\n";
    ss << "int sm_gl_SampleID = 0;\n";
    ss << "vec2 sm_gl_SamplePosition = vec2(0.5);\n";
    ss << "int sm_gl_Layer = 0;\n";
    ss << "int sm_gl_ViewportIndex = 0;\n";
    ss << "int sm_gl_PrimitiveID = 0;\n";
    ss << "vec3 sm_gl_BaryCoord = vec3(1.0, 0.0, 0.0);\n";
    ss << "vec3 sm_gl_BaryCoordNoPersp = vec3(1.0, 0.0, 0.0);\n";
    ss << "bool sm_gl_FullyCoveredEXT = false;\n";
    ss << "int sm_gl_ShadingRateEXT = 0;\n";
    if (reads_clip_dist || reads_cull_dist) {
        ss << "float sm_gl_ClipDistance[8];\n";
        ss << "float sm_gl_CullDistance[8];\n";
    }
    ss << "bool sm_discarded = false;\n";
    if (!is_fused_vsfs && !is_mode4_only && !is_mode5_only) {
        ss << "bool sm_pf_msaa2 = false;\n";
        ss << "uint sm_pf_mask = 0u;\n";
    }
    ss << "bool sm_quad_any_alive() { uint _a = sm_gl_HelperInvocation ? 0u : 1u; _a |= subgroupQuadSwapHorizontal(_a); _a |= subgroupQuadSwapVertical(_a); return _a != 0u; }\n\n";

    // 1-cycle Branchless Hopper/Blackwell Quad Subgroup Derivatives:
    // NVIDIA hardware OpImageSampleImplicitLod / dFdx / dFdxCoarse use coarse quad differences
    // (lane1 - lane0 for dPdx, lane2 - lane0 for dPdy); explicit dFdxFine/dFdyFine use per-row/col swaps.
    // For spatial-packed 4x MSAA (extra_cfg & 0x01000000u), the 4 quad lanes hold the 4 Vulkan standard
    // sample positions of ONE logical pixel: d1 = 0.5*dx + 0.25*dy, d2 = -0.25*dx + 0.5*dy,
    // whose exact inverse Jacobian is dx = 1.6*d1 - 0.8*d2, dy = 0.8*d1 + 1.6*d2.
    // For spatial-packed 2x MSAA (extra_cfg & 0x04000000u):
    //   - Wave 3I Pixel-Frequency 2x MSAA (SM_M4_MSAA == 2u or sm_pf_msaa2 == true): each 4-lane quad IS a true
    //     2x2 logical-pixel quad at pixel centers, giving 1-cycle native hardware derivatives (v1 - v0, v2 - v0)!
    //   - sample_shading=false fallback (SM_M4_MSAA == 3u or !sm_pf_msaa2): active lanes 0&1 interpolate at pixel
    //     center, helper lane 2 at (X+1.5,Y+0.5), helper lane 3 at (X+0.5,Y+1.5) -> dFdx = v2 - v0, dFdy = v3 - v0.
    //   - sample_shading=true (extra_cfg & 0x02000000u != 0u): lane0=(0.75,0.75), lane1=(0.25,0.25), lane2=(0.75,0.25),
    //     d1 = -0.5*dx - 0.5*dy, d2 = -0.5*dy -> exact inverse Jacobian: dx = 2.0*(d2 - d1), dy = -2.0*d2.
    if (is_mode4_only) {
        auto emit_m4_deriv = [&](const char* ty) {
            ss << ty << " sm_dFdx(" << ty << " v) { " << ty << " v0 = subgroupQuadBroadcast(v, 0u); "
               << "if (SM_M4_MSAA == 0u || SM_M4_MSAA == 2u) return subgroupQuadBroadcast(v, 1u) - v0; "
               << "if (SM_M4_MSAA == 1u) return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * (subgroupQuadBroadcast(v, 2u) - v0); "
               << "if ((sm_fs.extra_cfg & 0x01000000u) != 0u) { " << ty << " d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } "
               << "return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        };
        auto emit_m4_derivy = [&](const char* ty) {
            ss << ty << " sm_dFdy(" << ty << " v) { " << ty << " v0 = subgroupQuadBroadcast(v, 0u); "
               << "if (SM_M4_MSAA == 0u || SM_M4_MSAA == 2u) return subgroupQuadBroadcast(v, 2u) - v0; "
               << "if (SM_M4_MSAA == 1u) return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); "
               << "if ((sm_fs.extra_cfg & 0x01000000u) != 0u) { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } "
               << "return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        };
        emit_m4_deriv("float"); emit_m4_deriv("vec2"); emit_m4_deriv("vec3"); emit_m4_deriv("vec4");
        emit_m4_derivy("float"); emit_m4_derivy("vec2"); emit_m4_derivy("vec3"); emit_m4_derivy("vec4");
        ss << "float sm_fwidth(float v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec2  sm_fwidth(vec2  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec3  sm_fwidth(vec3  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec4  sm_fwidth(vec4  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        const std::string m4_any_msaa = "(SM_M4_MSAA == 1u || (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x01000000u) != 0u))";
        ss << "float sm_dFdxFine(float v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec2  sm_dFdxFine(vec2  v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec3  sm_dFdxFine(vec3  v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec4  sm_dFdxFine(vec4  v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "float sm_dFdyFine(float v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec2  sm_dFdyFine(vec2  v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec3  sm_dFdyFine(vec3  v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec4  sm_dFdyFine(vec4  v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "float sm_fwidthFine(float v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec2  sm_fwidthFine(vec2  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec3  sm_fwidthFine(vec3  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec4  sm_fwidthFine(vec4  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n\n";
    } else {
        const std::string msaa_cond = (!is_fused_vsfs && !is_mode5_only)
            ? "((!sm_pf_msaa2) && ((sm_fs.extra_cfg & 0x01000000u) != 0u))"
            : "((sm_fs.extra_cfg & 0x01000000u) != 0u)";
        ss << "float sm_dFdx(float v) { float v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { float d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "vec2  sm_dFdx(vec2  v) { vec2  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { vec2  d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "vec3  sm_dFdx(vec3  v) { vec3  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { vec3  d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "vec4  sm_dFdx(vec4  v) { vec4  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { vec4  d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "float sm_dFdy(float v) { float v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "vec2  sm_dFdy(vec2  v) { vec2  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "vec3  sm_dFdy(vec3  v) { vec3  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "vec4  sm_dFdy(vec4  v) { vec4  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "float sm_fwidth(float v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec2  sm_fwidth(vec2  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec3  sm_fwidth(vec3  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec4  sm_fwidth(vec4  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "float sm_dFdxFine(float v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec2  sm_dFdxFine(vec2  v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec3  sm_dFdxFine(vec3  v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec4  sm_dFdxFine(vec4  v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "float sm_dFdyFine(float v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec2  sm_dFdyFine(vec2  v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec3  sm_dFdyFine(vec3  v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec4  sm_dFdyFine(vec4  v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "float sm_fwidthFine(float v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec2  sm_fwidthFine(vec2  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec3  sm_fwidthFine(vec3  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec4  sm_fwidthFine(vec4  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n\n";
    }
    if (enable_m4) {
        ss << "bool sm_fb_hiz_cull(uint wv, uint dop, float tz0, float tz1) {\n"
           << "    SmTriSetup zt = sm_tris[wv];\n"
           << "    float tmn = clamp(min(zt.v0.z, min(zt.v1.z, zt.v2.z)), 0.0, 1.0);\n"
           << "    float tmx = clamp(max(zt.v0.z, max(zt.v1.z, zt.v2.z)), 0.0, 1.0);\n"
           << "    return (dop == 1u && tmn >= tz1) || (dop == 3u && tmn > tz1) ||\n"
           << "           (dop == 4u && tmx <= tz0) || (dop == 6u && tmx < tz0) ||\n"
           << "           (dop == 2u && (tmx < tz0 || tmn > tz1));\n"
           << "}\n\n";
    }

    // Determine helper requirements (zero register bloat for opaque RGBA8/BGRA8 or Mode 5!)
    bool need_any_blend = false;
    bool need_any_rmw = false;
    bool need_dyn_fmt = false;
    bool need_srgb = false;
    bool need_r11g11b10 = false;
    bool need_logic_op = !is_mode5_only && hints.logic_op_en;
    if (!is_mode5_only) {
        for (const auto& io : outputs) {
            if (io.array_size == 0 && io.location < SM_MAX_MRT) {
                uint32_t kwm = hints.write_mask[io.location] & 0xFu;
                if (kwm == 0u) continue;
                if (hints.blend_en[io.location] && !hints.logic_op_en) { need_any_blend = true; need_any_rmw = true; }
                if (kwm != 0xFu) need_any_rmw = true;
                int fc = hints.rt_fmt[io.location];
                if (fc < 0) { need_dyn_fmt = true; need_any_rmw = true; need_srgb = true; need_r11g11b10 = true; }
                else {
                    if (fc == 2 || fc == 3) need_srgb = true;
                    if (fc == 5) need_r11g11b10 = true;
                }
            }
        }
    }

    if (!is_mode5_only) {
        ss << "vec4 sm_safe_f16(vec4 v) { bvec4 bad = bvec4(isnan(v.x)||isinf(v.x), isnan(v.y)||isinf(v.y), isnan(v.z)||isinf(v.z), isnan(v.w)||isinf(v.w)); return clamp(mix(v, vec4(0.0), bad), vec4(-65504.0), vec4(65504.0)); }\n";
        ss << "uint sm_f32_to_f16_rtz(float v) { uint u = floatBitsToUint(v); uint s = (u >> 16u) & 0x8000u; uint a = u & 0x7FFFFFFFu; uint e = a >> 23u; if (e < 113u) return s | uint(abs(v) * 16777216.0); return s | ((e - 112u) << 10u) | ((a >> 13u) & 0x3FFu); }\n";
        ss << "uint sm_pack_f16x2_rtz(vec2 v) { return sm_f32_to_f16_rtz(v.x) | (sm_f32_to_f16_rtz(v.y) << 16u); }\n";
        ss << "uint sm_unorm8_hw(float v) { return (min(4095u, uint(clamp(v, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u; }\n";
        ss << "uint sm_pack_unorm4x8_hw(vec4 v) { uvec4 u = (min(uvec4(4095u), uvec4(clamp(v, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u; return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u); }\n";
        ss << "uint sm_unorm10_hw(float v) { return (min(16383u, uint(clamp(v, 0.0, 1.0) * 16384.0)) * 1023u + 8191u) >> 14u; }\n";
    }
    if (need_logic_op) {
        ss << "uint sm_logic_op(uint op, uint s, uint d) {\n"
           << "    if (op == 0u)  return 0u;\n"
           << "    if (op == 1u)  return s & d;\n"
           << "    if (op == 2u)  return s & (~d);\n"
           << "    if (op == 3u)  return s;\n"
           << "    if (op == 4u)  return (~s) & d;\n"
           << "    if (op == 5u)  return d;\n"
           << "    if (op == 6u)  return s ^ d;\n"
           << "    if (op == 7u)  return s | d;\n"
           << "    if (op == 8u)  return ~(s | d);\n"
           << "    if (op == 9u)  return ~(s ^ d);\n"
           << "    if (op == 10u) return ~d;\n"
           << "    if (op == 11u) return s | (~d);\n"
           << "    if (op == 12u) return ~s;\n"
           << "    if (op == 13u) return (~s) | d;\n"
           << "    if (op == 14u) return ~(s & d);\n"
           << "    return 0xFFFFFFFFu;\n"
           << "}\n";
    }
    if (need_srgb) {
        ss << "const uint SM_SRGB_THR[256] = uint[256](\n"
           << "    2u,7u,12u,17u,22u,27u,32u,37u,42u,47u,52u,58u,63u,69u,75u,82u,\n"
           << "    88u,96u,103u,110u,118u,127u,136u,145u,154u,164u,174u,184u,196u,208u,218u,230u,\n"
           << "    244u,256u,268u,282u,296u,310u,324u,340u,356u,372u,388u,404u,420u,440u,456u,476u,\n"
           << "    492u,512u,532u,552u,572u,592u,616u,636u,660u,680u,704u,728u,752u,776u,800u,828u,\n"
           << "    852u,880u,904u,936u,960u,992u,1016u,1048u,1076u,1104u,1136u,1168u,1200u,1232u,1264u,1296u,\n"
           << "    1328u,1368u,1400u,1432u,1472u,1504u,1544u,1580u,1616u,1656u,1696u,1736u,1776u,1816u,1856u,1896u,\n"
           << "    1936u,1984u,2024u,2064u,2112u,2152u,2200u,2248u,2288u,2336u,2384u,2432u,2480u,2528u,2576u,2632u,\n"
           << "    2680u,2736u,2784u,2832u,2888u,2944u,2992u,3048u,3104u,3160u,3216u,3272u,3328u,3392u,3448u,3504u,\n"
           << "    3568u,3632u,3688u,3744u,3808u,3872u,3936u,4000u,4064u,4128u,4192u,4264u,4336u,4400u,4464u,4528u,\n"
           << "    4608u,4672u,4744u,4816u,4888u,4960u,5040u,5104u,5184u,5264u,5328u,5408u,5488u,5568u,5648u,5712u,\n"
           << "    5792u,5872u,5952u,6048u,6128u,6208u,6288u,6368u,6464u,6544u,6624u,6720u,6800u,6896u,6976u,7072u,\n"
           << "    7152u,7248u,7344u,7424u,7520u,7616u,7712u,7808u,7904u,8000u,8096u,8192u,8284u,8380u,8492u,8588u,\n"
           << "    8684u,8796u,8892u,8988u,9100u,9196u,9308u,9404u,9516u,9628u,9724u,9836u,9948u,10060u,10172u,10268u,\n"
           << "    10396u,10492u,10620u,10732u,10844u,10956u,11068u,11196u,11308u,11420u,11548u,11676u,11788u,11900u,12028u,12156u,\n"
           << "    12284u,12396u,12524u,12636u,12764u,12892u,13020u,13148u,13276u,13404u,13548u,13676u,13820u,13948u,14076u,14204u,\n"
           << "    14332u,14492u,14620u,14748u,14892u,15036u,15164u,15308u,15452u,15580u,15740u,15868u,16028u,16156u,16316u,16385u\n"
           << ");\n"
           << "uint sm_srgb8_hw(float x) {\n"
           << "    float c = isnan(x) ? 0.0 : clamp(x, 0.0, 1.0);\n"
           << "    uint q = min(16384u, uint(c * 16384.0));\n"
           << "    float s = (c <= 0.0031308) ? (c * 12.92) : fma(1.055, pow(c, 0.4166666567325592), -0.055);\n"
           << "    uint k = clamp(uint(fma(s, 255.0, 0.5)), 0u, 255u);\n"
           << "    if (k > 0u && q < SM_SRGB_THR[k - 1u]) k -= 1u;\n"
           << "    else if (k < 255u && q >= SM_SRGB_THR[k]) k += 1u;\n"
           << "    return k;\n"
           << "}\n"
           << "uint sm_srgb_alp_tr(uint idx) {\n"
           << "    if (idx < 8u) return (idx << 8u) + 129u + idx;\n"
           << "    if (idx < 16u) return (idx << 8u) + 130u + (idx & ~1u);\n"
           << "    if (idx < 32u) return (idx << 8u) + 132u + (idx & ~3u);\n"
           << "    if (idx < 64u) return (idx << 8u) + 136u + (idx & ~7u);\n"
           << "    if (idx < 127u) return (idx << 8u) + 144u + (idx & ~15u);\n"
           << "    if (idx == 127u) return 32784u;\n"
           << "    return (idx << 8u) + 272u + (((idx - 127u) >> 5u) << 5u);\n"
           << "}\n"
           << "uint sm_srgb_alpha_hw(float x) {\n"
           << "    float c = isnan(x) ? 0.0 : clamp(x, 0.0, 1.0);\n"
           << "    uint q = min(65535u, uint(c * 65536.0));\n"
           << "    if (q >= 65392u) return 255u;\n"
           << "    uint k = min(254u, q >> 8u);\n"
           << "    if (q >= sm_srgb_alp_tr(k)) return k + 1u;\n"
           << "    if (k > 0u && q < sm_srgb_alp_tr(k - 1u)) return k - 1u;\n"
           << "    return k;\n"
           << "}\n"
           << "uint sm_pack_srgb4x8_hw(vec4 v, bool bgra) {\n"
           << "    uint r = sm_srgb8_hw(v.r), g = sm_srgb8_hw(v.g), b = sm_srgb8_hw(v.b), a = sm_srgb_alpha_hw(v.a);\n"
           << "    return bgra ? (b | (g << 8u) | (r << 16u) | (a << 24u)) : (r | (g << 8u) | (b << 16u) | (a << 24u));\n"
           << "}\n"
           << "float sm_srgb_to_lin(float x) { return (x <= 0.04045) ? (x / 12.92) : pow((max(x, 0.0) + 0.055) / 1.055, 2.4); }\n";
    }
    if (need_r11g11b10) {
        ss << "uint sm_f32_to_uf11(float v) {\n"
           << "    if (isnan(v) || v <= 0.0) return 0u;\n"
           << "    if (isinf(v) || v >= 65024.0) return 0x7BFu;\n"
           << "    uint u = floatBitsToUint(v);\n"
           << "    uint e = (u >> 23u) & 255u;\n"
           << "    if (e < 113u) return uint(v * 1048576.0);\n"
           << "    return min(((e - 112u) << 6u) | ((u >> 17u) & 63u), 0x7BFu);\n"
           << "}\n"
           << "uint sm_f32_to_uf10(float v) {\n"
           << "    if (isnan(v) || v <= 0.0) return 0u;\n"
           << "    if (isinf(v) || v >= 64512.0) return 0x3DFu;\n"
           << "    uint u = floatBitsToUint(v);\n"
           << "    uint e = (u >> 23u) & 255u;\n"
           << "    if (e < 113u) return uint(v * 524288.0);\n"
           << "    return min(((e - 112u) << 5u) | ((u >> 18u) & 31u), 0x3DFu);\n"
           << "}\n"
           << "float sm_uf11_to_f32(uint v) { uint e = (v >> 6u) & 31u; uint m = v & 63u; if (e == 0u) return float(m) * exp2(-20.0); if (e == 31u) return 65024.0; return uintBitsToFloat(((e + 112u) << 23u) | (m << 17u)); }\n"
           << "float sm_uf10_to_f32(uint v) { uint e = (v >> 5u) & 31u; uint m = v & 31u; if (e == 0u) return float(m) * exp2(-19.0); if (e == 31u) return 64512.0; return uintBitsToFloat(((e + 112u) << 23u) | (m << 18u)); }\n";
    }
    if (need_dyn_fmt) {
        ss << "uint sm_pack_u32_fmt(vec4 c, uint fc) {\n"
           << "    if (fc == 5u)  return sm_f32_to_uf11(c.r) | (sm_f32_to_uf11(c.g) << 11u) | (sm_f32_to_uf10(c.b) << 22u);\n"
           << "    if (fc == 6u)  return floatBitsToUint((isnan(c.r) || isinf(c.r)) ? 0.0 : c.r);\n"
           << "    if (fc == 7u)  return sm_pack_f16x2_rtz(sm_safe_f16(c).rg);\n"
           << "    if (fc == 9u)  { vec4 cl = clamp(c, 0.0, 1.0); return sm_unorm10_hw(cl.r) | (sm_unorm10_hw(cl.g)<<10u) | (sm_unorm10_hw(cl.b)<<20u) | (uint(round(cl.a*3.0))<<30u); }\n"
           << "    if (fc == 11u) return uint(c.r);\n"
           << "    if (fc == 12u) return packSnorm4x8(clamp(c, -1.0, 1.0));\n"
           << "    if (fc == 13u) return packUnorm2x16(clamp(c.rg, 0.0, 1.0));\n"
           << "    if (fc == 14u) return packSnorm2x16(clamp(c.rg, -1.0, 1.0));\n"
           << "    c = clamp(c, 0.0, 1.0);\n"
           << "    if (fc == 2u || fc == 3u) return sm_pack_srgb4x8_hw(c, fc == 3u);\n"
           << "    if (fc == 1u) c = c.bgra;\n"
           << "    return sm_pack_unorm4x8_hw(c);\n"
           << "}\n";
    }
    if (need_any_rmw && need_dyn_fmt) {
        ss << "vec4 sm_unpack_u32_fmt(uint pk, uint fc) {\n"
           << "    if (fc == 5u)  return vec4(sm_uf11_to_f32(pk & 0x7FFu), sm_uf11_to_f32((pk>>11u) & 0x7FFu), sm_uf10_to_f32((pk>>22u) & 0x3FFu), 1.0);\n"
           << "    if (fc == 6u)  return vec4(uintBitsToFloat(pk), 0.0, 0.0, 1.0);\n"
           << "    if (fc == 7u)  return vec4(unpackHalf2x16(pk), 0.0, 1.0);\n"
           << "    if (fc == 9u)  return vec4(float(pk&1023u)/1023.0, float((pk>>10u)&1023u)/1023.0, float((pk>>20u)&1023u)/1023.0, float((pk>>30u)&3u)/3.0);\n"
           << "    if (fc == 12u) return unpackSnorm4x8(pk);\n"
           << "    if (fc == 13u) return vec4(unpackUnorm2x16(pk), 0.0, 1.0);\n"
           << "    if (fc == 14u) return vec4(unpackSnorm2x16(pk), 0.0, 1.0);\n"
           << "    vec4 c = unpackUnorm4x8(pk);\n"
           << "    if (fc == 1u || fc == 3u) c = c.bgra;\n"
           << "    if (fc == 2u || fc == 3u) c.rgb = vec3(sm_srgb_to_lin(c.r), sm_srgb_to_lin(c.g), sm_srgb_to_lin(c.b));\n"
           << "    return c;\n"
           << "}\n";
    }
    if (need_any_blend) {
        ss << "vec4 sm_blend_factor(uint f, vec4 src, vec4 dst, vec4 src1) {\n"
           << "    if (f == 0u)  return vec4(0.0);\n"
           << "    if (f == 1u)  return vec4(1.0);\n"
           << "    if (f == 2u)  return src;\n"
           << "    if (f == 3u)  return vec4(1.0) - src;\n"
           << "    if (f == 4u)  return dst;\n"
           << "    if (f == 5u)  return vec4(1.0) - dst;\n"
           << "    if (f == 6u)  return vec4(src.a);\n"
           << "    if (f == 7u)  return vec4(1.0 - src.a);\n"
           << "    if (f == 8u)  return vec4(dst.a);\n"
           << "    if (f == 9u)  return vec4(1.0 - dst.a);\n"
           << "    if (f == 10u) return sm_fs.blend_const;\n"
           << "    if (f == 11u) return vec4(1.0) - sm_fs.blend_const;\n"
           << "    if (f == 12u) return vec4(sm_fs.blend_const.a);\n"
           << "    if (f == 13u) return vec4(1.0 - sm_fs.blend_const.a);\n"
           << "    if (f == 14u) return vec4(vec3(min(src.a, 1.0 - dst.a)), 1.0);\n"
           << "    if (f == 15u) return src1;\n"
           << "    if (f == 16u) return vec4(1.0) - src1;\n"
           << "    if (f == 17u) return vec4(src1.a);\n"
           << "    if (f == 18u) return vec4(1.0 - src1.a);\n"
           << "    return vec4(1.0);\n"
           << "}\n"
           << "vec3 sm_blend_combine3(uint op, vec3 rs, vec3 rd, vec3 sf, vec3 df) {\n"
           << "    if (op == 1u) return rs * sf - rd * df;\n"
           << "    if (op == 2u) return rd * df - rs * sf;\n"
           << "    if (op == 3u) return min(rs, rd);\n"
           << "    if (op == 4u) return max(rs, rd);\n"
           << "    return rs * sf + rd * df;\n"
           << "}\n"
           << "float sm_blend_combine1(uint op, float rs, float rd, float sf, float df) {\n"
           << "    if (op == 1u) return rs * sf - rd * df;\n"
           << "    if (op == 2u) return rd * df - rs * sf;\n"
           << "    if (op == 3u) return min(rs, rd);\n"
           << "    if (op == 4u) return max(rs, rd);\n"
           << "    return rs * sf + rd * df;\n"
           << "}\n\n";
    }
    if (!is_mode5_only && hints.has_adv_blend) {
        // Khronos Vulkan Spec §29.1.2 VK_EXT_blend_operation_advanced (all 46 ops, exact HSL & overlap modes)
        ss << "float sm_hsl_lum(vec3 c) { return dot(c, vec3(0.3, 0.59, 0.11)); }\n"
           << "float sm_hsl_sat(vec3 c) { return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b)); }\n"
           << "vec3 sm_hsl_clip(vec3 c) {\n"
           << "    float l = sm_hsl_lum(c), n = min(c.r, min(c.g, c.b)), x = max(c.r, max(c.g, c.b));\n"
           << "    if (n < 0.0 && l != n) c = vec3(l) + ((c - vec3(l)) * l) / (l - n);\n"
           << "    if (x > 1.0 && x != l) c = vec3(l) + ((c - vec3(l)) * (1.0 - l)) / (x - l);\n"
           << "    return c;\n"
           << "}\n"
           << "vec3 sm_hsl_setlum(vec3 c, float l) { return sm_hsl_clip(c + vec3(l - sm_hsl_lum(c))); }\n"
           << "vec3 sm_hsl_setsat(vec3 c, float s) {\n"
           << "    float mn = min(c.r, min(c.g, c.b)), mx = max(c.r, max(c.g, c.b));\n"
           << "    if (mx <= mn) return vec3(0.0);\n"
           << "    return (c - vec3(mn)) * (s / (mx - mn));\n"
           << "}\n"
           << "float sm_adv_chan(uint op, float cs, float cd) {\n"
           << "    if (op == 12u) return cs * cd;\n"
           << "    if (op == 13u) return cs + cd - cs * cd;\n"
           << "    if (op == 14u) return (cd <= 0.5) ? (2.0 * cs * cd) : (1.0 - 2.0 * (1.0 - cs) * (1.0 - cd));\n"
           << "    if (op == 15u) return min(cs, cd);\n"
           << "    if (op == 16u) return max(cs, cd);\n"
           << "    if (op == 17u) return (cd <= 0.0) ? 0.0 : ((cs >= 1.0) ? 1.0 : min(1.0, cd / (1.0 - cs)));\n"
           << "    if (op == 18u) return (cd >= 1.0) ? 1.0 : ((cs <= 0.0) ? 0.0 : (1.0 - min(1.0, (1.0 - cd) / cs)));\n"
           << "    if (op == 19u) return (cs <= 0.5) ? (2.0 * cs * cd) : (1.0 - 2.0 * (1.0 - cs) * (1.0 - cd));\n"
           << "    if (op == 20u) {\n"
           << "        if (cs <= 0.5) return cd - (1.0 - 2.0 * cs) * cd * (1.0 - cd);\n"
           << "        if (cd <= 0.25) return cd + (2.0 * cs - 1.0) * cd * ((16.0 * cd - 12.0) * cd + 3.0);\n"
           << "        return cd + (2.0 * cs - 1.0) * (sqrt(max(cd, 0.0)) - cd);\n"
           << "    }\n"
           << "    if (op == 21u) return abs(cd - cs);\n"
           << "    if (op == 22u) return cs + cd - 2.0 * cs * cd;\n"
           << "    if (op == 23u) return 1.0 - cd;\n"
           << "    if (op == 24u) return cs * (1.0 - cd);\n"
           << "    if (op == 25u) return min(1.0, cs + cd);\n"
           << "    if (op == 26u) return max(0.0, cs + cd - 1.0);\n"
           << "    if (op == 27u) return (cs <= 0.5) ? ((cs <= 0.0) ? 0.0 : (1.0 - min(1.0, (1.0 - cd) / (2.0 * cs))))\n"
           << "                                      : ((cs >= 1.0) ? 1.0 : min(1.0, cd / (2.0 * (1.0 - cs))));\n"
           << "    if (op == 28u) return clamp(2.0 * cs + cd - 1.0, 0.0, 1.0);\n"
           << "    if (op == 29u) return (2.0 * cs - 1.0 > cd) ? (2.0 * cs - 1.0) : ((2.0 * cs < cd) ? (2.0 * cs) : cd);\n"
           << "    if (op == 30u) return ((cs + cd) >= 1.0) ? 1.0 : 0.0;\n"
           << "    if (op == 41u) return clamp(0.5 + 2.0 * (cd - 0.5) * (cs - 0.5), 0.0, 1.0);\n"
           << "    if (op == 42u) return 1.0 - cd;\n"
           << "    return cs;\n"
           << "}\n"
           << "vec4 sm_adv_blend(uint op, vec4 src, vec4 dst, uint cfg) {\n"
           << "    bool src_pre = (cfg & 1u) != 0u;\n"
           << "    bool dst_pre = (cfg & 2u) != 0u;\n"
           << "    uint ov = (cfg >> 2u) & 3u;\n"
           << "    float as_v = clamp(src.a, 0.0, 1.0), ad_v = clamp(dst.a, 0.0, 1.0);\n"
           << "    vec3 sp = src_pre ? src.rgb : (src.rgb * as_v);\n"
           << "    vec3 dp = dst_pre ? dst.rgb : (dst.rgb * ad_v);\n"
           << "    vec3 cs = src_pre ? ((as_v > 0.0) ? clamp(src.rgb / as_v, 0.0, 1.0) : vec3(0.0)) : clamp(src.rgb, 0.0, 1.0);\n"
           << "    vec3 cd = dst_pre ? ((ad_v > 0.0) ? clamp(dst.rgb / ad_v, 0.0, 1.0) : vec3(0.0)) : clamp(dst.rgb, 0.0, 1.0);\n"
           << "    if (op == 35u) return vec4(sp + dp, as_v + ad_v);\n"
           << "    if (op == 36u) return min(vec4(1.0), vec4(sp + dp, as_v + ad_v));\n"
           << "    if (op == 37u) { float ra = min(1.0, as_v + ad_v); return vec4(min(vec3(ra), sp + dp), ra); }\n"
           << "    if (op == 38u) { float ra = min(1.0, as_v + ad_v); return vec4(max(vec3(0.0), vec3(ra) - ((vec3(as_v) - sp) + (vec3(ad_v) - dp))), ra); }\n"
           << "    if (op == 39u) return vec4(dp - sp, ad_v - as_v);\n"
           << "    if (op == 40u) return max(vec4(0.0), vec4(dp - sp, ad_v - as_v));\n"
           << "    if (op == 43u) return vec4(sp.r, dp.g, dp.b, ad_v);\n"
           << "    if (op == 44u) return vec4(dp.r, sp.g, dp.b, ad_v);\n"
           << "    if (op == 45u) return vec4(dp.r, dp.g, sp.b, ad_v);\n"
           << "    float p0, p1, p2;\n"
           << "    if (ov == 1u)      { p0 = max(as_v + ad_v - 1.0, 0.0); p1 = min(as_v, 1.0 - ad_v); p2 = min(ad_v, 1.0 - as_v); }\n"
           << "    else if (ov == 2u) { p0 = min(as_v, ad_v); p1 = max(as_v - ad_v, 0.0); p2 = max(ad_v - as_v, 0.0); }\n"
           << "    else               { p0 = as_v * ad_v; p1 = as_v * (1.0 - ad_v); p2 = ad_v * (1.0 - as_v); }\n"
           << "    float X = 1.0, Y = 1.0, Z = 1.0;\n"
           << "    vec3 f = vec3(0.0);\n"
           << "    if (op == 0u)      { X = 0.0; Y = 0.0; Z = 0.0; }\n"
           << "    else if (op == 1u) { Y = 1.0; Z = 0.0; f = cs; }\n"
           << "    else if (op == 2u) { Y = 0.0; Z = 1.0; f = cd; }\n"
           << "    else if (op == 3u) { f = cs; }\n"
           << "    else if (op == 4u) { f = cd; }\n"
           << "    else if (op == 5u) { Y = 0.0; Z = 0.0; f = cs; }\n"
           << "    else if (op == 6u) { Y = 0.0; Z = 0.0; f = cd; }\n"
           << "    else if (op == 7u) { X = 0.0; Y = 1.0; Z = 0.0; }\n"
           << "    else if (op == 8u) { X = 0.0; Y = 0.0; Z = 1.0; }\n"
           << "    else if (op == 9u) { Y = 0.0; Z = 1.0; f = cs; }\n"
           << "    else if (op == 10u){ Y = 1.0; Z = 0.0; f = cd; }\n"
           << "    else if (op == 11u){ X = 0.0; Y = 1.0; Z = 1.0; }\n"
           << "    else if (op == 31u){ f = sm_hsl_setlum(sm_hsl_setsat(cs, sm_hsl_sat(cd)), sm_hsl_lum(cd)); }\n"
           << "    else if (op == 32u){ f = sm_hsl_setlum(sm_hsl_setsat(cd, sm_hsl_sat(cs)), sm_hsl_lum(cd)); }\n"
           << "    else if (op == 33u){ f = sm_hsl_setlum(cs, sm_hsl_lum(cd)); }\n"
           << "    else if (op == 34u){ f = sm_hsl_setlum(cd, sm_hsl_lum(cs)); }\n"
           << "    else {\n"
           << "        if (op == 23u || op == 24u || op == 41u) Y = 0.0;\n"
           << "        f = vec3(sm_adv_chan(op, cs.r, cd.r), sm_adv_chan(op, cs.g, cd.g), sm_adv_chan(op, cs.b, cd.b));\n"
           << "    }\n"
           << "    return vec4(f * p0 + Y * cs * p1 + Z * cd * p2, X * p0 + Y * p1 + Z * p2);\n"
           << "}\n\n";
    }
    if (hints.has_vrs) {
        ss << "uvec2 sm_vrs_comb(uint op, uvec2 a, uvec2 b) {\n"
           << "    if (op == 1u) return b;\n"
           << "    if (op == 2u) return min(a, b);\n"
           << "    if (op == 3u) return max(a, b);\n"
           << "    if (op == 4u) return min(a * b, uvec2(4u));\n"
           << "    return a;\n"
           << "}\n"
           << "uint sm_vrs_log2(uint v) { return (v >= 4u) ? 2u : ((v >= 2u) ? 1u : 0u); }\n\n";
    }
    if (!is_mode5_only && hints.stencil_en) {
        ss << "bool sm_stencil_cmp(uint op, uint ref_m, uint val_m) {\n"
           << "    if (op == 0u) return false;\n"
           << "    if (op == 1u) return ref_m <  val_m;\n"
           << "    if (op == 2u) return ref_m == val_m;\n"
           << "    if (op == 3u) return ref_m <= val_m;\n"
           << "    if (op == 4u) return ref_m >  val_m;\n"
           << "    if (op == 5u) return ref_m != val_m;\n"
           << "    if (op == 6u) return ref_m >= val_m;\n"
           << "    return true;\n"
           << "}\n"
           << "uint sm_stencil_apply(uint op, uint cur, uint ref) {\n"
           << "    if (op == 1u) return 0u;\n"
           << "    if (op == 2u) return ref;\n"
           << "    if (op == 3u) return min(cur + 1u, 255u);\n"
           << "    if (op == 4u) return (cur > 0u) ? (cur - 1u) : 0u;\n"
           << "    if (op == 5u) return (~cur) & 0xFFu;\n"
           << "    if (op == 6u) return (cur + 1u) & 0xFFu;\n"
           << "    if (op == 7u) return (cur - 1u) & 0xFFu;\n"
           << "    return cur;\n"
           << "}\n\n";
    }

    bool uses_flat_or_primid = reads_clip_dist || reads_cull_dist ||
                               (body.find("sm_gl_PrimitiveID") != std::string::npos) ||
                               (body.find("sm_gl_BaryCoord") != std::string::npos);
    for (const auto& io : inputs) {
        if (io.is_flat || io.is_pervertex || io.basetype == SPVC_BASETYPE_INT32 || io.basetype == SPVC_BASETYPE_UINT32 ||
            io.basetype == SPVC_BASETYPE_INT16 || io.basetype == SPVC_BASETYPE_UINT16) {
            uses_flat_or_primid = true;
            break;
        }
    }
    if (out_uses_flat_or_primid) *out_uses_flat_or_primid = uses_flat_or_primid;

    // Vulkan Spec (Helper Invocations): helper lanes must never execute storage/image/atomic side effects.
    if (fs_has_side_effects && fs_needs_quad_helpers) {
        body = std::regex_replace(
            body,
            std::regex(R"(((?:imageStore|atomicAdd|atomicMin|atomicMax|atomicAnd|atomicOr|atomicXor|atomicExchange|atomicCompSwap)\s*\([^;]*\)\s*;))"),
            "if (!sm_gl_HelperInvocation) { $1 }");
    }
    // Wave 3I-4A: Quad-Safe Early-Return on `discard;` / `demote;` (opt-in: ACU shadow foliage discards at tail!).
    static const bool kDiscardRet = (getenv("SMRAST_DISCARD_RET") != nullptr);
    if (has_discard && !fs_has_side_effects && kDiscardRet) {
        size_t mp = body.find("void sm_user_fs_main()");
        if (mp != std::string::npos) {
            size_t ob = body.find('{', mp);
            if (ob != std::string::npos) {
                int bd = 1;
                size_t cur = ob + 1;
                while (cur < body.size() && bd > 0) {
                    if (body[cur] == '{') bd++;
                    else if (body[cur] == '}') bd--;
                    cur++;
                }
                if (bd == 0) {
                    const std::string needle = "{ sm_discarded = true; sm_gl_HelperInvocation = true; }";
                    const std::string repl = fs_needs_quad_helpers
                        ? "{ sm_discarded = true; sm_gl_HelperInvocation = true; if (!sm_quad_any_alive()) return; }"
                        : "{ sm_discarded = true; sm_gl_HelperInvocation = true; return; }";
                    std::string main_slice = body.substr(ob, cur - ob);
                    size_t rp = 0;
                    while ((rp = main_slice.find(needle, rp)) != std::string::npos) {
                        main_slice.replace(rp, needle.size(), repl);
                        rp += repl.size();
                    }
                    body.replace(ob, cur - ob, main_slice);
                }
            }
        }
    }
    // Wave 3I-6: Detect trivial `sm_gl_FragDepth = sm_io_in_X;` depth-only shader (enables 1-pass direct loop + vertex-minmax Hi-Z!).
    bool trivial_fdepth_io = false;
    uint32_t tf_off = 1u;
    uint32_t tf_comp = 0u;
    bool tf_nopersp = false;
    static const bool kNoTrivialFd = (getenv("SMRAST_NO_TRIVIAL_FD") != nullptr);
    if (!kNoTrivialFd && is_mode4_only && enable_m4 && uses_frag_depth && !early_any_blend && !has_discard &&
        !fs_needs_quad_helpers && !fs_has_side_effects && !hints.logic_op_en) {
        size_t mp = body.find("void sm_user_fs_main()");
        if (mp != std::string::npos) {
            size_t ob = body.find('{', mp);
            if (ob != std::string::npos) {
                int bd = 1;
                size_t cur = ob + 1;
                while (cur < body.size() && bd > 0) {
                    if (body[cur] == '{') bd++;
                    else if (body[cur] == '}') bd--;
                    cur++;
                }
                if (bd == 0) {
                    std::string main_slice = body.substr(ob, cur - ob);
                    std::smatch m;
                    std::regex re_tfd(R"(^\{\s*sm_gl_FragDepth\s*=\s*(sm_io_in_\d+)(?:\.([xyzw]))?\s*;\s*\}$)");
                    if (std::regex_match(main_slice, m, re_tfd)) {
                        std::string vnm = m[1].str();
                        uint32_t swc = m[2].matched ? (uint32_t)std::string("xyzw").find(m[2].str()[0]) : 0u;
                        for (const auto& io : inputs) {
                            if (io.name == vnm && io.array_size == 0u && io.columns <= 1u &&
                                !io.is_flat && io.basetype == SPVC_BASETYPE_FP32 &&
                                io.location < SM_MAX_VARYINGS && (io.component + swc) < 4u) {
                                trivial_fdepth_io = true;
                                tf_off = 1u + io.location;
                                tf_comp = io.component + swc;
                                tf_nopersp = io.is_noperspective;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    if (is_fused_vsfs) {
        ss << "vec4 sm_gl_Position;\n"
           << "int  sm_vidx;\n"
           << "int  sm_iidx;\n"
           << "int  sm_base_vertex;\n"
           << "int  sm_base_instance;\n\n";
        ss << vs_body << "\n\n";
        ss << "void sm_run_fused_quad_vert(uint gid) {\n"
           << "    sm_base_instance = int(sm_fs.qv_finst);\n"
           << "    sm_base_vertex   = int(sm_fs.qv_fvert);\n"
           << "    sm_iidx          = int(sm_fs.qv_finst);\n"
           << "    sm_vidx          = int(sm_fs.qv_fvert + gid);\n";
        if (fmeta.vb_count >= 1u)
            ss << "    SmQuadVbU32 _sm_qvb0 = SmQuadVbU32(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        if (fmeta.vb_count >= 2u)
            ss << "    SmQuadVbU32 _sm_qvb1 = SmQuadVbU32(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        for (const auto& io : vs_inputs) {
            uint32_t ncols = std::max(1u, io.columns);
            uint32_t loc_step = (io.basetype == SPVC_BASETYPE_FP64 && io.vecsize >= 3u) ? 2u : 1u;
            for (uint32_t col = 0; col < ncols; ++col) {
                uint32_t target_loc = io.location + col * loc_step;
                const VkVertexInputAttributeDescription* found = nullptr;
                for (const auto& a : fused_vs->vtx_in->attrs) {
                    if (a.location == target_loc) { found = &a; break; }
                }
                if (found) {
                    ReflectedIO col_io = io;
                    col_io.location = target_loc;
                    col_io.columns = 1;
                    if (ncols > 1u) {
                        col_io.name = io.name + "[" + std::to_string(col) + "]";
                        col_io.glsl_type = glsl_type_str(io.basetype, io.vecsize);
                    }
                    int slot = (fmeta.vb_count >= 2u && fmeta.vb_binds[1] == (uint8_t)found->binding) ? 1 : 0;
                    std::string bda_arr    = (slot == 0) ? "_sm_qvb0.w" : "_sm_qvb1.w";
                    std::string bda_off    = (slot == 0) ? "((sm_fs.qv_vcount >> 16u) & 3u)" : "((sm_fs.qv_vcount >> 18u) & 3u)";
                    std::string bda_stride = (slot == 0) ? "sm_fs.qv_vb0_stride" : "sm_fs.qv_vb1_stride";
                    std::string bda_icond  = (slot == 0) ? "((sm_fs.qv_vcount & 256u) != 0u)" : "((sm_fs.qv_vcount & 512u) != 0u)";
                    ss << emit_attr_unpack(col_io, found, 1u, bda_arr, bda_off, bda_stride, bda_icond, "sm_fs.qv_finst");
                }
            }
        }
        ss << "    sm_user_vs_main();\n"
           << "    uint base_slot = gid * " << fused_stride << "u;\n"
           << "    sm_qv_smem[base_slot] = sm_gl_Position;\n";
        for (uint32_t k = 1u; k < fused_stride; ++k)
            ss << "    sm_qv_smem[base_slot + " << k << "u] = vec4(0.0);\n";
        const char* vcomps = "xyzw";
        std::unordered_map<uint32_t, std::vector<const ReflectedIO*>> vloc_map;
        for (const auto& io : vs_outputs) {
            if (io.array_size == 0 && io.columns <= 1u) {
                if (1u + io.location < fused_stride) vloc_map[io.location].push_back(&io);
            } else {
                uint32_t n = (io.array_size > 0) ? io.array_size : io.columns;
                for (uint32_t a = 0; a < n; ++a) {
                    uint32_t loc = io.location + a;
                    if (1u + loc >= fused_stride) continue;
                    std::string expr = io.name + "[" + std::to_string(a) + "]";
                    ss << "    sm_qv_smem[base_slot + " << (1u + loc) << "u] = "
                       << pack_varying_to_vec4(expr, io.basetype, io.vecsize) << ";\n";
                }
            }
        }
        for (const auto& kv : vloc_map) {
            uint32_t loc = kv.first;
            if (kv.second.size() == 1 && kv.second[0]->component == 0) {
                const ReflectedIO* p = kv.second[0];
                ss << "    sm_qv_smem[base_slot + " << (1u + loc) << "u] = "
                   << pack_varying_to_vec4(p->name, p->basetype, p->vecsize) << ";\n";
            } else {
                ss << "    {\n        vec4 _v = vec4(0.0);\n";
                for (const ReflectedIO* p : kv.second) {
                    std::string expr = p->name;
                    if (p->basetype == SPVC_BASETYPE_INT32) expr = "intBitsToFloat(" + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_UINT32) expr = "uintBitsToFloat(" + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_FP16) expr = (p->vecsize == 1 ? std::string("float(") : ("vec" + std::to_string(p->vecsize) + "(")) + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_INT16) expr = "intBitsToFloat(" + (p->vecsize == 1 ? std::string("int(") : ("ivec" + std::to_string(p->vecsize) + "(")) + expr + "))";
                    else if (p->basetype == SPVC_BASETYPE_UINT16) expr = "uintBitsToFloat(" + (p->vecsize == 1 ? std::string("uint(") : ("uvec" + std::to_string(p->vecsize) + "(")) + expr + "))";
                    std::string s = ".";
                    for (uint32_t c = 0; c < p->vecsize && (p->component + c) < 4; ++c) s += vcomps[p->component + c];
                    ss << "        _v" << s << " = " << expr << ";\n";
                }
                ss << "        sm_qv_smem[base_slot + " << (1u + loc) << "u] = _v;\n    }\n";
            }
        }
        ss << "}\n\n";
    }

    ss << body << "\n\n";

    auto sm_body_uses_ident = [&](const std::string& id) -> bool {
        if (id.empty()) return true;
        auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
        size_t fn_start = body.find("void sm_user_fs_main()");
        if (fn_start == std::string::npos) fn_start = 0;
        // Also scan any helper functions declared before sm_user_fs_main() by checking inside function bodies (depth > 0 after ')')
        size_t pos = fn_start;
        while (pos < body.size()) {
            size_t f = body.find(id, pos);
            if (f == std::string::npos) break;
            bool lb = (f == 0) || (!is_id(body[f - 1]) && body[f - 1] != '.');
            bool rb = (f + id.size() >= body.size()) || !is_id(body[f + id.size()]);
            if (lb && rb) return true;
            pos = f + 1;
        }
        // Check if any helper function precedes sm_user_fs_main()
        if (fn_start > 0 && body.find('(', 0) < fn_start) {
            int depth = 0;
            bool after_paren = false;
            for (size_t i = 0; i < fn_start; ++i) {
                char c = body[i];
                if (c == ')') after_paren = true;
                else if (c == ';') after_paren = false;
                else if (c == '{') { if (after_paren || depth > 0) depth++; }
                else if (c == '}') { if (depth > 0) { depth--; if (depth == 0) after_paren = false; } }
                else if (depth > 0 && i + id.size() <= fn_start && body.compare(i, id.size(), id) == 0) {
                    bool lb = (i == 0) || (!is_id(body[i - 1]) && body[i - 1] != '.');
                    bool rb = (i + id.size() >= fn_start) || !is_id(body[i + id.size()]);
                    if (lb && rb) return true;
                }
            }
        }
        return false;
    };

    // Locate optional Dual-Source Blending secondary color output (layout(location = 0, index = 1))
    const ReflectedIO* dual_src1 = nullptr;
    for (const auto& io : outputs) {
        if (io.array_size == 0 && io.location == 0 && io.index == 1) {
            dual_src1 = &io;
            break;
        }
    }

    const bool sp_peel_capable = (has_discard || need_any_blend);
    if ((!sp_peel_capable && !can_fused_depth_m4) || !need_any_blend) bacc_rts.clear();

    auto emit_rt_pack_write = [&](int rt_i, int kfc, uint32_t kwm, const std::string& buf, const std::string& ind, bool f16_rn = false) {
        auto apply_u32_lop = [&](const std::string& sw_expr, bool bgra_order) {
            if (!hints.logic_op_en) {
                ss << ind << buf << "[rpidx] = " << sw_expr << ";\n";
            } else {
                uint32_t bmask = 0;
                if (!bgra_order) {
                    if (kwm & 1u) bmask |= 0x000000FFu;
                    if (kwm & 2u) bmask |= 0x0000FF00u;
                    if (kwm & 4u) bmask |= 0x00FF0000u;
                    if (kwm & 8u) bmask |= 0xFF000000u;
                } else {
                    if (kwm & 4u) bmask |= 0x000000FFu;
                    if (kwm & 2u) bmask |= 0x0000FF00u;
                    if (kwm & 1u) bmask |= 0x00FF0000u;
                    if (kwm & 8u) bmask |= 0xFF000000u;
                }
                ss << ind << "{ uint sw = " << sw_expr << "; uint dw = " << buf << "[rpidx]; uint lw = sm_logic_op(" << hints.logic_op << "u, sw, dw); "
                   << buf << "[rpidx] = (dw & ~" << bmask << "u) | (lw & " << bmask << "u); }\n";
            }
        };
        if (kfc >= 0) {
            if (kfc == 0)      apply_u32_lop("sm_pack_unorm4x8_hw(out_c)", false);
            else if (kfc == 1) apply_u32_lop("sm_pack_unorm4x8_hw(out_c.bgra)", true);
            else if (kfc == 2) apply_u32_lop("sm_pack_srgb4x8_hw(out_c, false)", false);
            else if (kfc == 3) apply_u32_lop("sm_pack_srgb4x8_hw(out_c, true)", true);
            else if (kfc == 4) {
                const char* pf = f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz";
                ss << ind << "{ vec4 s16 = sm_safe_f16(out_c); " << buf << "[rpidx*2u] = " << pf << "(s16.rg); " << buf << "[rpidx*2u+1u] = " << pf << "(s16.ba); }\n";
            }
            else if (kfc == 5) ss << ind << buf << "[rpidx] = sm_f32_to_uf11(out_c.r) | (sm_f32_to_uf11(out_c.g) << 11u) | (sm_f32_to_uf10(out_c.b) << 22u);\n";
            else if (kfc == 6) ss << ind << buf << "[rpidx] = floatBitsToUint((isnan(out_c.r) || isinf(out_c.r)) ? 0.0 : out_c.r);\n";
            else if (kfc == 7) ss << ind << buf << "[rpidx] = " << (f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz") << "(sm_safe_f16(out_c).rg);\n";
            else if (kfc == 8) ss << ind << buf << "[rpidx*4u]=floatBitsToUint(out_c.r); " << buf << "[rpidx*4u+1u]=floatBitsToUint(out_c.g); " << buf << "[rpidx*4u+2u]=floatBitsToUint(out_c.b); " << buf << "[rpidx*4u+3u]=floatBitsToUint(out_c.a);\n";
            else if (kfc == 9) { ss << ind << "{ vec4 cl = clamp(out_c, 0.0, 1.0); uint sw9 = sm_unorm10_hw(cl.r)|(sm_unorm10_hw(cl.g)<<10u)|(sm_unorm10_hw(cl.b)<<20u)|(uint(round(cl.a*3.0))<<30u);\n";
                if (hints.logic_op_en) ss << ind << buf << "[rpidx] = sm_logic_op(" << hints.logic_op << "u, sw9, " << buf << "[rpidx]); }\n";
                else ss << ind << buf << "[rpidx] = sw9; }\n"; }
            else if (kfc == 10) ss << ind << buf << "[rpidx*2u] = floatBitsToUint(out_c.r); " << buf << "[rpidx*2u+1u] = floatBitsToUint(out_c.g);\n";
            else if (kfc == 12) apply_u32_lop("packSnorm4x8(clamp(out_c, -1.0, 1.0))", false);
            else if (kfc == 13) { uint32_t m13 = ((kwm&1u)?0xFFFFu:0u)|((kwm&2u)?0xFFFF0000u:0u);
                if (hints.logic_op_en) ss << ind << "{ uint sw=packUnorm2x16(clamp(out_c.rg,0.0,1.0)); uint dw=" << buf << "[rpidx]; " << buf << "[rpidx]=(dw&~" << m13 << "u)|(sm_logic_op(" << hints.logic_op << "u,sw,dw)&" << m13 << "u); }\n";
                else ss << ind << buf << "[rpidx] = packUnorm2x16(clamp(out_c.rg, 0.0, 1.0));\n"; }
            else if (kfc == 14) { uint32_t m14 = ((kwm&1u)?0xFFFFu:0u)|((kwm&2u)?0xFFFF0000u:0u);
                if (hints.logic_op_en) ss << ind << "{ uint sw=packSnorm2x16(clamp(out_c.rg,-1.0,1.0)); uint dw=" << buf << "[rpidx]; " << buf << "[rpidx]=(dw&~" << m14 << "u)|(sm_logic_op(" << hints.logic_op << "u,sw,dw)&" << m14 << "u); }\n";
                else ss << ind << buf << "[rpidx] = packSnorm2x16(clamp(out_c.rg, -1.0, 1.0));\n"; }
            else if (kfc == 15) {
                if (hints.logic_op_en) ss << ind << buf << "[rpidx*2u]=sm_logic_op(" << hints.logic_op << "u,packUnorm2x16(clamp(out_c.rg,0.0,1.0))," << buf << "[rpidx*2u]); " << buf << "[rpidx*2u+1u]=sm_logic_op(" << hints.logic_op << "u,packUnorm2x16(clamp(out_c.ba,0.0,1.0))," << buf << "[rpidx*2u+1u]);\n";
                else ss << ind << buf << "[rpidx*2u] = packUnorm2x16(clamp(out_c.rg, 0.0, 1.0)); " << buf << "[rpidx*2u+1u] = packUnorm2x16(clamp(out_c.ba, 0.0, 1.0));\n"; }
            else if (kfc == 16) {
                if (hints.logic_op_en) ss << ind << buf << "[rpidx*2u]=sm_logic_op(" << hints.logic_op << "u,packSnorm2x16(clamp(out_c.rg,-1.0,1.0))," << buf << "[rpidx*2u]); " << buf << "[rpidx*2u+1u]=sm_logic_op(" << hints.logic_op << "u,packSnorm2x16(clamp(out_c.ba,-1.0,1.0))," << buf << "[rpidx*2u+1u]);\n";
                else ss << ind << buf << "[rpidx*2u] = packSnorm2x16(clamp(out_c.rg, -1.0, 1.0)); " << buf << "[rpidx*2u+1u] = packSnorm2x16(clamp(out_c.ba, -1.0, 1.0));\n"; }
            else if (kfc == 17) ss << ind << "{ uint sh=(rpidx&3u)<<3u; uint v8=sm_unorm8_hw(out_c.r)&0xFFu; " << (hints.logic_op_en ? ("v8=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v8,(" + buf + "[rpidx>>2u]>>sh)&0xFFu)&0xFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>2u],~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u],v8<<sh); }\n";
            else if (kfc == 21) ss << ind << "{ uint sh=(rpidx&3u)<<3u; uint v8=uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu; " << (hints.logic_op_en ? ("v8=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v8,(" + buf + "[rpidx>>2u]>>sh)&0xFFu)&0xFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>2u],~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u],v8<<sh); }\n";
            else if (kfc == 18) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=(sm_unorm8_hw(out_c.r)&0xFFu)|((sm_unorm8_hw(out_c.g)&0xFFu)<<8u); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 22) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=(uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu)|((uint(int(round(clamp(out_c.g,-1.0,1.0)*127.0)))&0xFFu)<<8u); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 19) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=" << (f16_rn ? "packHalf2x16(vec2(sm_safe_f16(out_c).r, 0.0))" : "sm_f32_to_f16_rtz(sm_safe_f16(out_c).r)") << "&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 20) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=uint(round(clamp(out_c.r,0.0,1.0)*65535.0))&0xFFFFu; " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 23) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=uint(int(round(clamp(out_c.r,-1.0,1.0)*32767.0)))&0xFFFFu; " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 31) ss << ind << "{ uint sh=(rpidx&1u)<<4u; vec3 c=clamp(out_c.rgb,0.0,1.0); uint v16=(uint(round(c.r*31.0))<<11u)|(uint(round(c.g*63.0))<<5u)|uint(round(c.b*31.0)); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 32) ss << ind << "{ uint sh=(rpidx&1u)<<4u; vec4 c=clamp(out_c,0.0,1.0); uint v16=(uint(round(c.r*15.0))<<12u)|(uint(round(c.g*15.0))<<8u)|(uint(round(c.b*15.0))<<4u)|uint(round(c.a*15.0)); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
        } else {
            const char* pf = f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz";
            ss << ind << "if (fc == 4u)       { vec4 s16 = sm_safe_f16(out_c); " << buf << "[rpidx*2u] = " << pf << "(s16.rg); " << buf << "[rpidx*2u+1u] = " << pf << "(s16.ba); }\n";
            ss << ind << "else if (fc == 10u) { " << buf << "[rpidx*2u] = floatBitsToUint(out_c.r); " << buf << "[rpidx*2u+1u] = floatBitsToUint(out_c.g); }\n";
            ss << ind << "else if (fc == 15u) { " << buf << "[rpidx*2u] = packUnorm2x16(clamp(out_c.rg,0.0,1.0)); " << buf << "[rpidx*2u+1u] = packUnorm2x16(clamp(out_c.ba,0.0,1.0)); }\n";
            ss << ind << "else if (fc == 16u) { " << buf << "[rpidx*2u] = packSnorm2x16(clamp(out_c.rg,-1.0,1.0)); " << buf << "[rpidx*2u+1u] = packSnorm2x16(clamp(out_c.ba,-1.0,1.0)); }\n";
            ss << ind << "else if (fc == 8u)  { " << buf << "[rpidx*4u]=floatBitsToUint(out_c.r); " << buf << "[rpidx*4u+1u]=floatBitsToUint(out_c.g); " << buf << "[rpidx*4u+2u]=floatBitsToUint(out_c.b); " << buf << "[rpidx*4u+3u]=floatBitsToUint(out_c.a); }\n";
            ss << ind << "else if (fc == 17u) { uint sh=(rpidx&3u)<<3u; uint v8=sm_unorm8_hw(out_c.r)&0xFFu; atomicAnd(" << buf << "[rpidx>>2u], ~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u], v8<<sh); }\n";
            ss << ind << "else if (fc == 21u) { uint sh=(rpidx&3u)<<3u; uint v8=uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu; atomicAnd(" << buf << "[rpidx>>2u], ~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u], v8<<sh); }\n";
            ss << ind << "else if (fc == 18u) { uint sh=(rpidx&1u)<<4u; uint v16=(sm_unorm8_hw(out_c.r)&0xFFu)|((sm_unorm8_hw(out_c.g)&0xFFu)<<8u); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 22u) { uint sh=(rpidx&1u)<<4u; uint v16=(uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu)|((uint(int(round(clamp(out_c.g,-1.0,1.0)*127.0)))&0xFFu)<<8u); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 19u) { uint sh=(rpidx&1u)<<4u; uint v16=" << (f16_rn ? "packHalf2x16(vec2(sm_safe_f16(out_c).r, 0.0))" : "sm_f32_to_f16_rtz(sm_safe_f16(out_c).r)") << "&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 20u) { uint sh=(rpidx&1u)<<4u; uint v16=uint(round(clamp(out_c.r,0.0,1.0)*65535.0))&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 23u) { uint sh=(rpidx&1u)<<4u; uint v16=uint(int(round(clamp(out_c.r,-1.0,1.0)*32767.0)))&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 31u) { uint sh=(rpidx&1u)<<4u; vec3 c=clamp(out_c.rgb,0.0,1.0); uint v16=(uint(round(c.r*31.0))<<11u)|(uint(round(c.g*63.0))<<5u)|uint(round(c.b*31.0)); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 32u) { uint sh=(rpidx&1u)<<4u; vec4 c=clamp(out_c,0.0,1.0); uint v16=(uint(round(c.r*15.0))<<12u)|(uint(round(c.g*15.0))<<8u)|(uint(round(c.b*15.0))<<4u)|uint(round(c.a*15.0)); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            if (hints.logic_op_en) {
                ss << ind << "else { uint sw = sm_pack_u32_fmt(out_c, fc); uint dw = " << buf << "[rpidx]; uint lw = sm_logic_op(" << hints.logic_op << "u, sw, dw);\n"
                   << ind << "       bool bgr = (fc == 1u || fc == 3u); uint bm = (bgr ? (((wm&4u)!=0u?0xFFu:0u)|((wm&2u)!=0u?0xFF00u:0u)|((wm&1u)!=0u?0xFF0000u:0u)) : (((wm&1u)!=0u?0xFFu:0u)|((wm&2u)!=0u?0xFF00u:0u)|((wm&4u)!=0u?0xFF0000u:0u))) | ((wm&8u)!=0u?0xFF000000u:0u);\n"
                   << ind << "       " << buf << "[rpidx] = (dw & ~bm) | (lw & bm); }\n";
            } else {
                ss << ind << "else { " << buf << "[rpidx] = sm_pack_u32_fmt(out_c, fc); }\n";
            }
        }
    };

    auto emit_rt_bacc_clamp = [&](int kfc, const std::string& ind) {
        if (kfc >= 0) {
            if (kfc == 0 || kfc == 1)
                ss << ind << "out_c = vec4((min(uvec4(4095u), uvec4(clamp(out_c, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u) * (1.0 / 255.0);\n";
            else if (kfc == 2 || kfc == 3)
                ss << ind << "out_c = vec4(sm_srgb_to_lin(float(sm_srgb8_hw(out_c.r)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.g)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.b)) * (1.0 / 255.0)), float(sm_srgb_alpha_hw(out_c.a)) * (1.0 / 255.0));\n";
            else if (kfc <= 3 || kfc == 9 || kfc == 13 || kfc == 15 || kfc == 17 || kfc == 18 || kfc == 20 || kfc == 31 || kfc == 32)
                ss << ind << "out_c = clamp(out_c, 0.0, 1.0);\n";
            else if (kfc == 12 || kfc == 14 || kfc == 16 || kfc == 21 || kfc == 22 || kfc == 23)
                ss << ind << "out_c = clamp(out_c, -1.0, 1.0);\n";
            else if (kfc == 4 || kfc == 7 || kfc == 19)
                ss << ind << "{ vec4 _b16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(packHalf2x16(_b16.rg)), unpackHalf2x16(packHalf2x16(_b16.ba))); }\n";
            else if (kfc == 5)
                ss << ind << "out_c = vec4(sm_uf11_to_f32(sm_f32_to_uf11(out_c.r)), sm_uf11_to_f32(sm_f32_to_uf11(out_c.g)), sm_uf10_to_f32(sm_f32_to_uf10(out_c.b)), 1.0);\n";
        } else {
            ss << ind << "if (fc == 0u || fc == 1u) out_c = vec4((min(uvec4(4095u), uvec4(clamp(out_c, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u) * (1.0 / 255.0);\n";
            ss << ind << "else if (fc == 2u || fc == 3u) out_c = vec4(sm_srgb_to_lin(float(sm_srgb8_hw(out_c.r)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.g)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.b)) * (1.0 / 255.0)), float(sm_srgb_alpha_hw(out_c.a)) * (1.0 / 255.0));\n";
            ss << ind << "else if (fc == 9u || fc == 13u || fc == 15u || fc == 17u || fc == 18u || fc == 20u || fc == 31u || fc == 32u) out_c = clamp(out_c, 0.0, 1.0);\n";
            ss << ind << "else if (fc == 12u || fc == 14u || fc == 16u || fc == 21u || fc == 22u || fc == 23u) out_c = clamp(out_c, -1.0, 1.0);\n";
            ss << ind << "else if (fc == 4u || fc == 7u || fc == 19u) { vec4 _b16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(packHalf2x16(_b16.rg)), unpackHalf2x16(packHalf2x16(_b16.ba))); }\n";
            ss << ind << "else if (fc == 5u) out_c = vec4(sm_uf11_to_f32(sm_f32_to_uf11(out_c.r)), sm_uf11_to_f32(sm_f32_to_uf11(out_c.g)), sm_uf10_to_f32(sm_f32_to_uf10(out_c.b)), 1.0);\n";
        }
    };

    // Per-RT write helper: compile-time specialized when format/blend/writeMask/logicOp are known!
    auto emit_rt_store = [&](int rt_i, const ReflectedIO& io, bool reg_bacc_ctx, bool pf_sample1 = false) {
        std::string buf = "sm_col" + std::to_string(rt_i);
        std::string rts = std::to_string(rt_i) + "u";
        auto u4 = [&](const char* f) -> std::string {
            return std::string("sm_fs.") + f + "[" + std::to_string(rt_i >> 2) + "u]." + "xyzw"[rt_i & 3];
        };
        int kfc = hints.rt_fmt[rt_i];
        bool ben = hints.blend_en[rt_i] && !hints.logic_op_en;
        uint32_t kwm = hints.write_mask[rt_i] & 0xFu;
        if (kwm == 0u) return;

        ss << "        if ((sm_fs.rt_active_mask & (1u << " << rts << ")) != 0u) {\n";
        ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x" << (pf_sample1 ? " + 1u" : "") << ";\n";
        bool is_int_io = (io.basetype == SPVC_BASETYPE_UINT32 || io.basetype == SPVC_BASETYPE_INT32 ||
                          kfc == 11 || (kfc >= 24 && kfc <= 30));
        if (is_int_io) {
            ss << "            uvec4 iv = ";
            if (io.vecsize == 4)      ss << "uvec4(" << io.name << ");\n";
            else if (io.vecsize == 3) ss << "uvec4(" << io.name << ", 0u);\n";
            else if (io.vecsize == 2) ss << "uvec4(" << io.name << ", 0u, 0u);\n";
            else                      ss << "uvec4(uint(" << io.name << "), 0u, 0u, 0u);\n";
            ss << "            uint ifc = " << (kfc >= 0 ? (std::to_string(kfc) + "u") : u4("rt_fmt")) << ";\n";
            auto lop_w = [&](const std::string& sw, const std::string& dw) -> std::string {
                if (!hints.logic_op_en) return sw;
                return "sm_logic_op(" + std::to_string(hints.logic_op) + "u, " + sw + ", " + dw + ")";
            };
            ss << "            if (ifc == 17u) {\n"
               << "                uint sh = (rpidx & 3u) << 3u; uint dw = (" << buf << "[rpidx >> 2u] >> sh) & 0xFFu;\n"
               << "                uint v8 = (" << lop_w("iv.x & 0xFFu", "dw") << ") & 0xFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 2u], ~(0xFFu << sh)); atomicOr(" << buf << "[rpidx >> 2u], v8 << sh);\n"
               << "            } else if (ifc == 20u) {\n"
               << "                uint sh = (rpidx & 1u) << 4u; uint dw = (" << buf << "[rpidx >> 1u] >> sh) & 0xFFFFu;\n"
               << "                uint v16 = (" << lop_w("iv.x & 0xFFFFu", "dw") << ") & 0xFFFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 1u], ~(0xFFFFu << sh)); atomicOr(" << buf << "[rpidx >> 1u], v16 << sh);\n"
               << "            } else if (ifc == 24u) {\n"
               << "                uint sh = (rpidx & 1u) << 4u; uint dw = (" << buf << "[rpidx >> 1u] >> sh) & 0xFFFFu;\n"
               << "                uint sw = (iv.x & 0xFFu) | ((iv.y & 0xFFu) << 8u);\n"
               << "                uint v16 = (" << lop_w("sw", "dw") << ") & 0xFFFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 1u], ~(0xFFFFu << sh)); atomicOr(" << buf << "[rpidx >> 1u], v16 << sh);\n"
               << "            } else if (ifc == 25u) {\n"
               << "                uint sw = (iv.x & 0xFFu) | ((iv.y & 0xFFu) << 8u) | ((iv.z & 0xFFu) << 16u) | ((iv.w & 0xFFu) << 24u);\n"
               << "                " << buf << "[rpidx] = " << lop_w("sw", buf + "[rpidx]") << ";\n"
               << "            } else if (ifc == 26u) {\n"
               << "                uint sw = (iv.x & 0xFFFFu) | ((iv.y & 0xFFFFu) << 16u);\n"
               << "                " << buf << "[rpidx] = " << lop_w("sw", buf + "[rpidx]") << ";\n"
               << "            } else if (ifc == 30u) {\n"
               << "                uint sw = (iv.x & 1023u) | ((iv.y & 1023u) << 10u) | ((iv.z & 1023u) << 20u) | ((iv.w & 3u) << 30u);\n"
               << "                " << buf << "[rpidx] = " << lop_w("sw", buf + "[rpidx]") << ";\n"
               << "            } else if (ifc == 27u) {\n"
               << "                uint sw0 = (iv.x & 0xFFFFu) | ((iv.y & 0xFFFFu) << 16u), sw1 = (iv.z & 0xFFFFu) | ((iv.w & 0xFFFFu) << 16u);\n"
               << "                " << buf << "[rpidx*2u] = " << lop_w("sw0", buf + "[rpidx*2u]") << ";\n"
               << "                " << buf << "[rpidx*2u+1u] = " << lop_w("sw1", buf + "[rpidx*2u+1u]") << ";\n"
               << "            } else if (ifc == 28u) {\n"
               << "                " << buf << "[rpidx*2u] = " << lop_w("iv.x", buf + "[rpidx*2u]") << ";\n"
               << "                " << buf << "[rpidx*2u+1u] = " << lop_w("iv.y", buf + "[rpidx*2u+1u]") << ";\n"
               << "            } else if (ifc == 29u) {\n"
               << "                " << buf << "[rpidx*4u+0u] = " << lop_w("iv.x", buf + "[rpidx*4u+0u]") << ";\n"
               << "                " << buf << "[rpidx*4u+1u] = " << lop_w("iv.y", buf + "[rpidx*4u+1u]") << ";\n"
               << "                " << buf << "[rpidx*4u+2u] = " << lop_w("iv.z", buf + "[rpidx*4u+2u]") << ";\n"
               << "                " << buf << "[rpidx*4u+3u] = " << lop_w("iv.w", buf + "[rpidx*4u+3u]") << ";\n"
               << "            } else {\n"
               << "                " << buf << "[rpidx] = " << lop_w("iv.x", buf + "[rpidx]") << ";\n"
               << "            }\n";
            ss << "        }\n";
            return;
        }
        const bool reg_bacc = (reg_bacc_ctx && ben && !is_int_io);
        const std::string bacc_var = (pf_sample1 ? "sm_bacc1_" : "sm_bacc_") + std::to_string(rt_i);
        const std::string bacc_v   = (pf_sample1 ? "sm_bacc1_v_" : "sm_bacc_v_") + std::to_string(rt_i);
        ss << "            vec4 out_c = ";
        if (io.vecsize == 4) ss << "vec4(" << io.name << ");\n";
        else if (io.vecsize == 3) ss << "vec4(" << io.name << ", 1.0);\n";
        else if (io.vecsize == 2) ss << "vec4(" << io.name << ", 0.0, 1.0);\n";
        else ss << "vec4(float(" << io.name << "), 0.0, 0.0, 1.0);\n";
        if (hints.line_smooth) {
            ss << "            if ((sm_fs.line_stipple_cfg & (1u << 26u)) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n"
               << "                float _v0 = sm_clip_verts[vi0 + 15u].y;\n"
               << "                float _vp = _v0 + (sm_clip_verts[vi1 + 15u].y - _v0) * l1 + (sm_clip_verts[vi2 + 15u].y - _v0) * l2;\n"
               << "                float _hw = sm_clip_verts[vi0 + 15u].w;\n"
               << "                float _cov = clamp((_hw + 0.6 - abs(_vp)) / 1.2, 0.0, 1.0);\n"
               << "                out_c.a *= _cov;\n"
               << "            }\n";
        }
        if (hints.alpha_to_one) {
            ss << "            if ((sm_fs.extra_cfg2 & 2u) != 0u) out_c.a = 1.0;\n";
        }
        if (ben) {
            ss << "            vec4 src1_c = ";
            if (rt_i == 0 && dual_src1) {
                if (dual_src1->vecsize == 4)      ss << "vec4(" << dual_src1->name << ");\n";
                else if (dual_src1->vecsize == 3) ss << "vec4(" << dual_src1->name << ", 1.0);\n";
                else if (dual_src1->vecsize == 2) ss << "vec4(" << dual_src1->name << ", 0.0, 1.0);\n";
                else                              ss << "vec4(float(" << dual_src1->name << "), 0.0, 0.0, 1.0);\n";
            } else {
                ss << "vec4(0.0);\n";
            }
        }

        const bool do_direct_img0 = (fs_direct_rt0_en && rt_i == 0 && !hints.logic_op_en);
        if (do_direct_img0) {
            ss << "            if ((sm_fs.extra_cfg & 0x80000000u) != 0u) {\n"
               << "                vec4 sm_dc = out_c;\n"
               << "                uint sm_dfc = sm_fs.rt_fmt[0].x;\n"
               << "                if (sm_dfc == 4u || sm_dfc == 7u || sm_dfc == 19u) sm_dc = sm_safe_f16(sm_dc);\n"
               << "                else if (sm_dfc == 6u) sm_dc.r = (isnan(sm_dc.r) || isinf(sm_dc.r)) ? 0.0 : sm_dc.r;\n"
               << "                imageStore(sm_direct_rt0, ivec2(p), sm_dc);\n"
               << "            } else {\n";
        }
        if (kfc >= 0) {
            bool need_wm = (kwm != 0xFu);
            bool need_rmw = ben || (need_wm && !hints.logic_op_en);
            if (need_rmw) {
                ss << "            vec4 dst_c;\n";
                if (reg_bacc) {
                    ss << "            if (sm_sp_blend && !sm_nanite_blay && " << bacc_v << ") {\n"
                       << "                dst_c = " << bacc_var << ";\n"
                       << "            } else {\n";
                }
                if (kfc == 4)       ss << "            dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx*2u]), unpackHalf2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 10) ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*2u]), uintBitsToFloat(" << buf << "[rpidx*2u+1u]), 0.0, 1.0);\n";
                else if (kfc == 15) ss << "            dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx*2u]), unpackUnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 16) ss << "            dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx*2u]), unpackSnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 8)  ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*4u]), uintBitsToFloat(" << buf << "[rpidx*4u+1u]), uintBitsToFloat(" << buf << "[rpidx*4u+2u]), uintBitsToFloat(" << buf << "[rpidx*4u+3u]));\n";
                else if (kfc == 5)  ss << "            { uint pk = " << buf << "[rpidx]; dst_c = vec4(sm_uf11_to_f32(pk&0x7FFu), sm_uf11_to_f32((pk>>11u)&0x7FFu), sm_uf10_to_f32((pk>>22u)&0x3FFu), 1.0); }\n";
                else if (kfc == 6)  ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx]), 0.0, 0.0, 1.0);\n";
                else if (kfc == 7)  ss << "            dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 9)  ss << "            { uint pk = " << buf << "[rpidx]; dst_c = vec4(float(pk&1023u)/1023.0, float((pk>>10u)&1023u)/1023.0, float((pk>>20u)&1023u)/1023.0, float((pk>>30u)&3u)/3.0); }\n";
                else if (kfc == 12) ss << "            dst_c = unpackSnorm4x8(" << buf << "[rpidx]);\n";
                else if (kfc == 13) ss << "            dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 14) ss << "            dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 17) ss << "            { uint b8 = (" << buf << "[rpidx >> 2u] >> ((rpidx & 3u) << 3u)) & 0xFFu; dst_c = vec4(float(b8)/255.0, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 21) ss << "            { int s8 = bitfieldExtract(int(" << buf << "[rpidx >> 2u]), int((rpidx & 3u) << 3u), 8); dst_c = vec4(max(float(s8)/127.0, -1.0), 0.0, 0.0, 1.0); }\n";
                else if (kfc == 18) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float(w16&255u)/255.0, float((w16>>8u)&255u)/255.0, 0.0, 1.0); }\n";
                else if (kfc == 22) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,8))/127.0,-1.0), max(float(bitfieldExtract(int(w16),8,8))/127.0,-1.0), 0.0, 1.0); }\n";
                else if (kfc == 19) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(unpackHalf2x16(w16).x, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 20) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float(w16)/65535.0, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 23) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,16))/32767.0,-1.0), 0.0, 0.0, 1.0); }\n";
                else if (kfc == 31) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float((w16>>11u)&31u)/31.0, float((w16>>5u)&63u)/63.0, float(w16&31u)/31.0, 1.0); }\n";
                else if (kfc == 32) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float((w16>>12u)&15u)/15.0, float((w16>>8u)&15u)/15.0, float((w16>>4u)&15u)/15.0, float(w16&15u)/15.0); }\n";
                else if (kfc == 1)  ss << "            dst_c = unpackUnorm4x8(" << buf << "[rpidx]).bgra;\n";
                else if (kfc == 2)  ss << "            { dst_c = unpackUnorm4x8(" << buf << "[rpidx]); dst_c.rgb = vec3(sm_srgb_to_lin(dst_c.r), sm_srgb_to_lin(dst_c.g), sm_srgb_to_lin(dst_c.b)); }\n";
                else if (kfc == 3)  ss << "            { dst_c = unpackUnorm4x8(" << buf << "[rpidx]).bgra; dst_c.rgb = vec3(sm_srgb_to_lin(dst_c.r), sm_srgb_to_lin(dst_c.g), sm_srgb_to_lin(dst_c.b)); }\n";
                else                ss << "            dst_c = unpackUnorm4x8(" << buf << "[rpidx]);\n";
                if (reg_bacc) {
                    ss << "            }\n";
                }
                if (ben) {
                    const bool kfc_unorm = (kfc <= 3 || kfc == 9 || kfc == 13 || kfc == 15 || kfc == 17 || kfc == 18 || kfc == 20 || kfc == 31 || kfc == 32);
                    const bool kfc_snorm = (kfc == 12 || kfc == 14 || kfc == 16 || kfc == 21 || kfc == 22 || kfc == 23);
                    if (kfc_unorm) {
                        ss << "            out_c = clamp(out_c, 0.0, 1.0);\n";
                        if (rt_i == 0 && dual_src1) ss << "            src1_c = clamp(src1_c, 0.0, 1.0);\n";
                    } else if (kfc_snorm) {
                        ss << "            out_c = clamp(out_c, -1.0, 1.0);\n";
                        if (rt_i == 0 && dual_src1) ss << "            src1_c = clamp(src1_c, -1.0, 1.0);\n";
                    } else if (kfc == 4 || kfc == 7 || kfc == 19) {
                        ss << "            { vec4 _s16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(sm_pack_f16x2_rtz(_s16.rg)), unpackHalf2x16(sm_pack_f16x2_rtz(_s16.ba))); }\n";
                    }
                    if (hints.has_adv_blend) {
                        ss << "            uint _bop = " << u4("rt_blend_op") << ";\n"
                           << "            if (_bop >= 16u) {\n";
                        if (kfc <= 3) ss << "                out_c = roundEven(clamp(out_c, 0.0, 1.0) * 255.0) * (1.0 / 255.0);\n";
                        ss << "                out_c = sm_adv_blend(_bop - 16u, out_c, dst_c, sm_fs.adv_blend_cfg);\n"
                           << "            } else {\n";
                    }
                    ss << "            vec3 sf_rgb = sm_blend_factor(" << u4("rt_src_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                    ss << "            vec3 df_rgb = sm_blend_factor(" << u4("rt_dst_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                    ss << "            float sf_a  = sm_blend_factor(" << u4("rt_src_alpha") << ", out_c, dst_c, src1_c).a;\n";
                    ss << "            float df_a  = sm_blend_factor(" << u4("rt_dst_alpha") << ", out_c, dst_c, src1_c).a;\n";
                    if (kfc_unorm) {
                        ss << "            sf_rgb = clamp(sf_rgb, 0.0, 1.0); df_rgb = clamp(df_rgb, 0.0, 1.0); sf_a = clamp(sf_a, 0.0, 1.0); df_a = clamp(df_a, 0.0, 1.0);\n";
                    } else if (kfc_snorm) {
                        ss << "            sf_rgb = clamp(sf_rgb, -1.0, 1.0); df_rgb = clamp(df_rgb, -1.0, 1.0); sf_a = clamp(sf_a, -1.0, 1.0); df_a = clamp(df_a, -1.0, 1.0);\n";
                    }
                    ss << "            out_c = vec4(sm_blend_combine3(" << u4("rt_blend_op") << ", out_c.rgb, dst_c.rgb, sf_rgb, df_rgb), "
                       << "sm_blend_combine1(" << u4("rt_alpha_op") << ", out_c.a, dst_c.a, sf_a, df_a));\n";
                    if (hints.has_adv_blend) ss << "            }\n";
                }
                if (need_wm && !hints.logic_op_en) {
                    ss << "            out_c = mix(dst_c, out_c, bvec4("
                       << ((kwm & 1u) ? "true" : "false") << ", "
                       << ((kwm & 2u) ? "true" : "false") << ", "
                       << ((kwm & 4u) ? "true" : "false") << ", "
                       << ((kwm & 8u) ? "true" : "false") << "));\n";
                }
            }
            if (reg_bacc) {
                ss << "            if (sm_sp_blend && !sm_nanite_blay) {\n";
                emit_rt_bacc_clamp(kfc, "                ");
                ss << "                " << bacc_var << " = out_c;\n"
                   << "                " << bacc_v << " = true;\n"
                   << "            } else {\n";
                emit_rt_pack_write(rt_i, kfc, kwm, buf, "                ", ben);
                ss << "            }\n";
            } else {
                emit_rt_pack_write(rt_i, kfc, kwm, buf, "            ", ben);
            }
        } else {
            ss << "            uint fc = " << u4("rt_fmt") << ";\n";
            ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            ss << "            if (wm != 0u) {\n";
            ss << "                bool do_bl = (" << u4("rt_blend_en") << " != 0u)" << (hints.logic_op_en ? " && false" : "") << ";\n";
            ss << "                if (do_bl || wm != 0xFu) {\n";
            ss << "                    vec4 dst_c;\n";
            if (reg_bacc) {
                ss << "                    if (sm_sp_blend && !sm_nanite_blay && " << bacc_v << ") {\n"
                   << "                        dst_c = " << bacc_var << ";\n"
                   << "                    } else {\n";
            }
            ss << "                    if (fc == 4u)       dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx*2u]), unpackHalf2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 10u) dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*2u]), uintBitsToFloat(" << buf << "[rpidx*2u+1u]), 0.0, 1.0);\n";
            ss << "                    else if (fc == 15u) dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx*2u]), unpackUnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 16u) dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx*2u]), unpackSnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 8u)  dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*4u]), uintBitsToFloat(" << buf << "[rpidx*4u+1u]), uintBitsToFloat(" << buf << "[rpidx*4u+2u]), uintBitsToFloat(" << buf << "[rpidx*4u+3u]));\n";
            ss << "                    else if (fc == 17u) { uint b8 = (" << buf << "[rpidx>>2u] >> ((rpidx&3u)<<3u)) & 0xFFu; dst_c = vec4(float(b8)/255.0, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 21u) { int s8 = bitfieldExtract(int(" << buf << "[rpidx>>2u]), int((rpidx&3u)<<3u), 8); dst_c = vec4(max(float(s8)/127.0, -1.0), 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 18u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float(w16&255u)/255.0, float((w16>>8u)&255u)/255.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 22u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,8))/127.0,-1.0), max(float(bitfieldExtract(int(w16),8,8))/127.0,-1.0), 0.0, 1.0); }\n";
            ss << "                    else if (fc == 19u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(unpackHalf2x16(w16).x, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 20u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float(w16)/65535.0, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 23u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,16))/32767.0,-1.0), 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 31u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float((w16>>11u)&31u)/31.0, float((w16>>5u)&63u)/63.0, float(w16&31u)/31.0, 1.0); }\n";
            ss << "                    else if (fc == 32u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float((w16>>12u)&15u)/15.0, float((w16>>8u)&15u)/15.0, float((w16>>4u)&15u)/15.0, float(w16&15u)/15.0); }\n";
            ss << "                    else dst_c = sm_unpack_u32_fmt(" << buf << "[rpidx], fc);\n";
            if (reg_bacc) {
                ss << "                    }\n";
            }
            if (ben) {
                ss << "                    if (do_bl) {\n";
                ss << "                        bool _bl_unorm = (fc <= 3u || fc == 9u || fc == 13u || fc == 15u || fc == 17u || fc == 18u || fc == 20u || fc == 31u || fc == 32u);\n";
                ss << "                        bool _bl_snorm = (!_bl_unorm) && (fc == 12u || fc == 14u || fc == 16u || fc == 21u || fc == 22u || fc == 23u);\n";
                ss << "                        if (_bl_unorm) { out_c = clamp(out_c, 0.0, 1.0);";
                if (rt_i == 0 && dual_src1) ss << " src1_c = clamp(src1_c, 0.0, 1.0);";
                ss << " }\n";
                ss << "                        else if (_bl_snorm) { out_c = clamp(out_c, -1.0, 1.0);";
                if (rt_i == 0 && dual_src1) ss << " src1_c = clamp(src1_c, -1.0, 1.0);";
                ss << " }\n";
                ss << "                        else if (fc == 4u || fc == 7u || fc == 19u) { vec4 _s16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(sm_pack_f16x2_rtz(_s16.rg)), unpackHalf2x16(sm_pack_f16x2_rtz(_s16.ba))); }\n";
                if (hints.has_adv_blend) {
                    ss << "                        uint _bop = " << u4("rt_blend_op") << ";\n"
                       << "                        if (_bop >= 16u) {\n"
                       << "                            if (fc <= 3u) out_c = roundEven(clamp(out_c, 0.0, 1.0) * 255.0) * (1.0 / 255.0);\n"
                       << "                            out_c = sm_adv_blend(_bop - 16u, out_c, dst_c, sm_fs.adv_blend_cfg);\n"
                       << "                        } else {\n";
                }
                ss << "                        vec3 sf_rgb = sm_blend_factor(" << u4("rt_src_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                ss << "                        vec3 df_rgb = sm_blend_factor(" << u4("rt_dst_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                ss << "                        float sf_a  = sm_blend_factor(" << u4("rt_src_alpha") << ", out_c, dst_c, src1_c).a;\n";
                ss << "                        float df_a  = sm_blend_factor(" << u4("rt_dst_alpha") << ", out_c, dst_c, src1_c).a;\n";
                ss << "                        if (_bl_unorm) { sf_rgb = clamp(sf_rgb, 0.0, 1.0); df_rgb = clamp(df_rgb, 0.0, 1.0); sf_a = clamp(sf_a, 0.0, 1.0); df_a = clamp(df_a, 0.0, 1.0); }\n";
                ss << "                        else if (_bl_snorm) { sf_rgb = clamp(sf_rgb, -1.0, 1.0); df_rgb = clamp(df_rgb, -1.0, 1.0); sf_a = clamp(sf_a, -1.0, 1.0); df_a = clamp(df_a, -1.0, 1.0); }\n";
                ss << "                        out_c = vec4(sm_blend_combine3(" << u4("rt_blend_op") << ", out_c.rgb, dst_c.rgb, sf_rgb, df_rgb), "
                   << "sm_blend_combine1(" << u4("rt_alpha_op") << ", out_c.a, dst_c.a, sf_a, df_a));\n";
                if (hints.has_adv_blend) ss << "                        }\n";
                ss << "                    }\n";
            }
            if (!hints.logic_op_en)
                ss << "                    if (wm != 0xFu) out_c = mix(dst_c, out_c, bvec4((wm&1u)!=0u, (wm&2u)!=0u, (wm&4u)!=0u, (wm&8u)!=0u));\n";
            ss << "                }\n";
            if (reg_bacc) {
                ss << "                if (sm_sp_blend && !sm_nanite_blay) {\n";
                emit_rt_bacc_clamp(-1, "                    ");
                ss << "                    " << bacc_var << " = out_c;\n"
                   << "                    " << bacc_v << " = true;\n"
                   << "                } else {\n";
                emit_rt_pack_write(rt_i, -1, 0xFu, buf, "                    ", ben);
                ss << "                }\n";
            } else {
                emit_rt_pack_write(rt_i, -1, 0xFu, buf, "                ", ben);
            }
            ss << "            }\n";
        }
        if (do_direct_img0) ss << "            }\n";
        ss << "        }\n";
    };

    ss << "bool sm_is_top_left(vec2 d) { return (d.y < 0.0) || (d.y == 0.0 && d.x > 0.0); }\n";
    ss << "vec4 sm_make_edge(vec2 a, vec2 b) {\n"
       << "    if (a.y < b.y || (a.y == b.y && a.x < b.x)) { vec2 d = b - a; return vec4(a.x, a.y, d.x, d.y); }\n"
       << "    else { vec2 d = a - b; return vec4(b.x, b.y, -d.x, -d.y); }\n"
       << "}\n";
    ss << "float sm_rcp_rn(float x) {\n"
       << "    precise float r = 1.0 / x;\n"
       << "    precise float e0 = fma(-x, r, 1.0); r = fma(r, e0, r);\n"
       << "    precise float e1 = fma(-x, r, 1.0); r = fma(r, e1, r);\n"
       << "    return r;\n"
       << "}\n";
    ss << "float sm_kahan_edge(vec4 e, float fx, float fy) {\n"
       << "    precise float dx = fx - e.x, dy = fy - e.y;\n"
       << "    precise float cd = e.w * dx;\n"
       << "    return fma(e.z, dy, -cd) + fma(-e.w, dx, cd);\n"
       << "}\n";
    ss << "float sm_edge_eval(vec2 a, vec2 b, float fx, float fy) {\n"
       << "    return sm_kahan_edge(sm_make_edge(a, b), fx, fy);\n"
       << "}\n";
    ss << "bool sm_depth_cmp(float fz, float rz, uint dop) {\n"
       << "    if (dop == 0u) return false;\n"
       << "    if (dop == 1u) return (fz <  rz);\n"
       << "    if (dop == 2u) return (fz == rz);\n"
       << "    if (dop == 3u) return (fz <= rz);\n"
       << "    if (dop == 4u) return (fz >  rz);\n"
       << "    if (dop == 5u) return (fz != rz);\n"
       << "    if (dop == 6u) return (fz >= rz);\n"
       << "    return true;\n"
       << "}\n";
    const bool early_stencil = (hints.stencil_en && !has_discard && !uses_frag_depth);
    const char* comps = "xyzw";

    auto emit_shade_body = [&](const char* eff_tri_expr, bool is_quad_mode, bool is_full_cov, bool use_shared_q = false, bool in_m4 = false, bool quad_occ = false, bool in_m5 = false) {
        const bool in_m4_ded = (in_m4 && is_mode4_only);
        const bool in_m4_a2  = (in_m4 && !is_mode4_only);
        const bool fb_smem   = (in_m4_ded || in_m5);
        if (fb_smem) {
            ss << "        uvec4 _fidx = sm_fb_idx[" << eff_tri_expr << "];\n";
            ss << "        vec4  _fzi  = sm_fb_zinv[" << eff_tri_expr << "];\n";
            ss << "        vec4  _fiw  = sm_fb_invw[" << eff_tri_expr << "];\n";
        } else if (use_shared_q) {
            ss << "        SmTriSetup ts = sm_qt[" << eff_tri_expr << "];\n";
        } else {
            ss << "        SmTriSetup ts = sm_tris[" << eff_tri_expr << "];\n";
        }
        if (is_quad_mode) {
            ss << "        uint sm_draw_id = 0u;\n";
        } else if (fb_smem) {
            ss << "        uint sm_draw_id = (_fidx.w >> 16u) & 0xFFFu;\n";
        } else {
            ss << "        uint sm_draw_id = (ts.idx.w >> 16u) & 0xFFFu;\n";
        }
        if (use_bindless_set) ss << "        sm_bl_mat_base = (sm_fs.batch_push_base + sm_draw_id) * 64u;\n";
        if (batched_push)     ss << push_init_code;
        if (batched_dyn_ubo)  ss << dyn_ubo_init_code;
        if (use_bindless_bda) ss << bindless_ubo_init_code;
        if (fb_smem) {
            if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_PrimitiveID"))
                ss << "        sm_gl_PrimitiveID = int((_fidx.x >> 23u) | ((_fidx.y >> 23u) << 9u) | ((_fidx.z >> 23u) << 18u));\n";
            if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_Layer"))
                ss << "        sm_gl_Layer = int(sm_fs.view_index);\n";
            if (sm_body_uses_ident("sm_gl_FrontFacing"))
                ss << "        sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
            else if (in_m4_ded)
                ss << "        if (SM_M4_STENCIL) sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
            else if (!in_m5)
                ss << "        sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
        } else {
            ss << "        sm_gl_PrimitiveID = int((ts.idx.x >> 23u) | ((ts.idx.y >> 23u) << 9u) | ((ts.idx.z >> 23u) << 18u));\n";
            ss << "        sm_gl_Layer = int(sm_fs.view_index);\n";
            ss << "        sm_gl_FrontFacing = (ts.idx.w & 0x80000000u) != 0u;\n";
        }
        if (in_m5) {
            ss << "        float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n";
            ss << "        bool sm_m2_ctr = false;\n";
            ss << "        float vfx = fx, vfy = fy;\n";
        } else if (in_m4_ded) {
            ss << "        float fx = qfx, fy = qfy;\n";
            ss << "        bool sm_m2_ctr = (SM_M4_MSAA >= 2u) && ((sm_fs.extra_cfg & 0x07000000u) == 0x05000000u);\n";
            ss << "        float vfx = fx, vfy = fy;\n";
            ss << "        if ((SM_M4_MSAA >= 2u) && sm_m2_ctr) {\n";
            ss << "            float _bx = float(p.x & ~1u), _by = float(p.y & ~1u);\n";
            ss << "            vfx = _bx + (((p.y & 1u) != 0u && (p.x & 1u) == 0u) ? 3.0 : 1.0);\n";
            ss << "            vfy = _by + (((p.y & 1u) != 0u && (p.x & 1u) != 0u) ? 3.0 : 1.0);\n";
            ss << "        }\n";
        } else {
            ss << "        float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n";
            ss << "        if ((sm_fs.extra_cfg2 & 2048u) != 0u) {\n";
            ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "                uint _sl_id = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
            ss << "                vec2 _sl = sm_fs.sample_locs[_sl_id];\n";
            ss << "                fx = float(p.x & ~1u) + _sl.x * 2.0;\n";
            ss << "                fy = float(p.y & ~1u) + _sl.y * 2.0;\n";
            ss << "            } else {\n";
            ss << "                fx = float(p.x) + sm_fs.sample_locs[0].x;\n";
            ss << "                fy = float(p.y) + sm_fs.sample_locs[0].y;\n";
            ss << "            }\n";
            ss << "        } else if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "            if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
            ss << "                fx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
            ss << "                fy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
            ss << "            } else {\n";
            ss << "                fx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
            ss << "                fy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
            ss << "            }\n";
            ss << "        }\n";
            if (in_m4_a2 && hints.has_vrs) {
                ss << "        float _sm_vrs_fx = fx, _sm_vrs_fy = fy;\n"
                   << "        if (sm_vrs_coarse && (sm_vrs_rw > 1u || sm_vrs_rh > 1u)) { fx = sm_vrs_cxy.x; fy = sm_vrs_cxy.y; }\n";
            }
            ss << "        bool sm_m2_ctr = ((sm_fs.extra_cfg & 0x07000000u) == 0x05000000u);\n";
            ss << "        float vfx = fx, vfy = fy;\n";
            ss << "        if (sm_m2_ctr) {\n";
            ss << "            float _bx = float(p.x & ~1u), _by = float(p.y & ~1u);\n";
            ss << "            vfx = _bx + (((p.y & 1u) != 0u && (p.x & 1u) == 0u) ? 3.0 : 1.0);\n";
            ss << "            vfy = _by + (((p.y & 1u) != 0u && (p.x & 1u) != 0u) ? 3.0 : 1.0);\n";
            ss << "        }\n";
        }
        ss << "        precise float l0, l1, l2, pz;\n";
        ss << "        precise float vl0, vl1, vl2, vpz;\n";
        if ((in_m4_ded || (!is_quad_mode && !in_m4_a2 && !in_m5)) && (hints.depth_write_en || hints.stencil_en || uses_frag_depth))
            ss << "        precise float pz1 = 0.0;\n";
        ss << "        float b0, b1, b2, wsum;\n";
        if (use_shared_q && !is_full_cov) {
            ss << "        SmTriSetup pe_b = sm_qe[" << eff_tri_expr << "];\n";
            ss << "        if ((pe_b.idx.w & 1u) != 0u) {\n";
            ss << "            vec3 _qpt = vec3(fx, fy, 1.0);\n";
            ss << "            float _he0 = dot(pe_b.v0.xyz, _qpt), _he1 = dot(pe_b.v1.xyz, _qpt), _he2 = dot(pe_b.v2.xyz, _qpt);\n";
            ss << "            float _hs = _he0 + _he1 + _he2;\n";
            ss << "            float _ihs = (abs(_hs) > 1e-12) ? (1.0 / _hs) : 0.0;\n";
            ss << "            b0 = _he0 * _ihs; b1 = _he1 * _ihs; b2 = 1.0 - b0 - b1;\n";
            ss << "            vec4 _hc0 = sm_qhom_c0[" << eff_tri_expr << "], _hc1 = sm_qhom_c1[" << eff_tri_expr << "], _hc2 = sm_qhom_c2[" << eff_tri_expr << "];\n";
            ss << "            float _hw = b0 * _hc0.w + b1 * _hc1.w + b2 * _hc2.w;\n";
            ss << "            float _ihw = (_hw > 1e-7) ? (1.0 / _hw) : 1.0;\n";
            ss << "            wsum = _ihw;\n";
            ss << "            l0 = b0 * _hc0.w * _ihw; l1 = b1 * _hc1.w * _ihw; l2 = (1.0 - l0) - l1;\n";
            ss << "            float _hndc_z = (b0 * _hc0.z + b1 * _hc1.z + b2 * _hc2.z) * _ihw;\n";
            ss << "            pz = clamp(fma(_hndc_z, sm_fs.quad_z.y - sm_fs.quad_z.x, sm_fs.quad_z.x), 0.0, 1.0);\n";
            ss << "            if (sm_m2_ctr) {\n";
            ss << "                vec3 _vqpt = vec3(vfx, vfy, 1.0);\n";
            ss << "                float _vhe0 = dot(pe_b.v0.xyz, _vqpt), _vhe1 = dot(pe_b.v1.xyz, _vqpt), _vhe2 = dot(pe_b.v2.xyz, _vqpt);\n";
            ss << "                float _vhs = _vhe0 + _vhe1 + _vhe2;\n";
            ss << "                float _vihs = (abs(_vhs) > 1e-12) ? (1.0 / _vhs) : 0.0;\n";
            ss << "                b0 = _vhe0 * _vihs; b1 = _vhe1 * _vihs; b2 = 1.0 - b0 - b1;\n";
            ss << "                float _vhw = b0 * _hc0.w + b1 * _hc1.w + b2 * _hc2.w;\n";
            ss << "                float _vihw = (_vhw > 1e-7) ? (1.0 / _vhw) : 1.0;\n";
            ss << "                wsum = _vihw;\n";
            ss << "                vl0 = b0 * _hc0.w * _vihw; vl1 = b1 * _hc1.w * _vihw; vl2 = (1.0 - vl0) - vl1;\n";
            ss << "                float _vhndc_z = (b0 * _hc0.z + b1 * _hc1.z + b2 * _hc2.z) * _vihw;\n";
            ss << "                vpz = clamp(fma(_vhndc_z, sm_fs.quad_z.y - sm_fs.quad_z.x, sm_fs.quad_z.x), 0.0, 1.0);\n";
            ss << "            } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            ss << "        } else {\n";
            ss << "            precise float _ev0 = sm_kahan_edge(pe_b.v0, fx, fy);\n";
            ss << "            precise float _ev1 = sm_kahan_edge(pe_b.v1, fx, fy);\n";
            ss << "            l0 = _ev0 * ts.area.x;\n";
            ss << "            l1 = _ev1 * ts.area.x;\n";
            ss << "            l2 = (1.0 - l0) - l1;\n";
            ss << "            precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
            ss << "            pz = clamp(fma(l2, _dz2, fma(l1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
            ss << "            if (sm_m2_ctr) {\n";
            ss << "                vl0 = sm_kahan_edge(pe_b.v0, vfx, vfy) * ts.area.x;\n";
            ss << "                vl1 = sm_kahan_edge(pe_b.v1, vfx, vfy) * ts.area.x;\n";
            ss << "                vl2 = (1.0 - vl0) - vl1;\n";
            ss << "                vpz = clamp(fma(vl2, _dz2, fma(vl1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
            ss << "            } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            ss << "            if (ts.v0.w == ts.v1.w && ts.v0.w == ts.v2.w) {\n";
            ss << "                wsum = ts.v0.w; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "            } else {\n";
            ss << "                float w0 = vl0 * ts.v0.w, w1 = vl1 * ts.v1.w, w2 = vl2 * ts.v2.w;\n";
            ss << "                wsum = w0 + w1 + w2;\n";
            ss << "                if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "                else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "            }\n";
            ss << "        }\n";
        } else if (fb_smem) {
            ss << "        l0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], fx, fy) * _fzi.w;\n";
            ss << "        l1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], fx, fy) * _fzi.w;\n";
            ss << "        l2 = (1.0 - l0) - l1;\n";
            ss << "        pz = clamp(fma(l2, _fzi.z, fma(l1, _fzi.y, _fzi.x)), 0.0, 1.0);\n";
            if (!in_m5) {
                ss << "        if (" << (in_m4_ded ? "(SM_M4_MSAA >= 2u) && " : "") << "sm_m2_ctr) {\n";
                ss << "            vl0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], vfx, vfy) * _fzi.w;\n";
                ss << "            vl1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], vfx, vfy) * _fzi.w;\n";
                ss << "            vl2 = (1.0 - vl0) - vl1;\n";
                ss << "            vpz = clamp(fma(vl2, _fzi.z, fma(vl1, _fzi.y, _fzi.x)), 0.0, 1.0);\n";
                if (in_m4_ded && (hints.depth_write_en || hints.stencil_en || uses_frag_depth)) {
                    ss << "            if (SM_M4_MSAA == 2u) {\n";
                    ss << "                precise float _l0s1 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], fx - 1.0, fy - 1.0) * _fzi.w;\n";
                    ss << "                precise float _l1s1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], fx - 1.0, fy - 1.0) * _fzi.w;\n";
                    ss << "                precise float _l2s1 = (1.0 - _l0s1) - _l1s1;\n";
                    ss << "                pz1 = clamp(fma(_l2s1, _fzi.z, fma(_l1s1, _fzi.y, _fzi.x)), 0.0, 1.0);\n";
                    ss << "            }\n";
                }
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            } else {
                ss << "        vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz;\n";
            }
            ss << "        if (_fiw.x == _fiw.y && _fiw.x == _fiw.z) {\n";
            ss << "            wsum = _fiw.x; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "        } else {\n";
            ss << "            float w0 = vl0 * _fiw.x, w1 = vl1 * _fiw.y, w2 = vl2 * _fiw.z;\n";
            ss << "            wsum = w0 + w1 + w2;\n";
            ss << "            if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "            else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "        }\n";
        } else {
            if (is_quad_mode) {
                if (use_shared_q) {
                    ss << "        SmTriSetup pe_b = sm_qe[" << eff_tri_expr << "];\n";
                } else if (is_full_cov) {
                    ss << "        SmTriSetup pe_b = sm_tris[17u];\n";
                } else {
                    ss << "        SmTriSetup pe_b = sm_tris[17u + " << eff_tri_expr << "];\n";
                }
                ss << "        precise float _ev0 = sm_kahan_edge(pe_b.v0, fx, fy);\n";
                ss << "        precise float _ev1 = sm_kahan_edge(pe_b.v1, fx, fy);\n";
                ss << "        l0 = _ev0 * ts.area.x;\n";
                ss << "        l1 = _ev1 * ts.area.x;\n";
                ss << "        l2 = (1.0 - l0) - l1;\n";
                ss << "        precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
                ss << "        pz = clamp(fma(l2, _dz2, fma(l1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                if (in_m4) {
                    ss << "        if (((sm_fs.extra_cfg2 >> 12u) & 3u) == 1u) {\n"
                       << "            float _czmn = clamp(min(ts.v0.z, min(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            float _czmx = clamp(max(ts.v0.z, max(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            pz = clamp(pz, _czmn, _czmx);\n"
                       << "        }\n";
                }
                if (in_m4 && hints.has_vrs) {
                    ss << "        if (sm_vrs_coarse) {\n"
                       << "            precise float _fl0 = sm_edge_eval(s1, s2, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl1 = sm_edge_eval(s2, s0, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl2 = (1.0 - _fl0) - _fl1;\n"
                       << "            pz = clamp(fma(_fl2, _dz2, fma(_fl1, _dz1, ts.v0.z)), 0.0, 1.0);\n"
                       << "        }\n";
                }
                ss << "        if (sm_m2_ctr) {\n";
                ss << "            vl0 = sm_kahan_edge(pe_b.v0, vfx, vfy) * ts.area.x;\n";
                ss << "            vl1 = sm_kahan_edge(pe_b.v1, vfx, vfy) * ts.area.x;\n";
                ss << "            vl2 = (1.0 - vl0) - vl1;\n";
                ss << "            vpz = clamp(fma(vl2, _dz2, fma(vl1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            } else {
                ss << "        vec2 s0 = ts.v0.xy, s1 = ts.v1.xy, s2 = ts.v2.xy;\n";
                ss << "        l0 = sm_edge_eval(s1, s2, fx, fy) * ts.area.x;\n";
                ss << "        l1 = sm_edge_eval(s2, s0, fx, fy) * ts.area.x;\n";
                ss << "        l2 = (1.0 - l0) - l1;\n";
                ss << "        precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
                ss << "        pz = clamp(fma(l2, _dz2, fma(l1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                if (in_m4) {
                    ss << "        if (((sm_fs.extra_cfg2 >> 12u) & 3u) == 1u) {\n"
                       << "            float _czmn = clamp(min(ts.v0.z, min(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            float _czmx = clamp(max(ts.v0.z, max(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            pz = clamp(pz, _czmn, _czmx);\n"
                       << "        }\n";
                }
                if (in_m4 && hints.has_vrs) {
                    ss << "        if (sm_vrs_coarse) {\n"
                       << "            precise float _fl0 = sm_edge_eval(s1, s2, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl1 = sm_edge_eval(s2, s0, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl2 = (1.0 - _fl0) - _fl1;\n"
                       << "            pz = clamp(fma(_fl2, _dz2, fma(_fl1, _dz1, ts.v0.z)), 0.0, 1.0);\n"
                       << "        }\n";
                }
                ss << "        if (sm_m2_ctr) {\n";
                ss << "            vl0 = sm_edge_eval(s1, s2, vfx, vfy) * ts.area.x;\n";
                ss << "            vl1 = sm_edge_eval(s2, s0, vfx, vfy) * ts.area.x;\n";
                ss << "            vl2 = (1.0 - vl0) - vl1;\n";
                ss << "            vpz = clamp(fma(vl2, _dz2, fma(vl1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                if (!is_quad_mode && !in_m4 && !in_m5 && (hints.depth_write_en || hints.stencil_en || uses_frag_depth)) {
                    ss << "            if (sm_pf_msaa2) {\n";
                    ss << "                precise float _l0s1 = sm_edge_eval(s1, s2, fx - 1.0, fy - 1.0) * ts.area.x;\n";
                    ss << "                precise float _l1s1 = sm_edge_eval(s2, s0, fx - 1.0, fy - 1.0) * ts.area.x;\n";
                    ss << "                precise float _l2s1 = (1.0 - _l0s1) - _l1s1;\n";
                    ss << "                pz1 = clamp(fma(_l2s1, _dz2, fma(_l1s1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                    ss << "            }\n";
                }
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            }
            ss << "        if (ts.v0.w == ts.v1.w && ts.v0.w == ts.v2.w) {\n";
            ss << "            wsum = ts.v0.w; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "        } else {\n";
            ss << "            float w0 = vl0 * ts.v0.w, w1 = vl1 * ts.v1.w, w2 = vl2 * ts.v2.w;\n";
            ss << "            wsum = w0 + w1 + w2;\n";
            ss << "            if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "            else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "        }\n";
        }
        if (in_m5) {
            if (sm_body_uses_ident("sm_gl_FragCoord"))
                ss << "        sm_gl_FragCoord = vec4(fx, fy, pz, wsum);\n";
        } else if (in_m4_ded) {
            const bool need_fc = sm_body_uses_ident("sm_gl_FragCoord");
            const bool need_sid = sm_body_uses_ident("sm_gl_SampleID");
            const bool need_spos = sm_body_uses_ident("sm_gl_SamplePosition");
            if (need_fc || need_sid || need_spos) {
                ss << "        if (SM_M4_MSAA != 0u && (SM_M4_MSAA != 3u || (sm_fs.extra_cfg & 0x01000000u) != 0u)) {\n";
                if (need_sid) {
                    ss << "            uint _sid = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
                    ss << "            sm_gl_SampleID = int(_sid);\n";
                }
                if (need_spos)
                    ss << "            sm_gl_SamplePosition = vec2(fx * 0.5 - float(p.x >> 1u), fy * 0.5 - float(p.y >> 1u));\n";
                if (need_fc)
                    ss << "            sm_gl_FragCoord = ((SM_M4_MSAA >= 2u) && sm_m2_ctr) ? vec4(vfx * 0.5, vfy * 0.5, vpz, wsum) : (((sm_fs.extra_cfg & 0x02000000u) != 0u) ? vec4(fx * 0.5, fy * 0.5, pz, wsum) : vec4(float(p.x >> 1u) + 0.5, float(p.y >> 1u) + 0.5, pz, wsum));\n";
                ss << "        }";
                if (need_fc) ss << " else {\n            sm_gl_FragCoord = vec4(fx, fy, pz, wsum);\n        }\n";
                else         ss << "\n";
            }
        } else {
            const bool need_fc = !is_fused_vsfs || sm_body_uses_ident("sm_gl_FragCoord");
            const bool need_sid = !is_fused_vsfs || sm_body_uses_ident("sm_gl_SampleID");
            const bool need_spos = !is_fused_vsfs || sm_body_uses_ident("sm_gl_SamplePosition");
            if (need_fc || need_sid || need_spos) {
                ss << "        if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
                if (need_sid) {
                    ss << "            uint _sid = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
                    ss << "            sm_gl_SampleID = int(_sid);\n";
                }
                if (need_spos)
                    ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[((p.y & 1u) << 1u) | (p.x & 1u)] : vec2(fx * 0.5 - float(p.x >> 1u), fy * 0.5 - float(p.y >> 1u));\n";
                if (need_fc)
                    ss << "            sm_gl_FragCoord = sm_m2_ctr ? vec4(vfx * 0.5, vfy * 0.5, vpz, wsum) : (((sm_fs.extra_cfg & 0x02000000u) != 0u) ? vec4(fx * 0.5, fy * 0.5, pz, wsum) : vec4(float(p.x >> 1u) + 0.5, float(p.y >> 1u) + 0.5, pz, wsum));\n";
                ss << "        }";
                if (need_fc || need_spos) {
                    ss << " else {\n";
                    if (need_spos) ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[0] : vec2(0.5);\n";
                    if (need_fc)   ss << "            sm_gl_FragCoord = vec4(fx, fy, pz, wsum);\n";
                    ss << "        }\n";
                } else {
                    ss << "\n";
                }
            }
            if (!is_fused_vsfs || uses_frag_depth || hints.depth_write_en || sm_body_uses_ident("sm_gl_FragDepth"))
                ss << "        sm_gl_FragDepth = pz;\n";
        }
        const std::string vbuf_name = is_fused_vsfs ? "sm_qv_smem" : "sm_clip_verts";
        const std::string vstr_expr = is_fused_vsfs ? (std::to_string(fused_stride) + "u") : "sm_fs.vert_stride_vec4";
        if (fb_smem) {
            ss << "        uint vi0 = (_fidx.x & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi1 = (_fidx.y & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi2 = (_fidx.z & 0x7FFFFFu) * " << vstr_expr << ";\n";
        } else {
            ss << "        uint vi0 = (ts.idx.x & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi1 = (ts.idx.y & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi2 = (ts.idx.z & 0x7FFFFFu) * " << vstr_expr << ";\n";
        }
        if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_BaryCoord") || sm_body_uses_ident("sm_gl_BaryCoordNoPersp") ||
            std::any_of(inputs.begin(), inputs.end(), [](const ReflectedIO& x){ return x.is_pervertex; })) {
            ss << "        bool _sm_bary_sw = (sm_gl_FrontFacing != ((sm_fs.extra_cfg2 & 1u) != 0u));\n";
            ss << "        bool _sm_bary_ur = ((sm_fs.extra_cfg2 & 32768u) != 0u);\n";
            ss << "        vec3 _sm_bp = _sm_bary_sw ? vec3(b0, b2, b1)   : vec3(b0, b1, b2);\n";
            ss << "        vec3 _sm_bn = _sm_bary_sw ? vec3(vl0, vl2, vl1) : vec3(vl0, vl1, vl2);\n";
            ss << "        sm_gl_BaryCoord        = _sm_bary_ur ? _sm_bp.yzx : _sm_bp;\n";
            ss << "        sm_gl_BaryCoordNoPersp = _sm_bary_ur ? _sm_bn.yzx : _sm_bn;\n";
        }

        if (reads_clip_dist || reads_cull_dist) {
            ss << "        if (sm_fs.vert_stride_vec4 >= 15u) {\n";
            ss << "            vec4 _ca0 = sm_clip_verts[vi0 + 13u], _cb0 = sm_clip_verts[vi0 + 14u];\n";
            ss << "            vec4 cda = _ca0 + (sm_clip_verts[vi1 + 13u] - _ca0) * b1 + (sm_clip_verts[vi2 + 13u] - _ca0) * b2;\n";
            ss << "            vec4 cdb = _cb0 + (sm_clip_verts[vi1 + 14u] - _cb0) * b1 + (sm_clip_verts[vi2 + 14u] - _cb0) * b2;\n";
            sm_emit_unpack_clip_cull(ss, "            ", "cda", "cdb", "((sm_fs.extra_cfg >> 16u) & 15u)",
                                     "sm_gl_ClipDistance", "sm_gl_CullDistance");
            ss << "        }\n";
        }

        for (const auto& io : inputs) {
            if (io.is_pervertex) {
                uint32_t pv_inner = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
                bool pv_is_2d = (io.num_array_dims >= 2);
                uint32_t pv_vcount = (io.num_array_dims >= 2 && io.array_size2 > 0) ? io.array_size2 : ((io.array_size > 0) ? io.array_size : 3u);
                if (pv_vcount > 3u) pv_vcount = 3u;
                std::string s;
                if (io.component == 0) {
                    s = swiz(io.vecsize);
                } else {
                    s = ".";
                    for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c];
                }
                ss << "        {\n"
                   << "            uint _pva = vi0, _pvb = _sm_bary_sw ? vi2 : vi1, _pvc = _sm_bary_sw ? vi1 : vi2;\n"
                   << "            uint _pvi[3] = _sm_bary_ur ? uint[3](_pvb, _pvc, _pva) : uint[3](_pva, _pvb, _pvc);\n";
                for (uint32_t v = 0; v < pv_vcount; ++v) {
                    for (uint32_t a = 0; a < pv_inner; ++a) {
                        uint32_t loc = io.location + a;
                        if (loc >= SM_MAX_VARYINGS) continue;
                        uint32_t off = 1u + loc;
                        std::string dst_var = pv_is_2d
                            ? (io.name + "[" + std::to_string(v) + "][" + std::to_string(a) + "]")
                            : (io.name + "[" + std::to_string(v) + "]");
                        std::string src_e = vbuf_name + "[_pvi[" + std::to_string(v) + "u] + " + std::to_string(off) + "u]" + s;
                        if (io.basetype == SPVC_BASETYPE_INT32)
                            ss << "            " << dst_var << " = floatBitsToInt(" << src_e << ");\n";
                        else if (io.basetype == SPVC_BASETYPE_UINT32)
                            ss << "            " << dst_var << " = floatBitsToUint(" << src_e << ");\n";
                        else if (io.basetype == SPVC_BASETYPE_INT16)
                            ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToInt(" << src_e << "));\n";
                        else if (io.basetype == SPVC_BASETYPE_UINT16)
                            ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToUint(" << src_e << "));\n";
                        else {
                            std::string cp = (io.basetype == SPVC_BASETYPE_FP16 || io.basetype == SPVC_BASETYPE_FP64)
                                ? (glsl_type_str(io.basetype, io.vecsize) + "(") : "";
                            std::string cs = cp.empty() ? "" : ")";
                            ss << "            " << dst_var << " = " << cp << src_e << cs << ";\n";
                        }
                    }
                }
                ss << "        }\n";
                continue;
            }
            if ((in_m5 || in_m4_ded || is_fused_vsfs) && !sm_body_uses_ident(io.name)) continue;
            uint32_t elems = (io.array_size > 0) ? io.array_size : std::max(1u, io.columns);
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc >= SM_MAX_VARYINGS) continue;
                uint32_t off = 1u + loc;
                std::string dst_var = (io.array_size > 0 || io.columns > 1u) ? (io.name + "[" + std::to_string(a) + "]") : io.name;
                std::string s;
                if (io.component == 0) {
                    s = swiz(io.vecsize);
                } else {
                    s = ".";
                    for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c];
                }
                ss << "        {\n";
                if (io.basetype == SPVC_BASETYPE_INT32) {
                    ss << "            " << dst_var << " = floatBitsToInt(" << vbuf_name << "[vi0 + " << off << "u]" << s << ");\n";
                } else if (io.basetype == SPVC_BASETYPE_UINT32) {
                    ss << "            " << dst_var << " = floatBitsToUint(" << vbuf_name << "[vi0 + " << off << "u]" << s << ");\n";
                } else if (io.basetype == SPVC_BASETYPE_INT16) {
                    ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToInt(" << vbuf_name << "[vi0 + " << off << "u]" << s << "));\n";
                } else if (io.basetype == SPVC_BASETYPE_UINT16) {
                    ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToUint(" << vbuf_name << "[vi0 + " << off << "u]" << s << "));\n";
                } else {
                    std::string cp = (io.basetype == SPVC_BASETYPE_FP16 || io.basetype == SPVC_BASETYPE_FP64)
                        ? (glsl_type_str(io.basetype, io.vecsize) + "(") : "";
                    std::string cs = cp.empty() ? "" : ")";
                    if (io.is_flat) {
                        ss << "            " << dst_var << " = " << cp << vbuf_name << "[vi0 + " << off << "u]" << s << cs << ";\n";
                    } else if (io.is_noperspective) {
                        ss << "            vec4 _v0 = " << vbuf_name << "[vi0 + " << off << "u];\n"
                           << "            vec4 interp = _v0 + (" << vbuf_name << "[vi1 + " << off << "u] - _v0) * vl1 + "
                           << "(" << vbuf_name << "[vi2 + " << off << "u] - _v0) * vl2;\n";
                        ss << "            " << dst_var << " = " << cp << "interp" << s << cs << ";\n";
                    } else {
                        ss << "            vec4 _v0 = " << vbuf_name << "[vi0 + " << off << "u];\n"
                           << "            vec4 interp = _v0 + (" << vbuf_name << "[vi1 + " << off << "u] - _v0) * b1 + "
                           << "(" << vbuf_name << "[vi2 + " << off << "u] - _v0) * b2;\n";
                        ss << "            " << dst_var << " = " << cp << "interp" << s << cs << ";\n";
                    }
                }
                ss << "        }\n";
            }
        }

        if (hints.has_discard_rects) {
            ss << "        if (lane_active && (sm_fs.extra_cfg2 & 4u) != 0u) {\n"
               << "            ivec2 _drp = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? ivec2(p >> 1u) : ivec2(p);\n"
               << "            uint _drn = min((sm_fs.extra_cfg2 >> 4u) & 15u, 8u);\n"
               << "            bool _dr_excl = (sm_fs.extra_cfg2 & 8u) != 0u;\n"
               << "            bool _dr_hit = false;\n"
               << "            for (uint _di = 0u; _di < _drn; ++_di) {\n"
               << "                ivec4 _dr = sm_fs.discard_rects[_di];\n"
               << "                if (_drp.x >= _dr.x && _drp.x < _dr.z && _drp.y >= _dr.y && _drp.y < _dr.w) { _dr_hit = true; break; }\n"
               << "            }\n"
               << "            bool _dr_pass = _dr_excl ? !_dr_hit : _dr_hit;\n"
               << "            if (!_dr_pass) { lane_active = false; sm_gl_HelperInvocation = true; }\n"
               << "        }\n";
        }

        if (early_stencil) {
            if (in_m4_ded) {
                ss << "        if (SM_M4_MSAA == 2u) {\n";
                ss << "            if (SM_M4_DTEST && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "                if (((sm_pf_mask & 1u) != 0u) && (fb_ref_d  < sm_fs.depth_bounds.x || fb_ref_d  > sm_fs.depth_bounds.y)) sm_pf_mask &= ~1u;\n";
                ss << "                if (((sm_pf_mask & 2u) != 0u) && (fb_ref_d1 < sm_fs.depth_bounds.x || fb_ref_d1 > sm_fs.depth_bounds.y)) sm_pf_mask &= ~2u;\n";
                ss << "            }\n";
                ss << "            if (SM_M4_STENCIL && !fb_ro_stn && sm_pf_mask != 0u && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "                uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "                uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "                uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    uint _epidx = pidx + _es;\n";
                ss << "                    uint old_s = sm_stencil_px[_epidx] & 0xFFu;\n";
                ss << "                    bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "                    bool dpass = true;\n";
                ss << "                    if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                        uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                        dpass = sm_depth_cmp((_es == 0u) ? pz : pz1, uintBitsToFloat(sm_depth_px[_epidx]), dop);\n";
                ss << "                    }\n";
                ss << "                    uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "                    uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "                    if (wmask != 0u) sm_stencil_px[_epidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "                    if (!spass || !dpass) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            lane_active = (sm_pf_mask != 0u); sm_gl_HelperInvocation = !lane_active;\n";
                ss << "        } else {\n";
            } else if (!is_quad_mode && !in_m4_a2 && !in_m5) {
                ss << "        if (sm_pf_msaa2) {\n";
                ss << "            if ((sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    float db_z = uintBitsToFloat(sm_depth_px[pidx + _es]);\n";
                ss << "                    if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            if (sm_pf_mask != 0u && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "                uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "                uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "                uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    uint _epidx = pidx + _es;\n";
                ss << "                    uint old_s = sm_stencil_px[_epidx] & 0xFFu;\n";
                ss << "                    bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "                    bool dpass = true;\n";
                ss << "                    if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                        uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                        dpass = sm_depth_cmp((_es == 0u) ? pz : pz1, uintBitsToFloat(sm_depth_px[_epidx]), dop);\n";
                ss << "                    }\n";
                ss << "                    uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "                    uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "                    if (wmask != 0u) sm_stencil_px[_epidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "                    if (!spass || !dpass) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            lane_active = (sm_pf_mask != 0u); sm_gl_HelperInvocation = !lane_active;\n";
                ss << "        } else {\n";
            }
            if (in_m4_ded) ss << "        if (SM_M4_DTEST) {\n";
            ss << "        if (lane_active && (sm_fs.extra_cfg & 512u) != 0u) {\n";
            ss << "            float db_z = " << (in_m4 ? "fb_ref_d" : "uintBitsToFloat(sm_depth_px[pidx])") << ";\n";
            ss << "            if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
            if (in_m4_ded) ss << "        }\n";
            if (in_m4_ded) ss << "        if (SM_M4_STENCIL) {\n";
            ss << "        if (lane_active && " << (in_m4_ded ? "!fb_ro_stn && " : "") << "(sm_fs.stencil_enable & 3u) == 3u) {\n";
            ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
            ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
            ss << "            uint cmask = (scfg >> 16u) & 0xFFu;\n";
            ss << "            uint wmask = (scfg >> 24u) & 0xFFu;\n";
            ss << "            uint old_s = sm_stencil_px[pidx] & 0xFFu;\n";
            ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
            ss << "            bool dpass = true;\n";
            ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
            ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
            ss << "                dpass = sm_depth_cmp(pz, uintBitsToFloat(sm_depth_px[pidx]), dop);\n";
            ss << "            }\n";
            ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
            ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
            ss << "            if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
            ss << "            if (!spass || !dpass) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
            if (in_m4_ded) ss << "        }\n";
            if (in_m4_ded || (!is_quad_mode && !in_m4_a2 && !in_m5)) ss << "        }\n";
            if (in_m4_a2) {
                ss << "        if ((sm_fs.extra_cfg2 & 1024u) != 0u && (sm_fs.extra_cfg & 0x01000000u) != 0u) {\n"
                   << "            uint _sb2 = lane_active ? (1u << sm_quad_lane) : 0u;\n"
                   << "            uint _sm2 = _sb2 | subgroupQuadSwapHorizontal(_sb2); _sm2 |= subgroupQuadSwapVertical(_sm2);\n"
                   << "            sm_gl_SampleMaskIn[0] = int(_sm2);\n"
                   << "        }\n";
            }
        }
        // v1.5 Inline Read-Only Early-Z for Fused Quad FS (skybox, deferred lighting, fog, SSAO, SSR quads!)
        if (is_quad_mode && !uses_frag_depth && hints.depth_test_en) {
            ss << "        if (lane_active && (sm_fs.extra_cfg & 32u) != 0u) {\n";
            ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "            if (!sm_depth_cmp(pz, uintBitsToFloat(sm_depth_px[pidx]), fq_dop)) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
        }
        // Zero-init non-array output globals to eliminate loop-carried PHI shared-mem spills on Hopper!
        if (!in_m5) {
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.columns <= 1u) {
                    if (io.location < SM_MAX_MRT && (hints.write_mask[io.location] & 0xFu) == 0u) continue;
                    ss << "        " << io.name << " = " << glsl_type_str(io.basetype, io.vecsize) << "(0);\n";
                }
            }
        }
        if (!in_m4_ded || uses_frag_depth || sm_body_uses_ident("sm_gl_FragDepth"))
            ss << "        sm_gl_FragDepth = pz;\n";
        else
            ss << "        if (SM_M4_DWRITE) sm_gl_FragDepth = pz;\n";
        ss << "        sm_discarded = false;\n";
        const char* fs_fn_call = "sm_user_fs_main();";
        if (enable_pstats_bda) {
            ss << "        if ((sm_fs.extra_cfg2 & 256u) != 0u) {\n"
               << "            uint _pfs_c = subgroupBallotBitCount(subgroupBallot(lane_active));\n"
               << "            if (subgroupElect() && _pfs_c > 0u) {\n"
               << "                SmQ64Buf _pq = SmQ64Buf(packUint2x32(uvec2(sm_fs.pstats_bda_lo, sm_fs.pstats_bda_hi)));\n"
               << "                atomicAdd(_pq.v[sm_fs.pstats_query_slot], uint64_t(_pfs_c));\n"
               << "            }\n"
               << "        }\n";
        }
        if (in_m4_a2 && hints.has_vrs) {
            ss << "        if (sm_vrs_coarse) {\n"
               << "            if (sm_vrs_is_ldr) {\n"
               << "                sm_user_fs_main();\n"
               << "                sm_vrs_ldr[sm_vrs_bid] = sm_discarded ? 0u : 1u;\n";
            if (uses_frag_depth) ss << "                sm_vrs_dep[sm_vrs_bid] = sm_gl_FragDepth;\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    ss << "                sm_vrs_out_" << io.location << "[sm_vrs_bid] = "
                       << pack_varying_to_vec4(io.name, io.basetype, io.vecsize) << ";\n";
                }
            }
            ss << "            }\n"
               << "            barrier();\n"
               << "            if (lane_active) {\n"
               << "                sm_discarded = (sm_vrs_ldr[sm_vrs_bid] == 0u);\n";
            if (uses_frag_depth) ss << "                sm_gl_FragDepth = sm_vrs_dep[sm_vrs_bid];\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    std::string sv = "sm_vrs_out_" + std::to_string(io.location) + "[sm_vrs_bid]" + swiz(io.vecsize);
                    if (io.basetype == SPVC_BASETYPE_INT32)
                        ss << "                " << io.name << " = floatBitsToInt(" << sv << ");\n";
                    else if (io.basetype == SPVC_BASETYPE_UINT32)
                        ss << "                " << io.name << " = floatBitsToUint(" << sv << ");\n";
                    else if (io.basetype == SPVC_BASETYPE_FP16)
                        ss << "                " << io.name << " = " << glsl_type_str(io.basetype, io.vecsize) << "(" << sv << ");\n";
                    else
                        ss << "                " << io.name << " = " << sv << ";\n";
                }
            }
            ss << "            }\n"
               << "            barrier();\n"
               << "        } else {\n";
            if (!fs_needs_quad_helpers) ss << "            if (lane_active) { sm_user_fs_main(); }\n";
            else                        ss << "            if (subgroupAny(lane_active)) { sm_user_fs_main(); }\n";
            ss << "        }\n";
        } else if (fb_smem) {
            if (!fs_needs_quad_helpers) {
                if (early_stencil && in_m4_ded) ss << "        if (!(SM_M4_STENCIL || SM_M4_DTEST) || lane_active) { " << fs_fn_call << " }\n";
                else if (early_stencil)     ss << "        if (lane_active) { " << fs_fn_call << " }\n";
                else                        ss << "        " << fs_fn_call << "\n";
            } else {
                if (early_stencil && in_m4_ded) {
                    ss << "        if (SM_M4_STENCIL || SM_M4_DTEST) { uint _ql2 = lane_active ? 1u : 0u; _ql2 |= subgroupQuadSwapHorizontal(_ql2); _ql2 |= subgroupQuadSwapVertical(_ql2); if (_ql2 != 0u) { " << fs_fn_call << " } } else { " << fs_fn_call << " }\n";
                } else if (early_stencil) {
                    ss << "        { uint _ql2 = lane_active ? 1u : 0u; _ql2 |= subgroupQuadSwapHorizontal(_ql2); _ql2 |= subgroupQuadSwapVertical(_ql2); if (_ql2 != 0u) { " << fs_fn_call << " } }\n";
                } else {
                    ss << "        " << fs_fn_call << "\n";
                }
            }
        } else if (!fs_needs_quad_helpers) {
            ss << "        if (lane_active) { " << fs_fn_call << " }\n";
        } else {
            ss << "        if (subgroupAny(lane_active)) { " << fs_fn_call << " }\n";
        }
        if (!is_quad_mode && hints.line_stipple) {
            ss << "        if (lane_active && !sm_discarded && (sm_fs.line_stipple_cfg & (1u << 25u)) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n"
               << "            float _u0 = sm_clip_verts[vi0 + 15u].x;\n"
               << "            float _u = _u0 + (sm_clip_verts[vi1 + 15u].x - _u0) * l1 + (sm_clip_verts[vi2 + 15u].x - _u0) * l2;\n"
               << "            uint _sf = max((sm_fs.line_stipple_cfg >> 16u) & 0x1FFu, 1u);\n"
               << "            uint _sp = sm_fs.line_stipple_cfg & 0xFFFFu;\n"
               << "            uint _sc = uint(max(_u, 0.0));\n"
               << "            uint _sb = (_sc / _sf) & 15u;\n"
               << "            if (((_sp >> _sb) & 1u) == 0u) sm_discarded = true;\n"
               << "        }\n";
        }
        if (in_m5) return;
        if (!is_quad_mode && !in_m4 && has_discard) {
            ss << "        if (lane_active && (sm_fs.mat_filter_id & 0x10000000u) != 0u) {\n";
            ss << "            sm_vis_px[pidx] = sm_discarded ? 0xFFFFFFFFFFFFFFFEul : 0xFFFFFFFFFFFFFFFFul;\n";
            ss << "        }\n";
            ss << "        if (lane_active && sm_discarded && sm_fs.peel_out_hdr != 0u) {\n";
            ss << "            sm_vis_px[pidx] = orig_vis;\n";
            ss << "            atomicOr(sm_peel_any, 1u);\n";
            ss << "        }\n";
        }
        if (in_m4_ded) {
            auto emit_m4_sample_commit = [&](bool s1) {
                const char* kvar = s1 ? "sm_keep1" : "sm_keep0";
                const char* pid_e = s1 ? "(pidx + 1u)" : "pidx";
                const char* rd_v  = s1 ? "fb_ref_d1" : "fb_ref_d";
                const char* dd_v  = s1 ? "fb_depth_dirty1" : "fb_depth_dirty";
                const char* pe_v  = s1 ? "fb_px_en1" : "fb_px_en";
                const char* pz_e  = uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : (s1 ? "pz1" : "pz");
                ss << "        bool " << kvar << " = ((sm_pf_mask & " << (s1 ? "2u" : "1u") << ") != 0u) && !sm_discarded;\n";
                if (!early_stencil) {
                    if (hints.depth_bounds_en) {
                        ss << "        if (SM_M4_DTEST && " << kvar << " && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                        ss << "            if (" << rd_v << " < sm_fs.depth_bounds.x || " << rd_v << " > sm_fs.depth_bounds.y) " << kvar << " = false;\n";
                        ss << "        }\n";
                    }
                    if (hints.stencil_en) {
                        ss << "        if (SM_M4_STENCIL && " << kvar << " && !fb_ro_stn && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                        ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                        ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                        ss << "            uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                        ss << "            uint old_s = sm_stencil_px[" << pid_e << "] & 0xFFu;\n";
                        ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                        ss << "            bool dpass = true;\n";
                        ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                        ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                        ss << "                dpass = sm_depth_cmp(" << pz_e << ", uintBitsToFloat(sm_depth_px[" << pid_e << "]), dop);\n";
                        ss << "            }\n";
                        ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                        ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                        ss << "            if (wmask != 0u) sm_stencil_px[" << pid_e << "] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                        ss << "            if (!spass || !dpass) " << kvar << " = false;\n";
                        ss << "        }\n";
                    }
                }
                if (uses_frag_depth && hints.depth_test_en) {
                    ss << "        if (SM_M4_DTEST && " << kvar << " && (sm_fs.extra_cfg & 32u) != 0u && (sm_fs.stencil_enable & 3u) != 3u) {\n";
                    ss << "            uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
                    ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), " << rd_v << ", ldop)) " << kvar << " = false;\n";
                    ss << "        }\n";
                }
                ss << "        if (" << kvar << ") {\n";
                ss << "            sm_occ_cnt += 1u;\n";
                if (hints.depth_write_en) {
                    ss << "            if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
                    ss << "                " << rd_v << " = " << pz_e << ";\n";
                    ss << "                m4_d_changed = true;\n";
                    ss << "                if (fb_db_en) " << pe_v << " = " << pe_v << " && (" << rd_v << " >= sm_fs.depth_bounds.x && " << rd_v << " <= sm_fs.depth_bounds.y);\n";
                    if (!fs_has_side_effects) {
                        ss << "                if (!SM_M4_STENCIL || fb_yslice) { " << dd_v << " = true; }\n";
                        ss << "                else { sm_depth_px[" << pid_e << "] = floatBitsToUint(" << rd_v << "); }\n";
                    } else {
                        ss << "                sm_depth_px[" << pid_e << "] = floatBitsToUint(" << rd_v << ");\n";
                    }
                    ss << "            }\n";
                }
                for (const auto& io : outputs) {
                    if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) emit_rt_store((int)io.location, io, !bacc_rts.empty(), s1);
                }
                ss << "        }\n";
            };
            ss << "        if (SM_M4_MSAA == 2u) {\n";
            emit_m4_sample_commit(false);
            emit_m4_sample_commit(true);
            ss << "        } else {\n";
        } else if (!is_quad_mode && !in_m4_a2) {
            ss << "        uint _pf_n = sm_pf_msaa2 ? 2u : 1u;\n";
            ss << "        uint _sav_px = p.x, _sav_pidx = pidx; float _sav_pz = pz;\n";
            ss << "        for (uint _pfs = 0u; _pfs < _pf_n; ++_pfs) {\n";
            ss << "        if (sm_pf_msaa2) { p.x = _sav_px + _pfs; pidx = _sav_pidx + _pfs; if (_pfs == 1u) pz = " << ((hints.depth_write_en || hints.stencil_en || uses_frag_depth) ? "pz1" : "_sav_pz") << "; }\n";
        }
        ss << "        bool sm_keep = " << ((!is_quad_mode && !in_m4) ? "(sm_pf_msaa2 ? ((sm_pf_mask & (1u << _pfs)) != 0u) : lane_active)" : "lane_active") << " && !sm_discarded;\n";
        if (!early_stencil) {
            if (hints.depth_bounds_en) {
                ss << "        if (" << (in_m4_ded ? "SM_M4_DTEST && " : "") << "sm_keep && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "            float db_z = " << (in_m4 ? "fb_ref_d" : "uintBitsToFloat(sm_depth_px[pidx])") << ";\n";
                ss << "            if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) sm_keep = false;\n";
                ss << "        }\n";
            }
            if (!is_mode5_only && hints.stencil_en) {
                ss << "        if (" << (in_m4_ded ? "SM_M4_STENCIL && " : "") << "sm_keep && " << (in_m4_ded ? "!fb_ro_stn && " : "") << "(sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "            uint cmask = (scfg >> 16u) & 0xFFu;\n";
                ss << "            uint wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "            uint old_s = sm_stencil_px[pidx] & 0xFFu;\n";
                ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "            bool dpass = true;\n";
                ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                float fz = " << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ";\n";
                ss << "                dpass = sm_depth_cmp(fz, uintBitsToFloat(sm_depth_px[pidx]), dop);\n";
                ss << "            }\n";
                ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "            if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "            if (!spass || !dpass) sm_keep = false;\n";
                ss << "        }\n";
            }
        }
        if (uses_frag_depth && hints.depth_test_en) {
            ss << "        if (" << (in_m4_ded ? "SM_M4_DTEST && " : "") << "sm_keep && (sm_fs.extra_cfg & 32u) != 0u && (sm_fs.stencil_enable & 3u) != 3u) {\n";
            ss << "            uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            if (in_m4) {
                ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), fb_ref_d, ldop)) sm_keep = false;\n";
            } else {
                ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), uintBitsToFloat(sm_depth_px[pidx]), ldop)) sm_keep = false;\n";
            }
            ss << "        }\n";
        }
        ss << "        if (sm_keep) {\n";
        if (!is_quad_mode) {
            ss << "            sm_occ_cnt += 1u;\n";
            if (sp_peel_capable || in_m4) ss << "            sm_px_kept = true;\n";
            if (hints.depth_write_en) {
                if (in_m4_ded && !fs_has_side_effects) {
                    ss << "            if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
                    ss << "                if (!SM_M4_STENCIL || fb_yslice) {\n";
                    ss << "                    fb_depth_dirty = true;\n";
                    ss << "                } else {\n";
                    ss << "                    sm_depth_px[pidx] = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                    ss << "                }\n";
                    ss << "            }\n";
                } else if (in_m4_a2 && uses_frag_depth && !early_any_blend && !fs_has_side_effects) {
                    ss << "            if (sm_fs.depth_write != 0u) fb_depth_dirty = true;\n";
                } else {
                    ss << "            if (" << (in_m4_ded ? "SM_M4_DWRITE && " : "") << "sm_fs.depth_write != 0u) {\n";
                    ss << "                uint sm_zu = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                    ss << "                if ((sm_fs.mat_filter_id & 0x40000000u) != 0u) {\n";
                    ss << "                    if ((sm_fs.mat_filter_id & 0x20000000u) != 0u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
                    ss << "                    else                                           atomicMin(sm_depth_px[pidx], sm_zu);\n";
                    ss << "                } else {\n";
                    ss << "                    sm_depth_px[pidx] = sm_zu;\n";
                    ss << "                }\n";
                    ss << "            }\n";
                }
            }
        } else {
            if (quad_occ) ss << "            sm_passed_occ = true;\n";
            if (hints.depth_write_en) {
                ss << "            if (sm_fs.depth_write != 0u) {\n";
                ss << "                sm_depth_px[pidx] = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                ss << "            }\n";
            }
        }
        for (const auto& io : outputs) {
            if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) emit_rt_store((int)io.location, io, !is_quad_mode && !bacc_rts.empty());
        }
        ss << "        }\n";
        if (in_m4_ded) {
            ss << "        }\n";
        } else if (!is_quad_mode && !in_m4_a2) {
            ss << "        }\n";
            ss << "        if (sm_pf_msaa2) { p.x = _sav_px; pidx = _sav_pidx; pz = _sav_pz; }\n";
        }
    };

    ss << "void main() {\n";
    ss << "    uint tid = gl_LocalInvocationIndex;\n";
    ss << "    sm_quad_lane = tid & 3u;\n";

    // =========================================================================
    // Wave 2B-2 Dedicated Mini Mode-5 Alpha-Test Module (`is_mode5_only == true`):
    //   Zero Mode 0/1/2/3/4 code, Zero color RT/blend/stencil bloat, spvtools::Optimizer
    //   backward-sliced alpha test, O(log2 N) sorted-bin slice lookup -> ~40 regs, max Hopper occupancy!
    // =========================================================================
    if (is_mode5_only) {
        // Wave 3C-2 / 3E-1: Lean-VGPR Mode 5 + Associative Interleaved-Chunk Hot-Tile Splitting (0B spill, 50% MaxOcc, 8-16x straggler speedup!)
        ss << "    uint _m5_raw_tid = sm_active_tiles[sm_fs.peel_in_base + gl_WorkGroupID.x];\n";
        ss << "    uint sm_tile_id = _m5_raw_tid & 0x3FFFFFu;\n";
        ss << "    uint fb_sub = tid >> 5u;\n";
        ss << "    uint fb_wq  = (tid >> 2u) & 7u;\n";
        ss << "    uvec2 p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (((fb_sub & 1u) << 3u) | ((fb_wq & 3u) << 1u) | (sm_quad_lane & 1u)),\n";
        ss << "                    (sm_tile_id / sm_fs.tiles_x) * 16u + (((fb_sub >> 1u) << 2u) | ((fb_wq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)));\n";
        ss << "    bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "    bool m5_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "    uint m5_my_mat   = sm_fs.mat_filter_id & 0x7Fu;\n";
        ss << "    bool m5_vis_mode = (sm_fs.extra_cfg & 0x08000000u) != 0u;\n";
        ss << "    if (tid == 0u) {\n";
        ss << "        sm_m5_sl_idx = (_m5_raw_tid >> 22u) & 15u;\n";
        ss << "        sm_m5_sl_cnt = ((_m5_raw_tid >> 26u) & 15u) + 1u;\n";
        ss << "        SmFbU32RW _tc0 = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "        sm_q_ntri = min(_tc0.w[sm_tile_id], sm_fs.qv_vb0_stride);\n";
        ss << "        if (!m5_mat_filt) {\n";
        ss << "            _tc0.w[sm_tile_id] = 0u;\n";
        ss << "            _tc0.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    barrier();\n";
        ss << "    if (sm_q_ntri == 0u) return;\n";
        ss << "    bool m5_direct_slice = (!m5_mat_filt) || (sm_q_ntri <= 4096u);\n";
        ss << "    if (m5_direct_slice) {\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            if (!m5_mat_filt) {\n";
        ss << "                sm_m5_lo = 0u; sm_m5_hi = sm_q_ntri;\n";
        ss << "            } else {\n";
        ss << "                SmFbU32RO _tb0 = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _bb0 = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                uint lo = 0u, hi = sm_q_ntri;\n";
        ss << "                while (lo < hi) {\n";
        ss << "                    uint mid = (lo + hi) >> 1u;\n";
        ss << "                    if ((_tb0.w[_bb0 + mid] >> 24u) < m5_my_mat) lo = mid + 1u;\n";
        ss << "                    else hi = mid;\n";
        ss << "                }\n";
        ss << "                uint slo = lo;\n";
        ss << "                hi = sm_q_ntri;\n";
        ss << "                while (lo < hi) {\n";
        ss << "                    uint mid = (lo + hi) >> 1u;\n";
        ss << "                    if ((_tb0.w[_bb0 + mid] >> 24u) <= m5_my_mat) lo = mid + 1u;\n";
        ss << "                    else hi = mid;\n";
        ss << "                }\n";
        ss << "                sm_m5_lo = slo; sm_m5_hi = lo;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        if (sm_m5_lo >= sm_m5_hi) return;\n";
        ss << "    }\n";
        ss << "    bool fb_gw = (((sm_fs.qv_vcount >> 4u) & 7u) == 4u || ((sm_fs.qv_vcount >> 4u) & 7u) == 6u);\n";
        ss << "    bool fb_tie_last = (((sm_fs.qv_vcount >> 4u) & 7u) == 3u || ((sm_fs.qv_vcount >> 4u) & 7u) == 6u);\n";
        ss << "    float fb_ref_d = in_bounds ? uintBitsToFloat(sm_depth_px[p.y * sm_fs.width + p.x]) : (fb_gw ? 1.0 : 0.0);\n";
        ss << "    bool fb_px_en = in_bounds && (((sm_fs.qv_vcount & 262144u) == 0u) || (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y));\n";
        ss << "    float fb_best_d = fb_ref_d;\n";
        ss << "    bool fb_d_hit = false;\n";
        ss << "    uint64_t fb_best_vis = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "    float fb_w_zmin = subgroupMin(fb_px_en ? fb_ref_d : 1e30);\n";
        ss << "    float fb_w_zmax = subgroupMax(fb_px_en ? fb_ref_d : -1e30);\n";
        ss << "    if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "    barrier();\n";
        ss << "    if (tid == 0u) {\n";
        ss << "        float mn = 1e30, mx = -1e30;\n";
        ss << "        for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "        sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "    }\n";
        ss << "    barrier();\n";
        ss << "    if (sm_fb_tzmin > sm_fb_tzmax) return;\n";
        ss << "    uint m5_wstart = m5_direct_slice ? sm_m5_lo : (sm_m5_sl_idx * 256u);\n";
        ss << "    uint m5_wend   = m5_direct_slice ? sm_m5_hi : sm_q_ntri;\n";
        ss << "    uint m5_wstep  = m5_direct_slice ? max(sm_m5_hi - sm_m5_lo, 1u) : (sm_m5_sl_cnt * 256u);\n";
        ss << "    for (uint wbase = m5_wstart; wbase < m5_wend; wbase += m5_wstep) {\n";
        ss << "        if (wbase > m5_wstart) barrier();\n";
        ss << "        uint mcnt = m5_direct_slice ? (sm_m5_hi - wbase) : min(256u, sm_q_ntri - wbase);\n";
        ss << "        if (!m5_direct_slice) {\n";
        ss << "            if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "            barrier();\n";
        ss << "            if (tid < mcnt) {\n";
        ss << "                SmFbU32RO _tbf = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint raw = _tbf.w[sm_tile_id * sm_fs.qv_vb0_stride + wbase + tid];\n";
        ss << "                if ((raw >> 24u) == m5_my_mat) {\n";
        ss << "                    uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                    sm_m5_filt[dst] = raw & 0x00FFFFFFu;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            mcnt = sm_fb_wcnt;\n";
        ss << "            barrier();\n";
        ss << "            if (mcnt == 0u) continue;\n";
        ss << "        }\n";
        ss << "        uint m5_cstart = m5_direct_slice ? (sm_m5_sl_idx << 6u) : 0u;\n";
        ss << "        uint m5_cstep  = m5_direct_slice ? (sm_m5_sl_cnt << 6u) : 64u;\n";
        ss << "        for (uint cbase = m5_cstart; cbase < mcnt; cbase += m5_cstep) {\n";
        ss << "            bool m5_tightened = (wbase > m5_wstart) || (cbase > m5_cstart);\n";
        ss << "            if (m5_tightened) {\n";
        ss << "                if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "                barrier();\n";
        ss << "                if (tid == 0u) {\n";
        ss << "                    float mn = 1e30, mx = -1e30;\n";
        ss << "                    for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                    sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            uint fb_cnt = min(64u, mcnt - cbase);\n";
        ss << "            if (tid < 16u) sm_fb_sub[tid >> 1u][tid & 1u] = 0u;\n";
        ss << "            barrier();\n";
        // Wave 3A/3C-2: Single-pass cooperative SmTriSetup load (BDA + tile Hi-Z localized to load block!)
        ss << "            if (tid < fb_cnt) {\n";
        ss << "                SmFbU32RO _tbl = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _btid = m5_direct_slice ? (_tbl.w[sm_tile_id * sm_fs.qv_vb0_stride + wbase + cbase + tid] & 0x00FFFFFFu) : sm_m5_filt[cbase + tid];\n";
        ss << "                SmTriSetup bt = sm_tris[_btid];\n";
        ss << "                bool bok = true;\n";
        ss << "                float tmn = clamp(min(bt.v0.z, min(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
        ss << "                float tmx = clamp(max(bt.v0.z, max(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
        ss << "                uint _dop0 = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "                float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
        ss << "                if (m5_vis_mode && m5_tightened) {\n";
        ss << "                    if (fb_gw) { if (tmx < _tz0) bok = false; }\n";
        ss << "                    else       { if (tmn > _tz1) bok = false; }\n";
        ss << "                } else {\n";
        ss << "                    if (_dop0 == 1u)      { if (tmn >= _tz1) bok = false; }\n";
        ss << "                    else if (_dop0 == 3u) { if (tmn >  _tz1) bok = false; }\n";
        ss << "                    else if (_dop0 == 4u) { if (tmx <= _tz0) bok = false; }\n";
        ss << "                    else if (_dop0 == 6u) { if (tmx <  _tz0) bok = false; }\n";
        ss << "                }\n";
        ss << "                int fb_tile_x0 = int((sm_tile_id % sm_fs.tiles_x) * 16u);\n";
        ss << "                int fb_tile_y0 = int((sm_tile_id / sm_fs.tiles_x) * 16u);\n";
        ss << "                float b_x0 = bt.area.y, b_y0 = bt.area.z, b_x1 = bt.area.w + 1.0, b_y1 = float(bt.idx.w & 0xFFFFu) + 1.0;\n";
        ss << "                if (bok && !(b_x1 + 1.5 < float(fb_tile_x0) || b_x0 - 1.5 > float(fb_tile_x0 + 16) || b_y1 + 1.5 < float(fb_tile_y0) || b_y0 - 1.5 > float(fb_tile_y0 + 16))) {\n";
        ss << "                    sm_fb_chunk_tids[tid] = _btid;\n";
        ss << "                    sm_fb_idx[tid]  = bt.idx;\n";
        ss << "                    sm_fb_invw[tid] = vec4(bt.v0.w, bt.v1.w, bt.v2.w, 0.0);\n";
        ss << "                    vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
        ss << "                    sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
        ss << "                    sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
        ss << "                    sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
        ss << "                    sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z - bt.v0.z, bt.v2.z - bt.v0.z, bt.area.x);\n";
        ss << "                    sm_fb_bb[tid]   = vec4(b_x0, b_y0, b_x1, b_y1);\n";
        ss << "                    sm_fb_zmm[tid]  = vec2(tmn, tmx);\n";
        ss << "                    sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
        ss << "                    int rx0 = clamp(int(floor(b_x0 - 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
        ss << "                    int rx1 = clamp(int(ceil(b_x1 + 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
        ss << "                    int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
        ss << "                    int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
        ss << "                    uint widx = tid >> 5u;\n";
        ss << "                    uint wbit = 1u << (tid & 31u);\n";
        ss << "                    for (int ry = ry0; ry <= ry1; ++ry)\n";
        ss << "                        for (int rx = rx0; rx <= rx1; ++rx)\n";
        ss << "                            atomicOr(sm_fb_sub[(ry << 1) | rx][widx], wbit);\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            if ((sm_fb_sub[fb_sub][0] | sm_fb_sub[fb_sub][1]) != 0u) {\n";
        ss << "                uvec2 m5_hmask = uvec2(0u);\n";
        ss << "                {\n";
        ss << "                float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
        ss << "                uint _dop1 = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
        ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "                for (uint fb_ph = 0u; fb_ph < 2u; ++fb_ph) {\n";
        ss << "                    uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
        ss << "                    uint fb_kb = fb_ph << 5u;\n";
        ss << "                    while (fb_msk != 0u) {\n";
        ss << "                        uint bk = fb_kb + uint(findLSB(fb_msk));\n";
        ss << "                        fb_msk &= (fb_msk - 1u);\n";
        ss << "                        vec2 zmm = sm_fb_zmm[bk];\n";
        ss << "                        if (m5_vis_mode && m5_tightened) {\n";
        ss << "                            if (fb_gw) { if (zmm.y < fb_w_zmin) continue; }\n";
        ss << "                            else       { if (zmm.x > fb_w_zmax) continue; }\n";
        ss << "                        } else {\n";
        ss << "                            if (_dop1 == 1u)      { if (zmm.x >= fb_w_zmax) continue; }\n";
        ss << "                            else if (_dop1 == 3u) { if (zmm.x >  fb_w_zmax) continue; }\n";
        ss << "                            else if (_dop1 == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
        ss << "                            else if (_dop1 == 6u) { if (zmm.y <  fb_w_zmin) continue; }\n";
        ss << "                        }\n";
        ss << "                        vec4 bb = sm_fb_bb[bk];\n";
        ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                        precise float _l0 = e0 * zi.w, _l1 = e1 * zi.w, _l2 = (1.0 - _l0) - _l1;\n";
        ss << "                                        float m5_fd = clamp(fma(_l2, zi.z, fma(_l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                        bool m5_ok = false;\n";
        ss << "                                        if (m5_vis_mode) {\n";
        ss << "                                            if (sm_depth_cmp(m5_fd, fb_ref_d, _dop1)) {\n";
        ss << "                                                uint m5_cur_tid = sm_fb_chunk_tids[bk];\n";
        ss << "                                                uint du = floatBitsToUint(m5_fd) & 0x7FFFFFFFu;\n";
        ss << "                                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
        ss << "                                                uint vis_lo = fb_tie_last ? (~m5_cur_tid) : m5_cur_tid;\n";
        ss << "                                                uint64_t m5_ckey = (uint64_t(d_u32) << 32) | uint64_t(vis_lo);\n";
        ss << "                                                m5_ok = (m5_ckey < fb_best_vis);\n";
        ss << "                                            }\n";
        ss << "                                        } else {\n";
        ss << "                                            m5_ok = fb_gw ? (m5_fd > fb_best_d) : (m5_fd < fb_best_d);\n";
        ss << "                                        }\n";
        ss << "                                        if (m5_ok) {\n";
        ss << "                                            if (bk < 32u) m5_hmask.x |= (1u << bk);\n";
        ss << "                                            else          m5_hmask.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                }\n";
            if (fs_needs_quad_helpers) {
                ss << "                bool m5_best_changed = false;\n";
                ss << "                uvec2 m5_qmask = m5_hmask;\n";
                ss << "                m5_qmask.x |= subgroupQuadSwapHorizontal(m5_qmask.x);\n";
                ss << "                m5_qmask.x |= subgroupQuadSwapVertical(m5_qmask.x);\n";
                ss << "                m5_qmask.y |= subgroupQuadSwapHorizontal(m5_qmask.y);\n";
                ss << "                m5_qmask.y |= subgroupQuadSwapVertical(m5_qmask.y);\n";
                ss << "                while (subgroupAny((m5_qmask.x | m5_qmask.y) != 0u)) {\n";
                ss << "                    bool quad_has = ((m5_qmask.x | m5_qmask.y) != 0u);\n";
                ss << "                    uint eff_tri = 0u;\n";
                ss << "                    bool lane_active = false;\n";
                ss << "                    if (quad_has) {\n";
                ss << "                        eff_tri = (m5_qmask.x != 0u) ? uint(findLSB(m5_qmask.x)) : (32u + uint(findLSB(m5_qmask.y)));\n";
                ss << "                        if (eff_tri < 32u) {\n";
                ss << "                            uint _mb = 1u << eff_tri;\n";
                ss << "                            m5_qmask.x &= ~_mb;\n";
                ss << "                            lane_active = ((m5_hmask.x & _mb) != 0u);\n";
                ss << "                        } else {\n";
                ss << "                            uint _mb = 1u << (eff_tri - 32u);\n";
                ss << "                            m5_qmask.y &= ~_mb;\n";
                ss << "                            lane_active = ((m5_hmask.y & _mb) != 0u);\n";
                ss << "                        }\n";
                ss << "                        if (lane_active && m5_best_changed) {\n";
                ss << "                            vec4 zi = sm_fb_zinv[eff_tri];\n";
                ss << "                            float _qfx = float(p.x) + 0.5, _qfy = float(p.y) + 0.5;\n";
                ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], _qfx, _qfy);\n";
                ss << "                            precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], _qfx, _qfy);\n";
                ss << "                            precise float _l0 = e0 * zi.w, _l1 = e1 * zi.w, _l2 = (1.0 - _l0) - _l1;\n";
                ss << "                            float m5_fd = clamp(fma(_l2, zi.z, fma(_l1, zi.y, zi.x)), 0.0, 1.0);\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint du = floatBitsToUint(m5_fd) & 0x7FFFFFFFu;\n";
                ss << "                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                                uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                                lane_active = (ckey < fb_best_vis);\n";
                ss << "                            } else {\n";
                ss << "                                lane_active = fb_gw ? (m5_fd > fb_best_d) : (m5_fd < fb_best_d);\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                        uint _ql4 = lane_active ? 1u : 0u;\n";
                ss << "                        _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
                ss << "                        _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
                ss << "                        quad_has = (_ql4 != 0u);\n";
                ss << "                    }\n";
                ss << "                    if (quad_has) {\n";
                ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
                ss << "                        sm_gl_SampleMask[0] = 1;\n";
                emit_shade_body("eff_tri", false, false, false, false, false, true);
                ss << "                        if (lane_active && !sm_discarded) {\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint du = floatBitsToUint(pz) & 0x7FFFFFFFu;\n";
                ss << "                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                                if (ckey < fb_best_vis) { fb_best_vis = ckey; fb_best_d = pz; m5_best_changed = true; }\n";
                ss << "                            } else if (fb_gw ? (pz > fb_best_d) : (pz < fb_best_d)) {\n";
                ss << "                                fb_best_d = pz; fb_d_hit = true; m5_best_changed = true;\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
                ss << "                }\n";
            } else {
                ss << "                bool m5_best_changed = false;\n";
                ss << "                while (subgroupAny((m5_hmask.x | m5_hmask.y) != 0u)) {\n";
                ss << "                    uint my_bk = 0xFFFFFFFFu;\n";
                ss << "                    float _qfx = float(p.x) + 0.5, _qfy = float(p.y) + 0.5;\n";
                ss << "                    while ((m5_hmask.x | m5_hmask.y) != 0u) {\n";
                ss << "                        uint cand = (m5_hmask.x != 0u) ? uint(findLSB(m5_hmask.x)) : (32u + uint(findLSB(m5_hmask.y)));\n";
                ss << "                        if (cand < 32u) m5_hmask.x &= ~(1u << cand);\n";
                ss << "                        else            m5_hmask.y &= ~(1u << (cand - 32u));\n";
                ss << "                        if (!m5_best_changed) { my_bk = cand; break; }\n";
                ss << "                        vec4 zi = sm_fb_zinv[cand];\n";
                ss << "                        precise float e0 = sm_kahan_edge(sm_fb_e0[cand], _qfx, _qfy);\n";
                ss << "                        precise float e1 = sm_kahan_edge(sm_fb_e1[cand], _qfx, _qfy);\n";
                ss << "                        precise float _l0 = e0 * zi.w, _l1 = e1 * zi.w, _l2 = (1.0 - _l0) - _l1;\n";
                ss << "                        float m5_fd = clamp(fma(_l2, zi.z, fma(_l1, zi.y, zi.x)), 0.0, 1.0);\n";
                ss << "                        bool ok = false;\n";
                ss << "                        if (m5_vis_mode) {\n";
                ss << "                            uint ctid = sm_fb_chunk_tids[cand];\n";
                ss << "                            uint du = floatBitsToUint(m5_fd) & 0x7FFFFFFFu;\n";
                ss << "                            uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                            uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                            ok = (ckey < fb_best_vis);\n";
                ss << "                        } else {\n";
                ss << "                            ok = fb_gw ? (m5_fd > fb_best_d) : (m5_fd < fb_best_d);\n";
                ss << "                        }\n";
                ss << "                        if (ok) { my_bk = cand; break; }\n";
                ss << "                    }\n";
                ss << "                    if (!subgroupAny(my_bk != 0xFFFFFFFFu)) break;\n";
                ss << "                    bool lane_active = (my_bk != 0xFFFFFFFFu);\n";
                ss << "                    if (lane_active) {\n";
                ss << "                        uint eff_tri = my_bk;\n";
                ss << "                        sm_gl_HelperInvocation = false;\n";
                ss << "                        sm_gl_SampleMask[0] = 1;\n";
                emit_shade_body("eff_tri", false, false, false, false, false, true);
                ss << "                        if (!sm_discarded) {\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint du = floatBitsToUint(pz) & 0x7FFFFFFFu;\n";
                ss << "                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                                if (ckey < fb_best_vis) { fb_best_vis = ckey; fb_best_d = pz; m5_best_changed = true; }\n";
                ss << "                            } else if (fb_gw ? (pz > fb_best_d) : (pz < fb_best_d)) {\n";
                ss << "                                fb_best_d = pz; fb_d_hit = true; m5_best_changed = true;\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
                ss << "                }\n";
            }
            ss << "                if (fb_gw) fb_w_zmin = subgroupMin(fb_px_en ? fb_best_d : 1e30);\n";
            ss << "                else       fb_w_zmax = subgroupMax(fb_px_en ? fb_best_d : -1e30);\n";
            ss << "            }\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    if (m5_vis_mode) {\n";
        ss << "        if (fb_best_vis != 0xFFFFFFFFFFFFFFFFul) {\n";
        ss << "            uint _opidx = p.y * sm_fs.width + p.x;\n";
        ss << "            if (m5_mat_filt || sm_m5_sl_cnt > 1u) atomicMin(sm_vis_px[_opidx], fb_best_vis);\n";
        ss << "            else                                  sm_vis_px[_opidx] = fb_best_vis;\n";
        ss << "        }\n";
        ss << "    } else {\n";
        ss << "        if (fb_d_hit) {\n";
        ss << "            uint _opidx = p.y * sm_fs.width + p.x;\n";
        ss << "            uint sm_zu = floatBitsToUint(fb_best_d) & 0x7FFFFFFFu;\n";
        ss << "            if (fb_gw) atomicMax(sm_depth_px[_opidx], sm_zu);\n";
        ss << "            else       atomicMin(sm_depth_px[_opidx], sm_zu);\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "fs_m5", out_comp_spv, err);
    }
    ss << "    uint quad_id = tid >> 2u;\n";
    ss << "    uint lx = ((quad_id & 7u) << 1u) | (sm_quad_lane & 1u);\n";
    ss << "    uint ly = ((quad_id >> 3u) << 1u) | ((sm_quad_lane >> 1u) & 1u);\n";

    // =========================================================================
    // SM_FS_MODE == 2u: Dedicated Ultra-Lean Fused-Quad FS (0 shared mem, 0 barriers,
    //                   0 VisBuf/WorkStealing/Peel/OccQuery/DepthWrite register bloat!)
    // =========================================================================
    if (!is_fused_vsfs && !is_mode4_only) {
    ss << "    if (SM_FS_MODE == 2u) {\n";
    ss << "        uvec2 p = gl_WorkGroupID.xy * 16u + uvec2(lx, ly);\n";
    ss << "        uvec2 qhdr = sm_tris[16u].idx.xy;\n";
    ss << "        uint ntri = qhdr.x;\n";
    ss << "        if (ntri == 0u) return;\n";
    ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
    ss << "        if (qhdr.y == 1u) {\n";
    ss << "            bool lane_active = (p.x < sm_fs.width && p.y < sm_fs.height) && !sm_m2_odd;\n";
    ss << "            uint pidx = (p.x < sm_fs.width && p.y < sm_fs.height) ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "            bool sm_passed_occ = false;\n";
    ss << "            sm_gl_HelperInvocation = !lane_active;\n";
    ss << "            sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("0u", true, true, false, false, true);
    ss << "            if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
    ss << "                uint occ_c = subgroupBallotBitCount(subgroupBallot(sm_passed_occ));\n";
    ss << "                if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
    ss << "            }\n";
    ss << "            return;\n";
    ss << "        }\n";
    ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height) && !sm_m2_odd;\n";
    ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "        uint my_tri = 0xFFFFFFFFu;\n";
    ss << "        if (in_bounds) {\n";
    ss << "            float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
    ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
    ss << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
    ss << "                    qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
    ss << "                } else {\n";
    ss << "                    qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            uint best_ord = 0u;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "            bool multi_dt = ((sm_fs.extra_cfg & 32u) != 0u) && (ntri > 1u);\n";
        ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
        ss << "            float fq_rz = multi_dt ? uintBitsToFloat(sm_depth_px[pidx]) : 0.0;\n";
    }
    ss << "            for (uint k = 0u; k < ntri; ++k) {\n";
    ss << "                SmTriSetup pe = sm_tris[17u + k];\n";
    ss << "                if (qfx < pe.area.y || qfx > pe.area.w + 1.0 || qfy < pe.area.z || qfy > float(pe.idx.y) + 1.0) continue;\n";
    ss << "                uint tlm = pe.idx.x;\n";
    ss << "                precise float e0 = sm_kahan_edge(pe.v0, qfx, qfy);\n";
    ss << "                if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                precise float e1 = sm_kahan_edge(pe.v1, qfx, qfy);\n";
    ss << "                if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                precise float e2 = sm_kahan_edge(pe.v2, qfx, qfy);\n";
    ss << "                if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                if (multi_dt) {\n";
        ss << "                    SmTriSetup qt = sm_tris[k];\n";
        ss << "                    precise float ql0 = e0 * pe.area.x, ql1 = e1 * pe.area.x, ql2 = (1.0 - ql0) - ql1;\n";
        ss << "                    precise float qdz1 = qt.v1.z - qt.v0.z, qdz2 = qt.v2.z - qt.v0.z;\n";
        ss << "                    precise float qz = clamp(fma(ql2, qdz2, fma(ql1, qdz1, qt.v0.z)), 0.0, 1.0);\n";
        ss << "                    if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                }\n";
    }
    ss << "                uint ord = ((pe.idx.z >> 24u) & 0x7Fu) + 1u;\n";
    ss << "                if (ord >= best_ord) { best_ord = ord; my_tri = k; }\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        bool active_px = (my_tri != 0xFFFFFFFFu);\n";
    ss << "        uint t0 = subgroupQuadBroadcast(my_tri, 0u);\n";
    ss << "        uint t1 = subgroupQuadBroadcast(my_tri, 1u);\n";
    ss << "        uint t2 = subgroupQuadBroadcast(my_tri, 2u);\n";
    ss << "        uint t3 = subgroupQuadBroadcast(my_tri, 3u);\n";
    ss << "        uint sq0 = 0xFFFFFFFFu, sq1 = 0xFFFFFFFFu, sq2 = 0xFFFFFFFFu, sq3 = 0xFFFFFFFFu;\n";
    ss << "        uint sm_qn = 0u;\n";
    ss << "        if (t0 != 0xFFFFFFFFu) { sq0 = t0; sm_qn = 1u; }\n";
    ss << "        if (t1 != 0xFFFFFFFFu && t1 != t0) { if (sm_qn == 0u) sq0 = t1; else sq1 = t1; sm_qn++; }\n";
    ss << "        if (t2 != 0xFFFFFFFFu && t2 != t0 && t2 != t1) { if (sm_qn == 0u) sq0 = t2; else if (sm_qn == 1u) sq1 = t2; else sq2 = t2; sm_qn++; }\n";
    ss << "        if (t3 != 0xFFFFFFFFu && t3 != t0 && t3 != t1 && t3 != t2) { if (sm_qn == 0u) sq0 = t3; else if (sm_qn == 1u) sq1 = t3; else if (sm_qn == 2u) sq2 = t3; else sq3 = t3; sm_qn++; }\n";
        ss << "        bool sm_passed_occ = false;\n";
        ss << "        for (uint sm_qi = 0u; sm_qi < sm_qn; ++sm_qi) {\n";
        ss << "            uint eff_tri = (sm_qi == 0u) ? sq0 : ((sm_qi == 1u) ? sq1 : ((sm_qi == 2u) ? sq2 : sq3));\n";
        ss << "            bool lane_active = active_px && (my_tri == eff_tri);\n";
        ss << "            sm_gl_HelperInvocation = !lane_active;\n";
        ss << "            sm_gl_SampleMask[0] = 1;\n";
        emit_shade_body("eff_tri", true, false, false, false, true);
        ss << "        }\n";
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupBallotBitCount(subgroupBallot(sm_passed_occ));\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
    ss << "    }\n";
    } // !is_fused_vsfs

    // =========================================================================
    // SM_FS_MODE == 3u / v1.8 1-Dispatch Fused VS+FS Quad:
    //   Zero VS dispatch, Zero VS->FS barrier, Zero HBM3 sm_clip_verts/sm_tris traffic!
    //   When is_fused_vsfs: threads 0..qv_vcount-1 run VS into sm_qv_smem, barrier(),
    //   then thread 0 runs inline triangle setup + SAT full-cover skip + shading!
    // =========================================================================
    if (!is_mode4_only) {
    if (is_fused_vsfs) {
        ss << "    {\n";
        ss << "        uint q_vc = min(sm_fs.qv_vcount & 0xFFu, 6u);\n";
        ss << "        if (tid < q_vc) { sm_run_fused_quad_vert(tid); }\n";
        ss << "        if (gl_SubgroupSize >= 6u) { subgroupMemoryBarrierShared(); subgroupBarrier(); } else { barrier(); }\n";
    } else {
        ss << "    if (SM_FS_MODE == 3u) {\n";
    }
    ss << "        uint q_tx = gl_WorkGroupID.x + (sm_fs.peel_in_base & 0xFFFFu);\n";
    ss << "        uint q_ty = gl_WorkGroupID.y + (sm_fs.peel_in_base >> 16u);\n";
    ss << "        uvec2 p = uvec2(q_tx, q_ty) * 16u + uvec2(lx, ly);\n";
    ss << "        if (tid == 0u) {\n";
    ss << "            uint qm = sm_fs.quad_meta;\n";
    ss << "            uint ntri_in = min(qm & 15u, 2u);\n";
    ss << "            uint qtopo = (qm >> 4u) & 7u;\n";
    ss << "            bool q_cull_b = (qm & 256u) != 0u;\n";
    ss << "            bool q_cull_f = (qm & 512u) != 0u;\n";
    ss << "            bool q_fcw    = (qm & 1024u) != 0u;\n";
    ss << "            bool q_dclamp = (qm & 2048u) != 0u;\n";
    ss << "            bool q_lpv    = (qm & 4096u) != 0u;\n";
    ss << "            bool q_pre    = (qm & 8192u) != 0u;\n";
    const std::string q_vbuf = is_fused_vsfs ? "sm_qv_smem" : "sm_clip_verts";
    ss << "            uint st = " << (is_fused_vsfs ? (std::to_string(fused_stride) + "u") : "sm_fs.vert_stride_vec4") << ";\n";
    ss << "            uint tx0 = q_tx * 16u, ty0 = q_ty * 16u;\n";
    ss << "            uint tx1 = min(tx0 + 15u, max(sm_fs.width, 1u) - 1u);\n";
    ss << "            uint ty1 = min(ty0 + 15u, max(sm_fs.height, 1u) - 1u);\n";
    ss << "            int scx0 = max(sm_fs.quad_sc.x, 0), scy0 = max(sm_fs.quad_sc.y, 0);\n";
    ss << "            int scx1 = min(sm_fs.quad_sc.z, int(sm_fs.width)), scy1 = min(sm_fs.quad_sc.w, int(sm_fs.height));\n";
    ss << "            uint out_n = 0u;\n";
    ss << "            if (int(tx0) < scx1 && int(tx1) >= scx0 && int(ty0) < scy1 && int(ty1) >= scy0) {\n";
    ss << "                for (uint tk = 0u; tk < ntri_in; ++tk) {\n";
    ss << "                    uint i0, i1, i2;\n";
    ss << "                    if (qtopo == 0u) {\n";
    ss << "                        if (!q_lpv) { i0 = tk * 3u;      i1 = tk * 3u + 1u; i2 = tk * 3u + 2u; }\n";
    ss << "                        else        { i0 = tk * 3u + 2u; i1 = tk * 3u;      i2 = tk * 3u + 1u; }\n";
    ss << "                    } else if (qtopo == 1u) {\n";
    ss << "                        uint par = tk & 1u;\n";
    ss << "                        if (q_pre && tk == 1u && floatBitsToUint(" << q_vbuf << "[0u].w) == 0x7FC0DEADu) par = 0u;\n";
    ss << "                        if (par == 0u) {\n";
    ss << "                            if (!q_lpv) { i0 = tk;      i1 = tk + 1u; i2 = tk + 2u; }\n";
    ss << "                            else        { i0 = tk + 2u; i1 = tk;      i2 = tk + 1u; }\n";
    ss << "                        } else {\n";
    ss << "                            if (!q_lpv) { i0 = tk;      i1 = tk + 2u; i2 = tk + 1u; }\n";
    ss << "                            else        { i0 = tk + 2u; i1 = tk + 1u; i2 = tk;      }\n";
    ss << "                        }\n";
    ss << "                    } else {\n";
    ss << "                        if (!q_lpv) { i0 = tk + 1u; i1 = tk + 2u; i2 = 0u; }\n";
    ss << "                        else        { i0 = tk + 2u; i1 = 0u;      i2 = tk + 1u; }\n";
    ss << "                    }\n";
    ss << "                    vec4 c0 = " << q_vbuf << "[i0 * st];\n";
    ss << "                    vec4 c1 = " << q_vbuf << "[i1 * st];\n";
    ss << "                    vec4 c2 = " << q_vbuf << "[i2 * st];\n";
    ss << "                    if (q_pre && (floatBitsToUint(c0.w) == 0x7FC0DEADu || floatBitsToUint(c1.w) == 0x7FC0DEADu || floatBitsToUint(c2.w) == 0x7FC0DEADu)) continue;\n";
    ss << "                    if (any(isnan(c0)) || any(isnan(c1)) || any(isnan(c2)) || any(isinf(c0)) || any(isinf(c1)) || any(isinf(c2))) continue;\n";
    ss << "                    if (c0.w <= 1e-6 && c1.w <= 1e-6 && c2.w <= 1e-6) continue;\n";
    ss << "                    if (c0.w > 1e-6 && c1.w > 1e-6 && c2.w > 1e-6) {\n";
    ss << "                        if ((c0.x < -c0.w && c1.x < -c1.w && c2.x < -c2.w) || (c0.x > c0.w && c1.x > c1.w && c2.x > c2.w) ||\n";
    ss << "                            (c0.y < -c0.w && c1.y < -c1.w && c2.y < -c2.w) || (c0.y > c0.w && c1.y > c1.w && c2.y > c2.w) ||\n";
    ss << "                            (!q_dclamp && ((c0.z < 0.0 && c1.z < 0.0 && c2.z < 0.0) || (c0.z > c0.w && c1.z > c1.w && c2.z > c2.w)))) continue;\n";
    ss << "                        precise float iw0 = sm_rcp_rn(c0.w), iw1 = sm_rcp_rn(c1.w), iw2 = sm_rcp_rn(c2.w);\n";
    ss << "                        float q_snap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 128.0 : 256.0;\n";
    ss << "                        float q_isnap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 0.0078125 : 0.00390625;\n";
    ss << "                        precise vec2 s0 = roundEven(vec2(fma(fma(c0.x * iw0, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c0.y * iw0, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise vec2 s1 = roundEven(vec2(fma(fma(c1.x * iw1, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c1.y * iw1, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise vec2 s2 = roundEven(vec2(fma(fma(c2.x * iw2, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c2.y * iw2, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise float _adx1 = s1.x - s0.x, _ady2 = s2.y - s0.y, _ady1 = s1.y - s0.y, _adx2 = s2.x - s0.x;\n";
    ss << "                        precise float _acd = _ady1 * _adx2;\n";
    ss << "                        precise float area = fma(_adx1, _ady2, -_acd) + fma(-_ady1, _adx2, _acd);\n";
    ss << "                        if (!(abs(area) >= 1e-6)) continue;\n";
    ss << "                        bool is_f = q_fcw ? (area > 0.0) : (area < 0.0);\n";
    ss << "                        if ((q_cull_b && !is_f) || (q_cull_f && is_f)) continue;\n";
    ss << "                        precise float nz0 = c0.z * iw0, nz1 = c1.z * iw1, nz2 = c2.z * iw2;\n";
    ss << "                        if (area < 0.0) {\n";
    ss << "                            vec2 ts_p = s1; s1 = s2; s2 = ts_p;\n";
    ss << "                            float tnz = nz1; nz1 = nz2; nz2 = tnz;\n";
    ss << "                            float tiw = iw1; iw1 = iw2; iw2 = tiw;\n";
    ss << "                            uint tii = i1; i1 = i2; i2 = tii;\n";
    ss << "                            area = -area;\n";
    ss << "                        }\n";
    ss << "                        int mnx = max(scx0, int(floor(clamp(min(s0.x, min(s1.x, s2.x)), -1e6, 1e6))));\n";
    ss << "                        int mny = max(scy0, int(floor(clamp(min(s0.y, min(s1.y, s2.y)), -1e6, 1e6))));\n";
    ss << "                        int mxx = min(scx1 - 1, int(ceil(clamp(max(s0.x, max(s1.x, s2.x)), -1e6, 1e6))));\n";
    ss << "                        int mxy = min(scy1 - 1, int(ceil(clamp(max(s0.y, max(s1.y, s2.y)), -1e6, 1e6))));\n";
    ss << "                        if (mnx > mxx || mny > mxy || int(tx1) < mnx || int(tx0) > mxx || int(ty1) < mny || int(ty0) > mxy) continue;\n";
    ss << "                        precise float q_zs = sm_fs.quad_z.y - sm_fs.quad_z.x;\n";
    ss << "                        precise float z0 = fma(nz0, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float z1 = fma(nz1, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float z2 = fma(nz2, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float inv_a = sm_rcp_rn(area);\n";
    ss << "                        vec4 e0 = sm_make_edge(s1, s2), e1 = sm_make_edge(s2, s0), e2 = sm_make_edge(s0, s1);\n";
    ss << "                        uint tlm = (sm_is_top_left(s2 - s1) ? 1u : 0u) | (sm_is_top_left(s0 - s2) ? 2u : 0u) | (sm_is_top_left(s1 - s0) ? 4u : 0u);\n";
    ss << "                        bool need_zc = !q_dclamp && (min(nz0, min(nz1, nz2)) < 0.0 || max(nz0, max(nz1, nz2)) > 1.0);\n";
    ss << "                        sm_qt[out_n].v0 = vec4(s0, z0, iw0); sm_qt[out_n].v1 = vec4(s1, z1, iw1); sm_qt[out_n].v2 = vec4(s2, z2, iw2);\n";
    ss << "                        sm_qt[out_n].area = vec4(inv_a, float(mnx), float(mny), float(mxx));\n";
    ss << "                        sm_qt[out_n].idx = uvec4((i0 & 0x7FFFFFu) | ((tk & 0x1FFu) << 23u), i1 & 0x7FFFFFu, i2 & 0x7FFFFFu, (uint(mxy) & 0xFFFFu) | ((tk & 0x7Fu) << 24u) | (is_f ? 0x80000000u : 0u));\n";
    ss << "                        sm_qe[out_n].v0 = e0; sm_qe[out_n].v1 = e1; sm_qe[out_n].v2 = e2;\n";
    ss << "                        sm_qe[out_n].area = vec4(inv_a, float(mnx), float(mny), float(mxx));\n";
    ss << "                        sm_qe[out_n].idx = uvec4(tlm, uint(mxy), tk + 1u, need_zc ? 2u : 0u);\n";
    ss << "                        if (need_zc) sm_qhom_c0[out_n] = vec4(nz0, nz1, nz2, 0.0);\n";
    ss << "                        out_n++;\n";
    ss << "                    } else {\n";
    ss << "                        // Exact Olano-Greer homogeneous 3x3 adjoint rasterization when any vertex has w <= 1e-6!\n";
    ss << "                        float hcx = sm_fs.quad_vp.x + 0.5 * sm_fs.quad_vp.z, hrx = 0.5 * sm_fs.quad_vp.z;\n";
    ss << "                        float hcy = sm_fs.quad_vp.y + 0.5 * sm_fs.quad_vp.w, hry = 0.5 * sm_fs.quad_vp.w;\n";
    ss << "                        vec3 col0 = vec3(hcx * c0.w + hrx * c0.x, hcy * c0.w + hry * c0.y, c0.w);\n";
    ss << "                        vec3 col1 = vec3(hcx * c1.w + hrx * c1.x, hcy * c1.w + hry * c1.y, c1.w);\n";
    ss << "                        vec3 col2 = vec3(hcx * c2.w + hrx * c2.x, hcy * c2.w + hry * c2.y, c2.w);\n";
    ss << "                        float det = dot(cross(col1, col2), col0);\n";
    ss << "                        if (!(abs(det) >= 1e-9)) continue;\n";
    ss << "                        bool is_f = q_fcw ? (det > 0.0) : (det < 0.0);\n";
    ss << "                        if ((q_cull_b && !is_f) || (q_cull_f && is_f)) continue;\n";
    ss << "                        if (det < 0.0) {\n";
    ss << "                            vec3 tc = col1; col1 = col2; col2 = tc;\n";
    ss << "                            vec4 tv = c1; c1 = c2; c2 = tv;\n";
    ss << "                            uint tii = i1; i1 = i2; i2 = tii;\n";
    ss << "                        }\n";
    ss << "                        vec3 r0 = cross(col1, col2), r1 = cross(col2, col0), r2 = cross(col0, col1);\n";
    ss << "                        uint tlm = ((r0.x > 0.0 || (r0.x == 0.0 && r0.y > 0.0)) ? 1u : 0u) |\n";
    ss << "                                   ((r1.x > 0.0 || (r1.x == 0.0 && r1.y > 0.0)) ? 2u : 0u) |\n";
    ss << "                                   ((r2.x > 0.0 || (r2.x == 0.0 && r2.y > 0.0)) ? 4u : 0u);\n";
    ss << "                        sm_qt[out_n].v0 = vec4(0.0); sm_qt[out_n].v1 = vec4(0.0); sm_qt[out_n].v2 = vec4(0.0); sm_qt[out_n].area = vec4(0.0);\n";
    ss << "                        sm_qt[out_n].idx = uvec4((i0 & 0x7FFFFFu) | ((tk & 0x1FFu) << 23u), i1 & 0x7FFFFFu, i2 & 0x7FFFFFu, ((tk & 0x7Fu) << 24u) | (is_f ? 0x80000000u : 0u));\n";
    ss << "                        sm_qe[out_n].v0 = vec4(r0, 0.0); sm_qe[out_n].v1 = vec4(r1, 0.0); sm_qe[out_n].v2 = vec4(r2, 0.0);\n";
    ss << "                        sm_qe[out_n].area = vec4(0.0, float(scx0), float(scy0), float(scx1 - 1));\n";
    ss << "                        sm_qe[out_n].idx = uvec4(tlm, uint(scy1 - 1), tk + 1u, 1u | (q_dclamp ? 0u : 2u));\n";
    ss << "                        sm_qhom_c0[out_n] = c0; sm_qhom_c1[out_n] = c1; sm_qhom_c2[out_n] = c2;\n";
    ss << "                        out_n++;\n";
    ss << "                    }\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            sm_q_ntri = out_n;\n";
    ss << "            uint qfull = 0u, qftri = 0u;\n";
    ss << "            bool tile_in_sc = (int(tx0) >= scx0 && int(ty0) >= scy0 && int(tx1) < scx1 && int(ty1) < scy1);\n";
    ss << "            if (out_n > 0u && tile_in_sc) {\n";
    ss << "                float fx0 = float(tx0) + 0.5, fx1 = float(tx1) + 0.5, fy0 = float(ty0) + 0.5, fy1 = float(ty1) + 0.5;\n";
    ss << "                bool cov[2] = bool[2](false, false);\n";
    ss << "                bool disj[2] = bool[2](false, false);\n";
    ss << "                for (uint k = 0u; k < out_n; ++k) {\n";
    ss << "                    if ((sm_qe[k].idx.w & 3u) != 0u) continue;\n";
    ss << "                    vec4 e0 = sm_qe[k].v0, e1 = sm_qe[k].v1, e2 = sm_qe[k].v2;\n";
    ss << "                    float mn0 = e0.z*((e0.z>0.0?fy0:fy1)-e0.y) - e0.w*((e0.w>0.0?fx1:fx0)-e0.x);\n";
    ss << "                    float mn1 = e1.z*((e1.z>0.0?fy0:fy1)-e1.y) - e1.w*((e1.w>0.0?fx1:fx0)-e1.x);\n";
    ss << "                    float mn2 = e2.z*((e2.z>0.0?fy0:fy1)-e2.y) - e2.w*((e2.w>0.0?fx1:fx0)-e2.x);\n";
    ss << "                    if (mn0 > 0.0 && mn1 > 0.0 && mn2 > 0.0) cov[k] = true;\n";
    ss << "                    float mx0 = e0.z*((e0.z>0.0?fy1:fy0)-e0.y) - e0.w*((e0.w<0.0?fx1:fx0)-e0.x);\n";
    ss << "                    float mx1 = e1.z*((e1.z>0.0?fy1:fy0)-e1.y) - e1.w*((e1.w<0.0?fx1:fx0)-e1.x);\n";
    ss << "                    float mx2 = e2.z*((e2.z>0.0?fy1:fy0)-e2.y) - e2.w*((e2.w<0.0?fx1:fx0)-e2.x);\n";
    ss << "                    if (mx0 < 0.0 || mx1 < 0.0 || mx2 < 0.0) disj[k] = true;\n";
    ss << "                }\n";
    ss << "                if (out_n == 1u) {\n";
    ss << "                    if (disj[0]) sm_q_ntri = 0u;\n";
    ss << "                    else if (cov[0]) { qfull = 1u; qftri = 0u; }\n";
    ss << "                } else {\n";
    ss << "                    bool mdt = ((sm_fs.extra_cfg & 32u) != 0u);\n";
    ss << "                    if (disj[0] && disj[1]) sm_q_ntri = 0u;\n";
    ss << "                    else if (cov[1] && (!mdt || disj[0])) { qfull = 1u; qftri = 1u; }\n";
    ss << "                    else if (cov[0] && disj[1]) { qfull = 1u; qftri = 0u; }\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            sm_q_full = qfull; sm_q_ftri = qftri;\n";
    ss << "        }\n";
    ss << "        barrier();\n";
    ss << "        uint ntri = sm_q_ntri;\n";
    ss << "        if (ntri == 0u) return;\n";
    ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
    ss << "        uint pidx = 0u;\n";
    ss << "        uint my_tri = 0xFFFFFFFFu;\n";
    ss << "        bool active_px = false;\n";
    ss << "        uint sq0 = 0xFFFFFFFFu, sq1 = 0xFFFFFFFFu, sq2 = 0xFFFFFFFFu, sq3 = 0xFFFFFFFFu;\n";
    ss << "        uint sm_qn = 0u;\n";
    ss << "        if (sm_q_full == 1u) {\n";
    ss << "            bool in_b = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
    ss << "            pidx = in_b ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "            active_px = in_b && !sm_m2_odd;\n";
    ss << "            sq0 = sm_q_ftri;\n";
    ss << "            my_tri = sq0;\n";
    ss << "            sm_qn = 1u;\n";
    ss << "        } else {\n";
    ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height && !sm_m2_odd &&\n";
    ss << "                          int(p.x) >= sm_fs.quad_sc.x && int(p.x) < sm_fs.quad_sc.z &&\n";
    ss << "                          int(p.y) >= sm_fs.quad_sc.y && int(p.y) < sm_fs.quad_sc.w);\n";
    ss << "        pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "        if (in_bounds) {\n";
    ss << "            float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
    ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
    ss << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
    ss << "                    qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
    ss << "                } else {\n";
    ss << "                    qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            uint best_ord = 0u;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "            bool multi_dt = ((sm_fs.extra_cfg & 32u) != 0u) && (ntri > 1u);\n";
        ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
        ss << "            float fq_rz = multi_dt ? uintBitsToFloat(sm_depth_px[pidx]) : 0.0;\n";
    }
    ss << "            for (uint k = 0u; k < ntri; ++k) {\n";
    ss << "                SmTriSetup pe = sm_qe[k];\n";
    ss << "                uint tlm = pe.idx.x;\n";
    ss << "                if ((pe.idx.w & 1u) != 0u) {\n";
    ss << "                    vec3 qpt = vec3(qfx, qfy, 1.0);\n";
    ss << "                    float e0 = dot(pe.v0.xyz, qpt), e1 = dot(pe.v1.xyz, qpt), e2 = dot(pe.v2.xyz, qpt);\n";
    ss << "                    if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                    if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                    if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    ss << "                    float hs = e0 + e1 + e2;\n";
    ss << "                    if (!(hs > 1e-12)) continue;\n";
    ss << "                    float ihs = 1.0 / hs, hb0 = e0 * ihs, hb1 = e1 * ihs, hb2 = 1.0 - hb0 - hb1;\n";
    ss << "                    float hw = hb0 * sm_qhom_c0[k].w + hb1 * sm_qhom_c1[k].w + hb2 * sm_qhom_c2[k].w;\n";
    ss << "                    if (!(hw > 1e-7)) continue;\n";
    ss << "                    float hnz = (hb0 * sm_qhom_c0[k].z + hb1 * sm_qhom_c1[k].z + hb2 * sm_qhom_c2[k].z) / hw;\n";
    ss << "                    if ((pe.idx.w & 2u) != 0u && (hnz < 0.0 || hnz > 1.0)) continue;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                    if (multi_dt) {\n";
        ss << "                        float qz = clamp(sm_fs.quad_z.x + hnz * (sm_fs.quad_z.y - sm_fs.quad_z.x), 0.0, 1.0);\n";
        ss << "                        if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                    }\n";
    }
    ss << "                } else {\n";
    ss << "                    if (qfx < pe.area.y || qfx > pe.area.w + 1.0 || qfy < pe.area.z || qfy > float(pe.idx.y) + 1.0) continue;\n";
    ss << "                    precise float e0 = sm_kahan_edge(pe.v0, qfx, qfy);\n";
    ss << "                    if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                    precise float e1 = sm_kahan_edge(pe.v1, qfx, qfy);\n";
    ss << "                    if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                    precise float e2 = sm_kahan_edge(pe.v2, qfx, qfy);\n";
    ss << "                    if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    ss << "                    if ((pe.idx.w & 2u) != 0u) {\n";
    ss << "                        precise float ql0 = e0 * pe.area.x, ql1 = e1 * pe.area.x, ql2 = (1.0 - ql0) - ql1;\n";
    ss << "                        float qnz = sm_qhom_c0[k].x * ql0 + sm_qhom_c0[k].y * ql1 + sm_qhom_c0[k].z * ql2;\n";
    ss << "                        if (qnz < 0.0 || qnz > 1.0) continue;\n";
    ss << "                    }\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                    if (multi_dt) {\n";
        ss << "                        SmTriSetup qt = sm_qt[k];\n";
        ss << "                        precise float ql0 = e0 * pe.area.x, ql1 = e1 * pe.area.x, ql2 = (1.0 - ql0) - ql1;\n";
        ss << "                        precise float qdz1 = qt.v1.z - qt.v0.z, qdz2 = qt.v2.z - qt.v0.z;\n";
        ss << "                        precise float qz = clamp(fma(ql2, qdz2, fma(ql1, qdz1, qt.v0.z)), 0.0, 1.0);\n";
        ss << "                        if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                    }\n";
    }
    ss << "                }\n";
    ss << "                uint ord = pe.idx.z;\n";
    ss << "                if (ord >= best_ord) { best_ord = ord; my_tri = k; }\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        active_px = (my_tri != 0xFFFFFFFFu);\n";
    ss << "        uint t0 = subgroupQuadBroadcast(my_tri, 0u);\n";
    ss << "        uint t1 = subgroupQuadBroadcast(my_tri, 1u);\n";
    ss << "        uint t2 = subgroupQuadBroadcast(my_tri, 2u);\n";
    ss << "        uint t3 = subgroupQuadBroadcast(my_tri, 3u);\n";
    ss << "        if (t0 != 0xFFFFFFFFu) { sq0 = t0; sm_qn = 1u; }\n";
    ss << "        if (t1 != 0xFFFFFFFFu && t1 != t0) { if (sm_qn == 0u) sq0 = t1; else sq1 = t1; sm_qn++; }\n";
    ss << "        if (t2 != 0xFFFFFFFFu && t2 != t0 && t2 != t1) { if (sm_qn == 0u) sq0 = t2; else if (sm_qn == 1u) sq1 = t2; else sq2 = t2; sm_qn++; }\n";
    ss << "        if (t3 != 0xFFFFFFFFu && t3 != t0 && t3 != t1 && t3 != t2) { if (sm_qn == 0u) sq0 = t3; else if (sm_qn == 1u) sq1 = t3; else if (sm_qn == 2u) sq2 = t3; else sq3 = t3; sm_qn++; }\n";
    ss << "        }\n";
    ss << "        for (uint sm_qi = 0u; sm_qi < sm_qn; ++sm_qi) {\n";
    ss << "            uint eff_tri = (sm_qi == 0u) ? sq0 : ((sm_qi == 1u) ? sq1 : ((sm_qi == 2u) ? sq2 : sq3));\n";
    ss << "            bool lane_active = active_px && (my_tri == eff_tri);\n";
    ss << "            sm_gl_HelperInvocation = !lane_active;\n";
    ss << "            sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("eff_tri", true, false, true);
    ss << "        }\n";
    ss << "        return;\n";
    ss << "    }\n";
    } // !is_mode4_only

    // =========================================================================
    // SM_FS_MODE == 0u (Non-Persistent Tile/VisBuf, 0 barrier/loop/smem)
    // SM_FS_MODE == 1u (Persistent Work-Stealing Tile/VisBuf)
    // =========================================================================
    if (is_fused_vsfs) {
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "vsfs_q", out_comp_spv, err, !g_sm_diag_en);
    }

    // =========================================================================
    // Wave 3A Dedicated Mini Mode-4 Module (`is_mode4_only == true`):
    //   Tile-SRAM Fused Raster + Inline FS for Alpha-Blend & Depth-Replacing (gl_FragDepth)!
    //   Zero Mode 0/1/2/3 dead code/SMEM -> slashes VGPR/Spill pressure on both Mode 4 AND Mode 0/1!
    // =========================================================================
    if (enable_m4 && !is_mode4_only) {
        ss << "    if (SM_FS_MODE == 4u) {\n";
        ss << "        bool fb_yslice = (gl_NumWorkGroups.y > 1u);\n";
        ss << "        uint sm_tile_id = fb_yslice ? gl_WorkGroupID.x : sm_active_tiles[sm_fs.peel_in_base + gl_WorkGroupID.x];\n";
        ss << "        uvec2 p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + lx, (sm_tile_id / sm_fs.tiles_x) * 16u + ly);\n";
        ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
        ss << "        float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
        ss << "        if ((sm_fs.extra_cfg2 & 2048u) != 0u) {\n";
        ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
        ss << "                uint _sl_id = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
        ss << "                vec2 _sl = sm_fs.sample_locs[_sl_id];\n";
        ss << "                qfx = float(p.x & ~1u) + _sl.x * 2.0;\n";
        ss << "                qfy = float(p.y & ~1u) + _sl.y * 2.0;\n";
        ss << "            } else {\n";
        ss << "                qfx = float(p.x) + sm_fs.sample_locs[0].x;\n";
        ss << "                qfy = float(p.y) + sm_fs.sample_locs[0].y;\n";
        ss << "            }\n";
        ss << "        } else if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
        ss << "            if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
        ss << "                qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
        ss << "            } else {\n";
        ss << "                qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        SmFbU32RW _fb_tc = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "        SmFbU32RO _fb_tb = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "        uint fb_max_tpt = sm_fs.qv_vb0_stride;\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            sm_q_ntri = min(_fb_tc.w[sm_tile_id], fb_max_tpt);\n";
        ss << "            if (!fb_yslice) {\n";
        ss << "                _fb_tc.w[sm_tile_id] = 0u;\n";
        ss << "                _fb_tc.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        uint sm_fb_total = sm_q_ntri;\n";
        ss << "        if (sm_fb_total == 0u) return;\n";
        ss << "        uint bin_base = sm_tile_id * fb_max_tpt;\n";
        ss << "        bool fb_depth_only_comm = " << ((uses_frag_depth && !early_any_blend && !fs_has_side_effects) ? "((sm_fs.rt_active_mask == 0u) && ((sm_fs.stencil_enable & 3u) != 3u))" : "false") << ";\n";
        ss << "        bool fb_use_sort = !fb_depth_only_comm && !fb_yslice && (sm_fb_total <= 2048u);\n";
        ss << "        if (fb_use_sort) {\n";
        ss << "            uint n_pow2 = 1u;\n";
        ss << "            while (n_pow2 < sm_fb_total) n_pow2 <<= 1u;\n";
        ss << "            for (uint idx = tid; idx < n_pow2; idx += 256u) {\n";
        ss << "                sm_fb_tids[idx] = (idx < sm_fb_total) ? _fb_tb.w[bin_base + idx] : 0xFFFFFFFFu;\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            if (sm_fb_total > 1u) {\n";
        ss << "                uint half_n = n_pow2 >> 1u;\n";
        ss << "                for (uint sk = 2u; sk <= n_pow2; sk <<= 1u) {\n";
        ss << "                    for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
        ss << "                        for (uint sp = tid; sp < half_n; sp += 256u) {\n";
        ss << "                            uint lo = sp & (sj - 1u);\n";
        ss << "                            uint si = ((sp - lo) << 1u) | lo;\n";
        ss << "                            uint sx = si | sj;\n";
        ss << "                            uint va = sm_fb_tids[si];\n";
        ss << "                            uint vb = sm_fb_tids[sx];\n";
        ss << "                            bool asc = ((si & sk) == 0u);\n";
        ss << "                            if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        uint fb_flags = sm_fs.qv_vcount;\n";
        ss << "        bool fb_dtest = " << (uses_frag_depth ? "false" : "((fb_flags & 8u) != 0u)") << ";\n";
        ss << "        uint fb_dop   = (fb_flags >> 4u) & 7u;\n";
        ss << "        bool fb_db_en = (fb_flags & 262144u) != 0u;\n";
        ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
        ss << "        bool fb_need_ref_d = fb_dtest || fb_db_en || ((sm_fs.extra_cfg & 32u) != 0u);\n";
        ss << "        float fb_ref_d = (in_bounds && fb_need_ref_d) ? uintBitsToFloat(sm_depth_px[pidx]) : 1.0;\n";
        ss << "        bool fb_px_en = in_bounds && !sm_m2_odd && ((!fb_db_en) || (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y));\n";
        ss << "        bool sm_sp_blend = " << (early_any_blend ? "true" : "false") << ";\n";
        ss << "        bool sm_nanite_blay = false;\n";
        ss << "        uint sm_occ_cnt = 0u;\n";
        ss << "        bool sm_px_kept = false;\n";
        ss << "        bool fb_depth_dirty = false;\n";
        ss << "        uint64_t orig_vis = 0xFFFFFFFFFFFFFFFFul;\n";
        for (int rti : bacc_rts) {
            ss << "        vec4 sm_bacc_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc_v_" << rti << " = false;\n";
        }
        ss << "        vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
        ss << "        vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "        uint fb_base_start = fb_yslice ? (gl_WorkGroupID.y * 64u) : 0u;\n";
        ss << "        uint fb_base_step  = fb_yslice ? (gl_NumWorkGroups.y * 64u) : 64u;\n";
        ss << "        for (uint fb_base = fb_base_start; fb_base < sm_fb_total; fb_base += fb_base_step) {\n";
        ss << "            uint fb_cnt = min(64u, sm_fb_total - fb_base);\n";
        ss << "            if (tid < fb_cnt) {\n";
        ss << "                uint _btid = fb_use_sort ? sm_fb_tids[fb_base + tid] : _fb_tb.w[bin_base + fb_base + tid];\n";
        ss << "                sm_fb_chunk_tids[tid] = _btid;\n";
        ss << "                SmTriSetup bt = sm_tris[_btid];\n";
        ss << "                vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
        ss << "                sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
        ss << "                sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
        ss << "                sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
        ss << "                sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z - bt.v0.z, bt.v2.z - bt.v0.z, bt.area.x);\n";
        ss << "                sm_fb_bb[tid]   = vec4(bt.area.y, bt.area.z, bt.area.w + 1.0, float(bt.idx.w & 0xFFFFu) + 1.0);\n";
        ss << "                sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            for (uint bk = 0u; bk < fb_cnt; ++bk) {\n";
        ss << "                vec4 bb = sm_fb_bb[bk];\n";
        if (!hints.has_vrs) {
            ss << "                if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        }
        ss << "                bool cov_ok = false;\n";
        ss << "                bool lane_active = false;\n";
        ss << "                sm_gl_FullyCoveredEXT = false;\n";
        ss << "                uint fb_cons = (sm_fs.extra_cfg2 >> 12u) & 3u;\n";
        ss << "                if (fb_px_en) {\n";
        ss << "                    if (qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                        uint tlm = sm_fb_tl[bk];\n";
        ss << "                        vec4 se0 = sm_fb_e0[bk], se1 = sm_fb_e1[bk], se2 = sm_fb_e2[bk];\n";
        ss << "                        precise float e0 = sm_kahan_edge(se0, qfx, qfy);\n";
        ss << "                        precise float e1 = sm_kahan_edge(se1, qfx, qfy);\n";
        ss << "                        precise float e2 = sm_kahan_edge(se2, qfx, qfy);\n";
        ss << "                        if (fb_cons == 0u) {\n";
        ss << "                            cov_ok = ((((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) &&\n";
        ss << "                                      (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) &&\n";
        ss << "                                      (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)));\n";
        ss << "                        } else {\n";
        ss << "                            bool _cms = (sm_fs.extra_cfg & 0x01000000u) != 0u;\n";
        ss << "                            float _pcx = _cms ? (float(p.x & ~1u) + 1.0) : (float(p.x) + 0.5);\n";
        ss << "                            float _pcy = _cms ? (float(p.y & ~1u) + 1.0) : (float(p.y) + 0.5);\n";
        ss << "                            float _ph  = _cms ? 1.0 : 0.5;\n";
        ss << "                            precise float ce0 = sm_kahan_edge(se0, _pcx, _pcy);\n";
        ss << "                            precise float ce1 = sm_kahan_edge(se1, _pcx, _pcy);\n";
        ss << "                            precise float ce2 = sm_kahan_edge(se2, _pcx, _pcy);\n";
        ss << "                            float m0 = abs(se0.z) + abs(se0.w), m1 = abs(se1.z) + abs(se1.w), m2 = abs(se2.z) + abs(se2.w);\n";
        ss << "                            bool _fc = (ce0 - _ph * m0 >= 0.0) && (ce1 - _ph * m1 >= 0.0) && (ce2 - _ph * m2 >= 0.0);\n";
        ss << "                            sm_gl_FullyCoveredEXT = _fc;\n";
        ss << "                            if (fb_cons == 1u) {\n";
        ss << "                                float _ch = (_cms ? 2.0 : 1.0) * (0.5 + sm_fs.cons_over_extra);\n";
        ss << "                                SmTriSetup _ct = sm_tris[sm_fb_chunk_tids[bk]];\n";
        ss << "                                vec2 _tmn = min(_ct.v0.xy, min(_ct.v1.xy, _ct.v2.xy));\n";
        ss << "                                vec2 _tmx = max(_ct.v0.xy, max(_ct.v1.xy, _ct.v2.xy));\n";
        ss << "                                bool _aabb = (_pcx + _ch >= _tmn.x) && (_pcx - _ch <= _tmx.x) && (_pcy + _ch >= _tmn.y) && (_pcy - _ch <= _tmx.y);\n";
        ss << "                                cov_ok = _aabb && (ce0 + _ch * m0 >= 0.0) && (ce1 + _ch * m1 >= 0.0) && (ce2 + _ch * m2 >= 0.0);\n";
        ss << "                            } else {\n";
        ss << "                                cov_ok = _fc;\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        if (cov_ok) {\n";
        ss << "                            if (fb_dtest) {\n";
        ss << "                                vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
        ss << "                                precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                if (fb_cons == 1u) {\n";
        ss << "                                    float _z1 = zi.x + zi.y, _z2 = zi.x + zi.z;\n";
        ss << "                                    fd = clamp(fd, clamp(min(zi.x, min(_z1, _z2)), 0.0, 1.0), clamp(max(zi.x, max(_z1, _z2)), 0.0, 1.0));\n";
        ss << "                                }\n";
        ss << "                                lane_active = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
        ss << "                            } else {\n";
        ss << "                                lane_active = true;\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                uint cur_tid = sm_fb_chunk_tids[bk];\n";
        if (hints.has_vrs) {
            ss << "                uvec2 _vr = uvec2(1u << ((sm_fs.vrs_comb_ops >> 10u) & 3u), 1u << ((sm_fs.vrs_comb_ops >> 8u) & 3u));\n";
            ss << "                if ((sm_fs.vrs_comb_ops & 4096u) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n";
            ss << "                    uint _pvi0 = (sm_tris[cur_tid].idx.x & 0x7FFFFFu) * sm_fs.vert_stride_vec4;\n";
            ss << "                    uint _pvr = floatBitsToUint(sm_clip_verts[_pvi0 + 15u].y);\n";
            ss << "                    _vr = sm_vrs_comb(sm_fs.vrs_comb_ops & 7u, _vr, uvec2(1u << ((_pvr >> 2u) & 3u), 1u << (_pvr & 3u)));\n";
            ss << "                }\n";
            ss << "                if ((sm_fs.vrs_comb_ops & 8192u) != 0u && in_bounds) {\n";
            ss << "                    uvec2 _ap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? (p >> 1u) : p;\n";
            ss << "                    uint _atx = _ap.x / max(sm_fs.vrs_texel_w, 1u);\n";
            ss << "                    uint _aty = _ap.y / max(sm_fs.vrs_texel_h, 1u);\n";
            ss << "                    uint _ai = _aty * sm_fs.vrs_stride + _atx;\n";
            ss << "                    SmFbU32RO _vb = SmFbU32RO(packUint2x32(uvec2(sm_fs.vrs_img_bda_lo, sm_fs.vrs_img_bda_hi)));\n";
            ss << "                    uint _ar = (_vb.w[_ai >> 2u] >> ((_ai & 3u) << 3u)) & 0xFFu;\n";
            ss << "                    _vr = sm_vrs_comb((sm_fs.vrs_comb_ops >> 4u) & 7u, _vr, uvec2(1u << ((_ar >> 2u) & 3u), 1u << (_ar & 3u)));\n";
            ss << "                }\n";
            ss << "                uint sm_vrs_rw = clamp(_vr.x, 1u, 4u), sm_vrs_rh = clamp(_vr.y, 1u, 4u);\n";
            ss << "                sm_gl_ShadingRateEXT = int((sm_vrs_log2(sm_vrs_rw) << 2u) | sm_vrs_log2(sm_vrs_rh));\n";
            ss << "                uint _vms = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 2u : 1u;\n";
            ss << "                uint _brw = sm_vrs_rw * _vms, _brh = sm_vrs_rh * _vms;\n";
            ss << "                if (tid == 0u) sm_vrs_any = 0u;\n";
            ss << "                sm_vrs_ldr[tid] = 0xFFFFFFFFu;\n";
            ss << "                barrier();\n";
            ss << "                uint sm_vrs_bid = (ly & ~(_brh - 1u)) * 16u + (lx & ~(_brw - 1u));\n";
            ss << "                if (lane_active) {\n";
            ss << "                    atomicOr(sm_vrs_any, (sm_vrs_rw > 1u || sm_vrs_rh > 1u) ? 2u : 1u);\n";
            ss << "                    atomicMin(sm_vrs_ldr[sm_vrs_bid], tid);\n";
            ss << "                }\n";
            ss << "                barrier();\n";
            ss << "                if (sm_vrs_any == 0u) continue;\n";
            ss << "                bool sm_vrs_coarse = ((sm_vrs_any & 2u) != 0u);\n";
            ss << "                bool sm_vrs_is_ldr = (sm_vrs_ldr[sm_vrs_bid] == tid);\n";
            ss << "                vec2 sm_vrs_cxy = vec2(float(p.x & ~(_brw - 1u)) + 0.5 * float(_brw), float(p.y & ~(_brh - 1u)) + 0.5 * float(_brh));\n";
        } else {
            ss << "                if (!subgroupAny(lane_active)) continue;\n";
        }
        ss << "                if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
        ss << "                    uint _sb = ((sm_fs.extra_cfg2 & 1024u) != 0u) ? (lane_active ? (1u << sm_quad_lane) : 0u)\n";
        ss << "                                                                  : (cov_ok ? (1u << sm_quad_lane) : 0u);\n";
        ss << "                    uint _sm = _sb | subgroupQuadSwapHorizontal(_sb);\n";
        ss << "                    _sm |= subgroupQuadSwapVertical(_sm);\n";
        ss << "                    sm_gl_SampleMaskIn[0] = int(_sm);\n";
        ss << "                } else {\n";
        ss << "                    sm_gl_SampleMaskIn[0] = lane_active ? 1 : 0;\n";
        ss << "                }\n";
        ss << "                sm_gl_HelperInvocation = !lane_active;\n";
        ss << "                sm_gl_SampleMask[0] = 1;\n";
        ss << "                sm_px_kept = false;\n";
        emit_shade_body("cur_tid", false, false, false, true);
        ss << "                if (sm_px_kept && sm_fs.depth_write != 0u) {\n";
        ss << "                    fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
        ss << "                    if (fb_db_en) fb_px_en = in_bounds && !sm_m2_odd && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "        }\n";
        if (uses_frag_depth && !early_any_blend && !fs_has_side_effects && hints.depth_write_en) {
            ss << "        if (fb_depth_dirty && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu = floatBitsToUint(fb_ref_d);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx], sm_zu);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx] = sm_zu;\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        if (fb_yslice) {\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u && sm_tile_id < 32u) {\n";
        ss << "                if (atomicAdd(sm_disp_cmds[4864u + sm_tile_id], 1u) + 1u == gl_NumWorkGroups.y) {\n";
        ss << "                    _fb_tc.w[sm_tile_id] = 0u;\n";
        ss << "                    _fb_tc.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "                    sm_disp_cmds[4864u + sm_tile_id] = 0u;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        for (int rti : bacc_rts) {
            std::string buf = "sm_col" + std::to_string(rti);
            auto u4 = [&](const char* f) -> std::string {
                return std::string("sm_fs.") + f + "[" + std::to_string(rti >> 2) + "u]." + "xyzw"[rti & 3];
            };
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            ss << "        if (sm_bacc_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x;\n";
            ss << "            vec4 out_c = sm_bacc_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
        }
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupAdd(sm_occ_cnt);\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
        ss << "    }\n";
    }
    if (enable_m4 && is_mode4_only) {
        // Wave 3C-3: Lean-VGPR Mode 4 + Tile-Entry Read-Only Early Stencil Early-Out + Already-Sorted Fast Path + Quad-Batch SIMT!
        ss << "    {\n";
        ss << "        bool fb_yslice = (gl_NumWorkGroups.y > 1u);\n";
        ss << "        uint sm_tile_id = fb_yslice ? gl_WorkGroupID.x : sm_active_tiles[sm_fs.peel_in_base + gl_WorkGroupID.x];\n";
        ss << "        uint fb_sub = tid >> 5u;\n";
        ss << "        uint fb_wq  = (tid >> 2u) & 7u;\n";
        ss << "        uvec2 p;\n";
        ss << "        bool in_bounds;\n";
        ss << "        float qfx, qfy;\n";
        ss << "        if (SM_M4_MSAA == 2u) {\n";
        ss << "            uint _lq = (tid >> 2u) & 15u;\n";
        ss << "            uint _lx2 = ((_lq & 3u) << 1u) | (sm_quad_lane & 1u);\n";
        ss << "            uint _ly2 = ((_lq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u);\n";
        ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (_lx2 << 1u),\n";
        ss << "                      (sm_tile_id / sm_fs.tiles_x) * 16u + (_ly2 << 1u));\n";
        ss << "            in_bounds = (tid < 64u) && (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "            qfx = float(p.x) + 1.5; qfy = float(p.y) + 1.5;\n";
        ss << "        } else {\n";
        ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (((fb_sub & 1u) << 3u) | ((fb_wq & 3u) << 1u) | (sm_quad_lane & 1u)),\n";
        ss << "                      (sm_tile_id / sm_fs.tiles_x) * 16u + (((fb_sub >> 1u) << 2u) | ((fb_wq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)));\n";
        ss << "            in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "            qfx = float(p.x) + 0.5; qfy = float(p.y) + 0.5;\n";
        ss << "            if (SM_M4_MSAA == 1u || (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x01000000u)) {\n";
        ss << "                qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
        ss << "            } else if (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) {\n";
        ss << "                qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
        ss << "        bool m4_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "        uint m4_my_mat   = sm_fs.mat_filter_id & 0x7Fu;\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            SmFbU32RW _tc0 = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "            sm_q_ntri = min(_tc0.w[sm_tile_id], sm_fs.qv_vb0_stride);\n";
        ss << "            if (!fb_yslice && !m4_mat_filt) {\n";
        ss << "                _tc0.w[sm_tile_id] = 0u;\n";
        ss << "                _tc0.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        uint sm_fb_total = sm_q_ntri;\n";
        ss << "        if (sm_fb_total == 0u) return;\n";
        ss << "        bool fb_stn_en = SM_M4_STENCIL && ((sm_fs.stencil_enable & 3u) == 3u);\n";
        ss << "        bool fb_ro_stn = false;\n";
        ss << "        bool fb_depth_only_comm = " << ((uses_frag_depth && !early_any_blend && !fs_has_side_effects) ? "((sm_fs.rt_active_mask == 0u) && ((sm_fs.stencil_enable & 3u) != 3u))" : "false") << ";\n";
        ss << "        bool fb_dtest = " << (trivial_fdepth_io ? "(fb_depth_only_comm && SM_M4_MSAA == 0u && SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u))" : (uses_frag_depth ? "false" : "(SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u))")) << ";\n";
        ss << "        uint fb_dop   = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "        bool fb_db_en = SM_M4_DTEST && ((sm_fs.qv_vcount & 262144u) != 0u);\n";
        ss << "        bool sm_m2_odd = (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
        ss << "        float fb_ref_d  = (in_bounds && SM_M4_DTEST) ? uintBitsToFloat(sm_depth_px[pidx]) : 1.0;\n";
        ss << "        float fb_ref_d1 = (SM_M4_MSAA == 2u && in_bounds && SM_M4_DTEST) ? uintBitsToFloat(sm_depth_px[pidx + 1u]) : 1.0;\n";
        ss << "        bool fb_px_en  = in_bounds && !sm_m2_odd && ((!fb_db_en) || (fb_ref_d  >= sm_fs.depth_bounds.x && fb_ref_d  <= sm_fs.depth_bounds.y));\n";
        ss << "        bool fb_px_en1 = (SM_M4_MSAA == 2u) && in_bounds && ((!fb_db_en) || (fb_ref_d1 >= sm_fs.depth_bounds.x && fb_ref_d1 <= sm_fs.depth_bounds.y));\n";
        if (hints.stencil_en && !uses_frag_depth && !fs_has_side_effects) {
            ss << "        if (SM_M4_STENCIL && !fb_yslice && fb_stn_en) {\n";
            ss << "            uint _sf = sm_fs.stencil_front_cfg, _sb = sm_fs.stencil_back_cfg, _sr = sm_fs.stencil_refs;\n";
            ss << "            bool _no_wr = (((_sf >> 24u) == 0u) || (((_sf >> 3u) & 0x1FFu) == 0u)) &&\n";
            ss << "                          (((_sb >> 24u) == 0u) || (((_sb >> 3u) & 0x1FFu) == 0u));\n";
            ss << "            bool _sym = ((_sf & 0x00FF0007u) == (_sb & 0x00FF0007u)) && ((_sr & 0xFFu) == ((_sr >> 8u) & 0xFFu));\n";
            ss << "            if (_no_wr && _sym) {\n";
            ss << "                fb_ro_stn = true;\n";
            ss << "                uint _cm = (_sf >> 16u) & 0xFFu;\n";
            ss << "                if (fb_px_en) {\n";
            ss << "                    uint _os = sm_stencil_px[pidx] & 0xFFu;\n";
            ss << "                    if (!sm_stencil_cmp(_sf & 7u, (_sr & 0xFFu) & _cm, _os & _cm)) fb_px_en = false;\n";
            ss << "                }\n";
            ss << "                if (SM_M4_MSAA == 2u && fb_px_en1) {\n";
            ss << "                    uint _os1 = sm_stencil_px[pidx + 1u] & 0xFFu;\n";
            ss << "                    if (!sm_stencil_cmp(_sf & 7u, (_sr & 0xFFu) & _cm, _os1 & _cm)) fb_px_en1 = false;\n";
            ss << "                }\n";
            ss << "                uint _wa = subgroupAny(fb_px_en || fb_px_en1) ? 1u : 0u;\n";
            ss << "                if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wa;\n";
            ss << "                barrier();\n";
            ss << "                { uint _any_w = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_w |= sm_fb_sub[_w][0]; if (_any_w == 0u) return; }\n";
            ss << "                barrier();\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        bool fb_eff_stn_rw = fb_stn_en && !fb_ro_stn;\n";
        ss << "        uint fb_eff_total = sm_fb_total;\n";
        ss << "        uint m4_presort_cap = m4_mat_filt ? ((sm_fs.mat_filter_id >> 8u) & 0xFFFFu) : 0u;\n";
        ss << "        bool m4_presorted = m4_mat_filt && (m4_presort_cap > 0u) && (sm_fb_total <= m4_presort_cap);\n";
        ss << "        uint fb_slice_base = 0u;\n";
        ss << "        bool fb_pre_loaded = false;\n";
        ss << "        if (m4_mat_filt) {\n";
        ss << "            SmFbU32RO _tb_mf = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "            uint _bb_mf = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "            if (m4_presorted || sm_fb_total <= 4096u) {\n";
        ss << "                if (tid == 0u) {\n";
        ss << "                    uint lo = 0u, hi = sm_fb_total;\n";
        ss << "                    while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) < m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
        ss << "                    uint slo = lo; hi = sm_fb_total;\n";
        ss << "                    while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) <= m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
        ss << "                    sm_fb_wmin = slo; sm_fb_wmax = lo;\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                uint slo4 = sm_fb_wmin, shi4 = sm_fb_wmax;\n";
        ss << "                fb_eff_total = (shi4 > slo4) ? (shi4 - slo4) : 0u;\n";
        ss << "                if (fb_eff_total == 0u) return;\n";
        ss << "                if (m4_presorted) {\n";
        ss << "                    fb_slice_base = slo4;\n";
        ss << "                } else if (fb_eff_total <= 2048u) {\n";
        ss << "                    for (uint wi = tid; wi < fb_eff_total; wi += gl_WorkGroupSize.x) sm_fb_tids[wi] = _tb_mf.w[_bb_mf + slo4 + wi] & 0x00FFFFFFu;\n";
        ss << "                    barrier();\n";
        ss << "                    fb_pre_loaded = true;\n";
        ss << "                }\n";
        ss << "            } else {\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_mf.w[_bb_mf + wi];\n";
        ss << "                    if ((raw >> 24u) == m4_my_mat) {\n";
        ss << "                        uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                        if (dst < 2048u) sm_fb_tids[dst] = raw & 0x00FFFFFFu;\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                fb_eff_total = sm_fb_wcnt;\n";
        ss << "                if (fb_eff_total == 0u) return;\n";
        ss << "                fb_pre_loaded = (fb_eff_total <= 2048u);\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        bool fb_use_sort = !m4_presorted && !fb_depth_only_comm && !fb_yslice && (fb_eff_total <= 2048u);\n";
        ss << "        bool fb_multi_win = !m4_presorted && !fb_depth_only_comm && !fb_yslice && (fb_eff_total > 2048u);\n";
        ss << "        bool sm_sp_blend = " << (early_any_blend ? "true" : "false") << ";\n";
        ss << "        bool sm_nanite_blay = false;\n";
        ss << "        uint sm_occ_cnt = 0u;\n";
        ss << "        uint sm_pf_mask = 0u;\n";
        ss << "        bool sm_px_kept = false;\n";
        ss << "        bool fb_depth_dirty = false;\n";
        ss << "        bool fb_depth_dirty1 = false;\n";
        for (int rti : bacc_rts) {
            ss << "        vec4 sm_bacc_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc_v_" << rti << " = false;\n";
            ss << "        vec4 sm_bacc1_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc1_v_" << rti << " = false;\n";
        }
        // Wave 3B-1/3C-3/3E-2/3I: Monotonic dynamic Hi-Z dead-code eliminated when !SM_M4_DTEST!
        ss << "        bool fb_hiz_mono = SM_M4_DTEST && fb_dtest && !fb_eff_stn_rw && (fb_dop == 1u || fb_dop == 3u || fb_dop == 4u || fb_dop == 6u);\n";
        ss << "        bool fb_hiz_en = fb_hiz_mono || (SM_M4_DTEST && fb_dtest && !fb_eff_stn_rw && (!SM_M4_DWRITE || sm_fs.depth_write == 0u) && fb_dop == 2u);\n";
        ss << "        float fb_w_zmin = 0.0, fb_w_zmax = 1.0;\n";
        ss << "        if (fb_hiz_en) {\n";
        ss << "            float _d0mn = fb_px_en ? fb_ref_d : 1e30;\n";
        ss << "            float _d0mx = fb_px_en ? fb_ref_d : -1e30;\n";
        ss << "            if (SM_M4_MSAA == 2u && fb_px_en1) { _d0mn = min(_d0mn, fb_ref_d1); _d0mx = max(_d0mx, fb_ref_d1); }\n";
        ss << "            fb_w_zmin = subgroupMin(_d0mn);\n";
        ss << "            fb_w_zmax = subgroupMax(_d0mx);\n";
        ss << "            if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u) {\n";
        ss << "                float mn = 1e30, mx = -1e30;\n";
        ss << "                for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "        }\n";
        ss << "        uint fb_win_lo = 0u, fb_win_max = 0u;\n";
        ss << "        if (fb_multi_win && !(fb_hiz_en && sm_fb_tzmin > sm_fb_tzmax)) {\n";
        ss << "            SmFbU32RO _tb_mw = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "            uint _bb_mw = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "            uint lmn = 0xFFFFFFFFu, lmx = 0u;\n";
        ss << "            for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                uint raw = _tb_mw.w[_bb_mw + wi];\n";
        ss << "                if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                lmn = min(lmn, wv); lmx = max(lmx, wv);\n";
        ss << "            }\n";
        ss << "            uint wmn_u = subgroupMin(lmn), wmx_u = subgroupMax(lmx);\n";
        ss << "            if (tid == 0u) { sm_fb_wmin = 0xFFFFFFFFu; sm_fb_wmax = 0u; }\n";
        ss << "            barrier();\n";
        ss << "            if (subgroupElect()) { atomicMin(sm_fb_wmin, wmn_u); atomicMax(sm_fb_wmax, wmx_u); }\n";
        ss << "            barrier();\n";
        ss << "            fb_win_lo = sm_fb_wmin; fb_win_max = sm_fb_wmax;\n";
        ss << "        }\n";
        ss << "        uint fb_base_start = fb_yslice ? (gl_WorkGroupID.y * 64u) : 0u;\n";
        ss << "        uint fb_base_step  = fb_yslice ? (gl_NumWorkGroups.y * 64u) : 64u;\n";
        ss << "        bool fb_win_done = (fb_hiz_en && sm_fb_tzmin > sm_fb_tzmax) || (fb_multi_win && fb_win_lo > fb_win_max);\n";
        ss << "        while (!fb_win_done) {\n";
        ss << "            uint fb_win_n = fb_eff_total;\n";
        ss << "            uint fb_split_hi = fb_win_max;\n";
        ss << "            if (fb_multi_win) {\n";
        ss << "                SmFbU32RO _tb_w = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _bb_w = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                uint lc = 0u;\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                    if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                    uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                    if (wv >= fb_win_lo) lc++;\n";
        ss << "                }\n";
        ss << "                uint wc = subgroupAdd(lc);\n";
        ss << "                if (subgroupElect() && wc > 0u) atomicAdd(sm_fb_wcnt, wc);\n";
        ss << "                barrier();\n";
        ss << "                if (sm_fb_wcnt == 0u) { fb_win_done = true; break; }\n";
        ss << "                if (sm_fb_wcnt > 2048u) {\n";
        ss << "                    uint rlo = fb_win_lo, rhi = fb_win_max, rem_cap = 2048u, rbest = fb_win_lo;\n";
        ss << "                    for (int rpass = 0; rpass < 4; ++rpass) {\n";
        ss << "                        uint rspan = rhi - rlo;\n";
        ss << "                        uint rsh = (rspan >= 16777216u) ? 24u : ((rspan >= 65536u) ? 16u : ((rspan >= 256u) ? 8u : 0u));\n";
        ss << "                        for (uint _bi = tid; _bi < 256u; _bi += gl_WorkGroupSize.x) sm_fb_tids[_bi] = 0u;\n";
        ss << "                        barrier();\n";
        ss << "                        for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                            uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                            if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                            uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                            if (wv >= rlo && wv <= rhi) atomicAdd(sm_fb_tids[(wv - rlo) >> rsh], 1u);\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                        if (tid == 0u) {\n";
        ss << "                            uint acc = 0u, cb = 256u;\n";
        ss << "                            for (uint b = 0u; b < 256u; ++b) {\n";
        ss << "                                uint c = sm_fb_tids[b];\n";
        ss << "                                if (acc + c > rem_cap) { cb = b; break; }\n";
        ss << "                                acc += c;\n";
        ss << "                            }\n";
        ss << "                            if (cb == 256u) {\n";
        ss << "                                sm_fb_wmin = rhi; sm_fb_wmax = rhi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else if (rsh == 0u) {\n";
        ss << "                                uint sp_hi = (cb > 0u) ? (rlo + cb - 1u) : max(rbest, rlo);\n";
        ss << "                                sm_fb_wmin = sp_hi; sm_fb_wmax = sp_hi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else if (cb > 0u && acc == rem_cap) {\n";
        ss << "                                uint sp_hi = rlo + (cb << rsh) - 1u;\n";
        ss << "                                sm_fb_wmin = sp_hi; sm_fb_wmax = sp_hi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else {\n";
        ss << "                                uint nlo = rlo + (cb << rsh);\n";
        ss << "                                uint nhi = min(rhi, nlo + ((1u << rsh) - 1u));\n";
        ss << "                                if (cb > 0u) rbest = nlo - 1u;\n";
        ss << "                                sm_fb_wmin = nlo; sm_fb_wmax = nhi; sm_fb_wcnt = rem_cap - acc;\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                        rlo = sm_fb_wmin; rhi = sm_fb_wmax; rem_cap = sm_fb_wcnt;\n";
        ss << "                        if (rem_cap == 0u) break;\n";
        ss << "                    }\n";
        ss << "                    fb_split_hi = rlo;\n";
        ss << "                }\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                    if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                    uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                    if (wv >= fb_win_lo && wv <= fb_split_hi) {\n";
        ss << "                        uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                        if (dst < 2048u) sm_fb_tids[dst] = wv;\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                fb_win_n = min(sm_fb_wcnt, 2048u);\n";
        ss << "            }\n";
        ss << "            if ((fb_use_sort || fb_multi_win) && fb_win_n > 0u) {\n";
        ss << "                uint n_pow2 = 1u;\n";
        ss << "                while (n_pow2 < fb_win_n) n_pow2 <<= 1u;\n";
        ss << "                if (fb_use_sort && !fb_pre_loaded) {\n";
        ss << "                    SmFbU32RO _tb_s = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                    uint _bb_s = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                    for (uint idx = tid; idx < n_pow2; idx += gl_WorkGroupSize.x) {\n";
        ss << "                        sm_fb_tids[idx] = (idx < fb_win_n) ? _tb_s.w[_bb_s + idx] : 0xFFFFFFFFu;\n";
        ss << "                    }\n";
        ss << "                } else {\n";
        ss << "                    for (uint idx = fb_win_n + tid; idx < n_pow2; idx += gl_WorkGroupSize.x) sm_fb_tids[idx] = 0xFFFFFFFFu;\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                if (fb_win_n > 1u) {\n";
        // Wave 3C-3: Skip all bitonic sort barriers if sm_fb_tids is already monotonically non-decreasing!
        ss << "                    bool _uns = false;\n";
        ss << "                    for (uint idx = tid; idx + 1u < fb_win_n; idx += gl_WorkGroupSize.x) {\n";
        ss << "                        if (sm_fb_tids[idx] > sm_fb_tids[idx + 1u]) { _uns = true; break; }\n";
        ss << "                    }\n";
        ss << "                    uint _wu = subgroupAny(_uns) ? 1u : 0u;\n";
        ss << "                    if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wu;\n";
        ss << "                    barrier();\n";
        ss << "                    uint _any_u = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_u |= sm_fb_sub[_w][0];\n";
        ss << "                    bool _need_sort = (_any_u != 0u);\n";
        ss << "                    if (_need_sort) {\n";
        if (hints.subgroup_size == 32u) {
            // Wave 3G: Ultra-compact single-loop warp32 subgroupShuffleXor bitonic sort (eliminates 3-copy VGPR bloat!)
            ss << "                        uint _lane = gl_SubgroupInvocationID;\n";
            ss << "                        uint _sk_max = min(n_pow2, 32u);\n";
            ss << "                        for (uint _wb = gl_SubgroupID * 32u; _wb < n_pow2; _wb += gl_WorkGroupSize.x) {\n";
            ss << "                            uint _v = (_wb + _lane < n_pow2) ? sm_fb_tids[_wb + _lane] : 0xFFFFFFFFu;\n";
            ss << "                            for (uint sk = 2u; sk <= _sk_max; sk <<= 1u) {\n";
            ss << "                                bool asc = (((_wb + _lane) & sk) == 0u);\n";
            ss << "                                for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                    uint _pv = subgroupShuffleXor(_v, sj);\n";
            ss << "                                    bool _wm = (((_lane & sj) == 0u) == asc);\n";
            ss << "                                    _v = _wm ? min(_v, _pv) : max(_v, _pv);\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (_wb + _lane < n_pow2) sm_fb_tids[_wb + _lane] = _v;\n";
            ss << "                        }\n";
            ss << "                        barrier();\n";
            ss << "                        uint half_n = n_pow2 >> 1u;\n";
            ss << "                        for (uint sk = 64u; sk <= n_pow2; sk <<= 1u) {\n";
            ss << "                            for (uint sj = sk >> 1u; sj >= 32u; sj >>= 1u) {\n";
            ss << "                                for (uint sp = tid; sp < half_n; sp += gl_WorkGroupSize.x) {\n";
            ss << "                                    uint lo = sp & (sj - 1u);\n";
            ss << "                                    uint si = ((sp - lo) << 1u) | lo;\n";
            ss << "                                    uint sx = si | sj;\n";
            ss << "                                    uint va = sm_fb_tids[si];\n";
            ss << "                                    uint vb = sm_fb_tids[sx];\n";
            ss << "                                    bool asc = ((si & sk) == 0u);\n";
            ss << "                                    if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
            ss << "                                }\n";
            ss << "                                barrier();\n";
            ss << "                            }\n";
            ss << "                            for (uint _wb = gl_SubgroupID * 32u; _wb < n_pow2; _wb += gl_WorkGroupSize.x) {\n";
            ss << "                                uint _v = sm_fb_tids[_wb + _lane];\n";
            ss << "                                bool asc = (((_wb + _lane) & sk) == 0u);\n";
            ss << "                                for (uint sj = 16u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                    uint _pv = subgroupShuffleXor(_v, sj);\n";
            ss << "                                    bool _wm = (((_lane & sj) == 0u) == asc);\n";
            ss << "                                    _v = _wm ? min(_v, _pv) : max(_v, _pv);\n";
            ss << "                                }\n";
            ss << "                                sm_fb_tids[_wb + _lane] = _v;\n";
            ss << "                            }\n";
            ss << "                            barrier();\n";
            ss << "                        }\n";
        } else {
            ss << "                        uint half_n = n_pow2 >> 1u;\n";
            ss << "                        for (uint sk = 2u; sk <= n_pow2; sk <<= 1u) {\n";
            ss << "                            for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                for (uint sp = tid; sp < half_n; sp += gl_WorkGroupSize.x) {\n";
            ss << "                                    uint lo = sp & (sj - 1u);\n";
            ss << "                                    uint si = ((sp - lo) << 1u) | lo;\n";
            ss << "                                    uint sx = si | sj;\n";
            ss << "                                    uint va = sm_fb_tids[si];\n";
            ss << "                                    uint vb = sm_fb_tids[sx];\n";
            ss << "                                    bool asc = ((si & sk) == 0u);\n";
            ss << "                                    if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
            ss << "                                }\n";
            ss << "                                barrier();\n";
            ss << "                            }\n";
            ss << "                        }\n";
        }
        ss << "                    }\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            for (uint fb_base = fb_base_start; fb_base < fb_win_n; fb_base += fb_base_step) {\n";
        ss << "                uint fb_cnt = min(64u, fb_win_n - fb_base);\n";
        ss << "                if (tid < 16u) sm_fb_sub[tid >> 1u][tid & 1u] = 0u;\n";
        ss << "                barrier();\n";
        ss << "                if (tid < fb_cnt) {\n";
        ss << "                    uint _btid;\n";
        ss << "                    if (fb_use_sort || fb_multi_win) {\n";
        ss << "                        _btid = sm_fb_tids[fb_base + tid];\n";
        ss << "                    } else {\n";
        ss << "                        SmFbU32RO _tb_c = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                        uint _raw_c = _tb_c.w[sm_tile_id * sm_fs.qv_vb0_stride + fb_slice_base + fb_base + tid];\n";
        ss << "                        _btid = m4_mat_filt ? (_raw_c & 0x00FFFFFFu) : _raw_c;\n";
        ss << "                    }\n";
                    ss << "                    SmTriSetup bt = sm_tris[_btid];\n";
                    ss << "                    bool bok = true;\n";
                    ss << "                    float tmn = 0.0, tmx = 1.0;\n";
                    if (trivial_fdepth_io) {
                        const char tfc = comps[tf_comp];
                        ss << "                    float _td0 = bt.v0.z, _td1 = bt.v1.z, _td2 = bt.v2.z;\n";
                        ss << "                    if (fb_depth_only_comm && SM_M4_MSAA == 0u) {\n";
                        ss << "                        _td0 = sm_clip_verts[(bt.idx.x & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        _td1 = sm_clip_verts[(bt.idx.y & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        _td2 = sm_clip_verts[(bt.idx.z & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        if (fb_hiz_en && bt.v0.w > 0.0 && bt.v1.w > 0.0 && bt.v2.w > 0.0) {\n";
                        ss << "                            float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
                        ss << "                            tmn = clamp(min(_td0, min(_td1, _td2)), 0.0, 1.0);\n";
                        ss << "                            tmx = clamp(max(_td0, max(_td1, _td2)), 0.0, 1.0);\n";
                        ss << "                            if (fb_dop == 1u) { if (tmn >= _tz1) bok = false; }\n";
                        ss << "                            else if (fb_dop == 3u) { if (tmn > _tz1) bok = false; }\n";
                        ss << "                            else if (fb_dop == 4u) { if (tmx <= _tz0) bok = false; }\n";
                        ss << "                            else if (fb_dop == 6u) { if (tmx < _tz0) bok = false; }\n";
                        ss << "                            else if (fb_dop == 2u) { if (tmx < _tz0 || tmn > _tz1) bok = false; }\n";
                        ss << "                        }\n";
                        ss << "                    }\n";
                    } else {
                        ss << "                    if (fb_hiz_en) {\n";
                        ss << "                        float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
                        ss << "                        tmn = clamp(min(bt.v0.z, min(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
                        ss << "                        tmx = clamp(max(bt.v0.z, max(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
                        ss << "                        if (fb_dop == 1u) { if (tmn >= _tz1) bok = false; }\n";
                        ss << "                        else if (fb_dop == 3u) { if (tmn > _tz1) bok = false; }\n";
                        ss << "                        else if (fb_dop == 4u) { if (tmx <= _tz0) bok = false; }\n";
                        ss << "                        else if (fb_dop == 6u) { if (tmx < _tz0) bok = false; }\n";
                        ss << "                        else if (fb_dop == 2u) { if (tmx < _tz0 || tmn > _tz1) bok = false; }\n";
                        ss << "                    }\n";
                    }
                    ss << "                    int fb_tile_x0 = int((sm_tile_id % sm_fs.tiles_x) * 16u);\n";
                    ss << "                    int fb_tile_y0 = int((sm_tile_id / sm_fs.tiles_x) * 16u);\n";
                    ss << "                    float b_x0 = bt.area.y, b_y0 = bt.area.z, b_x1 = bt.area.w + 1.0, b_y1 = float(bt.idx.w & 0xFFFFu) + 1.0;\n";
                    ss << "                    if (bok && !(b_x1 + 1.5 < float(fb_tile_x0) || b_x0 - 1.5 > float(fb_tile_x0 + 16) || b_y1 + 1.5 < float(fb_tile_y0) || b_y0 - 1.5 > float(fb_tile_y0 + 16))) {\n";
                    ss << "                        sm_fb_chunk_tids[tid] = _btid;\n";
                    ss << "                        sm_fb_idx[tid]  = bt.idx;\n";
                    ss << "                        sm_fb_invw[tid] = vec4(bt.v0.w, bt.v1.w, bt.v2.w, 0.0);\n";
                    ss << "                        vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
                    ss << "                        sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
                    ss << "                        sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
                    ss << "                        sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
                    if (trivial_fdepth_io) {
                        ss << "                        sm_fb_zinv[tid] = vec4(_td0, _td1 - _td0, _td2 - _td0, bt.area.x);\n";
                    } else {
                        ss << "                        sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z - bt.v0.z, bt.v2.z - bt.v0.z, bt.area.x);\n";
                    }
                    ss << "                        sm_fb_bb[tid]   = vec4(b_x0, b_y0, b_x1, b_y1);\n";
                    ss << "                        sm_fb_zmm[tid]  = vec2(tmn, tmx);\n";
                    ss << "                        sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
                    ss << "                        uint widx = tid >> 5u;\n";
                    ss << "                        uint wbit = 1u << (tid & 31u);\n";
                    ss << "                        if (SM_M4_MSAA == 2u) {\n";
                    ss << "                            int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 3;\n";
                    ss << "                            int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 3;\n";
                    ss << "                            for (int ry = ry0; ry <= ry1; ++ry) atomicOr(sm_fb_sub[ry][widx], wbit);\n";
                    ss << "                        } else {\n";
                    ss << "                            int rx0 = clamp(int(floor(b_x0 - 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
                    ss << "                            int rx1 = clamp(int(ceil(b_x1 + 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
                    ss << "                            int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
                    ss << "                            int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
                    ss << "                            for (int ry = ry0; ry <= ry1; ++ry)\n";
                    ss << "                                for (int rx = rx0; rx <= rx1; ++rx)\n";
                    ss << "                                    atomicOr(sm_fb_sub[(ry << 1) | rx][widx], wbit);\n";
                    ss << "                        }\n";
                    ss << "                    }\n";
                    ss << "                }\n";
                    ss << "                barrier();\n";
        ss << "                bool m4_d_changed = false;\n";
        // Wave 3D-1/3I: Quad-Synchronized Mode 4 + PF 2x MSAA (tid < 64) + 1-pass trivial gl_FragDepth + Coplanar 2-tri fast path!
        ss << "                if ((SM_M4_MSAA != 2u || tid < 64u) && (sm_fb_sub[fb_sub][0] | sm_fb_sub[fb_sub][1]) != 0u) {\n";
        static const bool kNoM4QBatch = (getenv("SMRAST_M4_NO_QBATCH") != nullptr);
        const bool m4_quad_batch = (!fs_needs_quad_helpers || (!kNoM4QBatch && body.size() < 32000u));
        static const bool kPipeStatsGen = (getenv("SMRAST_PIPE_STATS") != nullptr);
        if (kPipeStatsGen) {
            fprintf(stderr, "[SmPipeStats] FS_M4_GEN body=%zu qh=%d qbatch=%d bl=%d dw=%d st=%d\n",
                    body.size(), (int)fs_needs_quad_helpers, (int)m4_quad_batch,
                    (int)early_any_blend, (int)hints.depth_write_en, (int)hints.stencil_en);
        }
        if (!m4_quad_batch) {
            // Wave 3H-5C / 3I-5: Simultaneous 2-triangle tile-quad + Coplanar Parallelogram 1-Pass fast path (`_q2_planar`)!
            ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx) - (SM_M4_MSAA == 2u ? 1.0 : 0.0), subgroupMin(qfy) - (SM_M4_MSAA == 2u ? 1.0 : 0.0));\n";
            ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
            ss << "                bool _use_q2 = (SM_M4_MSAA != 2u && fb_cnt == 2u && sm_fb_sub[fb_sub][1] == 0u && sm_fb_sub[fb_sub][0] == 3u && (!SM_M4_DWRITE || sm_fs.depth_write == 0u) && !fb_eff_stn_rw);\n";
            ss << "                uint _q2_h = 0u, _q2_m = 0u;\n";
            ss << "                bool _q2_planar = false;\n";
            ss << "                if (_use_q2) {\n";
            ss << "                    for (uint _ti = 0u; _ti < 2u; ++_ti) {\n";
            ss << "                        vec4 bb = sm_fb_bb[_ti];\n";
            ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                            uint tlm = sm_fb_tl[_ti];\n";
            ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[_ti], qfx, qfy);\n";
            ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[_ti], qfx, qfy);\n";
            ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[_ti], qfx, qfy);\n";
            ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                        bool _la = true;\n";
            ss << "                                        if (fb_dtest) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[_ti];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                            _la = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                        }\n";
            ss << "                                        if (_la) _q2_h |= (1u << _ti);\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    _q2_m = _q2_h;\n";
            ss << "                    _q2_m |= subgroupQuadSwapHorizontal(_q2_m);\n";
            ss << "                    _q2_m |= subgroupQuadSwapVertical(_q2_m);\n";
            static const bool kQ2Planar = (getenv("SMRAST_Q2_PLANAR") != nullptr);
            bool can_check_q2_planar = (kQ2Planar && !reads_clip_dist && !reads_cull_dist &&
                                        !sm_body_uses_ident("sm_gl_PrimitiveID"));
            std::vector<std::pair<uint32_t, bool>> q2_used_locs; // (off, is_flat)
            if (can_check_q2_planar) {
                for (const auto& io : inputs) {
                    if (!sm_body_uses_ident(io.name)) continue;
                    if (io.basetype != SPVC_BASETYPE_FP32) { can_check_q2_planar = false; break; }
                    uint32_t elems = (io.array_size > 0) ? io.array_size : std::max(1u, io.columns);
                    for (uint32_t a = 0; a < elems; ++a) {
                        if (io.location + a >= SM_MAX_VARYINGS) { can_check_q2_planar = false; break; }
                        q2_used_locs.push_back({1u + io.location + a, io.is_flat});
                    }
                    if (!can_check_q2_planar) break;
                }
            }
            if (can_check_q2_planar) {
                ss << "                    if (SM_M4_MSAA == 0u && !subgroupAny(_q2_h == 3u) && subgroupAny(_q2_m == 3u)) {\n";
                ss << "                        uvec4 _i0 = sm_fb_idx[0], _i1 = sm_fb_idx[1];\n";
                ss << "                        vec4 _w0 = sm_fb_invw[0], _w1 = sm_fb_invw[1];\n";
                ss << "                        if (((_i0.w & 0x8FFF0000u) == (_i1.w & 0x8FFF0000u)) &&\n";
                ss << "                            _w0.x == _w0.y && _w0.x == _w0.z && _w0.x == _w1.x && _w0.x == _w1.y && _w0.x == _w1.z) {\n";
                ss << "                            SmTriSetup _t0 = sm_tris[sm_fb_chunk_tids[0]], _t1 = sm_tris[sm_fb_chunk_tids[1]];\n";
                ss << "                            vec3 _p0[3] = vec3[3](_t0.v0.xyz, _t0.v1.xyz, _t0.v2.xyz);\n";
                ss << "                            vec3 _p1[3] = vec3[3](_t1.v0.xyz, _t1.v1.xyz, _t1.v2.xyz);\n";
                ss << "                            uint _v0[3] = uint[3](_i0.x & 0x7FFFFFu, _i0.y & 0x7FFFFFu, _i0.z & 0x7FFFFFu);\n";
                ss << "                            uint _v1[3] = uint[3](_i1.x & 0x7FFFFFu, _i1.y & 0x7FFFFFu, _i1.z & 0x7FFFFFu);\n";
                ss << "                            uint _sh_cnt = 0u, _m0 = 0u, _m1 = 0u, _sA = 0u, _sB = 0u;\n";
                ss << "                            for (uint _a = 0u; _a < 3u; ++_a) {\n";
                ss << "                                for (uint _b = 0u; _b < 3u; ++_b) {\n";
                ss << "                                    if ((_m1 & (1u << _b)) == 0u && _p0[_a] == _p1[_b]) {\n";
                ss << "                                        if (_sh_cnt == 0u) _sA = _a; else if (_sh_cnt == 1u) _sB = _a;\n";
                ss << "                                        _sh_cnt++; _m0 |= (1u << _a); _m1 |= (1u << _b); break;\n";
                ss << "                                    }\n";
                ss << "                                }\n";
                ss << "                            }\n";
                ss << "                            if (_sh_cnt == 2u) {\n";
                ss << "                                uint _u0 = (_m0 == 3u) ? 2u : ((_m0 == 5u) ? 1u : 0u);\n";
                ss << "                                uint _u1 = (_m1 == 3u) ? 2u : ((_m1 == 5u) ? 1u : 0u);\n";
                ss << "                                vec3 _dp = (_p0[_u0] + _p1[_u1]) - (_p0[_sA] + _p0[_sB]);\n";
                ss << "                                if (abs(_dp.x) <= 1e-4 && abs(_dp.y) <= 1e-4 && abs(_dp.z) <= 1e-6) {\n";
                ss << "                                    bool _vok = true;\n";
                if (!q2_used_locs.empty()) {
                    ss << "                                    uint _st = sm_fs.vert_stride_vec4;\n";
                    ss << "                                    uint _bA = _v0[_sA] * _st, _bB = _v0[_sB] * _st, _bC = _v0[_u0] * _st, _bD = _v1[_u1] * _st;\n";
                    for (const auto& locp : q2_used_locs) {
                        uint32_t off = locp.first;
                        if (locp.second) {
                            ss << "                                    if (_vok && sm_clip_verts[_v0[0] * _st + " << off << "u] != sm_clip_verts[_v1[0] * _st + " << off << "u]) _vok = false;\n";
                        } else {
                            ss << "                                    if (_vok) {\n";
                            ss << "                                        vec4 _va = sm_clip_verts[_bA + " << off << "u], _vb = sm_clip_verts[_bB + " << off << "u];\n";
                            ss << "                                        vec4 _vc = sm_clip_verts[_bC + " << off << "u], _vd = sm_clip_verts[_bD + " << off << "u];\n";
                            ss << "                                        if (any(greaterThan(abs((_vc + _vd) - (_va + _vb)), vec4(1e-5) * max(vec4(1.0), abs(_va) + abs(_vb))))) _vok = false;\n";
                            ss << "                                    }\n";
                        }
                    }
                }
                ss << "                                    _q2_planar = _vok;\n";
                ss << "                                }\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
            }
            ss << "                }\n";
            ss << "                uint fb_ph = 0u;\n";
            ss << "                uint fb_msk = _use_q2 ? 0u : sm_fb_sub[fb_sub][0];\n";
            ss << "                while (true) {\n";
            ss << "                    uint bk = 0u;\n";
            ss << "                    bool lane_active = false;\n";
            ss << "                    bool do_shade = false;\n";
            ss << "                    if (_use_q2) {\n";
            ss << "                        if (!subgroupAny(_q2_m != 0u)) break;\n";
            ss << "                        if (_q2_m != 0u) {\n";
            ss << "                            if (_q2_planar) {\n";
            ss << "                                bk = ((_q2_h & 1u) != 0u) ? 0u : (((_q2_h & 2u) != 0u) ? 1u : (((_q2_m & 1u) != 0u) ? 0u : 1u));\n";
            ss << "                                lane_active = (_q2_h != 0u);\n";
            ss << "                                _q2_m = 0u;\n";
            ss << "                                do_shade = true;\n";
            ss << "                            } else {\n";
            ss << "                                bk = ((_q2_m & 1u) != 0u) ? 0u : 1u;\n";
            ss << "                                _q2_m &= ~(1u << bk);\n";
            ss << "                                lane_active = ((_q2_h & (1u << bk)) != 0u);\n";
            ss << "                                do_shade = true;\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    } else {\n";
            ss << "                        if (fb_msk == 0u && fb_ph == 0u) { fb_ph = 1u; fb_msk = sm_fb_sub[fb_sub][1]; }\n";
            ss << "                        if (fb_msk == 0u) break;\n";
            ss << "                        bk = (fb_ph << 5u) + uint(findLSB(fb_msk));\n";
            ss << "                        fb_msk &= (fb_msk - 1u);\n";
            ss << "                        vec4 bb = sm_fb_bb[bk];\n";
            ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
            ss << "                        if (fb_hiz_en) {\n";
            ss << "                            vec2 zmm = sm_fb_zmm[bk];\n";
            ss << "                            if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
            ss << "                            else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
            ss << "                            else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
            ss << "                            else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
            ss << "                            else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
            ss << "                        }\n";
            ss << "                        sm_pf_mask = 0u;\n";
            ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                            uint tlm = sm_fb_tl[bk];\n";
            ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
            ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
            ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
            ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                        bool _h0 = true;\n";
            ss << "                                        if (fb_dtest && !fb_eff_stn_rw) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                            _h0 = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                        }\n";
            ss << "                                        if (_h0) sm_pf_mask |= 1u;\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1 && (qfx - 1.0) >= bb.x && (qfx - 1.0) <= bb.z && (qfy - 1.0) >= bb.y && (qfy - 1.0) <= bb.w) {\n";
            ss << "                            uint tlm = sm_fb_tl[bk];\n";
            ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                        bool _h1 = true;\n";
            ss << "                                        if (fb_dtest && !fb_eff_stn_rw) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                            _h1 = sm_depth_cmp(fd, fb_ref_d1, fb_dop);\n";
            ss << "                                        }\n";
            ss << "                                        if (_h1) sm_pf_mask |= 2u;\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                        lane_active = (sm_pf_mask != 0u);\n";
            ss << "                        if (!subgroupAny(lane_active)) continue;\n";
            ss << "                        uint _ql4 = lane_active ? 1u : 0u;\n";
            ss << "                        _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
            ss << "                        _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
            ss << "                        do_shade = (_ql4 != 0u);\n";
            ss << "                    }\n";
            ss << "                    if (do_shade) {\n";
            ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("bk", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        } else {
        if (trivial_fdepth_io) {
            // Wave 3I-6: Single-Pass Direct Depth + Live Warp Vertex-MinMax Hi-Z (zero m4_hmask, zero double edge eval!)
            ss << "                if (fb_depth_only_comm && SM_M4_MSAA == 0u) {\n";
            ss << "                    vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
            ss << "                    vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
            ss << "                    for (uint fb_ph = 0u; fb_ph < 2u; ++fb_ph) {\n";
            ss << "                        uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
            ss << "                        uint fb_kb = fb_ph << 5u;\n";
            ss << "                        while (fb_msk != 0u) {\n";
            ss << "                            uint bk = fb_kb + uint(findLSB(fb_msk));\n";
            ss << "                            fb_msk &= (fb_msk - 1u);\n";
            ss << "                            vec4 bb = sm_fb_bb[bk];\n";
            ss << "                            if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
            ss << "                            if (fb_hiz_en) {\n";
            ss << "                                vec2 zmm = sm_fb_zmm[bk];\n";
            ss << "                                if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
            ss << "                                else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
            ss << "                                else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
            ss << "                                else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
            ss << "                                else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
            ss << "                            }\n";
            ss << "                            bool _upd = false;\n";
            ss << "                            if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                                uint tlm = sm_fb_tl[bk];\n";
            ss << "                                precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
            ss << "                                if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
            ss << "                                    if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                        precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
            ss << "                                        if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            if (tf_nopersp) {
                ss << "                                            float fd = clamp(zi.x + zi.y * l1 + zi.z * l2, 0.0, 1.0);\n";
            } else {
                ss << "                                            vec4 iw = sm_fb_invw[bk];\n";
                ss << "                                            float b1, b2;\n";
                ss << "                                            if (iw.x == iw.y && iw.x == iw.z) { b1 = l1; b2 = l2; }\n";
                ss << "                                            else {\n";
                ss << "                                                float w0 = l0 * iw.x, w1 = l1 * iw.y, w2 = l2 * iw.z;\n";
                ss << "                                                float ws = w0 + w1 + w2;\n";
                ss << "                                                if (ws > 1e-7) { float iws = 1.0 / ws; b1 = w1 * iws; b2 = w2 * iws; }\n";
                ss << "                                                else           { b1 = l1; b2 = l2; }\n";
                ss << "                                            }\n";
                ss << "                                            float fd = clamp(zi.x + zi.y * b1 + zi.z * b2, 0.0, 1.0);\n";
            }
            ss << "                                            bool dkeep = (!fb_dtest) || sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                            if (dkeep) {\n";
            ss << "                                                sm_occ_cnt += 1u;\n";
            ss << "                                                if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
            ss << "                                                    fb_ref_d = fd; fb_depth_dirty = true; m4_d_changed = true; _upd = true;\n";
            ss << "                                                    if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                                                }\n";
            ss << "                                            }\n";
            ss << "                                        }\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (fb_hiz_mono && subgroupAny(_upd)) {\n";
            ss << "                                fb_w_zmin = subgroupMin(fb_px_en ? fb_ref_d : 1e30);\n";
            ss << "                                fb_w_zmax = subgroupMax(fb_px_en ? fb_ref_d : -1e30);\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                } else {\n";
        }
        ss << "                uvec2 m4_hmask  = uvec2(0u);\n";
        ss << "                uvec2 m4_hmask1 = uvec2(0u);\n";
        ss << "                bool m4_p1_dtest = SM_M4_DTEST && fb_dtest && !fb_eff_stn_rw && (!SM_M4_DWRITE || sm_fs.depth_write == 0u || fb_dop == 1u || fb_dop == 3u || fb_dop == 4u || fb_dop == 6u);\n";
        ss << "                bool m4_p2_dtest = SM_M4_DTEST && SM_M4_DWRITE && fb_dtest && !fb_eff_stn_rw && (sm_fs.depth_write != 0u);\n";
        ss << "                {\n";
        ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx) - (SM_M4_MSAA == 2u ? 1.0 : 0.0), subgroupMin(qfy) - (SM_M4_MSAA == 2u ? 1.0 : 0.0));\n";
        ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "                for (uint fb_ph = 0u; fb_ph < 2u; ++fb_ph) {\n";
        ss << "                    uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
        ss << "                    uint fb_kb = fb_ph << 5u;\n";
        ss << "                    while (fb_msk != 0u) {\n";
        ss << "                        uint bk = fb_kb + uint(findLSB(fb_msk));\n";
        ss << "                        fb_msk &= (fb_msk - 1u);\n";
        ss << "                        vec4 bb = sm_fb_bb[bk];\n";
        ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        ss << "                        if (fb_hiz_en) {\n";
        ss << "                            vec2 zmm = sm_fb_zmm[bk];\n";
        ss << "                            if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
        ss << "                            else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
        ss << "                            else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
        ss << "                            else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
        ss << "                            else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
        ss << "                        }\n";
        ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        bool m4_ok = true;\n";
        ss << "                                        if (m4_p1_dtest) {\n";
        ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
        ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                            m4_ok = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
        ss << "                                        }\n";
        ss << "                                        if (m4_ok) {\n";
        ss << "                                            if (bk < 32u) m4_hmask.x |= (1u << bk);\n";
        ss << "                                            else          m4_hmask.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1 && (qfx - 1.0) >= bb.x && (qfx - 1.0) <= bb.z && (qfy - 1.0) >= bb.y && (qfy - 1.0) <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        bool m4_ok1 = true;\n";
        ss << "                                        if (m4_p1_dtest) {\n";
        ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
        ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                            m4_ok1 = sm_depth_cmp(fd, fb_ref_d1, fb_dop);\n";
        ss << "                                        }\n";
        ss << "                                        if (m4_ok1) {\n";
        ss << "                                            if (bk < 32u) m4_hmask1.x |= (1u << bk);\n";
        ss << "                                            else          m4_hmask1.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                }\n";
        if (fs_needs_quad_helpers) {
            // Wave 2B-3D / 3D-1 / 3I: Quad-Synchronized q_mask Lockstep Mode 4 + PF 2x MSAA!
            ss << "                uvec2 m4_qmask = (SM_M4_MSAA == 2u) ? (m4_hmask | m4_hmask1) : m4_hmask;\n";
            ss << "                m4_qmask.x |= subgroupQuadSwapHorizontal(m4_qmask.x);\n";
            ss << "                m4_qmask.x |= subgroupQuadSwapVertical(m4_qmask.x);\n";
            ss << "                m4_qmask.y |= subgroupQuadSwapHorizontal(m4_qmask.y);\n";
            ss << "                m4_qmask.y |= subgroupQuadSwapVertical(m4_qmask.y);\n";
            ss << "                while (subgroupAny((m4_qmask.x | m4_qmask.y) != 0u)) {\n";
            ss << "                    bool quad_has = ((m4_qmask.x | m4_qmask.y) != 0u);\n";
            ss << "                    uint eff_tri = 0u;\n";
            ss << "                    bool lane_active = false;\n";
            ss << "                    sm_pf_mask = 0u;\n";
            ss << "                    if (quad_has) {\n";
            ss << "                        eff_tri = (m4_qmask.x != 0u) ? uint(findLSB(m4_qmask.x)) : (32u + uint(findLSB(m4_qmask.y)));\n";
            ss << "                        if (eff_tri < 32u) {\n";
            ss << "                            uint _mb = 1u << eff_tri;\n";
            ss << "                            m4_qmask.x &= ~_mb;\n";
            ss << "                            if (((m4_hmask.x & _mb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                            if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _mb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                        } else {\n";
            ss << "                            uint _mb = 1u << (eff_tri - 32u);\n";
            ss << "                            m4_qmask.y &= ~_mb;\n";
            ss << "                            if (((m4_hmask.y & _mb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                            if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _mb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                        }\n";
            ss << "                        if (sm_pf_mask != 0u && m4_p2_dtest && (!m4_p1_dtest || m4_d_changed)) {\n";
            ss << "                            vec2 zmm = sm_fb_zmm[eff_tri];\n";
            ss << "                            if ((sm_pf_mask & 1u) != 0u) {\n";
            ss << "                                bool zpass = !fb_hiz_en ||\n";
            ss << "                                    !((fb_dop == 1u && zmm.x >= fb_ref_d) || (fb_dop == 3u && zmm.x > fb_ref_d) ||\n";
            ss << "                                      (fb_dop == 4u && zmm.y <= fb_ref_d) || (fb_dop == 6u && zmm.y < fb_ref_d));\n";
            ss << "                                if (zpass) {\n";
            ss << "                                    vec4 zi = sm_fb_zinv[eff_tri];\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], qfx, qfy);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], qfx, qfy);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d, fb_dop)) sm_pf_mask &= ~1u;\n";
            ss << "                                } else { sm_pf_mask &= ~1u; }\n";
            ss << "                            }\n";
            ss << "                            if (SM_M4_MSAA == 2u && (sm_pf_mask & 2u) != 0u) {\n";
            ss << "                                bool zpass1 = !fb_hiz_en ||\n";
            ss << "                                    !((fb_dop == 1u && zmm.x >= fb_ref_d1) || (fb_dop == 3u && zmm.x > fb_ref_d1) ||\n";
            ss << "                                      (fb_dop == 4u && zmm.y <= fb_ref_d1) || (fb_dop == 6u && zmm.y < fb_ref_d1));\n";
            ss << "                                if (zpass1) {\n";
            ss << "                                    vec4 zi = sm_fb_zinv[eff_tri];\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d1, fb_dop)) sm_pf_mask &= ~2u;\n";
            ss << "                                } else { sm_pf_mask &= ~2u; }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                        lane_active = (sm_pf_mask != 0u);\n";
            ss << "                        if (m4_p2_dtest || fb_db_en) {\n";
            ss << "                            uint _ql4 = lane_active ? 1u : 0u;\n";
            ss << "                            _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
            ss << "                            _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
            ss << "                            quad_has = (_ql4 != 0u);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    if (quad_has) {\n";
            ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("eff_tri", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        } else {
            ss << "                uvec2 m4_um = (SM_M4_MSAA == 2u) ? (m4_hmask | m4_hmask1) : m4_hmask;\n";
            ss << "                while (subgroupAny((m4_um.x | m4_um.y) != 0u)) {\n";
            ss << "                    uint my_bk = 0xFFFFFFFFu;\n";
            ss << "                    sm_pf_mask = 0u;\n";
            ss << "                    if (m4_p2_dtest && (!m4_p1_dtest || m4_d_changed)) {\n";
            ss << "                        while ((m4_um.x | m4_um.y) != 0u) {\n";
            ss << "                            uint cand = (m4_um.x != 0u) ? uint(findLSB(m4_um.x)) : (32u + uint(findLSB(m4_um.y)));\n";
            ss << "                            uint _cb = (cand < 32u) ? (1u << cand) : (1u << (cand - 32u));\n";
            ss << "                            uint _sm = 0u;\n";
            ss << "                            if (cand < 32u) {\n";
            ss << "                                m4_um.x &= ~_cb;\n";
            ss << "                                if (((m4_hmask.x & _cb) != 0u) && fb_px_en) _sm |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _cb) != 0u) && fb_px_en1) _sm |= 2u;\n";
            ss << "                            } else {\n";
            ss << "                                m4_um.y &= ~_cb;\n";
            ss << "                                if (((m4_hmask.y & _cb) != 0u) && fb_px_en) _sm |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _cb) != 0u) && fb_px_en1) _sm |= 2u;\n";
            ss << "                            }\n";
            ss << "                            if (_sm == 0u) continue;\n";
            ss << "                            vec2 zmm = sm_fb_zmm[cand];\n";
            ss << "                            vec4 zi = sm_fb_zinv[cand];\n";
            ss << "                            if ((_sm & 1u) != 0u) {\n";
            ss << "                                if (fb_hiz_en && ((fb_dop == 1u && zmm.x >= fb_ref_d) || (fb_dop == 3u && zmm.x > fb_ref_d) ||\n";
            ss << "                                                  (fb_dop == 4u && zmm.y <= fb_ref_d) || (fb_dop == 6u && zmm.y < fb_ref_d))) _sm &= ~1u;\n";
            ss << "                                else {\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[cand], qfx, qfy);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[cand], qfx, qfy);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d, fb_dop)) _sm &= ~1u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (SM_M4_MSAA == 2u && (_sm & 2u) != 0u) {\n";
            ss << "                                if (fb_hiz_en && ((fb_dop == 1u && zmm.x >= fb_ref_d1) || (fb_dop == 3u && zmm.x > fb_ref_d1) ||\n";
            ss << "                                                  (fb_dop == 4u && zmm.y <= fb_ref_d1) || (fb_dop == 6u && zmm.y < fb_ref_d1))) _sm &= ~2u;\n";
            ss << "                                else {\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[cand], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[cand], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d1, fb_dop)) _sm &= ~2u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (_sm != 0u) { my_bk = cand; sm_pf_mask = _sm; break; }\n";
            ss << "                        }\n";
            ss << "                    } else if ((m4_um.x | m4_um.y) != 0u) {\n";
            ss << "                        if (!fb_px_en && !fb_px_en1) { m4_um = uvec2(0u); } else {\n";
            ss << "                            my_bk = (m4_um.x != 0u) ? uint(findLSB(m4_um.x)) : (32u + uint(findLSB(m4_um.y)));\n";
            ss << "                            if (my_bk < 32u) {\n";
            ss << "                                uint _cb = 1u << my_bk; m4_um.x &= ~_cb;\n";
            ss << "                                if (((m4_hmask.x & _cb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _cb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                            } else {\n";
            ss << "                                uint _cb = 1u << (my_bk - 32u); m4_um.y &= ~_cb;\n";
            ss << "                                if (((m4_hmask.y & _cb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _cb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                            }\n";
            ss << "                            if (sm_pf_mask == 0u) my_bk = 0xFFFFFFFFu;\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    if (!subgroupAny(my_bk != 0xFFFFFFFFu)) break;\n";
            ss << "                    bool lane_active = (my_bk != 0xFFFFFFFFu);\n";
            ss << "                    if (lane_active) {\n";
            ss << "                        uint eff_tri = my_bk;\n";
            ss << "                        sm_gl_HelperInvocation = false;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("eff_tri", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        }
        if (trivial_fdepth_io) {
            ss << "                }\n";
        }
        }
        ss << "                }\n";
        ss << "                if (SM_M4_DWRITE && fb_hiz_mono && sm_fs.depth_write != 0u && ((fb_base + fb_base_step < fb_win_n) || (fb_multi_win && fb_split_hi < fb_win_max))) {\n";
        ss << "                    bool _wd_chg = subgroupAny(m4_d_changed);\n";
        ss << "                    if (_wd_chg) {\n";
        ss << "                        float _dmn = fb_px_en ? fb_ref_d : 1e30;\n";
        ss << "                        float _dmx = fb_px_en ? fb_ref_d : -1e30;\n";
        ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1) { _dmn = min(_dmn, fb_ref_d1); _dmx = max(_dmx, fb_ref_d1); }\n";
        ss << "                        fb_w_zmin = subgroupMin(_dmn);\n";
        ss << "                        fb_w_zmax = subgroupMax(_dmx);\n";
        ss << "                        if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "                    }\n";
        ss << "                    if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wd_chg ? 1u : 0u;\n";
        ss << "                    barrier();\n";
        ss << "                    uint _any_dc = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_dc |= sm_fb_sub[_w][0];\n";
        ss << "                    if (_any_dc != 0u) {\n";
        ss << "                        if (tid == 0u) {\n";
        ss << "                            float mn = 1e30, mx = -1e30;\n";
        ss << "                            for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                            sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                    }\n";
        ss << "                } else if (fb_base + fb_base_step < fb_win_n) {\n";
        ss << "                    barrier();\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            if (fb_multi_win && fb_split_hi < fb_win_max) {\n";
        ss << "                fb_win_lo = fb_split_hi + 1u;\n";
        ss << "                barrier();\n";
        ss << "            } else {\n";
        ss << "                fb_win_done = true;\n";
        ss << "            }\n";
        ss << "        }\n";
        if (!fs_has_side_effects && hints.depth_write_en) {
            ss << "        if (SM_M4_DWRITE && (!SM_M4_STENCIL || fb_yslice) && fb_depth_dirty && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu = floatBitsToUint(fb_ref_d);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx], sm_zu);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx] = sm_zu;\n";
            ss << "            }\n";
            ss << "        }\n";
            ss << "        if (SM_M4_MSAA == 2u && SM_M4_DWRITE && (!SM_M4_STENCIL || fb_yslice) && fb_depth_dirty1 && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu1 = floatBitsToUint(fb_ref_d1);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx + 1u], sm_zu1);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx + 1u], sm_zu1);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx + 1u] = sm_zu1;\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        if (fb_yslice) {\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u && sm_tile_id < 32u) {\n";
        ss << "                if (atomicAdd(sm_disp_cmds[4864u + sm_tile_id], 1u) + 1u == gl_NumWorkGroups.y) {\n";
        ss << "                    SmFbU32RW _tc_y = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "                    _tc_y.w[sm_tile_id] = 0u;\n";
        ss << "                    _tc_y.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "                    sm_disp_cmds[4864u + sm_tile_id] = 0u;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        for (int rti : bacc_rts) {
            std::string buf = "sm_col" + std::to_string(rti);
            auto u4 = [&](const char* f) -> std::string {
                return std::string("sm_fs.") + f + "[" + std::to_string(rti >> 2) + "u]." + "xyzw"[rti & 3];
            };
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            ss << "        if (sm_bacc_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x;\n";
            ss << "            vec4 out_c = sm_bacc_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
            ss << "        if (SM_M4_MSAA == 2u && sm_bacc1_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x + 1u;\n";
            ss << "            vec4 out_c = sm_bacc1_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
        }
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupAdd(sm_occ_cnt);\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
        ss << "    }\n";
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "fs_m4", out_comp_spv, err);
    }
    ss << "    const bool sm_ws_en = (SM_FS_MODE == 1u);\n";
    ss << "    bool sm_is_ws = sm_ws_en && (sm_fs.ws_cursor_idx != 0u) && (sm_fs.direct_2d <= 1u);\n";
    ss << "    uint sm_ws_cur = sm_fs.ws_cursor_idx & 0xFFFFu;\n";
    ss << "    uint sm_ws_hdr = sm_fs.ws_cursor_idx >> 16u;\n";
    ss << "    uint sm_max_tiles = sm_fs.tiles_x * ((sm_fs.height + 15u) >> 4u);\n";
    ss << "    uint sm_ws_n   = sm_is_ws ? ((sm_ws_hdr == 0u) ? sm_max_tiles : min(sm_disp_cmds[sm_ws_hdr], sm_max_tiles)) : 1u;\n";
    ss << "    if (sm_is_ws && sm_ws_n == 0u) return;\n";
    // Wave 3I-3: Pixel-Frequency 2x MSAA (4x fewer FS invocations + 4 virtual tiles/WG in work-stealing!)
    ss << "    {\n";
    ss << "        bool _pf2_ok = ((sm_fs.extra_cfg & 0x17000000u) == 0x15000000u) && (sm_fs.peel_out_hdr == 0u);\n";
    if (sp_peel_capable) {
        ss << "        uint _pf2_k = ((sm_fs.extra_cfg >> 12u) & 7u) | (((sm_fs.extra_cfg >> 20u) & 7u) << 3u);\n";
        ss << "        sm_pf_msaa2 = _pf2_ok && (_pf2_k <= 1u) && ((sm_fs.extra_cfg & 32768u) == 0u) && ((sm_fs.mat_filter_id & 0x18000000u) == 0u);\n";
    } else {
        ss << "        sm_pf_msaa2 = _pf2_ok;\n";
    }
    ss << "    }\n";
    ss << "    uint _pf_lt = tid & 63u, _pf_lq = _pf_lt >> 2u;\n";
    ss << "    uint _pf_lx = (((_pf_lq & 3u) << 1u) | (sm_quad_lane & 1u)) << 1u;\n";
    ss << "    uint _pf_ly = (((_pf_lq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)) << 1u;\n";
    ss << "    for (uint sm_ws_iter = 0u; sm_ws_iter < (sm_ws_en ? 65536u : 1u); ++sm_ws_iter) {\n";
    ss << "        uint sm_cur_widx = gl_WorkGroupID.x;\n";
    ss << "        if (sm_is_ws) {\n";
    ss << "            if (tid == 0u) sm_ws_idx = atomicAdd(sm_disp_cmds[sm_ws_cur], sm_pf_msaa2 ? 4u : 1u);\n";
    ss << "            barrier();\n";
    ss << "            if (sm_ws_idx >= sm_ws_n) break;\n";
    ss << "            sm_cur_widx = sm_pf_msaa2 ? (sm_ws_idx + (tid >> 6u)) : sm_ws_idx;\n";
    ss << "        } else if (sm_ws_iter > 0u) {\n";
    ss << "            break;\n";
    ss << "        }\n";
    if (has_discard) {
        ss << "        if (sm_fs.peel_out_hdr != 0u) {\n";
        ss << "            if (tid == 0u) sm_peel_any = 0u;\n";
        ss << "            barrier();\n";
        ss << "        }\n";
    }
    ss << "    bool _tile_ok = sm_pf_msaa2 ? (sm_is_ws ? (sm_cur_widx < sm_ws_n) : (tid < 64u)) : true;\n";
    ss << "    uvec2 p = uvec2(0u);\n";
    ss << "    uint sm_tile_id = 0u;\n";
    ss << "    uint _elx = sm_pf_msaa2 ? _pf_lx : lx;\n";
    ss << "    uint _ely = sm_pf_msaa2 ? _pf_ly : ly;\n";
    ss << "    if (_tile_ok) {\n";
    ss << "        if (sm_fs.direct_2d != 0u) {\n";
    ss << "            if (sm_is_ws) {\n";
    ss << "                sm_tile_id = sm_cur_widx;\n";
    ss << "                p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + _elx, (sm_tile_id / sm_fs.tiles_x) * 16u + _ely);\n";
    ss << "            } else {\n";
    ss << "                p = gl_WorkGroupID.xy * 16u + uvec2(_elx, _ely);\n";
    ss << "                sm_tile_id = gl_WorkGroupID.y * sm_fs.tiles_x + gl_WorkGroupID.x;\n";
    ss << "            }\n";
    ss << "        } else {\n";
    ss << "            sm_tile_id = sm_active_tiles[sm_fs.peel_in_base + sm_cur_widx];\n";
    ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + _elx, (sm_tile_id / sm_fs.tiles_x) * 16u + _ely);\n";
    ss << "        }\n";
    ss << "    }\n";
    ss << "    bool in_bounds = _tile_ok && (p.x < sm_fs.width && p.y < sm_fs.height);\n";
    ss << "    uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "    bool active_px;\n";
    ss << "    uint my_tri;\n";
    ss << "    uint my_tri1 = 0xFFFFFFFFu;\n";
    ss << "    uint64_t orig_vis = 0xFFFFFFFFFFFFFFFFul;\n";
    if (!sp_peel_capable) {
        ss << "    uint64_t vis = in_bounds ? sm_vis_px[pidx] : 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "    orig_vis = vis;\n";
        ss << "    active_px = in_bounds && (vis != 0xFFFFFFFFFFFFFFFFul);\n";
        ss << "    if (active_px && (sm_fs.extra_cfg & 2048u) == 0u) sm_vis_px[pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "    uint sm_raw_lo = uint(vis & 0xFFFFFFFFul);\n";
        ss << "    my_tri = active_px ? (((sm_raw_lo & 0x80000000u) != 0u) ? (~sm_raw_lo) : sm_raw_lo) : 0xFFFFFFFFu;\n";
        ss << "    if (active_px && (sm_fs.mat_filter_id & 0x80000000u) != 0u) {\n";
        ss << "        uint sm_did_c = (sm_tris[my_tri].idx.w >> 16u) & 0xFFFu;\n";
        ss << "        uint sm_mid_c = (sm_disp_cmds[5632u + (sm_did_c >> 2u)] >> ((sm_did_c & 3u) * 8u)) & 0x7Fu;\n";
        ss << "        if (sm_mid_c != (sm_fs.mat_filter_id & 0x7Fu)) { active_px = false; my_tri = 0xFFFFFFFFu; }\n";
        ss << "    }\n";
        ss << "    if (sm_pf_msaa2 && in_bounds) {\n";
        ss << "        uint64_t vis1 = sm_vis_px[pidx + 1u];\n";
        ss << "        if (vis1 != 0xFFFFFFFFFFFFFFFFul) {\n";
        ss << "            if ((sm_fs.extra_cfg & 2048u) == 0u) sm_vis_px[pidx + 1u] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "            uint _rlo1 = uint(vis1 & 0xFFFFFFFFul);\n";
        ss << "            my_tri1 = ((_rlo1 & 0x80000000u) != 0u) ? (~_rlo1) : _rlo1;\n";
        ss << "            if ((sm_fs.mat_filter_id & 0x80000000u) != 0u) {\n";
        ss << "                uint _did1 = (sm_tris[my_tri1].idx.w >> 16u) & 0xFFFu;\n";
        ss << "                uint _mid1 = (sm_disp_cmds[5632u + (_did1 >> 2u)] >> ((_did1 & 3u) * 8u)) & 0x7Fu;\n";
        ss << "                if (_mid1 != (sm_fs.mat_filter_id & 0x7Fu)) my_tri1 = 0xFFFFFFFFu;\n";
        ss << "            }\n";
        ss << "            if (my_tri1 != 0xFFFFFFFFu) active_px = true;\n";
        ss << "        }\n";
        ss << "    }\n";
    }
    ss << "    uint sm_occ_cnt = 0u;\n";
    if (sp_peel_capable) {
        ss << "    uint sm_sp_k = ((sm_fs.extra_cfg >> 12u) & 7u) | (((sm_fs.extra_cfg >> 20u) & 7u) << 3u);\n";
        ss << "    bool sm_sp_blend = (sm_fs.extra_cfg & 32768u) != 0u;\n";
        ss << "    bool sm_nanite_lay  = (sm_fs.mat_filter_id & 0x10000000u) != 0u;\n";
        ss << "    bool sm_nanite_blay = (sm_fs.mat_filter_id & 0x08000000u) != 0u;\n";
        ss << "    uint sm_nl = (sm_fs.mat_filter_id >> 8u) & 7u;\n";
        ss << "    uint sm_layer_stride = sm_fs.width * sm_fs.height;\n";
        ss << "    uint sm_num_layers = (sm_sp_k > 0u) ? sm_sp_k : 1u;\n";
        ss << "    bool sm_px_done = false;\n";
        ss << "    bool sm_sp_hit0 = false;\n";
        ss << "    bool sm_sp_last_hit = false;\n";
        for (int rti : bacc_rts) {
            ss << "    vec4 sm_bacc_" << rti << " = vec4(0.0);\n";
            ss << "    bool sm_bacc_v_" << rti << " = false;\n";
        }
        ss << "    for (uint sm_pl = 0u; sm_pl < sm_num_layers; ++sm_pl) {\n";
        ss << "        my_tri1 = 0xFFFFFFFFu;\n";
        ss << "        uint64_t vis = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        if (!sm_px_done && in_bounds) {\n";
        ss << "            if (sm_nanite_lay) {\n";
        ss << "                uint64_t v0 = sm_vis_px[pidx];\n";
        ss << "                if (sm_nl == 0u) vis = v0;\n";
        ss << "                else if (v0 == 0xFFFFFFFFFFFFFFFEul) vis = sm_vis_px[sm_nl * sm_layer_stride + pidx];\n";
        ss << "            } else if (sm_nanite_blay) {\n";
        ss << "                vis = sm_vis_px[sm_nl * sm_layer_stride + pidx];\n";
        ss << "            } else {\n";
        ss << "                vis = sm_vis_px[sm_pl * sm_layer_stride + pidx];\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        orig_vis = vis;\n";
        ss << "        bool sm_vis_valid = !sm_px_done && in_bounds && (vis != 0xFFFFFFFFFFFFFFFFul) && (vis != 0xFFFFFFFFFFFFFFFEul);\n";
        ss << "        bool sm_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "        if (!sm_nanite_lay && !sm_nanite_blay && sm_vis_valid && !sm_mat_filt) {\n";
        ss << "            if (sm_pl == 0u) sm_sp_hit0 = true;\n";
        ss << "            if (sm_pl + 1u == sm_sp_k) sm_sp_last_hit = true;\n";
        ss << "            if ((sm_pl == 0u || sm_sp_blend) && (sm_fs.extra_cfg & 2048u) == 0u &&\n";
        ss << "                !((sm_fs.extra_cfg & 8388608u) != 0u && sm_sp_blend && sm_pl + 1u == sm_sp_k))\n";
        ss << "                sm_vis_px[sm_pl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        }\n";
        ss << "        active_px = sm_vis_valid;\n";
        ss << "        if ((sm_pl > 0u || sm_nanite_blay || (sm_nanite_lay && sm_nl > 0u)) && !subgroupAny(active_px)) break;\n";
        ss << "        uint sm_raw_lo = uint(vis & 0xFFFFFFFFul);\n";
        ss << "        my_tri = active_px ? (((sm_raw_lo & 0x80000000u) != 0u) ? (~sm_raw_lo) : sm_raw_lo) : 0xFFFFFFFFu;\n";
        ss << "        if (active_px && sm_mat_filt) {\n";
        ss << "            uint sm_did_c = (sm_tris[my_tri].idx.w >> 16u) & 0xFFFu;\n";
        ss << "            uint sm_mid_c = (sm_disp_cmds[5632u + (sm_did_c >> 2u)] >> ((sm_did_c & 3u) * 8u)) & 0x7Fu;\n";
        ss << "            if (sm_mid_c != (sm_fs.mat_filter_id & 0x7Fu)) {\n";
        ss << "                active_px = false; my_tri = 0xFFFFFFFFu;\n";
        ss << "            } else if (!sm_nanite_lay && !sm_nanite_blay && (sm_pl == 0u || sm_sp_blend) && (sm_fs.extra_cfg & 2048u) == 0u) {\n";
        ss << "                if (sm_pl == 0u) sm_sp_hit0 = true;\n";
        ss << "                sm_vis_px[sm_pl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        if (sm_pf_msaa2 && in_bounds) {\n";
        ss << "            uint64_t vis1 = sm_vis_px[pidx + 1u];\n";
        ss << "            if (vis1 != 0xFFFFFFFFFFFFFFFFul && vis1 != 0xFFFFFFFFFFFFFFFEul) {\n";
        ss << "                uint _rlo1 = uint(vis1 & 0xFFFFFFFFul);\n";
        ss << "                uint _t1 = ((_rlo1 & 0x80000000u) != 0u) ? (~_rlo1) : _rlo1;\n";
        ss << "                bool _ok1 = true;\n";
        ss << "                if (sm_mat_filt) {\n";
        ss << "                    uint _did1 = (sm_tris[_t1].idx.w >> 16u) & 0xFFFu;\n";
        ss << "                    uint _mid1 = (sm_disp_cmds[5632u + (_did1 >> 2u)] >> ((_did1 & 3u) * 8u)) & 0x7Fu;\n";
        ss << "                    if (_mid1 != (sm_fs.mat_filter_id & 0x7Fu)) _ok1 = false;\n";
        ss << "                }\n";
        ss << "                if (_ok1) {\n";
        ss << "                    my_tri1 = _t1; active_px = true;\n";
        ss << "                    if ((sm_fs.extra_cfg & 2048u) == 0u) sm_vis_px[pidx + 1u] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        if ((sm_nanite_lay || sm_nanite_blay) && !subgroupAny(active_px)) break;\n";
        ss << "        bool sm_px_kept = false;\n";
    }
    ss << "    uint _qr0 = my_tri;\n";
    ss << "    uint _qr1 = sm_pf_msaa2 ? my_tri1 : 0xFFFFFFFFu;\n";
    ss << "    for (uint sm_qi = 0u; sm_qi < 8u; ++sm_qi) {\n";
    ss << "        uint _qc = (_qr0 != 0xFFFFFFFFu) ? _qr0 : _qr1;\n";
    ss << "        uint _qm0 = subgroupQuadBroadcast(_qc, 0u);\n";
    ss << "        uint _qm1 = subgroupQuadBroadcast(_qc, 1u);\n";
    ss << "        uint _qm2 = subgroupQuadBroadcast(_qc, 2u);\n";
    ss << "        uint _qm3 = subgroupQuadBroadcast(_qc, 3u);\n";
    ss << "        uint eff_tri = min(min(_qm0, _qm1), min(_qm2, _qm3));\n";
    ss << "        if (eff_tri == 0xFFFFFFFFu) break;\n";
    ss << "        sm_pf_mask = ((_qr0 == eff_tri) ? 1u : 0u) | ((_qr1 == eff_tri) ? 2u : 0u);\n";
    ss << "        if (_qr0 == eff_tri) _qr0 = 0xFFFFFFFFu;\n";
    ss << "        if (_qr1 == eff_tri) _qr1 = 0xFFFFFFFFu;\n";
    ss << "        bool lane_active = (sm_pf_mask != 0u);\n";
    ss << "        sm_gl_HelperInvocation = !lane_active;\n";
    ss << "        sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("eff_tri", false, false);
    ss << "    }\n";
    if (sp_peel_capable) {
        ss << "        if (!sm_sp_blend) { if (sm_px_kept || !sm_vis_valid) sm_px_done = true; }\n";
        ss << "        else              { if (!sm_vis_valid) sm_px_done = true; }\n";
        ss << "    }\n";
        for (int rti : bacc_rts) {
            std::string buf = "sm_col" + std::to_string(rti);
            auto u4 = [&](const char* f) -> std::string {
                return std::string("sm_fs.") + f + "[" + std::to_string(rti >> 2) + "u]." + "xyzw"[rti & 3];
            };
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            ss << "    if (sm_bacc_v_" << rti << ") {\n";
            ss << "        uint rpidx = p.y * " << u4("rt_stride") << " + p.x;\n";
            ss << "        vec4 out_c = sm_bacc_" << rti << ";\n";
            if (kfc < 0) {
                ss << "        uint fc = " << u4("rt_fmt") << ";\n";
                ss << "        uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "        ", true);
            ss << "    }\n";
        }
        ss << "    if (!sm_sp_blend && sm_sp_hit0 && sm_sp_k > 1u && (sm_fs.extra_cfg & 2048u) == 0u) {\n";
        ss << "        if ((sm_fs.extra_cfg & 8388608u) != 0u && !sm_px_done && sm_sp_last_hit) {\n";
        ss << "            sm_vis_px[pidx] = 0xFFFFFFFFFFFFFFFEul;\n";
        ss << "            for (uint sm_cl = 1u; sm_cl + 1u < sm_sp_k; ++sm_cl) sm_vis_px[sm_cl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        } else {\n";
        ss << "            for (uint sm_cl = 1u; sm_cl < sm_sp_k; ++sm_cl) sm_vis_px[sm_cl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        }\n";
        ss << "    }\n";
    }
    ss << "    if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
    ss << "        uint occ_c = subgroupAdd(sm_occ_cnt);\n";
    ss << "        if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
    ss << "    }\n";
    if (has_discard) {
        ss << "    if (sm_fs.peel_out_hdr != 0u) {\n";
        ss << "        barrier();\n";
        ss << "        if (tid == 0u && sm_peel_any != 0u) {\n";
        ss << "            uint pslot = atomicAdd(sm_disp_cmds[sm_fs.peel_out_hdr], 1u);\n";
        ss << "            sm_active_tiles[sm_fs.peel_out_base + pslot] = sm_tile_id;\n";
        ss << "        }\n";
        ss << "    }\n";
    }
    ss << "        if (sm_is_ws) barrier();\n";
    ss << "    }\n";
    ss << "}\n";

    return compile_glsl_to_spv(ss.str(), "fs", out_comp_spv, err);
}

bool sm_lower_fragment_spirv(const std::vector<uint32_t>& in_spv,
                             const VkSpecializationInfo* spec,
                             uint32_t sm_set_idx,
                             const SmFsCompileHints& hints,
                             std::vector<uint32_t>& out_comp_spv,
                             std::string& err,
                             bool* out_fs_uses_push,
                             bool* out_fs_has_discard,
                             bool* out_fs_writes_depth,
                             const std::vector<SmDynUboDesc>* dyn_ubos,
                             bool* out_fs_batched_push_ok,
                             SmDynUboDesc* out_batched_dyn_ubo,
                             uint32_t* out_stride_vec4,
                             bool enable_bindless,
                             SmFsBindlessMeta* out_bindless,
                             bool* out_uses_flat_or_primid) {
    return sm_lower_fragment_spirv_impl(
        in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
        out_fs_uses_push, out_fs_has_discard, out_fs_writes_depth,
        dyn_ubos, out_fs_batched_push_ok, out_batched_dyn_ubo,
        out_stride_vec4, enable_bindless, out_bindless, out_uses_flat_or_primid,
        nullptr, nullptr, nullptr);
}

bool sm_lower_fragment_spirv_mode4(const std::vector<uint32_t>& in_spv,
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
    SmMode5LowerInput m4{};
    m4.pinned_bl_slots = pinned_bl_slots;
    m4.pinned_batched_push = pinned_batched_push;
    m4.pinned_dyn_ubo = pinned_dyn_ubo;
    m4.target_mode = 4u;
    return sm_lower_fragment_spirv_impl(
        in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
        nullptr, nullptr, nullptr, dyn_ubos, nullptr, nullptr, nullptr,
        enable_bindless, nullptr, nullptr, nullptr, nullptr, &m4);
}

bool sm_lower_fragment_spirv_mode5(const std::vector<uint32_t>& in_spv,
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
    SmMode5LowerInput m5{};
    m5.pinned_bl_slots = pinned_bl_slots;
    m5.pinned_batched_push = pinned_batched_push;
    m5.pinned_dyn_ubo = pinned_dyn_ubo;
    return sm_lower_fragment_spirv_impl(
        in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
        nullptr, nullptr, nullptr, dyn_ubos, nullptr, nullptr, nullptr,
        enable_bindless, nullptr, nullptr, nullptr, nullptr, &m5);
}

bool sm_lower_fused_vsfs_quad_spirv(const std::vector<uint32_t>& vs_spv,
                                    const std::vector<uint32_t>& fs_spv,
                                    const SmVertexInputState& vtx_in,
                                    uint32_t sm_set_idx,
                                    const SmFsCompileHints& hints,
                                    std::vector<uint32_t>& out_comp_spv,
                                    std::string& err,
                                    SmFusedVsQuadMeta* out_meta,
                                    bool enable_direct_storage) {
    SmFusedVsQuadInput fin{};
    fin.vs_spv = &vs_spv;
    fin.vtx_in = &vtx_in;
    fin.enable_direct_storage = enable_direct_storage;
    return sm_lower_fragment_spirv_impl(
        fs_spv, nullptr, sm_set_idx, hints, out_comp_spv, err,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        false, nullptr, nullptr, &fin, out_meta);
}

bool sm_build_null_fs_stencil_spv(uint32_t sm_set_idx,
                                  std::vector<uint32_t>& out_comp_spv,
                                  std::string& err) {
    SmCancelDisableGuard _cancel_guard;
    std::ostringstream ss;
    ss << "#version 460\n"
       << "#extension GL_ARB_gpu_shader_int64 : require\n"
       << "#extension GL_KHR_shader_subgroup_ballot : require\n"
       << "layout(local_size_x = 16, local_size_y = 16) in;\n"
       << "struct SmTriSetup { vec4 v0; vec4 v1; vec4 v2; vec4 area; uvec4 idx; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 1)  readonly buffer SmTriSetupBuf { SmTriSetup sm_tris[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 2)  buffer SmVisBuf               { uint64_t sm_vis_px[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 11) buffer SmDepthBuf             { float sm_depth_px[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 12) buffer SmStencilBuf           { uint sm_stencil_px[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 13) readonly buffer SmFsParams {\n"
       << "    uint width; uint height; uint vert_stride_vec4; uint depth_write;\n"
       << "    uint rt_active_mask; uint stencil_enable; uint stencil_front_cfg; uint stencil_back_cfg; uint stencil_refs;\n"
       << "    uint tiles_x; uint direct_2d; uint batch_push_base;\n"
       << "    vec4 blend_const;\n"
       << "    uvec4 rt_fmt[2]; uvec4 rt_blend_en[2]; uvec4 rt_src_blend[2]; uvec4 rt_dst_blend[2];\n"
       << "    uvec4 rt_blend_op[2]; uvec4 rt_src_alpha[2]; uvec4 rt_dst_alpha[2]; uvec4 rt_alpha_op[2];\n"
       << "    uvec4 rt_write_mask[2]; uvec4 rt_stride[2];\n"
       << "    vec4 quad_vp; ivec4 quad_sc; vec2 quad_z; uint quad_meta; uint peel_in_base;\n"
       << "    uint peel_out_base; uint peel_out_hdr; uint extra_cfg; uint occ_query_idx; vec2 depth_bounds; uint view_index; uint ws_cursor_idx; uint mat_filter_id; uint line_stipple_cfg;\n"
       << "    uint qv_vb0_lo; uint qv_vb0_hi; uint qv_vb1_lo; uint qv_vb1_hi; uint qv_vb0_stride; uint qv_vb1_stride; uint qv_vcount; uint qv_fvert; uint qv_finst; uint qv_draw_id;\n"
       << "    uint extra_cfg2; uint pstats_query_slot; uint pstats_bda_lo; uint pstats_bda_hi;\n"
       << "    ivec4 discard_rects[8]; vec2 sample_locs[4]; float cons_over_extra; uint vrs_comb_ops;\n"
       << "    uint vrs_img_bda_lo; uint vrs_img_bda_hi; uint vrs_texel_w; uint vrs_texel_h; uint vrs_stride; uint adv_blend_cfg; uvec4 dyn_rt_loc_map[2]; uvec4 fs_ext_pad;\n"
       << "} sm_fs;\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 14) readonly buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 18) buffer SmDispCmdBuf { uint sm_disp_cmds[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 19) buffer SmOccQueryBuf { uint sm_occ_counts[]; };\n"
       << "shared uint sm_ws_idx;\n"
       << "vec4 sm_make_edge(vec2 a, vec2 b) {\n"
       << "    if (a.y < b.y || (a.y == b.y && a.x < b.x)) { vec2 d = b - a; return vec4(a.x, a.y, d.x, d.y); }\n"
       << "    else { vec2 d = a - b; return vec4(b.x, b.y, -d.x, -d.y); }\n"
       << "}\n"
       << "float sm_edge_eval(vec2 a, vec2 b, float fx, float fy) { vec4 e = sm_make_edge(a, b); precise float dx = fx - e.x, dy = fy - e.y; precise float cd = e.w * dx; return fma(e.z, dy, -cd) + fma(-e.w, dx, cd); }\n"
       << "bool sm_stencil_cmp(uint op, uint ref_m, uint val_m) {\n"
       << "    if (op == 0u) return false; if (op == 1u) return ref_m < val_m; if (op == 2u) return ref_m == val_m;\n"
       << "    if (op == 3u) return ref_m <= val_m; if (op == 4u) return ref_m > val_m; if (op == 5u) return ref_m != val_m;\n"
       << "    if (op == 6u) return ref_m >= val_m; return true;\n"
       << "}\n"
       << "uint sm_stencil_apply(uint op, uint cur, uint ref) {\n"
       << "    if (op == 1u) return 0u; if (op == 2u) return ref; if (op == 3u) return min(cur + 1u, 255u);\n"
       << "    if (op == 4u) return (cur > 0u) ? (cur - 1u) : 0u; if (op == 5u) return (~cur) & 0xFFu;\n"
       << "    if (op == 6u) return (cur + 1u) & 0xFFu; if (op == 7u) return (cur - 1u) & 0xFFu; return cur;\n"
       << "}\n"
       << "void main() {\n"
       << "    bool sm_is_ws = (sm_fs.ws_cursor_idx != 0u) && (sm_fs.direct_2d <= 1u);\n"
       << "    uint sm_ws_cur = sm_fs.ws_cursor_idx & 0xFFFFu;\n"
       << "    uint sm_ws_hdr = sm_fs.ws_cursor_idx >> 16u;\n"
       << "    uint sm_max_tiles = sm_fs.tiles_x * ((sm_fs.height + 15u) >> 4u);\n"
       << "    uint sm_ws_n = sm_is_ws ? ((sm_ws_hdr == 0u) ? sm_max_tiles : min(sm_disp_cmds[sm_ws_hdr], sm_max_tiles)) : 1u;\n"
       << "    if (sm_is_ws && sm_ws_n == 0u) return;\n"
       << "    for (uint sm_ws_iter = 0u; sm_ws_iter < 65536u; ++sm_ws_iter) {\n"
       << "        uint sm_cur_widx = gl_WorkGroupID.x;\n"
       << "        if (sm_is_ws) {\n"
       << "            if (gl_LocalInvocationIndex == 0u) sm_ws_idx = atomicAdd(sm_disp_cmds[sm_ws_cur], 1u);\n"
       << "            barrier();\n"
       << "            sm_cur_widx = sm_ws_idx;\n"
       << "            if (sm_cur_widx >= sm_ws_n) break;\n"
       << "        } else if (sm_ws_iter > 0u) {\n"
       << "            break;\n"
       << "        }\n"
       << "    uvec2 p;\n"
       << "    if (sm_fs.direct_2d != 0u) {\n"
       << "        if (sm_is_ws) p = uvec2((sm_cur_widx % sm_fs.tiles_x) * 16u + gl_LocalInvocationID.x, (sm_cur_widx / sm_fs.tiles_x) * 16u + gl_LocalInvocationID.y);\n"
       << "        else          p = gl_GlobalInvocationID.xy;\n"
       << "    } else {\n"
       << "        uint tile_id = sm_active_tiles[sm_fs.peel_in_base + sm_cur_widx];\n"
       << "        p = uvec2((tile_id % sm_fs.tiles_x) * 16u + gl_LocalInvocationID.x, (tile_id / sm_fs.tiles_x) * 16u + gl_LocalInvocationID.y);\n"
       << "    }\n"
       << "    bool passed = false;\n"
       << "    if (p.x < sm_fs.width && p.y < sm_fs.height) {\n"
       << "        uint pidx = p.y * sm_fs.width + p.x;\n"
       << "        uint64_t vis = sm_vis_px[pidx];\n"
       << "        if (vis != 0xFFFFFFFFFFFFFFFFul) {\n"
       << "            sm_vis_px[pidx] = 0xFFFFFFFFFFFFFFFFul;\n"
       << "            uint raw_lo = uint(vis & 0xFFFFFFFFul);\n"
       << "            uint tid = ((raw_lo & 0x80000000u) != 0u) ? (~raw_lo) : raw_lo;\n"
       << "            SmTriSetup ts = sm_tris[tid];\n"
       << "            bool ff = (ts.idx.w & 0x80000000u) != 0u;\n"
       << "            float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n"
       << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n"
       << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n"
       << "                    fx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n"
       << "                    fy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n"
       << "                } else {\n"
       << "                    fx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n"
       << "                    fy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n"
       << "                }\n"
       << "            }\n"
       << "            vec2 s0 = ts.v0.xy, s1 = ts.v1.xy, s2 = ts.v2.xy;\n"
       << "            precise float l0 = sm_edge_eval(s1, s2, fx, fy) * ts.area.x;\n"
       << "            precise float l1 = sm_edge_eval(s2, s0, fx, fy) * ts.area.x;\n"
       << "            precise float l2 = (1.0 - l0) - l1;\n"
       << "            precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n"
       << "            precise float pz = clamp(fma(l2, _dz2, fma(l1, _dz1, ts.v0.z)), 0.0, 1.0);\n"
       << "            bool keep = true;\n"
       << "            if ((sm_fs.extra_cfg2 & 4u) != 0u) {\n"
       << "                ivec2 _drp = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? ivec2(p >> 1u) : ivec2(p);\n"
       << "                uint _drn = min((sm_fs.extra_cfg2 >> 4u) & 15u, 8u);\n"
       << "                bool _dr_excl = (sm_fs.extra_cfg2 & 8u) != 0u;\n"
       << "                bool _dr_hit = false;\n"
       << "                for (uint _di = 0u; _di < _drn; ++_di) {\n"
       << "                    ivec4 _dr = sm_fs.discard_rects[_di];\n"
       << "                    if (_drp.x >= _dr.x && _drp.x < _dr.z && _drp.y >= _dr.y && _drp.y < _dr.w) { _dr_hit = true; break; }\n"
       << "                }\n"
       << "                if (_dr_excl ? _dr_hit : !_dr_hit) keep = false;\n"
       << "            }\n"
       << "            if (keep && (sm_fs.stencil_enable & 3u) == 3u) {\n"
       << "                uint scfg = ff ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n"
       << "                uint sref = ff ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n"
       << "                uint cmask = (scfg >> 16u) & 0xFFu;\n"
       << "                uint wmask = (scfg >> 24u) & 0xFFu;\n"
       << "                uint old_s = sm_stencil_px[pidx] & 0xFFu;\n"
       << "                bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n"
       << "                bool dpass = true;\n"
       << "                if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n"
       << "                    uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n"
       << "                    float rz = sm_depth_px[pidx];\n"
       << "                    if (dop == 0u) dpass = false; else if (dop == 1u) dpass = (pz < rz); else if (dop == 2u) dpass = (pz == rz);\n"
       << "                    else if (dop == 3u) dpass = (pz <= rz); else if (dop == 4u) dpass = (pz > rz); else if (dop == 5u) dpass = (pz != rz);\n"
       << "                    else if (dop == 6u) dpass = (pz >= rz); else dpass = true;\n"
       << "                }\n"
       << "                uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n"
       << "                uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n"
       << "                if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n"
       << "                if (!spass || !dpass) keep = false;\n"
       << "            }\n"
       << "            if (keep) {\n"
       << "                passed = true;\n"
       << "                if (sm_fs.depth_write != 0u) sm_depth_px[pidx] = pz;\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "    if ((sm_fs.extra_cfg & 1024u) != 0u) {\n"
       << "        uint occ_c = subgroupBallotBitCount(subgroupBallot(passed));\n"
       << "        if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n"
       << "    }\n"
       << "        if (sm_is_ws) barrier();\n"
       << "    }\n"
       << "}\n";
    return compile_glsl_to_spv(ss.str(), "nullfs_stn", out_comp_spv, err);
}

bool sm_reflect_xfb_spirv(const std::vector<uint32_t>& spv,
                          std::vector<SmXfbAttr>& out_attrs,
                          uint32_t out_strides[4]) {
    out_attrs.clear();
    for (int i = 0; i < 4; ++i) out_strides[i] = 0u;
    if (spv.size() < 5 || spv[0] != 0x07230203u) return false;

    bool has_xfb_mode = false;
    std::unordered_map<uint32_t, uint32_t> vec_comps;   // type_id -> component count (1..4)
    std::unordered_map<uint32_t, uint32_t> ptr_pointee; // ptr_type_id -> pointee type_id
    std::unordered_map<uint32_t, std::vector<uint32_t>> struct_members;
    std::unordered_map<uint32_t, uint32_t> out_vars;    // var_id -> pointee type_id

    struct Decs {
        int32_t  builtin = -1;
        int32_t  loc = -1;
        uint32_t comp = 0;
        int32_t  xfb_buf = -1;
        uint32_t xfb_stride = 0;
        int32_t  xfb_off = -1;
    };
    std::unordered_map<uint32_t, Decs> var_decs;
    std::unordered_map<uint64_t, Decs> mem_decs; // (struct_tid<<32 | member)

    for (size_t p = 5; p < spv.size(); ) {
        uint32_t w0 = spv[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) break;
        if (op == 16 && wc >= 3 && spv[p + 2] == 11u) { // OpExecutionMode Xfb (SpvExecutionModeXfb = 11)
            has_xfb_mode = true;
        } else if (op == 21 || op == 22) { // OpTypeInt / OpTypeFloat
            vec_comps[spv[p + 1]] = 1u;
        } else if (op == 23 && wc >= 4) { // OpTypeVector
            vec_comps[spv[p + 1]] = spv[p + 3];
        } else if (op == 30 && wc >= 2) { // OpTypeStruct
            std::vector<uint32_t> ms;
            for (uint32_t k = 2; k < wc; ++k) ms.push_back(spv[p + k]);
            struct_members[spv[p + 1]] = std::move(ms);
        } else if (op == 32 && wc >= 4) { // OpTypePointer
            ptr_pointee[spv[p + 1]] = spv[p + 3];
        } else if (op == 59 && wc >= 4 && spv[p + 3] == 3u) { // OpVariable StorageClassOutput
            auto it = ptr_pointee.find(spv[p + 1]);
            if (it != ptr_pointee.end()) out_vars[spv[p + 2]] = it->second;
        } else if (op == 71 && wc >= 4) { // OpDecorate
            uint32_t tid = spv[p + 1], dec = spv[p + 2], val = spv[p + 3];
            auto& d = var_decs[tid];
            if (dec == 11u) d.builtin = (int32_t)val;
            else if (dec == 30u) d.loc = (int32_t)val;
            else if (dec == 31u) d.comp = val;
            else if (dec == 35u) d.xfb_off = (int32_t)val;
            else if (dec == 36u) d.xfb_buf = (int32_t)val;
            else if (dec == 37u) d.xfb_stride = val;
        } else if (op == 72 && wc >= 5) { // OpMemberDecorate
            uint64_t key = ((uint64_t)spv[p + 1] << 32) | spv[p + 2];
            uint32_t dec = spv[p + 3], val = spv[p + 4];
            auto& d = mem_decs[key];
            if (dec == 11u) d.builtin = (int32_t)val;
            else if (dec == 30u) d.loc = (int32_t)val;
            else if (dec == 31u) d.comp = val;
            else if (dec == 35u) d.xfb_off = (int32_t)val;
            else if (dec == 36u) d.xfb_buf = (int32_t)val;
            else if (dec == 37u) d.xfb_stride = val;
        }
        p += wc;
    }
    if (!has_xfb_mode) return false;

    for (const auto& kv : out_vars) {
        uint32_t vid = kv.first, ptid = kv.second;
        const Decs vd = var_decs.count(vid) ? var_decs[vid] : Decs{};
        auto sit = struct_members.find(ptid);
        if (sit != struct_members.end()) {
            for (uint32_t m = 0; m < sit->second.size(); ++m) {
                uint64_t mk = ((uint64_t)ptid << 32) | m;
                const Decs md = mem_decs.count(mk) ? mem_decs[mk] : Decs{};
                int32_t buf = (md.xfb_buf >= 0) ? md.xfb_buf : vd.xfb_buf;
                uint32_t stride = md.xfb_stride ? md.xfb_stride : vd.xfb_stride;
                int32_t off = md.xfb_off;
                if (buf < 0 || buf >= 4 || off < 0) continue;
                uint32_t nc = vec_comps.count(sit->second[m]) ? vec_comps[sit->second[m]] : 4u;
                if (stride > 0) out_strides[buf] = std::max(out_strides[buf], stride);
                else out_strides[buf] = std::max(out_strides[buf], (uint32_t)off + nc * 4u);
                SmXfbAttr a{};
                if (md.builtin == 0) { a.src_vec4 = 0u; a.src_comp = 0u; }
                else if (md.loc >= 0 && md.loc < (int32_t)SM_MAX_VARYINGS) { a.src_vec4 = 1u + (uint32_t)md.loc; a.src_comp = md.comp & 3u; }
                else continue;
                a.dst_buf = (uint32_t)buf; a.n_comps = std::min(nc, 4u); a.dst_off = (uint32_t)off;
                out_attrs.push_back(a);
            }
        } else if (vd.xfb_buf >= 0 && vd.xfb_buf < 4 && vd.xfb_off >= 0) {
            uint32_t nc = vec_comps.count(ptid) ? vec_comps[ptid] : 4u;
            if (vd.xfb_stride > 0) out_strides[vd.xfb_buf] = std::max(out_strides[vd.xfb_buf], vd.xfb_stride);
            else out_strides[vd.xfb_buf] = std::max(out_strides[vd.xfb_buf], (uint32_t)vd.xfb_off + nc * 4u);
            SmXfbAttr a{};
            if (vd.builtin == 0) { a.src_vec4 = 0u; a.src_comp = 0u; }
            else if (vd.loc >= 0 && vd.loc < (int32_t)SM_MAX_VARYINGS) { a.src_vec4 = 1u + (uint32_t)vd.loc; a.src_comp = vd.comp & 3u; }
            else continue;
            a.dst_buf = (uint32_t)vd.xfb_buf; a.n_comps = std::min(nc, 4u); a.dst_off = (uint32_t)vd.xfb_off;
            out_attrs.push_back(a);
        }
    }
    return !out_attrs.empty();
}

bool sm_compile_glsl_stage_to_spv(const std::string& glsl, uint32_t stage_hint, const char* tag,
                                  std::vector<uint32_t>& out_spv, std::string& err) {
    if (stage_hint == 0u) {
        return compile_glsl_to_spv(glsl, tag, out_spv, err);
    }
    shaderc_shader_kind kind = shaderc_compute_shader;
    if (stage_hint == 1u) kind = shaderc_vertex_shader;
    else if (stage_hint == 2u) kind = shaderc_fragment_shader;
    GlobalShaderc& sc = sm_get_shaderc();
    shaderc_compilation_result_t res = shaderc_compile_into_spv(
        sc.compiler, glsl.data(), glsl.size(), kind, tag ? tag : "smrast_rt.glsl", "main", sc.opts);
    if (!res || shaderc_result_get_compilation_status(res) != shaderc_compilation_status_success) {
        if (res) { err = shaderc_result_get_error_message(res); shaderc_result_release(res); }
        else err = "shaderc returned null result";
        return false;
    }
    size_t nbytes = shaderc_result_get_length(res);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(shaderc_result_get_bytes(res));
    out_spv.assign(words, words + nbytes / 4);
    shaderc_result_release(res);
    return !out_spv.empty();
}
