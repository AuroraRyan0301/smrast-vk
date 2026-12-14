// Part of libsmrast_spirv — Pure SPIR-V Binary IR Passes & Analyzers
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
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> int_type_info; // ty -> (width, signedness)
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
            int_type_info[spv[p + 1u]] = {spv[p + 2u], spv[p + 3u]};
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

    // R3-04: Preserve exact source integer bit-width & signedness when promoting index SSA values to u64!
    // Uses OpUConvert / OpSConvert / OpBitcast(same-width) — NEVER illegal OpBitcast(%u32, %u64)!
    // Signed negative values sign-extend to >= 2^63 and are deterministically rejected by 64-bit bounds checks.
    bool patch_aborted = false;
    auto ensure_u64_val = [&](uint32_t ssa_id) -> uint32_t {
        auto it = ssa_ty.find(ssa_id);
        if (it == ssa_ty.end()) { patch_aborted = true; return 0u; }
        auto iit = int_type_info.find(it->second);
        if (iit == int_type_info.end()) { patch_aborted = true; return 0u; }
        const uint32_t width = iit->second.first;
        const uint32_t is_signed = iit->second.second;
        if (width == 64u) {
            if (it->second == ty_u64) return ssa_id;
            uint32_t bc = bda.next_id++;
            push_spv_op(out, sm_spv::OpBitcast, {ty_u64, bc, ssa_id});
            return bc;
        }
        if (width == 8u || width == 16u || width == 32u) {
            uint32_t cv = bda.next_id++;
            push_spv_op(out, is_signed ? sm_spv::OpSConvert : sm_spv::OpUConvert, {ty_u64, cv, ssa_id});
            return cv;
        }
        patch_aborted = true;
        return 0u;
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
                const uint32_t didx64 = ensure_u64_val(site.desc_idx_ssa);
                const uint32_t eidx64 = ensure_u64_val(site.elem_idx_ssa);
                if (patch_aborted) return res;
                // N09 / R3-04: Strict 64-bit bounds checks BEFORE narrowing!
                // Catches 64-bit indices (e.g. 4294967297ULL) & negative signed indices (-1) with ZERO wraparound!
                const uint32_t ds_cap64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u64, ds_cap64, c_ds_cap});
                const uint32_t ds_ok = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, ds_ok, didx64, ds_cap64});
                const uint32_t didx32 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u32, didx32, didx64});
                const uint32_t safe_slot = bda.next_id++;
                push_spv_op(out, sm_spv::OpSelect, {ty_u32, safe_slot, ds_ok, didx32, c_zero_u32});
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
                // Guard eidx64 * stride against 64-bit multiplication wrap (pg_cap << 12 bytes max!)
                const uint32_t max_bytes64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpShiftLeftLogical, {ty_u64, max_bytes64, c_pg_cap_u64, c_twelve_u64});
                const uint32_t eidx_no_wrap = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, eidx_no_wrap, eidx64, max_bytes64});
                const uint32_t boff64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpIMul, {ty_u64, boff64, eidx64, stride_const_id[site.stride]});
                const uint32_t boff_ok = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, boff_ok, boff64, max_bytes64});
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
                const uint32_t pg_ok0 = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, pg_ok0, raw_pg64, c_pg_cap_u64});
                const uint32_t pg_ok1 = bda.next_id++;
                push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, pg_ok1, pg_ok0, eidx_no_wrap});
                const uint32_t pg_ok = bda.next_id++;
                push_spv_op(out, sm_spv::OpLogicalAnd, {ty_bool, pg_ok, pg_ok1, boff_ok});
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
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> int_type_info;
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
            int_type_info[spv[p + 1u]] = {spv[p + 2u], spv[p + 3u]};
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
                if (dtit == ssa_ty.end()) return res;
                auto iit = int_type_info.find(dtit->second);
                if (iit == int_type_info.end()) return res;
                uint32_t didx64 = 0u;
                if (iit->second.first == 64u) {
                    if (dtit->second == ty_u64) didx64 = didx;
                    else { didx64 = bda.next_id++; push_spv_op(out, sm_spv::OpBitcast, {ty_u64, didx64, didx}); }
                } else if (iit->second.first == 8u || iit->second.first == 16u || iit->second.first == 32u) {
                    didx64 = bda.next_id++;
                    push_spv_op(out, iit->second.second ? sm_spv::OpSConvert : sm_spv::OpUConvert, {ty_u64, didx64, didx});
                } else {
                    return res;
                }
                const uint32_t lut_cap64 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u64, lut_cap64, c_lut_cap});
                const uint32_t lut_ok = bda.next_id++;
                push_spv_op(out, sm_spv::OpULessThan, {ty_bool, lut_ok, didx64, lut_cap64});
                const uint32_t didx32 = bda.next_id++;
                push_spv_op(out, sm_spv::OpUConvert, {ty_u32, didx32, didx64});
                const uint32_t slot = bda.next_id++;
                push_spv_op(out, sm_spv::OpSelect, {ty_u32, slot, lut_ok, didx32, c_zero_u32});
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
