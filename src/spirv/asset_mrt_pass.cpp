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

bool sm_spirv_is_fragment_module(const std::vector<uint32_t>& spv) noexcept {
    if (!sm_spirv_validate_stream(spv)) return false;
    constexpr uint32_t kExecModelFragment = 4u;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 1] == kExecModelFragment) return true;
        if (op == sm_spv::OpFunction) break;
        p += wc;
    }
    return false;
}

bool sm_spirv_patch_fs_append_draw_id_mrt(std::vector<uint32_t>& spv, uint32_t out_draw_loc) {
    if (!sm_spirv_validate_stream(spv)) return false;
    constexpr uint32_t kExecModelFragment = 4u;
    constexpr uint32_t kOpReturn          = 253u;
    uint32_t main_func_id = 0u, ep_count = 0u;
    uint32_t ty_f32 = 0u, ty_v4f32 = 0u, ty_ptr_out_v4f32 = 0u;
    std::unordered_set<uint32_t> f32_types;
    std::unordered_map<uint32_t, uint32_t> var_sc, loc_dec;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpEntryPoint && wc >= 4u) {
            ep_count++;
            if (spv[p + 1] == kExecModelFragment && main_func_id == 0u) main_func_id = spv[p + 2];
        } else if (op == sm_spv::OpTypeFloat && wc >= 3u && spv[p + 2] == 32u) {
            f32_types.insert(spv[p + 1]);
            if (!ty_f32) ty_f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypeVector && wc >= 4u && spv[p + 3] == 4u) {
            if (f32_types.count(spv[p + 2]) && !ty_v4f32) ty_v4f32 = spv[p + 1];
        } else if (op == sm_spv::OpTypePointer && wc >= 4u) {
            if (spv[p + 2] == sm_spv::StorageClassOutput && ty_v4f32 && spv[p + 3] == ty_v4f32 && !ty_ptr_out_v4f32) {
                ty_ptr_out_v4f32 = spv[p + 1];
            }
        } else if (op == sm_spv::OpVariable && wc >= 4u) {
            var_sc[spv[p + 2]] = spv[p + 3];
        } else if (op == sm_spv::OpDecorate && wc >= 4u && spv[p + 2] == sm_spv::DecorationLocation) {
            loc_dec[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpFunction) {
            break;
        }
        p += wc;
    }
    if (main_func_id == 0u || ep_count != 1u) return false;
    for (const auto& kv : var_sc) {
        if (kv.second == sm_spv::StorageClassOutput) {
            auto lit = loc_dec.find(kv.first);
            if (lit != loc_dec.end() && lit->second == out_draw_loc) return false;
        }
    }
    uint32_t next_id = spv[3];
    const bool need_f32 = (ty_f32 == 0u); if (need_f32) ty_f32 = next_id++;
    const bool need_v4f32 = (ty_v4f32 == 0u); if (need_v4f32) ty_v4f32 = next_id++;
    const bool need_ptr_out_f = (ty_ptr_out_v4f32 == 0u); if (need_ptr_out_f) ty_ptr_out_v4f32 = next_id++;
    const uint32_t var_draw_out_id = next_id++;
    const uint32_t c_one_f32 = next_id++;
    const uint32_t c_ones_v4f32 = next_id++;
    auto push_op = [](std::vector<uint32_t>& dst, uint32_t op, std::initializer_list<uint32_t> args) {
        dst.push_back(sm_spv::make_op(1u + (uint32_t)args.size(), op));
        for (uint32_t a : args) dst.push_back(a);
    };
    auto is_type_const_or_var = [](uint32_t op) {
        return (op >= 19u && op <= 39u) || (op >= 41u && op <= 52u) || op == sm_spv::OpVariable || op == sm_spv::OpFunction;
    };
    std::vector<uint32_t> out;
    out.reserve(spv.size() + 48u);
    out.insert(out.end(), spv.begin(), spv.begin() + 5u);
    bool decs_flushed = false, decls_flushed = false, in_main = false;
    auto flush_decs = [&]() {
        if (decs_flushed) return;
        decs_flushed = true;
        push_op(out, sm_spv::OpDecorate, {var_draw_out_id, sm_spv::DecorationLocation, out_draw_loc});
    };
    auto flush_decls = [&]() {
        if (decls_flushed) return;
        decls_flushed = true;
        if (need_f32)       push_op(out, sm_spv::OpTypeFloat, {ty_f32, 32u});
        if (need_v4f32)     push_op(out, sm_spv::OpTypeVector, {ty_v4f32, ty_f32, 4u});
        if (need_ptr_out_f) push_op(out, sm_spv::OpTypePointer, {ty_ptr_out_v4f32, sm_spv::StorageClassOutput, ty_v4f32});
        push_op(out, sm_spv::OpConstant, {ty_f32, c_one_f32, 0x3f800000u});
        push_op(out, sm_spv::OpConstantComposite, {ty_v4f32, c_ones_v4f32, c_one_f32, c_one_f32, c_one_f32, c_one_f32});
        push_op(out, sm_spv::OpVariable, {ty_ptr_out_v4f32, var_draw_out_id, sm_spv::StorageClassOutput});
    };
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (!decs_flushed && is_type_const_or_var(op)) flush_decs();
        if (!decls_flushed && op == sm_spv::OpFunction) flush_decls();
        if (op == sm_spv::OpEntryPoint && wc >= 4u && spv[p + 2] == main_func_id) {
            std::vector<uint32_t> ep(spv.begin() + p, spv.begin() + p + wc);
            ep.push_back(var_draw_out_id);
            ep[0] = sm_spv::make_op((uint32_t)ep.size(), sm_spv::OpEntryPoint);
            out.insert(out.end(), ep.begin(), ep.end());
            p += wc; continue;
        }
        if (op == sm_spv::OpFunction && wc >= 3u) in_main = (spv[p + 2] == main_func_id);
        else if (op == sm_spv::OpFunctionEnd) in_main = false;
        else if (in_main && op == kOpReturn) {
            push_op(out, sm_spv::OpStore, {var_draw_out_id, c_ones_v4f32});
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

