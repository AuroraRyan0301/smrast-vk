// Part of libsmrast_spirv (parser_analysis: IO location, FS normal MRT, NaN fold, passthrough GS)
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


bool sm_outline_3d_image_query_levels(std::vector<uint32_t>& spv) {
    if (!sm_spirv_validate_stream(spv)) return false;
    const uint32_t bound = spv[3];
    if (bound == 0u || bound > 4000000u) return false;

    constexpr uint32_t kOpUndef             = 1u;
    constexpr uint32_t kOpTypeImage         = 25u;
    constexpr uint32_t kOpTypeFunction      = 33u;
    constexpr uint32_t kOpFunction          = 54u;
    constexpr uint32_t kOpFunctionParameter = 55u;
    constexpr uint32_t kOpFunctionEnd       = 56u;
    constexpr uint32_t kOpFunctionCall      = 57u;
    constexpr uint32_t kOpLoad              = 61u;
    constexpr uint32_t kOpDecorate          = 71u;
    constexpr uint32_t kOpMemberDecorate    = 72u;
    constexpr uint32_t kOpDecorationGroup   = 73u;
    constexpr uint32_t kOpGroupDecorate     = 74u;
    constexpr uint32_t kOpGroupMemberDec    = 75u;
    constexpr uint32_t kOpCopyObject        = 83u;
    constexpr uint32_t kOpImage             = 100u;
    constexpr uint32_t kOpImageQueryLevels  = 106u;
    constexpr uint32_t kOpSelect            = 169u;
    constexpr uint32_t kOpPhi               = 245u;
    constexpr uint32_t kOpLoopMerge         = 246u;
    constexpr uint32_t kOpLabel             = 248u;
    constexpr uint32_t kOpReturnValue       = 254u;
    constexpr uint32_t kOpDecorateId        = 332u;
    constexpr uint32_t kOpDecorateString    = 5632u;
    constexpr uint32_t kOpMemberDecString   = 5633u;
    constexpr uint32_t kDim3D               = 2u;
    constexpr uint32_t kDecNonUniform       = 5300u;
    constexpr uint32_t kFnCtrlDontInline    = 2u;

    std::vector<uint8_t> is_3d_img_type(bound, 0u);
    std::vector<uint8_t> is_nonuniform(bound, 0u);
    std::vector<uint32_t> id_3d_img_type(bound, 0u);
    std::unordered_map<uint64_t, uint32_t> existing_fn_types;

    bool has_any_loop = false;
    size_t last_annot_end = 0u;
    size_t first_type_off = 0u;
    size_t first_fn_off = 0u;

    struct Candidate {
        size_t off;
        uint32_t res_type;
        uint32_t res_id;
        uint32_t img_id;
        uint32_t img_type;
        uint8_t  nonuniform;
    };
    std::vector<Candidate> cands;

    bool in_fn = false;
    bool fn_dont_inline = false;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16;
        const uint32_t op = spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) return false;
        const uint32_t* w = spv.data() + p;

        if (!in_fn) {
            if (op == kOpDecorate || op == kOpMemberDecorate || op == kOpDecorationGroup ||
                op == kOpGroupDecorate || op == kOpGroupMemberDec || op == kOpDecorateId ||
                op == kOpDecorateString || op == kOpMemberDecString) {
                last_annot_end = p + wc;
                if (op == kOpDecorate && wc >= 3u && w[1] < bound && w[2] == kDecNonUniform) {
                    is_nonuniform[w[1]] = 1u;
                }
            } else if (op == kOpFunction) {
                if (first_fn_off == 0u) first_fn_off = p;
                in_fn = true;
                fn_dont_inline = (wc >= 4u) && ((w[3] & kFnCtrlDontInline) != 0u);
            } else {
                // First instruction in types/constants/globals section
                if (first_type_off == 0u &&
                    ((op >= 19u && op <= 52u) || op == 59u || op == kOpUndef)) {
                    first_type_off = p;
                }
                if (op == kOpTypeImage && wc >= 9u && w[1] < bound) {
                    if (w[3] == kDim3D) is_3d_img_type[w[1]] = 1u;
                } else if (op == kOpTypeFunction && wc == 4u && w[1] < bound) {
                    const uint64_t ftk = ((uint64_t)w[2] << 32) | (uint64_t)w[3];
                    existing_fn_types.emplace(ftk, w[1]);
                }
            }
        } else {
            if (op == kOpFunctionEnd) {
                in_fn = false;
                fn_dont_inline = false;
            } else if (op == kOpLoopMerge) {
                has_any_loop = true;
            } else if ((op == kOpLoad || op == kOpCopyObject || op == kOpPhi ||
                        op == kOpFunctionParameter || op == kOpSelect || op == kOpImage ||
                        op == kOpUndef) &&
                       wc >= 3u && w[1] < bound && w[2] < bound && is_3d_img_type[w[1]]) {
                id_3d_img_type[w[2]] = w[1];
            } else if (!fn_dont_inline && op == kOpImageQueryLevels && wc == 4u &&
                       w[1] < bound && w[2] < bound && w[3] < bound && id_3d_img_type[w[3]] != 0u) {
                cands.push_back({p, w[1], w[2], w[3], id_3d_img_type[w[3]], is_nonuniform[w[3]]});
            }
        }
        p += wc;
    }

    if (!has_any_loop || cands.empty() || first_fn_off == 0u) return false;

    const size_t annot_ins = (last_annot_end != 0u) ? last_annot_end
                           : ((first_type_off != 0u) ? first_type_off : first_fn_off);

    struct HelperKey {
        uint32_t res_type;
        uint32_t img_type;
        uint8_t  nonuniform;
        bool operator==(const HelperKey& o) const {
            return res_type == o.res_type && img_type == o.img_type && nonuniform == o.nonuniform;
        }
    };
    struct HelperKeyHash {
        size_t operator()(const HelperKey& k) const {
            uint64_t h = ((uint64_t)k.res_type << 32) ^ (uint64_t)k.img_type ^ ((uint64_t)k.nonuniform << 63);
            h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
            return (size_t)h;
        }
    };
    struct HelperInfo {
        uint32_t fn_type_id = 0u;
        uint32_t fn_id      = 0u;
        uint32_t param_id   = 0u;
        uint32_t lbl_id     = 0u;
        uint32_t ret_id     = 0u;
        uint32_t res_type   = 0u;
        uint32_t img_type   = 0u;
        uint8_t  nonuniform = 0u;
    };

    uint32_t next_id = bound;
    std::unordered_map<HelperKey, uint32_t, HelperKeyHash> helper_map;
    std::vector<HelperInfo> helpers;
    std::vector<uint32_t> new_annots;
    std::vector<uint32_t> new_types;
    std::vector<uint32_t> cand_fn_ids(cands.size(), 0u);

    for (size_t i = 0; i < cands.size(); ++i) {
        const auto& c = cands[i];
        HelperKey hk{c.res_type, c.img_type, c.nonuniform};
        auto it = helper_map.find(hk);
        if (it != helper_map.end()) {
            cand_fn_ids[i] = helpers[it->second].fn_id;
            continue;
        }
        HelperInfo hi{};
        hi.res_type   = c.res_type;
        hi.img_type   = c.img_type;
        hi.nonuniform = c.nonuniform;
        const uint64_t ftk = ((uint64_t)c.res_type << 32) | (uint64_t)c.img_type;
        auto ft_it = existing_fn_types.find(ftk);
        if (ft_it != existing_fn_types.end()) {
            hi.fn_type_id = ft_it->second;
        } else {
            hi.fn_type_id = next_id++;
            existing_fn_types.emplace(ftk, hi.fn_type_id);
            new_types.push_back((4u << 16) | kOpTypeFunction);
            new_types.push_back(hi.fn_type_id);
            new_types.push_back(c.res_type);
            new_types.push_back(c.img_type);
        }
        hi.fn_id    = next_id++;
        hi.param_id = next_id++;
        hi.lbl_id   = next_id++;
        hi.ret_id   = next_id++;
        if (c.nonuniform) {
            new_annots.push_back((3u << 16) | kOpDecorate);
            new_annots.push_back(hi.param_id);
            new_annots.push_back(kDecNonUniform);
        }
        helper_map.emplace(hk, (uint32_t)helpers.size());
        helpers.push_back(hi);
        cand_fn_ids[i] = hi.fn_id;
    }

    std::vector<uint32_t> out;
    out.reserve(spv.size() + new_annots.size() + new_types.size() + helpers.size() * 18u + cands.size());
    size_t cand_idx = 0u;
    for (size_t p = 0u; p < spv.size(); ) {
        if (p == annot_ins && !new_annots.empty()) {
            out.insert(out.end(), new_annots.begin(), new_annots.end());
        }
        if (p == first_fn_off && !new_types.empty()) {
            out.insert(out.end(), new_types.begin(), new_types.end());
        }
        if (p < 5u) {
            out.push_back(spv[p++]);
            continue;
        }
        const uint32_t wc = spv[p] >> 16;
        if (cand_idx < cands.size() && p == cands[cand_idx].off) {
            const auto& c = cands[cand_idx];
            out.push_back((5u << 16) | kOpFunctionCall);
            out.push_back(c.res_type);
            out.push_back(c.res_id);
            out.push_back(cand_fn_ids[cand_idx]);
            out.push_back(c.img_id);
            cand_idx++;
            p += wc;
        } else {
            out.insert(out.end(), spv.begin() + p, spv.begin() + p + wc);
            p += wc;
        }
    }
    for (const auto& hi : helpers) {
        out.push_back((5u << 16) | kOpFunction);
        out.push_back(hi.res_type);
        out.push_back(hi.fn_id);
        out.push_back(kFnCtrlDontInline);
        out.push_back(hi.fn_type_id);
        out.push_back((3u << 16) | kOpFunctionParameter);
        out.push_back(hi.img_type);
        out.push_back(hi.param_id);
        out.push_back((2u << 16) | kOpLabel);
        out.push_back(hi.lbl_id);
        out.push_back((4u << 16) | kOpImageQueryLevels);
        out.push_back(hi.res_type);
        out.push_back(hi.ret_id);
        out.push_back(hi.param_id);
        out.push_back((2u << 16) | kOpReturnValue);
        out.push_back(hi.ret_id);
        out.push_back((1u << 16) | kOpFunctionEnd);
    }
    out[3] = next_id;
    if (!sm_spirv_validate_stream(out)) return false;
    spv.swap(out);
    return true;
}
