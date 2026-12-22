// SMRast-RT: Pure-Compute Software Ray Tracing for Any Datacenter GPU
// Implements VK_KHR_deferred_host_operations, VK_KHR_acceleration_structure,
// VK_KHR_ray_query, VK_KHR_ray_tracing_pipeline, VK_KHR_ray_tracing_maintenance1,
// VK_KHR_ray_tracing_position_fetch, VK_EXT_opacity_micromap, and
// VK_NV_ray_tracing_invocation_reorder / VK_EXT_ray_tracing_invocation_reorder
// purely on VK_QUEUE_COMPUTE_BIT.
// BVH build pipeline adapted from Mesa MIT (src/vulkan/runtime/bvh/) + Aila-Laine / tinybvh dual-child layout.

#include "smrast_internal.h"
#include "smrast_icd_internal.h"
#include "smrast_rt.h"
#include <spirv_cross_c.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include "smrast/spirv/glsl_rewriter.h"
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "smrast/rt/rt_internal.h"

// ----------------------------------------------------------------------------
// VK_KHR_ray_tracing_pipeline + PositionFetch + OMM + SER (Uber-Compute Lowering!)
// ----------------------------------------------------------------------------
static std::string sm_rt_replace_ident(const std::string& s, const std::string& from, const std::string& to) {
    if (s.find(from) == std::string::npos) return s;
    std::string out;
    out.reserve(s.size() + 64);
    auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
    size_t pos = 0;
    while (pos < s.size()) {
        size_t f = s.find(from, pos);
        if (f == std::string::npos) { out.append(s, pos, std::string::npos); break; }
        bool left_ok  = (f == 0 || !is_id(s[f - 1]));
        bool right_ok = (f + from.size() >= s.size() || !is_id(s[f + from.size()]));
        if (left_ok && right_ok) {
            out.append(s, pos, f - pos);
            out.append(to);
            pos = f + from.size();
        } else {
            out.append(s, pos, f - pos + 1);
            pos = f + 1;
        }
    }
    return out;
}

static bool sm_rt_decompile_stage(const std::vector<uint32_t>& raw_spv, std::string& out_glsl,
                                  std::unordered_map<uint32_t, int>& out_var_to_loc) {
    std::vector<uint32_t> spv = raw_spv;
    // Record SPIR-V Location decorations on payload/callable variables before preprocessing
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 71u && wc >= 4u && spv[i + 2] == 30u) { // OpDecorate %id Location loc
            out_var_to_loc[spv[i + 1]] = (int)spv[i + 3];
        }
        i += wc;
    }
    sm_preprocess_rq_posfetch_spirv(spv);
    sm_preprocess_ser_spirv(spv);

    spvc_context ctx = nullptr;
    spvc_parsed_ir ir = nullptr;
    spvc_compiler comp = nullptr;
    spvc_compiler_options opts = nullptr;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) return false;
    if (spvc_context_parse_spirv(ctx, spv.data(), spv.size(), &ir) != SPVC_SUCCESS) {
        spvc_context_destroy(ctx);
        return false;
    }
    if (spvc_context_create_compiler(ctx, SPVC_BACKEND_GLSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) != SPVC_SUCCESS) {
        spvc_context_destroy(ctx);
        return false;
    }
    spvc_compiler_create_compiler_options(comp, &opts);
    spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_GLSL_VERSION, 460);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_FALSE);
    spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_VULKAN_SEMANTICS, SPVC_TRUE);
    spvc_compiler_install_compiler_options(comp, opts);
    const char* glsl_cstr = nullptr;
    bool ok = (spvc_compiler_compile(comp, &glsl_cstr) == SPVC_SUCCESS && glsl_cstr != nullptr);
    if (ok) out_glsl = glsl_cstr;
    else fprintf(stderr, "[SMRast-RT] SPIRV-Cross RT stage decompile failed: %s\n", spvc_context_get_last_error_string(ctx));
    spvc_context_destroy(ctx);
    return ok;
}

static std::vector<std::string> sm_split_call_args(const std::string& inner) {
    std::vector<std::string> out;
    int d = 0;
    size_t st = 0;
    for (size_t i = 0; i < inner.size(); ++i) {
        char c = inner[i];
        if (c == '(' || c == '[' || c == '{') d++;
        else if (c == ')' || c == ']' || c == '}') d--;
        else if (c == ',' && d == 0) {
            std::string a = inner.substr(st, i - st);
            size_t b = a.find_first_not_of(" \t\r\n");
            size_t e = a.find_last_not_of(" \t\r\n");
            out.push_back((b == std::string::npos) ? "" : a.substr(b, e - b + 1));
            st = i + 1;
        }
    }
    std::string a = inner.substr(st);
    size_t b = a.find_first_not_of(" \t\r\n");
    size_t e = a.find_last_not_of(" \t\r\n");
    if (b != std::string::npos) out.push_back(a.substr(b, e - b + 1));
    return out;
}

// Rewrites `traceRayEXT(tlas, flags, mask, sbtOff, sbtStride, missIdx, orig, tmin, dir, tmax, payLoc)`
// and `_sm_ho_trace_ray__p<id>_<k>(hObj, tlas, flags, mask, sbtOff, sbtStride, missIdx, orig, tmin, dir, tmax)`
// and `_sm_ho_*_<k>(...)` into clean runtime calls!
static bool sm_rt_expr_needs_bda_field(const std::string& expr, const std::unordered_set<std::string>& as_vars) {
    if (expr.find(".bda") != std::string::npos || expr.find("_sm_as_to_u64(") != std::string::npos) return false;
    // Extract leading identifier (stripping leading spaces/parens and trailing array subscript)
    size_t b = 0;
    while (b < expr.size() && (expr[b] == ' ' || expr[b] == '\t' || expr[b] == '(')) ++b;
    size_t e = b;
    while (e < expr.size() && (std::isalnum((unsigned char)expr[e]) || expr[e] == '_')) ++e;
    if (e > b && !as_vars.empty()) {
        return as_vars.count(expr.substr(b, e - b)) != 0;
    }
    return as_vars.empty() ? false : true;
}

static std::string sm_rewrite_rt_calls(const std::string& body, const std::unordered_map<uint32_t, int>& var_to_loc,
                                       const std::unordered_set<std::string>& as_vars) {
    std::string s = body;
    // Helper to wrap `as_arg` with `.bda` at arg index `as_idx`
    auto fix_as_arg = [&](const std::string& tok, size_t as_idx, const std::string& repl_name, int extra_pay_loc = -1) {
        size_t pos = 0;
        while ((pos = s.find(tok, pos)) != std::string::npos) {
            size_t lp = pos + tok.size();
            int d = 1;
            size_t k = lp;
            while (k < s.size() && d > 0) {
                if (s[k] == '(') d++;
                else if (s[k] == ')') d--;
                k++;
            }
            if (d != 0) break;
            auto args = sm_split_call_args(s.substr(lp, k - lp - 1));
            if (as_idx < args.size() && sm_rt_expr_needs_bda_field(args[as_idx], as_vars)) {
                args[as_idx] = "(" + args[as_idx] + ").bda";
            }
            std::string call = repl_name + "(";
            for (size_t i = 0; i < args.size(); ++i) {
                if (i) call += ", ";
                call += args[i];
            }
            if (extra_pay_loc >= 0) {
                if (!args.empty()) call += ", ";
                call += std::to_string(extra_pay_loc);
            }
            call += ")";
            s.replace(pos, k - pos, call);
            pos += call.size();
        }
    };
    fix_as_arg("traceRayEXT(", 0u, "_sm_trace_ray");

    // Rewrite every synthetic `_sm_ho_<op>[_+p<id>]_<idx>(` call!
    // Note: SPIRV-Cross sanitizes double underscores `__` -> `_`, so match `_+p(\d+)`!
    auto ho_matches = smrast::spirv::glsl::find_ho_calls(s);
    std::string out;
    out.reserve(s.size() + 64u);
    auto it = s.cbegin();
    for (const auto& hm : ho_matches) {
        if ((size_t)(it - s.cbegin()) > hm.pos) continue;
        out.append(s.data() + (size_t)(it - s.cbegin()), hm.pos - (size_t)(it - s.cbegin()));
        std::string base = hm.base;
        int pay_loc = -1;
        if (hm.has_pay) {
            auto vit = var_to_loc.find(hm.pay_id);
            pay_loc = (vit != var_to_loc.end()) ? vit->second : 0;
        }
        size_t lp = hm.open_paren_after;
        int d = 1;
        size_t k = lp;
        while (k < s.size() && d > 0) {
            if (s[k] == '(') d++;
            else if (s[k] == ')') d--;
            k++;
        }
        auto args = sm_split_call_args(s.substr(lp, k - lp - 1));
        if (base == "_sm_ho_trace_ray" && args.size() >= 11u) {
            if (sm_rt_expr_needs_bda_field(args[1], as_vars)) args[1] = "(" + args[1] + ").bda";
            out += "_sm_ho_trace_ray(" + args[0] + ", " + args[1] + ", " + args[2] + ", " + args[3] + ", " +
                   args[4] + ", " + args[5] + ", " + args[6] + ", " + args[7] + ", " + args[8] + ", " +
                   args[9] + ", " + args[10] + ", " + std::to_string(std::max(0, pay_loc)) + ")";
        } else if (base == "_sm_ho_record_hit" && args.size() >= 10u) {
            if (sm_rt_expr_needs_bda_field(args[1], as_vars)) args[1] = "(" + args[1] + ").bda";
            out += "_sm_ho_record_hit(" + args[0] + ", " + args[1] + ", " + args[2] + ", " + args[3] + ", " +
                   args[4] + ", " + args[5] + ", " + args[6] + ", " + args[7] + ", " + args[8] + ", " +
                   args[9] + ")";
        } else if (base == "_sm_ho_exec" && args.size() >= 1u) {
            out += "_sm_ho_exec(" + args[0] + ", " + std::to_string(std::max(0, pay_loc)) + ")";
        } else if (base == "_sm_ho_reorder") {
            out += "_sm_ho_reorder(" + (args.empty() ? "" : args[0]) + ")";
        } else if (base == "_sm_ho_reorder_hint") {
            out += "/* reorderThreadNV(hint) */";
        } else {
            out += base + "(";
            for (size_t i = 0; i < args.size(); ++i) { if (i) out += ", "; out += args[i]; }
            out += ")";
        }
        it = s.cbegin() + k;
    }
    out.append(it, s.cend());
    return out;
}

static bool sm_compile_rt_uber_pipeline(SmDevice* dev, const VkRayTracingPipelineCreateInfoKHR& ci, SmPipeline* sp) {
    if (!sm_rt_ensure_pipelines(dev)) return false;
    auto* pl = sp->layout;
    if (!pl) return false;

    // Create compute pipeline layout = [app_dsls..., rt_params_dsl]
    auto dsls = pl->app_dsls;
    sp->rt_set_index = (uint32_t)dsls.size();
    dsls.push_back(dev->rt.rt_params_dsl);
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        (uint32_t)dsls.size(), dsls.data(),
        (uint32_t)pl->push_ranges.size(), pl->push_ranges.data()};
    if (dev->fn.CreatePipelineLayout(dev->real_dev, &plci, nullptr, &sp->rt_comp_layout) != VK_SUCCESS) return false;

    struct StageInfo {
        VkShaderStageFlagBits stage;
        std::string fn_name;
        std::string body;
        std::string sbt_rec_decl;
        std::string sbt_rec_type;
        std::string sbt_rec_inst;
        bool has_sbt_rec = false;
    };
    std::vector<StageInfo> stages(ci.stageCount);
    std::unordered_map<std::string, std::string> shared_descs; // "set:binding:varname" -> decl (deduplicates identical decls while preserving aliased bindless views!)
    std::vector<std::string> shared_desc_order;
    std::unordered_set<std::string> as_var_names;
    auto extract_decl_var_name = [](const std::string& decl) -> std::string {
        // Find trailing identifier before ';' (skipping any '[...]' array brackets)
        size_t semi = decl.rfind(';');
        if (semi == std::string::npos) return "";
        size_t p = semi;
        while (p > 0) {
            while (p > 0 && (decl[p - 1] == ' ' || decl[p - 1] == '\t' || decl[p - 1] == '\r' || decl[p - 1] == '\n')) --p;
            if (p > 0 && decl[p - 1] == ']') {
                int bd = 1; --p;
                while (p > 0 && bd > 0) { --p; if (decl[p] == ']') bd++; else if (decl[p] == '[') bd--; }
                continue;
            }
            break;
        }
        size_t e = p;
        while (p > 0 && (std::isalnum((unsigned char)decl[p - 1]) || decl[p - 1] == '_')) --p;
        return (e > p) ? decl.substr(p, e - p) : "";
    };
    std::unordered_map<std::string, std::string> shared_structs; // struct name -> full def
    std::vector<std::string> shared_struct_order;
    std::unordered_map<int, std::pair<std::string, std::string>> payloads; // loc -> (type, global_name)
    std::unordered_map<int, std::pair<std::string, std::string>> callables;
    std::string hit_attr_type = "vec2";
    std::string push_const_decl;
    std::set<std::string> extra_exts;

    auto add_desc = [&](const std::string& key, const std::string& decl) {
        if (shared_descs.find(key) == shared_descs.end()) {
            shared_descs[key] = decl;
            shared_desc_order.push_back(key);
        }
    };

    for (uint32_t si = 0; si < ci.stageCount; ++si) {
        const auto& st = ci.pStages[si];
        auto* mod = reinterpret_cast<SmShaderModule*>(st.module);
        if (!mod || mod->spirv.empty()) return false;
        std::string raw_glsl;
        std::unordered_map<uint32_t, int> var_to_loc;
        if (!sm_rt_decompile_stage(mod->spirv, raw_glsl, var_to_loc)) return false;

        stages[si].stage = st.stage;
        stages[si].fn_name = "_sm_stage_" + std::to_string(si);

        // Strip synthetic stub definitions produced by our SPIR-V preprocessors
        raw_glsl = sm_strip_dummy_fn_def(raw_glsl, "_sm_rq_pos_fetch(");
        raw_glsl = sm_strip_dummy_fn_def(raw_glsl, "_sm_ho_");

        // Parse top-level declarations (blocks, structs, payload/attr/callable/shaderRecord, uniforms)
        std::istringstream iss(raw_glsl);
        std::ostringstream fn_body;
        std::string line;
        std::unordered_map<std::string, std::string> local_renames;
        bool in_block = false;
        std::string cur_block, cur_block_kind, cur_block_key;
        int blk_depth = 0;

        auto flush_block = [&]() {
            if (cur_block_kind == "struct") {
                if (cur_block_key != "_SmHitObjStub" && shared_structs.find(cur_block_key) == shared_structs.end()) {
                    shared_structs[cur_block_key] = cur_block;
                    shared_struct_order.push_back(cur_block_key);
                }
            } else if (cur_block_kind == "push") {
                if (push_const_decl.empty()) push_const_decl = cur_block;
            } else if (cur_block_kind == "desc") {
                std::string vn = extract_decl_var_name(cur_block);
                add_desc(vn.empty() ? cur_block_key : (cur_block_key + ":" + vn), cur_block);
            } else if (cur_block_kind == "sbt_rec") {
                // Convert `layout(shaderRecordEXT) buffer RecName { ... } [inst];` -> buffer_reference!
                size_t lb = cur_block.find('{');
                size_t rb = cur_block.rfind('}');
                if (lb != std::string::npos && rb != std::string::npos) {
                    std::string fields = cur_block.substr(lb, rb - lb + 1);
                    std::string tail = cur_block.substr(rb + 1);
                    size_t semi = tail.find(';');
                    if (semi != std::string::npos) tail = tail.substr(0, semi);
                    size_t tb = tail.find_first_not_of(" \t\r\n");
                    size_t te = tail.find_last_not_of(" \t\r\n");
                    std::string inst = (tb == std::string::npos) ? "" : tail.substr(tb, te - tb + 1);
                    std::string rtype = "_SmSbtRec_" + std::to_string(si);
                    stages[si].has_sbt_rec = true;
                    stages[si].sbt_rec_type = rtype;
                    stages[si].sbt_rec_inst = inst;
                    stages[si].sbt_rec_decl = "layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer " +
                                              rtype + " " + fields + ";\n";
                    if (!inst.empty()) {
                        local_renames[inst] = rtype + "(_sm_cur_sbt_rec_bda)";
                    } else {
                        // Anonymous shaderRecordEXT block: rewrite each field name -> _SmSbtRec_N(_sm_cur_sbt_rec_bda).field
                        std::istringstream fiss(cur_block.substr(lb + 1, rb - lb - 1));
                        std::string fl;
                        while (std::getline(fiss, fl)) {
                            std::string fnm;
                            if (smrast::spirv::glsl::parse_field_name_before_semi(fl, fnm)) {
                                local_renames[fnm] = "(" + rtype + "(_sm_cur_sbt_rec_bda)." + fnm + ")";
                            }
                        }
                    }
                }
            }
            cur_block.clear(); cur_block_kind.clear(); cur_block_key.clear();
            in_block = false; blk_depth = 0;
        };

        namespace gl = smrast::spirv::glsl;
        while (std::getline(iss, line)) {
            if (in_block) {
                cur_block += line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            if (gl::parse_version_line(line)) continue;
            std::string_view ext_sv;
            if (gl::parse_extension_line(line, ext_sv)) {
                if (ext_sv != "GL_EXT_ray_tracing" && ext_sv != "GL_EXT_ray_query" &&
                    ext_sv != "GL_EXT_ray_flags_primitive_culling" && ext_sv != "GL_EXT_ray_tracing_position_fetch" &&
                    ext_sv != "GL_NV_shader_invocation_reorder" && ext_sv != "GL_EXT_shader_invocation_reorder" &&
                    ext_sv != "GL_EXT_opacity_micromap") {
                    extra_exts.insert(line);
                }
                continue;
            }
            int loc = 0; std::string ty, nm;
            if (gl::parse_rt_loc_var_line(line, "rayPayload", true, loc, ty, nm)) {
                std::string gname = "_sm_pay_" + std::to_string(loc);
                payloads[loc] = {ty, gname};
                local_renames[nm] = gname;
                continue;
            }
            if (gl::parse_rt_loc_var_line(line, "callableData", true, loc, ty, nm)) {
                std::string gname = "_sm_call_" + std::to_string(loc);
                callables[loc] = {ty, gname};
                local_renames[nm] = gname;
                continue;
            }
            if (gl::parse_hit_attr_line(line, ty, nm)) {
                hit_attr_type = ty;
                local_renames[nm] = "_sm_hit_attr";
                continue;
            }
            gl::AsDeclMatch adm;
            if (gl::parse_as_decl_line(line, adm)) {
                uint32_t ds = 0u, db = 0u;
                std::string key = gl::find_layout_set_binding(line, ds, db) ? (std::to_string(ds) + ":" + std::to_string(db)) : ("as_" + adm.name);
                std::string decl = "layout(" + adm.layout + ", scalar) readonly buffer _sm_rt_as_" +
                                   std::to_string(shared_desc_order.size()) + " { uint64_t bda; } " + adm.name + adm.arr + ";\n";
                as_var_names.insert(adm.name);
                add_desc(key + ":" + adm.name, decl);
                continue;
            }
            std::string snm;
            if (gl::parse_struct_decl_line(line, snm)) {
                in_block = true; cur_block_kind = "struct"; cur_block_key = std::move(snm);
                cur_block = line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            if (line.find("shaderRecordEXT") != std::string::npos) {
                in_block = true; cur_block_kind = "sbt_rec"; cur_block_key = "rec";
                cur_block = line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            if (line.find("push_constant") != std::string::npos) {
                in_block = true; cur_block_kind = "push"; cur_block_key = "push";
                cur_block = line + "\n";
                for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                continue;
            }
            uint32_t dset = 0u, dbind = 0u;
            if (gl::find_layout_set_binding(line, dset, dbind)) {
                std::string key = std::to_string(dset) + ":" + std::to_string(dbind);
                // Single-line uniform (image2D/sampler2D) or multi-line buffer/uniform block
                if (line.find(';') != std::string::npos && line.find('{') == std::string::npos) {
                    std::string vn = extract_decl_var_name(line);
                    add_desc(vn.empty() ? key : (key + ":" + vn), line + "\n");
                } else {
                    in_block = true; cur_block_kind = "desc"; cur_block_key = key;
                    cur_block = line + "\n";
                    for (char c : line) { if (c == '{') blk_depth++; else if (c == '}') blk_depth--; }
                    if (blk_depth <= 0 && line.find('}') != std::string::npos && line.find(';') != std::string::npos) flush_block();
                }
                continue;
            }
            fn_body << line << "\n";
        }

        std::string b = fn_body.str();
        // Replace stage-local renames (payload, callable, hitAttribute, shaderRecord)
        for (const auto& kv : local_renames) b = sm_rt_replace_ident(b, kv.first, kv.second);
        b = sm_rt_replace_ident(b, "_SmHitObjStub", "SmHitObject");
        b = sm_rt_replace_ident(b, "rayQueryEXT", "SmRayQuery");
        b = sm_rt_replace_ident(b, "gl_LaunchIDEXT", "_sm_launch_id");
        b = sm_rt_replace_ident(b, "gl_LaunchSizeEXT", "_sm_launch_size");
        b = sm_rt_replace_ident(b, "gl_WorldRayOriginEXT", "_sm_rt_w_orig");
        b = sm_rt_replace_ident(b, "gl_WorldRayDirectionEXT", "_sm_rt_w_dir");
        b = sm_rt_replace_ident(b, "gl_ObjectRayOriginEXT", "_sm_rt_o_orig");
        b = sm_rt_replace_ident(b, "gl_ObjectRayDirectionEXT", "_sm_rt_o_dir");
        b = sm_rt_replace_ident(b, "gl_RayTminEXT", "_sm_rt_tmin");
        b = sm_rt_replace_ident(b, "gl_RayTmaxEXT", "_sm_rt_tmax");
        b = sm_rt_replace_ident(b, "gl_HitTEXT", "_sm_rt_tmax");
        b = sm_rt_replace_ident(b, "gl_IncomingRayFlagsEXT", "_sm_rt_flags");
        b = sm_rt_replace_ident(b, "gl_InstanceCustomIndexEXT", "_sm_rt_inst_custom");
        b = sm_rt_replace_ident(b, "gl_InstanceID", "_sm_rt_inst_id");
        b = sm_rt_replace_ident(b, "gl_GeometryIndexEXT", "_sm_rt_geom_idx");
        b = sm_rt_replace_ident(b, "gl_PrimitiveID", "_sm_rt_prim_idx");
        b = sm_rt_replace_ident(b, "gl_HitKindEXT", "_sm_rt_hit_kind");
        b = sm_rt_replace_ident(b, "gl_ObjectToWorldEXT", "_sm_rt_otw");
        b = sm_rt_replace_ident(b, "gl_WorldToObjectEXT", "_sm_rt_wto");
        b = sm_rt_replace_ident(b, "gl_HitTriangleVertexPositionsEXT", "_sm_rt_hit_pos");
        b = sm_rt_replace_ident(b, "gl_BuiltIn_5335", "_sm_rt_hit_pos");
        b = gl::replace_zero_arg_call(b, "ignoreIntersectionEXT", "{ _sm_ahit_state = 1u; return; }", true);
        b = gl::replace_zero_arg_call(b, "terminateRayEXT", "{ _sm_ahit_state = 2u; return; }", true);
        b = sm_rt_replace_ident(b, "reportIntersectionEXT", "_sm_report_isect");
        b = sm_rt_replace_ident(b, "executeCallableEXT", "_sm_exec_callable");
        b = gl::replace_call_prefix(b, "accelerationStructureEXT", "_sm_as_to_u64");
        b = sm_rt_replace_ident(b, "accelerationStructureEXT", "uint64_t");
        b = sm_rewrite_rt_calls(b, var_to_loc, as_var_names);
        b = gl::replace_void_main(b, stages[si].fn_name);
        stages[si].body = std::move(b);
    }

    // Assemble unified RT compute shader!
    std::ostringstream ss;
    ss << "#version 460\n"
       << "#extension GL_EXT_buffer_reference : require\n"
       << "#extension GL_EXT_buffer_reference2 : require\n"
       << "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n"
       << "#extension GL_EXT_scalar_block_layout : require\n"
       << "#extension GL_KHR_shader_subgroup_basic : require\n";
    for (const auto& ex : extra_exts) ss << ex << "\n";
    ss << "layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;\n\n";
    ss << kSmRayQueryRuntimeGlsl << "\n";

    // Internal dispatch params set
    ss << "layout(std430, set = " << sp->rt_set_index << ", binding = 0) readonly buffer _SmRtParamsBuf {\n"
       << "    uint64_t rgen_addr; uint64_t rgen_size; uint64_t rgen_stride;\n"
       << "    uint64_t miss_addr; uint64_t miss_size; uint64_t miss_stride;\n"
       << "    uint64_t hit_addr;  uint64_t hit_size;  uint64_t hit_stride;\n"
       << "    uint64_t call_addr; uint64_t call_size; uint64_t call_stride;\n"
       << "    uint width; uint height; uint depth; uint pad0;\n"
       << "} _sm_rtp;\n\n";

    if (!push_const_decl.empty()) ss << push_const_decl << "\n";
    for (const auto& k : shared_struct_order) ss << shared_structs[k] << "\n";
    for (const auto& k : shared_desc_order)   ss << shared_descs[k] << "\n";
    for (const auto& st : stages) if (st.has_sbt_rec) ss << st.sbt_rec_decl;
    ss << "\n";

    // RT built-in globals + payload/callable/attribute globals
    ss << "uvec3 _sm_launch_id;\n"
       << "uvec3 _sm_launch_size;\n"
       << "vec3 _sm_rt_w_orig = vec3(0.0), _sm_rt_w_dir = vec3(0.0,0.0,1.0);\n"
       << "vec3 _sm_rt_o_orig = vec3(0.0), _sm_rt_o_dir = vec3(0.0,0.0,1.0);\n"
       << "float _sm_rt_tmin = 0.0, _sm_rt_tmax = 1e30;\n"
       << "uint _sm_rt_flags = 0u, _sm_rt_hit_kind = 0xFEu;\n"
       << "int _sm_rt_inst_custom = 0, _sm_rt_inst_id = 0, _sm_rt_geom_idx = 0, _sm_rt_prim_idx = 0;\n"
       << "mat4x3 _sm_rt_otw = mat4x3(1.0), _sm_rt_wto = mat4x3(1.0);\n"
       << "vec3 _sm_rt_hit_pos[3] = vec3[3](vec3(0.0), vec3(0.0), vec3(0.0));\n"
       << "uint64_t _sm_cur_sbt_rec_bda = 0ul;\n"
       << "uint _sm_ahit_state = 0u;\n"
       << "bool _sm_isect_hit = false;\n"
       << "float _sm_isect_t = 0.0;\n"
       << "uint _sm_isect_kind = 0u;\n"
       << hit_attr_type << " _sm_hit_attr;\n";
    for (const auto& kv : payloads)  ss << kv.second.first << " " << kv.second.second << ";\n";
    for (const auto& kv : callables) ss << kv.second.first << " " << kv.second.second << ";\n";

    // HitObject SER struct
    ss << "struct SmHitObject {\n"
       << "    uint state; // 0=empty, 1=hit, 2=miss\n"
       << "    uint sbt_idx; uint hit_kind; uint flags;\n"
       << "    int inst_custom; int inst_id; int geom_idx; int prim_idx;\n"
       << "    float t_min; float t_max;\n"
       << "    vec3 w_orig; vec3 w_dir; vec3 o_orig; vec3 o_dir;\n"
       << "    mat4x3 otw; mat4x3 wto;\n"
       << "    vec3 hit_pos[3];\n"
       << "    vec2 bary;\n"
       << "    uint64_t sbt_rec_bda;\n"
       << "    uint miss_idx;\n"
       << "};\n";

    // Forward declarations for stage entrypoints & dispatchers
    ss << "bool _sm_report_isect(float tHit, uint hitKind);\n"
       << "void _sm_exec_callable(uint idx, int loc);\n"
       << "void _sm_trace_ray(uint64_t tlas_bda, uint rayFlags, uint cullMask, uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax, int payLoc);\n"
       << "void _sm_ho_trace_ray(inout SmHitObject ho, uint64_t tlas_bda, uint rayFlags, uint cullMask, uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax, int payLoc);\n"
       << "void _sm_ho_record_empty(inout SmHitObject ho) { ho.state = 0u; ho.sbt_idx = 0u; ho.sbt_rec_bda = 0ul; }\n"
       << "void _sm_ho_record_miss(inout SmHitObject ho, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax) {\n"
       << "    ho.state = 2u; ho.miss_idx = missIdx; ho.sbt_idx = missIdx; ho.w_orig = orig; ho.t_min = tMin; ho.w_dir = dir; ho.t_max = tMax;\n"
       << "    ho.sbt_rec_bda = (_sm_rtp.miss_addr != 0ul) ? (_sm_rtp.miss_addr + uint64_t(missIdx) * _sm_rtp.miss_stride + 32ul) : 0ul;\n"
       << "}\n"
       << "void _sm_ho_reorder(SmHitObject ho) { /* subgroup execution ready */ }\n"
       << "bool _sm_ho_is_empty(SmHitObject ho) { return ho.state == 0u; }\n"
       << "bool _sm_ho_is_hit(SmHitObject ho)   { return ho.state == 1u; }\n"
       << "bool _sm_ho_is_miss(SmHitObject ho)  { return ho.state == 2u; }\n"
       << "float _sm_ho_get_t_min(SmHitObject ho) { return ho.t_min; }\n"
       << "float _sm_ho_get_t_max(SmHitObject ho) { return ho.t_max; }\n"
       << "vec3 _sm_ho_get_w_orig(SmHitObject ho) { return ho.w_orig; }\n"
       << "vec3 _sm_ho_get_w_dir(SmHitObject ho)  { return ho.w_dir; }\n"
       << "vec3 _sm_ho_get_o_orig(SmHitObject ho) { return ho.o_orig; }\n"
       << "vec3 _sm_ho_get_o_dir(SmHitObject ho)  { return ho.o_dir; }\n"
       << "mat4x3 _sm_ho_get_otw(SmHitObject ho)  { return ho.otw; }\n"
       << "mat4x3 _sm_ho_get_wto(SmHitObject ho)  { return ho.wto; }\n"
       << "int _sm_ho_get_inst_custom_idx(SmHitObject ho) { return ho.inst_custom; }\n"
       << "int _sm_ho_get_inst_id(SmHitObject ho)  { return ho.inst_id; }\n"
       << "int _sm_ho_get_geom_idx(SmHitObject ho) { return ho.geom_idx; }\n"
       << "int _sm_ho_get_prim_idx(SmHitObject ho) { return ho.prim_idx; }\n"
       << "uint _sm_ho_get_hit_kind(SmHitObject ho){ return ho.hit_kind; }\n"
       << "uint _sm_ho_get_sbt_idx(SmHitObject ho) { return ho.sbt_idx; }\n"
       << "uvec2 _sm_ho_get_sbt_rec(SmHitObject ho){ return unpackUint2x32(ho.sbt_rec_bda); }\n"
       << "void _sm_ho_exec(SmHitObject ho, int payLoc);\n\n";

    // Emit stage functions: non-RGEN stages first (so _sm_dispatch_* can call them cleanly without recursion),
    // wait: if RCHIT calls traceRayEXT, forward-declare _sm_trace_ray above and emit all stage bodies first?
    // GLSL forbids static recursion; RayGen -> TraceRay -> Hit/Miss is a clean DAG (depth 1) when Hit/Miss don't recurse!
    // Emit Hit/Miss/Callable stages first, then _sm_dispatch_*, then _sm_trace_ray & _sm_ho_*, then RayGen stages!
    for (uint32_t si = 0; si < ci.stageCount; ++si) {
        if (stages[si].stage != VK_SHADER_STAGE_RAYGEN_BIT_KHR) ss << stages[si].body << "\n";
    }

    // Group dispatch tables (handle_id = group_index + 1)
    ss << "void _sm_dispatch_miss(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.generalShader < ci.stageCount &&
            stages[grp.generalShader].stage == VK_SHADER_STAGE_MISS_BIT_KHR) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.generalShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "void _sm_dispatch_chit(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.closestHitShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.closestHitShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "bool _sm_has_ahit(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.anyHitShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) return true;\n";
        }
    }
    ss << "    return false;\n}\n";
    ss << "void _sm_dispatch_ahit(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.anyHitShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.anyHitShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "void _sm_dispatch_isect(uint gid) {\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR && grp.intersectionShader < ci.stageCount) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.intersectionShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";
    ss << "void _sm_exec_callable(uint idx, int loc) {\n"
       << "    if (_sm_rtp.call_addr == 0ul) return;\n"
       << "    uint64_t rec = _sm_rtp.call_addr + uint64_t(idx) * _sm_rtp.call_stride;\n"
       << "    uint gid = _SmRtU32RoRef(rec).d[0];\n"
       << "    uint64_t prev_rec = _sm_cur_sbt_rec_bda;\n"
       << "    _sm_cur_sbt_rec_bda = rec + 32ul;\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.generalShader < ci.stageCount &&
            stages[grp.generalShader].stage == VK_SHADER_STAGE_CALLABLE_BIT_KHR) {
            ss << "    if (gid == " << (g + 1u) << "u) { " << stages[grp.generalShader].fn_name << "(); _sm_cur_sbt_rec_bda = prev_rec; return; }\n";
        }
    }
    ss << "    _sm_cur_sbt_rec_bda = prev_rec;\n}\n";
    ss << "bool _sm_report_isect(float tHit, uint hitKind) {\n"
       << "    if (tHit >= _sm_rt_tmin && tHit < _sm_rt_tmax) { _sm_isect_hit = true; _sm_isect_t = tHit; _sm_isect_kind = hitKind; return true; }\n"
       << "    return false;\n}\n\n";

    // Core traversal helper shared by _sm_trace_ray and _sm_ho_trace_ray!
    ss << "void _sm_run_trace(inout SmHitObject ho, uint64_t tlas_bda, uint rayFlags, uint cullMask,\n"
       << "                   uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax) {\n"
       << "    SmRayQuery rq;\n"
       << "    rayQueryInitializeEXT(rq, tlas_bda, rayFlags, cullMask, orig, tMin, dir, tMax);\n"
       << "    uint64_t saved_rec = _sm_cur_sbt_rec_bda;\n"
       << "    while (rayQueryProceedEXT(rq)) {\n"
       << "        uint ctype = rayQueryGetIntersectionTypeEXT(rq, false);\n"
       << "        uint hidx = sbtOff + uint(rayQueryGetIntersectionGeometryIndexEXT(rq, false)) * sbtStride\n"
       << "                  + rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, false);\n"
       << "        uint64_t hrec = (_sm_rtp.hit_addr != 0ul) ? (_sm_rtp.hit_addr + uint64_t(hidx) * _sm_rtp.hit_stride) : 0ul;\n"
       << "        uint hgid = (hrec != 0ul) ? _SmRtU32RoRef(hrec).d[0] : 0u;\n"
       << "        _sm_rt_w_orig = orig; _sm_rt_w_dir = dir; _sm_rt_tmin = tMin; _sm_rt_flags = rayFlags;\n"
       << "        _sm_rt_o_orig = rayQueryGetIntersectionObjectRayOriginEXT(rq, false);\n"
       << "        _sm_rt_o_dir  = rayQueryGetIntersectionObjectRayDirectionEXT(rq, false);\n"
       << "        _sm_rt_otw    = rayQueryGetIntersectionObjectToWorldEXT(rq, false);\n"
       << "        _sm_rt_wto    = rayQueryGetIntersectionWorldToObjectEXT(rq, false);\n"
       << "        _sm_rt_inst_custom = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);\n"
       << "        _sm_rt_inst_id     = rayQueryGetIntersectionInstanceIdEXT(rq, false);\n"
       << "        _sm_rt_geom_idx    = rayQueryGetIntersectionGeometryIndexEXT(rq, false);\n"
       << "        _sm_rt_prim_idx    = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);\n"
       << "        _sm_cur_sbt_rec_bda = (hrec != 0ul) ? (hrec + 32ul) : 0ul;\n"
       << "        if (ctype == gl_RayQueryCandidateIntersectionTriangleEXT) {\n"
       << "            _sm_rt_tmax = rayQueryGetIntersectionTEXT(rq, false);\n"
       << "            _sm_rt_hit_kind = rayQueryGetIntersectionFrontFaceEXT(rq, false) ? 0xFEu : 0xFFu;\n"
       << "            _sm_rt_hit_pos = _sm_rq_pos_fetch_impl(rq, false);\n";
    if (hit_attr_type == "vec2") ss << "            _sm_hit_attr = rayQueryGetIntersectionBarycentricsEXT(rq, false);\n";
    ss << "            _sm_ahit_state = 0u;\n"
       << "            if (_sm_has_ahit(hgid)) _sm_dispatch_ahit(hgid);\n"
       << "            if (_sm_ahit_state != 1u) rayQueryConfirmIntersectionEXT(rq);\n"
       << "            if (_sm_ahit_state == 2u) rayQueryTerminateEXT(rq);\n"
       << "        } else {\n"
       << "            _sm_rt_tmax = rq.t_max; _sm_isect_hit = false;\n"
       << "            _sm_dispatch_isect(hgid);\n"
       << "            if (_sm_isect_hit) {\n"
       << "                _sm_rt_tmax = _sm_isect_t; _sm_rt_hit_kind = _sm_isect_kind; _sm_ahit_state = 0u;\n"
       << "                if (_sm_has_ahit(hgid)) _sm_dispatch_ahit(hgid);\n"
       << "                if (_sm_ahit_state != 1u) rayQueryGenerateIntersectionEXT(rq, _sm_isect_t);\n"
       << "                if (_sm_ahit_state == 2u) rayQueryTerminateEXT(rq);\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "    _sm_cur_sbt_rec_bda = saved_rec;\n"
       << "    ho.w_orig = orig; ho.w_dir = dir; ho.t_min = tMin; ho.flags = rayFlags; ho.miss_idx = missIdx;\n"
       << "    uint comm = rayQueryGetIntersectionTypeEXT(rq, true);\n"
       << "    if (comm != gl_RayQueryCommittedIntersectionNoneEXT) {\n"
       << "        ho.state = 1u;\n"
       << "        ho.t_max = rayQueryGetIntersectionTEXT(rq, true);\n"
       << "        ho.bary  = rayQueryGetIntersectionBarycentricsEXT(rq, true);\n"
       << "        ho.hit_kind = (comm == gl_RayQueryCommittedIntersectionTriangleEXT) ? (rayQueryGetIntersectionFrontFaceEXT(rq, true) ? 0xFEu : 0xFFu) : _sm_isect_kind;\n"
       << "        ho.inst_custom = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);\n"
       << "        ho.inst_id     = rayQueryGetIntersectionInstanceIdEXT(rq, true);\n"
       << "        ho.geom_idx    = rayQueryGetIntersectionGeometryIndexEXT(rq, true);\n"
       << "        ho.prim_idx    = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);\n"
       << "        ho.o_orig      = rayQueryGetIntersectionObjectRayOriginEXT(rq, true);\n"
       << "        ho.o_dir       = rayQueryGetIntersectionObjectRayDirectionEXT(rq, true);\n"
       << "        ho.otw         = rayQueryGetIntersectionObjectToWorldEXT(rq, true);\n"
       << "        ho.wto         = rayQueryGetIntersectionWorldToObjectEXT(rq, true);\n"
       << "        ho.hit_pos     = _sm_rq_pos_fetch_impl(rq, true);\n"
       << "        ho.sbt_idx     = sbtOff + uint(ho.geom_idx) * sbtStride + rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);\n"
       << "        ho.sbt_rec_bda = (_sm_rtp.hit_addr != 0ul) ? (_sm_rtp.hit_addr + uint64_t(ho.sbt_idx) * _sm_rtp.hit_stride + 32ul) : 0ul;\n"
       << "    } else {\n"
       << "        ho.state = 2u; ho.t_max = tMax; ho.sbt_idx = missIdx;\n"
       << "        ho.sbt_rec_bda = (_sm_rtp.miss_addr != 0ul) ? (_sm_rtp.miss_addr + uint64_t(missIdx) * _sm_rtp.miss_stride + 32ul) : 0ul;\n"
       << "    }\n"
       << "}\n\n"
       << "void _sm_ho_trace_ray(inout SmHitObject ho, uint64_t tlas_bda, uint rayFlags, uint cullMask,\n"
       << "                      uint sbtOff, uint sbtStride, uint missIdx, vec3 orig, float tMin, vec3 dir, float tMax, int payLoc) {\n"
       << "    _sm_run_trace(ho, tlas_bda, rayFlags, cullMask, sbtOff, sbtStride, missIdx, orig, tMin, dir, tMax);\n"
       << "}\n"
       << "void _sm_ho_exec(SmHitObject ho, int payLoc) {\n"
       << "    if (ho.state == 0u) return;\n"
       << "    uint64_t saved_rec = _sm_cur_sbt_rec_bda;\n"
       << "    _sm_rt_w_orig = ho.w_orig; _sm_rt_w_dir = ho.w_dir; _sm_rt_tmin = ho.t_min; _sm_rt_tmax = ho.t_max; _sm_rt_flags = ho.flags;\n"
       << "    if (ho.state == 1u) {\n"
       << "        if ((ho.flags & gl_RayFlagsSkipClosestHitShaderEXT) == 0u && _sm_rtp.hit_addr != 0ul) {\n"
       << "            uint64_t hrec = _sm_rtp.hit_addr + uint64_t(ho.sbt_idx) * _sm_rtp.hit_stride;\n"
       << "            uint hgid = _SmRtU32RoRef(hrec).d[0];\n"
       << "            _sm_cur_sbt_rec_bda = hrec + 32ul;\n"
       << "            _sm_rt_o_orig = ho.o_orig; _sm_rt_o_dir = ho.o_dir;\n"
       << "            _sm_rt_otw = ho.otw; _sm_rt_wto = ho.wto;\n"
       << "            _sm_rt_inst_custom = ho.inst_custom; _sm_rt_inst_id = ho.inst_id;\n"
       << "            _sm_rt_geom_idx = ho.geom_idx; _sm_rt_prim_idx = ho.prim_idx;\n"
       << "            _sm_rt_hit_kind = ho.hit_kind; _sm_rt_hit_pos = ho.hit_pos;\n";
    if (hit_attr_type == "vec2") ss << "            _sm_hit_attr = ho.bary;\n";
    ss << "            _sm_dispatch_chit(hgid);\n"
       << "        }\n"
       << "    } else if (ho.state == 2u && _sm_rtp.miss_addr != 0ul) {\n"
       << "        uint64_t mrec = _sm_rtp.miss_addr + uint64_t(ho.miss_idx) * _sm_rtp.miss_stride;\n"
       << "        uint mgid = _SmRtU32RoRef(mrec).d[0];\n"
       << "        _sm_cur_sbt_rec_bda = mrec + 32ul;\n"
       << "        _sm_dispatch_miss(mgid);\n"
       << "    }\n"
       << "    _sm_cur_sbt_rec_bda = saved_rec;\n"
       << "}\n"
       << "void _sm_trace_ray(uint64_t tlas_bda, uint rayFlags, uint cullMask, uint sbtOff, uint sbtStride, uint missIdx,\n"
       << "                   vec3 orig, float tMin, vec3 dir, float tMax, int payLoc) {\n"
       << "    SmHitObject ho;\n"
       << "    _sm_run_trace(ho, tlas_bda, rayFlags, cullMask, sbtOff, sbtStride, missIdx, orig, tMin, dir, tMax);\n"
       << "    _sm_ho_exec(ho, payLoc);\n"
       << "}\n\n";

    // Emit RayGen stages last (so they can call _sm_trace_ray and _sm_ho_* cleanly!)
    for (uint32_t si = 0; si < ci.stageCount; ++si) {
        if (stages[si].stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) ss << stages[si].body << "\n";
    }

    // Compute main()
    ss << "void main() {\n"
       << "    _sm_launch_id   = gl_GlobalInvocationID;\n"
       << "    _sm_launch_size = uvec3(_sm_rtp.width, _sm_rtp.height, _sm_rtp.depth);\n"
       << "    if (_sm_launch_id.x >= _sm_launch_size.x || _sm_launch_id.y >= _sm_launch_size.y || _sm_launch_id.z >= _sm_launch_size.z) return;\n"
       << "    if (_sm_rtp.rgen_addr == 0ul) return;\n"
       << "    uint rgid = _SmRtU32RoRef(_sm_rtp.rgen_addr).d[0];\n"
       << "    _sm_cur_sbt_rec_bda = _sm_rtp.rgen_addr + 32ul;\n";
    for (uint32_t g = 0; g < ci.groupCount; ++g) {
        const auto& grp = ci.pGroups[g];
        if (grp.type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR && grp.generalShader < ci.stageCount &&
            stages[grp.generalShader].stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
            ss << "    if (rgid == " << (g + 1u) << "u) { " << stages[grp.generalShader].fn_name << "(); return; }\n";
        }
    }
    ss << "}\n";

    std::vector<uint32_t> comp_spv;
    std::string err;
    if (!sm_compile_glsl_stage_to_spv(ss.str(), 5u /* compute */, "rt_pipe", comp_spv, err)) {
        fprintf(stderr, "[SMRast-RT] Failed to compile uber RT compute pipeline: %s\n", err.c_str());
        if (sm_config().rt_dbg) {
            FILE* df = fopen("/tmp/smrast_fail_rt_pipe.comp", "wb");
            if (df) { auto txt = ss.str(); fwrite(txt.data(), 1, txt.size(), df); fclose(df); }
        }
        return false;
    }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, comp_spv.size() * 4, comp_spv.data()};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &mod) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr},
        sp->rt_comp_layout, VK_NULL_HANDLE, -1};
    VkResult r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, &sp->real_compute_pipe);
    dev->fn.DestroyShaderModule(dev->real_dev, mod, nullptr);
    return r == VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRayTracingPipelinesKHR(
        VkDevice d, VkDeferredOperationKHR, VkPipelineCache,
        uint32_t createInfoCount, const VkRayTracingPipelineCreateInfoKHR* pCreateInfos,
        const VkAllocationCallbacks*, VkPipeline* pPipelines) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!pCreateInfos || !pPipelines) return VK_ERROR_INITIALIZATION_FAILED;
    static const bool kRtDbgPipe = (sm_config().rt_dbg);
    for (uint32_t i = 0; i < createInfoCount; ++i) {
        auto* sp = new SmPipeline();
        sp->is_compute = true;
        sp->is_rt_pipe = true;
        sp->layout = reinterpret_cast<SmPipelineLayout*>(pCreateInfos[i].layout);
        if (sp->layout) sp->layout->ref_cnt.fetch_add(1, std::memory_order_relaxed);
        sp->rt_group_count = pCreateInfos[i].groupCount;
        if (kRtDbgPipe) {
            fprintf(stderr, "[SMRast-RT] CreateRayTracingPipelinesKHR[%u]: stages=%u groups=%u maxRec=%u\n",
                    i, pCreateInfos[i].stageCount, pCreateInfos[i].groupCount, pCreateInfos[i].maxPipelineRayRecursionDepth);
        }
        if (!sm_compile_rt_uber_pipeline(dev, pCreateInfos[i], sp)) {
            fprintf(stderr, "[SMRast-RT] ERROR: RT pipeline #%u compile failed (fail-closed)\n", i);
            if (sp->layout) {
                if (sp->layout->ref_cnt.fetch_sub(1, std::memory_order_acq_rel) == 1) delete sp->layout;
            }
            delete sp;
            pPipelines[i] = VK_NULL_HANDLE;
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        pPipelines[i] = reinterpret_cast<VkPipeline>(sp);
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_GetRayTracingShaderGroupHandlesKHR(
        VkDevice, VkPipeline, uint32_t firstGroup, uint32_t groupCount,
        size_t dataSize, void* pData) {
    if (!pData || dataSize < (size_t)groupCount * 32u) return VK_ERROR_OUT_OF_HOST_MEMORY;
    memset(pData, 0, dataSize);
    auto* dst = reinterpret_cast<uint8_t*>(pData);
    for (uint32_t i = 0; i < groupCount; ++i) {
        uint32_t handle_id = firstGroup + i + 1u;
        memcpy(dst + (size_t)i * 32u, &handle_id, sizeof(uint32_t));
    }
    return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL sm_GetRayTracingShaderGroupStackSizeKHR(
        VkDevice, VkPipeline, uint32_t, VkShaderGroupShaderKHR) {
    return 1024u;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer, uint32_t) {}

static void sm_rt_bind_rt_sets_and_push(SmCommandBuffer* scb, SmPipeline* pipe, uint32_t slot) {
    auto* dev = scb->dev;
    VkPipelineLayout pl = pipe->rt_comp_layout;
    for (uint32_t s = 0; s < pipe->rt_set_index && s < 16u; ++s) {
        if (scb->rt_set_mask & (1u << s)) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                s, 1, &scb->rt_sets[s], scb->rt_dyn_counts[s],
                scb->rt_dyn_counts[s] ? scb->rt_dyn_offs[s] : nullptr);
        }
    }
    uint32_t psz = scb->rt_push_size ? scb->rt_push_size : scb->push_size;
    const uint8_t* pdata = scb->rt_push_size ? scb->rt_push_data : scb->push_data;
    if (psz > 0 && pipe->layout && !pipe->layout->push_ranges.empty()) {
        for (const auto& pr : pipe->layout->push_ranges) {
            if (pr.offset < psz) {
                uint32_t sz = std::min(pr.size, psz - pr.offset);
                if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, pdata + pr.offset);
            }
        }
    }
    uint32_t dyn_off = slot * (uint32_t)sizeof(SmRtDispatchParams);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                                  pipe->rt_set_index, 1, &dev->rt.rt_params_ds, 1, &dyn_off);
}

static uint32_t sm_rt_alloc_dispatch_slot(SmDevice* dev) {
    {
        std::lock_guard<std::mutex> lk(dev->rt.rt_mtx);
        if (dev->rt.rt_dispatch_ring.capacity == 0u) {
            dev->rt.rt_dispatch_ring.init("rt_dispatch", SmRtEngine::MAX_RT_DISPATCH_SLOTS, sm_config().ring_strict);
        }
    }
    return sm_ring_alloc_one(dev, dev->rt.rt_dispatch_ring);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysKHR(
        VkCommandBuffer cb,
        const VkStridedDeviceAddressRegionKHR* pRgen,
        const VkStridedDeviceAddressRegionKHR* pMiss,
        const VkStridedDeviceAddressRegionKHR* pHit,
        const VkStridedDeviceAddressRegionKHR* pCall,
        uint32_t width, uint32_t height, uint32_t depth) {
    static std::atomic<uint64_t> s_tr_calls{0};
    static const bool kRtDbgTr = (sm_config().rt_dbg);
    uint64_t tid = s_tr_calls.fetch_add(1, std::memory_order_relaxed);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    SmXrayGpuScope _xg_tr(scb, 3, "TraceRays(%ux%ux%u id=%llu)", width, height, depth, (unsigned long long)tid);
    if (kRtDbgTr && (tid < 10 || (tid % 200) == 0)) {
        fprintf(stderr, "[SMRast-RT] CmdTraceRaysKHR #%llu (%ux%ux%u, pipe=%p)\n",
                (unsigned long long)tid, width, height, depth,
                (void*)(scb && scb->cur_rt_pipe ? scb->cur_rt_pipe->real_compute_pipe : VK_NULL_HANDLE));
    }
    if (!scb || !scb->cur_rt_pipe || !scb->cur_rt_pipe->real_compute_pipe) {
        static std::atomic<uint64_t> s_skip_warn{0};
        if (s_skip_warn.fetch_add(1, std::memory_order_relaxed) < 8) {
            fprintf(stderr, "[SMRast-RT] ERROR: CmdTraceRaysKHR skipped due to invalid/uncompiled RT pipeline\n");
        }
        return;
    }
    if (width == 0u || height == 0u || depth == 0u) return;
    auto* dev = scb->dev;
    uint32_t slot = sm_rt_alloc_dispatch_slot(dev);
    SmRtDispatchParams p{};
    if (pRgen) { p.rgen_addr = pRgen->deviceAddress; p.rgen_size = pRgen->size; p.rgen_stride = pRgen->stride; }
    if (pMiss) { p.miss_addr = pMiss->deviceAddress; p.miss_size = pMiss->size; p.miss_stride = pMiss->stride; }
    if (pHit)  { p.hit_addr  = pHit->deviceAddress;  p.hit_size  = pHit->size;  p.hit_stride  = pHit->stride;  }
    if (pCall) { p.call_addr = pCall->deviceAddress; p.call_size = pCall->size; p.call_stride = pCall->stride; }
    p.width = width; p.height = height; p.depth = depth;
    dev->fn.CmdUpdateBuffer(scb->real_cb, dev->rt.rt_params_buf, (VkDeviceSize)slot * sizeof(SmRtDispatchParams), sizeof(SmRtDispatchParams), &p);
    sm_rt_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_rt_pipe->real_compute_pipe);
    sm_rt_bind_rt_sets_and_push(scb, scb->cur_rt_pipe, slot);
    dev->fn.CmdDispatch(scb->real_cb, (width + 7u) / 8u, (height + 7u) / 8u, depth);
    scb->comp_state_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysIndirectKHR(
        VkCommandBuffer cb,
        const VkStridedDeviceAddressRegionKHR* pRgen,
        const VkStridedDeviceAddressRegionKHR* pMiss,
        const VkStridedDeviceAddressRegionKHR* pHit,
        const VkStridedDeviceAddressRegionKHR* pCall,
        VkDeviceAddress indirectDeviceAddress) {
    static std::atomic<uint64_t> s_tri_calls{0};
    static const bool kRtDbgTri = (sm_config().rt_dbg);
    uint64_t tid = s_tri_calls.fetch_add(1, std::memory_order_relaxed);
    if (kRtDbgTri && (tid < 10 || (tid % 200) == 0)) {
        fprintf(stderr, "[SMRast-RT] CmdTraceRaysIndirectKHR #%llu\n", (unsigned long long)tid);
    }
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !scb->cur_rt_pipe || !scb->cur_rt_pipe->real_compute_pipe || indirectDeviceAddress == 0ull) return;
    auto* dev = scb->dev;
    if (!sm_rt_ensure_pipelines(dev) || !dev->rt.ind_pipe) return;
    uint32_t slot = sm_rt_alloc_dispatch_slot(dev);
    SmRtDispatchParams p{};
    if (pRgen) { p.rgen_addr = pRgen->deviceAddress; p.rgen_size = pRgen->size; p.rgen_stride = pRgen->stride; }
    if (pMiss) { p.miss_addr = pMiss->deviceAddress; p.miss_size = pMiss->size; p.miss_stride = pMiss->stride; }
    if (pHit)  { p.hit_addr  = pHit->deviceAddress;  p.hit_size  = pHit->size;  p.hit_stride  = pHit->stride;  }
    if (pCall) { p.call_addr = pCall->deviceAddress; p.call_size = pCall->size; p.call_stride = pCall->stride; }
    dev->fn.CmdUpdateBuffer(scb->real_cb, dev->rt.rt_params_buf, (VkDeviceSize)slot * sizeof(SmRtDispatchParams), sizeof(SmRtDispatchParams), &p);
    sm_rt_barrier(scb);
    struct { uint64_t src_ind_bda, dst_disp_bda, dst_params_bda; uint32_t mode, pad0; } ipc = {
        indirectDeviceAddress,
        dev->rt.rt_ind_disp_bda + (uint64_t)slot * 16ull,
        dev->rt.rt_params_bda + (uint64_t)slot * sizeof(SmRtDispatchParams),
        0u, 0u
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.ind_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1u, 1u, 1u);
    sm_rt_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_rt_pipe->real_compute_pipe);
    sm_rt_bind_rt_sets_and_push(scb, scb->cur_rt_pipe, slot);
    dev->fn.CmdDispatchIndirect(scb->real_cb, dev->rt.rt_ind_disp_buf, (VkDeviceSize)slot * 16ull);
    scb->comp_state_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL sm_CmdTraceRaysIndirect2KHR(VkCommandBuffer cb, VkDeviceAddress indirectDeviceAddress) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (!scb || !scb->cur_rt_pipe || !scb->cur_rt_pipe->real_compute_pipe || indirectDeviceAddress == 0ull) return;
    auto* dev = scb->dev;
    if (!sm_rt_ensure_pipelines(dev) || !dev->rt.ind_pipe) return;
    uint32_t slot = sm_rt_alloc_dispatch_slot(dev);
    struct { uint64_t src_ind_bda, dst_disp_bda, dst_params_bda; uint32_t mode, pad0; } ipc = {
        indirectDeviceAddress,
        dev->rt.rt_ind_disp_bda + (uint64_t)slot * 16ull,
        dev->rt.rt_params_bda + (uint64_t)slot * sizeof(SmRtDispatchParams),
        1u, 0u
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rt.ind_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rt.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1u, 1u, 1u);
    sm_rt_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_rt_pipe->real_compute_pipe);
    sm_rt_bind_rt_sets_and_push(scb, scb->cur_rt_pipe, slot);
    dev->fn.CmdDispatchIndirect(scb->real_cb, dev->rt.rt_ind_disp_buf, (VkDeviceSize)slot * 16ull);
    scb->comp_state_dirty = true;
}
