// spirv_lower.cpp — SmRast-VK v0.3: Automated SPIR-V VS/FS -> H20 Compute Shader Lowerer
// Features:
//   - In-process thread-local libshaderc compilation (zero fork/exec, lock-free parallel PSO builds!)
//   - In-memory + disk SPIR-V cache
//   - Full 8 Vertex Buffers + all float/half/int/uint/unorm/snorm/packed vertex formats (including unaligned byte offsets)
//   - Integer/Uint flat varyings (provoking vertex bit-cast) + Array stage I/O + location/component qualifiers
//   - Full 4x MRT + 11 HDR/Float/Unorm RT formats + RGBA8 hardware packUnorm4x8 fast-path
//   - Independent per-RT blending + Quad-Subgroup 1-cycle dFdx/dFdy/fwidth + H20 Hardware TMU textureGrad()
//   - DXVK/vkd3d-proton shader qualifiers, separate texture+sampler call-site rewriter, Specialization Constants

#include "smrast_spirv_lower_internal.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include "smrast/spirv/glsl_rewriter.h"
#include "smrast_spirv_defs.h"
#include "smrast/common/cache_key.h"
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



static std::mutex g_spv_cache_mtx;
static std::unordered_map<std::string, std::vector<uint32_t>> g_spv_mem_cache;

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

const std::string& sm_get_compiler_abi_tag() {
    static const std::string kTag = []() {
        unsigned int spv_ver = 0u, spv_rev = 0u;
        shaderc_get_spv_version(&spv_ver, &spv_rev);
        std::string flags = "vk1.3_spv1.6_perf";
        flags += "_msaa4";
        return smrast::common::make_compiler_abi_tag(
            SMRAST_COMPILER_ABI_SRC_SHA, spv_ver, spv_rev, flags);
    }();
    return kTag;
}


// Pure SPIR-V binary IR passes (sm_sink_op_sampled_image, sm_strip_explicit_lod_bias,
// sm_promote_ubo_array_to_ssbo, sm_sanitize_divergent_workgroup_barrier_ir,
// sm_lower_msaa_image_to_1x, sm_lower_wave_a4_spirv) live in src/smrast_spirv_ir.cpp.
// SPIRV-Cross 1.3.239 (Ubuntu 24.04) predates SPV_EXT_shader_image_int64 GLSL emission and lowers
// `OpTypeImage %ulong/%long ... Sampled=2 R64ui/R64i` to unqualified `uniform image<Dim>` without
// `GL_EXT_shader_image_int64`. Restore the exact 64-bit image type, format qualifier, and extension
// directly from SPIR-V bytecode (matched by exact variable name + set/binding).
static void sm_fixup_int64_storage_images_glsl(const std::vector<uint32_t>& spv,
                                               spvc_compiler comp,
                                               std::string& glsl) {
    if (spv.size() < 5u || glsl.empty()) return;
    struct Img64 { bool is_signed = false; uint32_t fmt = 0u; };
    std::unordered_map<uint32_t, bool> i64_types;
    std::unordered_map<uint32_t, Img64> img64_types;
    std::unordered_map<uint32_t, Img64> var_img64;
    std::unordered_map<uint32_t, uint32_t> set_dec, bind_dec;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) break;
        if (op == sm_spv::OpTypeInt && wc >= 4u && spv[p + 2] == 64u) {
            i64_types[spv[p + 1]] = (spv[p + 3] != 0u);
        } else if (op == sm_spv::OpTypeImage && wc >= 9u && spv[p + 7] == 2u) {
            auto it = i64_types.find(spv[p + 2]);
            if (it != i64_types.end()) img64_types[spv[p + 1]] = Img64{it->second, spv[p + 8]};
        } else if ((op == sm_spv::OpTypeArray || op == sm_spv::OpTypeRuntimeArray) && wc >= 3u) {
            auto it = img64_types.find(spv[p + 2]);
            if (it != img64_types.end()) img64_types[spv[p + 1]] = it->second;
        } else if (op == sm_spv::OpTypePointer && wc >= 4u && spv[p + 2] == 0u /* UniformConstant */) {
            auto it = img64_types.find(spv[p + 3]);
            if (it != img64_types.end()) img64_types[spv[p + 1]] = it->second;
        } else if (op == sm_spv::OpVariable && wc >= 4u && spv[p + 3] == 0u /* UniformConstant */) {
            auto it = img64_types.find(spv[p + 1]);
            if (it != img64_types.end()) var_img64[spv[p + 2]] = it->second;
        } else if (op == sm_spv::OpDecorate && wc >= 4u) {
            if (spv[p + 2] == 34u /* DescriptorSet */) set_dec[spv[p + 1]] = spv[p + 3];
            else if (spv[p + 2] == 33u /* Binding */) bind_dec[spv[p + 1]] = spv[p + 3];
        } else if (op == sm_spv::OpFunction) {
            break;
        }
        p += wc;
    }
    if (var_img64.empty()) return;

    struct Target { std::string name; uint32_t set; uint32_t binding; bool is_signed; uint32_t fmt; };
    std::vector<Target> targets;
    targets.reserve(var_img64.size());
    for (const auto& kv : var_img64) {
        auto sit = set_dec.find(kv.first), bit = bind_dec.find(kv.first);
        if (sit == set_dec.end() || bit == bind_dec.end()) continue;
        const char* cn = comp ? spvc_compiler_get_name(comp, kv.first) : nullptr;
        std::string nm = (cn && cn[0]) ? std::string(cn) : ("_" + std::to_string(kv.first));
        targets.push_back(Target{std::move(nm), sit->second, bit->second, kv.second.is_signed, kv.second.fmt});
    }
    if (targets.empty()) return;

    namespace gl = smrast::spirv::glsl;
    auto is_qual = [](std::string_view w) noexcept {
        return w == "uniform" || w == "readonly" || w == "writeonly" || w == "coherent" ||
               w == "volatile" || w == "restrict" || w == "highp" || w == "mediump" || w == "lowp";
    };
    bool any_fixed = false;
    std::istringstream iss(glsl);
    std::ostringstream oss;
    std::string line;
    bool in_globals = true;
    while (std::getline(iss, line)) {
        if (in_globals && line.find("void ") == 0u && line.find('(') != std::string::npos) {
            in_globals = false;
        }
        if (in_globals && line.find("layout(") != std::string::npos && line.find("uniform") != std::string::npos &&
            line.find(';') != std::string::npos) {
            uint32_t ls = 0u, lb = 0u;
            if (gl::find_layout_set_binding(line, ls, lb)) {
                size_t lp = line.find("layout(");
                size_t rp = gl::find_matching(line, lp + 6u, '(', ')');
                if (rp != std::string::npos) {
                    size_t pos = rp + 1u;
                    std::string_view tok;
                    bool saw_uniform = false;
                    while (gl::read_ident(line, pos, tok) && is_qual(tok)) {
                        if (tok == "uniform") saw_uniform = true;
                    }
                    if (saw_uniform && !tok.empty()) {
                        const size_t ty_off = static_cast<size_t>(tok.data() - line.data());
                        const size_t ty_len = tok.size();
                        const std::string ty_s(tok);
                        std::string_view vnm;
                        if (gl::read_ident(line, pos, vnm)) {
                            size_t after = gl::skip_ws(line, pos);
                            const bool ok_end = (after < line.size() && (line[after] == ';' || line[after] == '['));
                            if (ok_end) {
                                for (const auto& t : targets) {
                                    if (t.set == ls && t.binding == lb && vnm == t.name) {
                                        // 1. Upgrade image type token (replace later offset first so rp stays valid)
                                        if (ty_s.rfind("u64image", 0) != 0 && ty_s.rfind("i64image", 0) != 0) {
                                            std::string suffix;
                                            if (ty_s.rfind("image", 0) == 0) suffix = ty_s;
                                            else if (ty_s.rfind("uimage", 0) == 0 || ty_s.rfind("iimage", 0) == 0) suffix = ty_s.substr(1u);
                                            if (!suffix.empty()) {
                                                const std::string new_ty = (t.is_signed ? "i64" : "u64") + suffix;
                                                line.replace(ty_off, ty_len, new_ty);
                                                any_fixed = true;
                                            }
                                        }
                                        // 2. Restore r64ui (40) / r64i (41) format qualifier inside layout(...)
                                        const char* fq = (t.fmt == 40u) ? "r64ui" : (t.fmt == 41u ? "r64i" : nullptr);
                                        if (fq) {
                                            std::string_view inner(line.data() + lp + 7u, rp - (lp + 7u));
                                            if (!gl::layout_has_ident(inner, fq)) {
                                                line.insert(rp, std::string(", ") + fq);
                                                any_fixed = true;
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        oss << line << '\n';
    }
    if (!any_fixed) return;
    glsl = oss.str();
    size_t vpos = glsl.find("#version ");
    size_t ins = (vpos != std::string::npos) ? glsl.find('\n', vpos) : std::string::npos;
    ins = (ins != std::string::npos) ? (ins + 1u) : 0u;
    std::string exts;
    if (glsl.find("GL_ARB_gpu_shader_int64") == std::string::npos)
        exts += "#extension GL_ARB_gpu_shader_int64 : require\n";
    if (glsl.find("GL_EXT_shader_image_int64") == std::string::npos)
        exts += "#extension GL_EXT_shader_image_int64 : require\n";
    if (!exts.empty()) glsl.insert(ins, exts);
}


// Work around libspirv-cross 1.3.239 promoting non-Block OpTypeStruct pointees of
// OpTypePointer PhysicalStorageBuffer (e.g. structs inside a buffer_reference array)
// into `layout(buffer_reference, std430) buffer _N` instead of plain `struct _N`.
// Pure string scanning (zero std::regex); no-op unless such a struct exists.
static void sm_fixup_spvc_bda_nonblock_structs(const std::vector<uint32_t>& spv,
                                               spvc_compiler comp,
                                               std::string& glsl) {
    if (glsl.find("layout(buffer_reference") == std::string::npos || !sm_spirv_validate_stream(spv))
        return;
    std::unordered_set<uint32_t> block_ids, struct_ids;
    std::vector<uint32_t> nonblock_ids;
    std::unordered_set<uint32_t> seen_nb;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u;
        const uint32_t op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpDecorate && wc >= 3u &&
            (spv[p + 2u] == sm_spv::DecorationBlock || spv[p + 2u] == sm_spv::DecorationBufferBlock)) {
            block_ids.insert(spv[p + 1u]);
        } else if (op == sm_spv::OpTypeStruct && wc >= 2u) {
            struct_ids.insert(spv[p + 1u]);
        }
        p += wc;
    }
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u;
        const uint32_t op = spv[p] & 0xFFFFu;
        if (op == sm_spv::OpTypePointer && wc == 4u &&
            spv[p + 2u] == sm_spv::StorageClassPhysicalStorageBuffer) {
            const uint32_t pt = spv[p + 3u];
            if (struct_ids.count(pt) && !block_ids.count(pt) && seen_nb.insert(pt).second) {
                nonblock_ids.push_back(pt);
            }
        }
        p += wc;
    }
    if (nonblock_ids.empty()) return;

    auto is_ident = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
    };
    auto contains_word = [&](const std::string& hay, const std::string& w) {
        size_t pos = 0;
        while ((pos = hay.find(w, pos)) != std::string::npos) {
            bool lb = (pos == 0 || !is_ident(hay[pos - 1]));
            bool rb = (pos + w.size() >= hay.size() || !is_ident(hay[pos + w.size()]));
            if (lb && rb) return true;
            pos += w.size();
        }
        return false;
    };

    std::unordered_set<std::string> block_names;
    for (uint32_t bid : block_ids) {
        block_names.insert("_" + std::to_string(bid));
        if (comp) {
            const char* cn = spvc_compiler_get_name(comp, bid);
            if (cn && cn[0]) block_names.insert(cn);
        }
    }

    std::vector<std::string> cand_names;
    std::unordered_set<std::string> seen_nm;
    for (uint32_t tid : nonblock_ids) {
        std::string fallback = "_" + std::to_string(tid);
        if (!block_names.count(fallback) && seen_nm.insert(fallback).second) cand_names.push_back(fallback);
        if (comp) {
            const char* cn = spvc_compiler_get_name(comp, tid);
            if (cn && cn[0] && !block_names.count(cn) && seen_nm.insert(cn).second) cand_names.push_back(cn);
        }
    }

    struct Hoisted { std::string name; std::string code; };
    std::vector<Hoisted> hoisted;

    auto strip_qual_buffer = [](const std::string& rest, const std::string& nm) -> bool {
        size_t i = 0;
        while (i < rest.size()) {
            while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t')) ++i;
            size_t j = i;
            while (j < rest.size() && rest[j] != ' ' && rest[j] != '\t' && rest[j] != '\r') ++j;
            std::string tok = rest.substr(i, j - i);
            i = j;
            if (tok == "readonly" || tok == "writeonly" || tok == "coherent" || tok == "volatile" || tok == "restrict")
                continue;
            if (tok == "buffer") {
                while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t')) ++i;
                size_t k = i;
                while (k < rest.size() && rest[k] != ' ' && rest[k] != '\t' && rest[k] != '\r') ++k;
                return rest.substr(i, k - i) == nm;
            }
            return false;
        }
        return false;
    };

    for (const auto& nm : cand_names) {
        const std::string fwd = "layout(buffer_reference) buffer " + nm + ";\n";
        size_t fp = 0;
        while ((fp = glsl.find(fwd, fp)) != std::string::npos) glsl.erase(fp, fwd.size());
        size_t pos = 0;
        while ((pos = glsl.find("layout(buffer_reference", pos)) != std::string::npos) {
            if (pos > 0 && glsl[pos - 1] != '\n') { pos += 23; continue; }
            size_t nl = glsl.find('\n', pos);
            if (nl == std::string::npos) break;
            std::string line = glsl.substr(pos, nl - pos);
            size_t rp = line.find(')');
            if (rp == std::string::npos || !strip_qual_buffer(line.substr(rp + 1), nm)) {
                pos = nl + 1;
                continue;
            }
            size_t ob = glsl.find('{', nl + 1);
            if (ob == std::string::npos) { pos = nl + 1; continue; }
            bool only_ws = true;
            for (size_t t = nl + 1; t < ob; ++t) {
                if (glsl[t] != ' ' && glsl[t] != '\t' && glsl[t] != '\r' && glsl[t] != '\n') { only_ws = false; break; }
            }
            if (!only_ws) { pos = nl + 1; continue; }
            int depth = 0;
            size_t cb = ob;
            for (; cb < glsl.size(); ++cb) {
                if (glsl[cb] == '{') ++depth;
                else if (glsl[cb] == '}' && --depth == 0) break;
            }
            if (depth != 0) break;
            size_t semi = cb + 1;
            while (semi < glsl.size() && (glsl[semi] == ' ' || glsl[semi] == '\t')) ++semi;
            if (semi >= glsl.size() || glsl[semi] != ';') { pos = nl + 1; continue; }
            size_t end = semi + 1;
            if (end < glsl.size() && glsl[end] == '\n') ++end;
            hoisted.push_back({nm, "struct " + nm + "\n" + glsl.substr(nl + 1, end - (nl + 1))});
            glsl.erase(pos, end - pos);
            break;
        }
    }
    if (hoisted.empty()) return;

    std::vector<Hoisted> ordered;
    std::vector<bool> used(hoisted.size(), false);
    for (size_t iter = 0; iter < hoisted.size(); ++iter) {
        bool picked = false;
        for (size_t i = 0; i < hoisted.size(); ++i) {
            if (used[i]) continue;
            bool dep = false;
            for (size_t j = 0; j < hoisted.size(); ++j) {
                if (i != j && !used[j] && contains_word(hoisted[i].code, hoisted[j].name)) { dep = true; break; }
            }
            if (!dep) { ordered.push_back(hoisted[i]); used[i] = true; picked = true; break; }
        }
        if (!picked) {
            for (size_t i = 0; i < hoisted.size(); ++i) if (!used[i]) { ordered.push_back(hoisted[i]); used[i] = true; }
            break;
        }
    }
    std::string block;
    for (const auto& h : ordered) block += h.code + "\n";
    size_t ins = glsl.find("layout(buffer_reference");
    if (ins == std::string::npos) ins = glsl.find("void main");
    if (ins != std::string::npos) glsl.insert(ins, block);
}

bool sm_sanitize_divergent_workgroup_barrier(std::vector<uint32_t>& spv) {
    if (!sm_sanitize_divergent_workgroup_barrier_ir(spv)) return false;
    // Round-trip the sanitized compute shader through SPIRV-Cross -> shaderc (cached in-memory + on-disk)
    // to emit clean structured Logical GLSL SPIR-V 1.6 free of dead OpGroupNonUniformElect and unstructured
    // frontier-PHI ladders that can still miscompile on Hopper 535 drivers after CFG rewrites.
    {
        SmCancelDisableGuard _cg;
        const std::string& abi = sm_get_compiler_abi_tag();
        const std::string h_hex = smrast::common::hash_spv_source_hex(
            "san", abi, reinterpret_cast<const char*>(spv.data()), spv.size() * 4u);
        const std::string h_short = h_hex.substr(0u, 16u);
        {
            std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
            auto it = g_spv_mem_cache.find(h_hex);
            if (it != g_spv_mem_cache.end()) {
                spv = it->second;
                return true;
            }
        }
        const auto cache_root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
        const std::string spv_path_s = smrast::common::make_spv_cache_path(cache_root.dir, abi, "san", h_hex);
        const char* spv_path = spv_path_s.c_str();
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
                        g_spv_mem_cache[h_hex] = cbuf;
                        spv.swap(cbuf);
                        return true;
                    }
                }
            }
        }
        std::vector<uint32_t> spv_opcl;
        const std::vector<uint32_t>* spv_for_cross = &spv;
        {
            bool cl_fail = false; std::string cl_err;
            std::vector<uint32_t> tmp_cl = spv;
            if (sm_lower_op_copy_logical_spirv(tmp_cl, &cl_fail, &cl_err)) {
                spv_opcl = std::move(tmp_cl);
                spv_for_cross = &spv_opcl;
            } else if (cl_fail) {
                fprintf(stderr, "[SmRast WARN] sm_sanitize_divergent_workgroup_barrier: %s (keeping IR-sanitized SPIR-V)\n", cl_err.c_str());
                return true;
            }
        }
        spvc_context ctx = nullptr;
        spvc_parsed_ir ir = nullptr;
        spvc_compiler comp = nullptr;
        const char* compiled_glsl = nullptr;
        if (spvc_context_create(&ctx) == SPVC_SUCCESS &&
            spvc_context_parse_spirv(ctx, spv_for_cross->data(), spv_for_cross->size(), &ir) == SPVC_SUCCESS &&
            spvc_context_create_compiler(ctx, SPVC_BACKEND_GLSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) == SPVC_SUCCESS) {
            spvc_compiler_options opts = nullptr;
            spvc_compiler_create_compiler_options(comp, &opts);
            spvc_compiler_options_set_uint(opts, SPVC_COMPILER_OPTION_GLSL_VERSION, 460);
            spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_FALSE);
            spvc_compiler_options_set_bool(opts, SPVC_COMPILER_OPTION_GLSL_VULKAN_SEMANTICS, SPVC_TRUE);
            spvc_compiler_install_compiler_options(comp, opts);
            if (spvc_compiler_compile(comp, &compiled_glsl) == SPVC_SUCCESS && compiled_glsl && compiled_glsl[0]) {
                std::string san_glsl(compiled_glsl);
                sm_fixup_int64_storage_images_glsl(spv, comp, san_glsl);
                sm_fixup_spvc_bda_nonblock_structs(*spv_for_cross, comp, san_glsl);
                GlobalShaderc& sc = sm_get_shaderc();
                char fname[64];
                snprintf(fname, sizeof(fname), "smrast_san_%s.comp", h_short.c_str());
                shaderc_compilation_result_t res = shaderc_compile_into_spv(
                    sc.compiler, san_glsl.data(), san_glsl.size(), shaderc_compute_shader, fname, "main", sc.opts_zero);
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
                        sm_outline_3d_image_query_levels(rt);
                        smrast::common::mkdir_p(smrast::common::parent_dir_of(spv_path_s));
                        const std::string tmp_path_s = spv_path_s + ".tmp." + std::to_string((int)getpid()) + "." + std::to_string((unsigned long long)g_tmp_seq.fetch_add(1));
                        const char* tmp_path = tmp_path_s.c_str();
                        std::ofstream fout(tmp_path, std::ios::binary);
                        if (fout.good()) {
                            fout.write((const char*)rt.data(), rt.size() * 4);
                            fout.close();
                            rename(tmp_path, spv_path);
                        }
                        {
                            std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
                            g_spv_mem_cache[h_hex] = rt;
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

bool compile_glsl_to_spv(const std::string& glsl, const char* tag,
                         std::vector<uint32_t>& out_spv, std::string& err,
                         bool quiet_on_fail) {
    const std::string& abi = sm_get_compiler_abi_tag();
    const std::string h_hex = smrast::common::hash_spv_source_hex(tag, abi, glsl.data(), glsl.size());
    const std::string h_short = h_hex.substr(0u, 16u);

    // 1. Hot in-memory cache (<1 microsecond)
    {
        std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
        auto it = g_spv_mem_cache.find(h_hex);
        if (it != g_spv_mem_cache.end()) {
            out_spv = it->second;
            return true;
        }
    }

    // 2. Warm disk cache (<0.1 ms, SHA-256 256-bucket layout, written atomically via rename)
    const auto cache_root = smrast::common::resolve_cache_root(sm_config().shader_cache_dir);
    const std::string spv_path_s = smrast::common::make_spv_cache_path(cache_root.dir, abi, tag, h_hex);
    const char* spv_path = spv_path_s.c_str();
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
                    g_spv_mem_cache[h_hex] = out_spv;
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
    snprintf(fname, sizeof(fname), "smrast_%s_%s.comp", tag, h_short.c_str());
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
            snprintf(dump_path, sizeof(dump_path), "/tmp/smrast_fail_%s_%s.comp", tag, h_short.c_str());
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
    sm_fold_nan_minmax(out_spv);
    sm_outline_3d_image_query_levels(out_spv);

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
                            sm_fold_nan_minmax(opt_spv);
                            sm_outline_3d_image_query_levels(opt_spv);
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
        smrast::common::mkdir_p(smrast::common::parent_dir_of(spv_path_s));
        const std::string tmp_path_s = spv_path_s + ".tmp." + std::to_string((int)getpid()) + "." + std::to_string((unsigned long long)g_tmp_seq.fetch_add(1));
        const char* tmp_path = tmp_path_s.c_str();
        std::ofstream out(tmp_path, std::ios::binary);
        if (out.good()) {
            out.write((const char*)out_spv.data(), out_spv.size() * 4);
            out.close();
            static const bool kValidateSpv = (getenv("SMRAST_VALIDATE_SPIRV") != nullptr && atoi(getenv("SMRAST_VALIDATE_SPIRV")) != 0);
            if (kValidateSpv) {
                char a0[] = "spirv-val";
                char a1[] = "--target-env";
                char a2[] = "vulkan1.3";
                char a3[] = "--scalar-block-layout";
                char* vargv[] = { a0, a1, a2, a3, const_cast<char*>(tmp_path), nullptr };
                pid_t vchild = -1;
                bool val_ok = false;
                if (posix_spawnp(&vchild, "spirv-val", nullptr, nullptr, vargv, environ) == 0 && vchild > 0) {
                    int vst = 0;
                    while (waitpid(vchild, &vst, 0) < 0 && errno == EINTR) {}
                    val_ok = (WIFEXITED(vst) && WEXITSTATUS(vst) == 0);
                }
                if (!val_ok) {
                    fprintf(stderr, "[SmRast] ERROR: spirv-val failed for %s (%s)\n", tag ? tag : "?", tmp_path);
                    err = std::string("spirv-val failed for ") + (tag ? tag : "?");
                    unlink(tmp_path);
                    return false;
                }
            }
            rename(tmp_path, spv_path);
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_spv_cache_mtx);
        g_spv_mem_cache[h_hex] = out_spv;
    }
    return true;
}



std::string glsl_type_str(spvc_basetype bt, uint32_t vecsize) {
    if (bt == SPVC_BASETYPE_INT32)  return (vecsize == 1) ? "int"       : ("ivec"   + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_UINT32) return (vecsize == 1) ? "uint"      : ("uvec"   + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_FP64)   return (vecsize == 1) ? "double"    : ("dvec"   + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_FP16)   return (vecsize == 1) ? "float16_t" : ("f16vec" + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_INT16)  return (vecsize == 1) ? "int16_t"   : ("i16vec" + std::to_string(vecsize));
    if (bt == SPVC_BASETYPE_UINT16) return (vecsize == 1) ? "uint16_t"  : ("u16vec" + std::to_string(vecsize));
    return (vecsize == 1) ? "float" : ("vec" + std::to_string(vecsize));
}

void emit_io_type_exts(std::ostringstream& ss, const std::string& user_exts,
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



bool decompile_spirv(const std::vector<uint32_t>& spv,
                     std::string& out_glsl,
                     std::vector<ReflectedIO>& inputs,
                     std::vector<ReflectedIO>& outputs,
                     std::string& err,
                     const std::vector<SmDynUboDesc>* dyn_ubos,
                     ReflectedBlock* out_push,
                     ReflectedBlock* out_dyn_ubo,
                     std::vector<ReflectedBlock>* out_all_ubos,
                     uint32_t* out_used_sets,
                     std::vector<uint64_t>* out_bindings,
                     const char* name_prefix) {
    // Wave A4 + RayQuery binary pre-lowering before SPIRV-Cross (handles VK 1.4 / SM 6.6-6.8 ops cleanly!)
    std::vector<uint32_t> rq_lowered_spv;
    const std::vector<uint32_t>* use_spv = &spv;
    {
        std::vector<uint32_t> tmp = spv;
        bool a4_mod = sm_lower_wave_a4_spirv(tmp, SM_A4_LOWER_ALL_NON_COOP);
        bool cl_fail = false; std::string cl_err;
        bool cl_mod = sm_lower_op_copy_logical_spirv(tmp, &cl_fail, &cl_err);
        if (cl_fail) { err = cl_err; return false; }
        if (a4_mod || cl_mod) {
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

    auto reflect_block = [&](const spvc_reflected_resource& r, size_t max_bytes, size_t max_arr, ReflectedBlock& out) {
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
                if (bm.array_size == 0 || bm.array_size > max_arr) { out.batchable = false; break; }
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

    // P0-1: Isolate named descriptor resource instances (e.g., DXVK HLSL t0/s0/u0/cb0)
    // at SPIRV-Cross AST level so they can never be shadowed by SmRast wrapper locals.
    if (!name_prefix) {
        const spvc_resource_type kIsoRtypes[] = {
            SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, SPVC_RESOURCE_TYPE_STORAGE_BUFFER,
            SPVC_RESOURCE_TYPE_STORAGE_IMAGE,  SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
            SPVC_RESOURCE_TYPE_SEPARATE_IMAGE, SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS,
            SPVC_RESOURCE_TYPE_SUBPASS_INPUT
        };
        for (auto rt : kIsoRtypes) {
            const spvc_reflected_resource* rl = nullptr;
            size_t rc = 0;
            spvc_resources_get_resource_list_for_type(res, rt, &rl, &rc);
            for (size_t i = 0; i < rc; ++i) {
                const char* cur = spvc_compiler_get_name(comp, rl[i].id);
                if (cur && cur[0] && strncmp(cur, "sm_", 3) != 0) {
                    std::string safe = "sm_ur" + std::to_string((int)rt) + "_" + std::to_string(i);
                    spvc_compiler_set_name(comp, rl[i].id, safe.c_str());
                }
            }
        }
    }

    if (out_push) {
        const spvc_reflected_resource* plist = nullptr;
        size_t pcnt = 0;
        spvc_resources_get_resource_list_for_type(res, SPVC_RESOURCE_TYPE_PUSH_CONSTANT, &plist, &pcnt);
        if (pcnt == 1) reflect_block(plist[0], 256, 64, *out_push);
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
        std::unordered_map<uint64_t, uint32_t> ubo_sb_cnt;
        for (size_t i = 0; i < ucnt; ++i) {
            uint64_t k = (uint64_t(spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationDescriptorSet)) << 32) |
                         uint64_t(spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationBinding));
            ubo_sb_cnt[k]++;
        }
        for (size_t i = 0; i < ucnt; ++i) {
            spvc_type ut = spvc_compiler_get_type_handle(comp, ulist[i].type_id);
            if (ut && spvc_type_get_num_array_dimensions(ut) > 0) continue; // skip UBO arrays
            ReflectedBlock ub;
            reflect_block(ulist[i], 4096, 32, ub);
            uint64_t sbk = (uint64_t(spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationDescriptorSet)) << 32) |
                           uint64_t(spvc_compiler_get_decoration(comp, ulist[i].id, SpvDecorationBinding));
            if (ubo_sb_cnt[sbk] > 1u) ub.batchable = false;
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
            reflect_block(ulist[match_idx], 4096, 32, *out_dyn_ubo);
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
    sm_fixup_int64_storage_images_glsl(*use_spv, comp, out_glsl);
    sm_fixup_spvc_bda_nonblock_structs(*use_spv, comp, out_glsl);
    spvc_context_destroy(ctx);
    return true;
}

bool rewrite_block_to_ssbo_unpack(std::string& body,
                                  const ReflectedBlock& blk,
                                  bool is_push,
                                  const std::string& struct_name,
                                  const std::string& buf_var,
                                  const std::string& base_word_expr,
                                  std::string& out_init_code,
                                  const std::string& pre_init_decl,
                                  std::string* out_inst_name) {
    if (!blk.batchable || blk.members.empty()) return false;
    size_t main_pos = body.find("void sm_user_fs_main()");
    if (main_pos == std::string::npos) main_pos = body.find("void sm_user_vs_main()");
    size_t search_end = (main_pos == std::string::npos) ? body.size() : main_pos;

    auto has_exact_kv = [](const std::string& hdr, const std::string& key, uint32_t val) -> bool {
        return smrast::spirv::glsl::layout_has_u32(hdr, key, val);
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
        if (out_inst_name) *out_inst_name = inst;
        out_init_code = init.str();
        return true;
    }
    return false;
}

// v1.3 Robust Bounds-Checked BDA UBO Lowering (100% VK_EXT_robustness2 safe, ZERO MMU Faults!):
//   - Fast Path A: DXVK-style single 16B-vector array UBO `layout(...) uniform Foo { vec4/uvec4/ivec4 m0[N]; } cb;`
//     Rewrites every `cb.m0[idx]` into `(uint(idx) < sm_bda_nK) ? sm_bda_pK.d[uint(idx)] : vec4(0.0)`!
//   - Fast Path B: Fixed-size non-array struct UBO (<= 4096B, verified in-bounds by sm_pack_bindless_mat_entry!).
bool rewrite_ubo_to_bda_ref(std::string& body,
                            const ReflectedBlock& blk,
                            uint32_t ubo_slot,
                            std::string& out_init_code,
                            uint32_t& out_min_bytes,
                            uint32_t mat_word_base) {
    out_min_bytes = 0u;
    size_t main_pos = body.find("void sm_user_fs_main()");
    if (main_pos == std::string::npos) main_pos = body.find("void sm_user_vs_main()");
    size_t search_end = (main_pos == std::string::npos) ? body.size() : main_pos;

    auto has_exact_kv = [](const std::string& hdr, const std::string& key, uint32_t val) -> bool {
        return smrast::spirv::glsl::layout_has_u32(hdr, key, val);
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
        smrast::spirv::glsl::Vec4ArrayMember am;
        if (smrast::spirv::glsl::parse_vec4_array_member(inner_t, am)) {
            std::string vty = am.type;
            std::string mnm = am.name;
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
        const bool kNoBlExtUbo = false;
        const uint32_t max_struct_ubo = kNoBlExtUbo ? 4096u : 65536u;
        bool has_any_arr = false;
        for (const auto& bm : blk.members) if (bm.array_size > 0) { has_any_arr = true; break; }
        bool layout_aligned = true;
        {
            for (const auto& bm : blk.members) {
                uint32_t esz = (bm.basetype == SPVC_BASETYPE_FP16 || bm.basetype == SPVC_BASETYPE_UINT16 || bm.basetype == SPVC_BASETYPE_INT16) ? 2u
                             : (bm.basetype == SPVC_BASETYPE_FP64 || bm.basetype == SPVC_BASETYPE_UINT64 || bm.basetype == SPVC_BASETYPE_INT64) ? 8u : 4u;
                uint32_t req = (bm.vecsize <= 1u) ? esz : ((bm.vecsize == 2u) ? (2u * esz) : (4u * esz));
                if (qual == "std140" && (bm.cols > 1u || bm.array_size > 0u)) req = std::max(req, 16u);
                if ((bm.offset % req) != 0u || (bm.cols > 1u && bm.matrix_stride > 0u && (bm.matrix_stride % req) != 0u)) {
                    layout_aligned = false; break;
                }
            }
        }
        if (blk.batchable && layout_aligned && !has_any_arr && blk.byte_size > 0 && blk.byte_size <= max_struct_ubo) {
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
bool rewrite_readonly_ssbos_to_bda_ref(std::string& body,
                                       bool has_op_array_length,
                                       const std::vector<SmDynUboDesc>* dyn_ubos,
                                       const std::vector<SmBindlessSlot>* pinned_bl,
                                       uint32_t& io_ubo_cnt,
                                       std::vector<SmBindlessSlot>& io_slots,
                                       std::string& io_init_code) {
    // Vulkan §15.10: PhysicalStorageBuffer accesses are explicitly exempt from
    // robustBufferAccess / robustBufferAccess2 (which SmRast enables unconditionally
    // for DXVK/vkd3d-proton OOB SSBO safety). Promoting runtime-sized readonly SSBOs
    // to unchecked BDA pointers drops hardware bounds clamping and triggers GPU MMU
    // page faults on shaders with OOB SSBO loads. Keep readonly SSBOs as StorageBuffer.
    (void)body; (void)has_op_array_length; (void)io_ubo_cnt; (void)io_slots; (void)io_init_code;
    return false;
    auto trim = [](std::string s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        size_t b = s.find_last_not_of(" \t\r\n");
        return (a == std::string::npos) ? std::string() : s.substr(a, b - a + 1);
    };
    auto extract_u32 = [](const std::string& hdr, const std::string& key, uint32_t& out) -> bool {
        return smrast::spirv::glsl::layout_get_u32(hdr, key, out);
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

std::string replace_ident(const std::string& src, const std::string& from, const std::string& to) {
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
std::string rewrite_texture_calls(const std::string& src) {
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

std::string strip_version_and_stage_io(const std::string& glsl, std::string& out_exts,
                                       uint32_t gs_in_verts, uint32_t out_arr_len, bool shared_out) {
    std::istringstream iss(glsl);
    std::ostringstream oss;
    std::ostringstream ext_ss;
    std::string line;
    namespace gl = smrast::spirv::glsl;
    static constexpr std::string_view kFsLayoutKeys[] = {
        "early_fragment_tests", "origin_upper_left", "pixel_center_integer",
        "depth_any", "depth_greater", "depth_less", "depth_unchanged", "post_depth_coverage",
        "pixel_interlock_ordered", "pixel_interlock_unordered",
        "sample_interlock_ordered", "sample_interlock_unordered",
        "shading_rate_interlock_ordered", "shading_rate_interlock_unordered",
    };
    static constexpr std::string_view kGsLayoutKeys[] = {
        "points", "lines", "lines_adjacency", "triangles", "triangles_adjacency",
        "line_strip", "triangle_strip", "max_vertices", "invocations", "vertices",
        "quads", "isolines", "equal_spacing", "fractional_even_spacing", "fractional_odd_spacing",
        "cw", "ccw", "point_mode", "xfb_buffer", "xfb_stride",
    };
    static constexpr std::string_view kXfbKeys[] = {"xfb_buffer", "xfb_stride"};
    static constexpr std::string_view kFsDropExts[] = {
        "GL_ARB_fragment_shader_interlock", "GL_INTEL_fragment_shader_ordering",
        "GL_EXT_demote_to_helper_invocation", "GL_ARB_derivative_control",
        "GL_EXT_fragment_shader_barycentric", "GL_NV_fragment_shader_barycentric",
        "GL_EXT_post_depth_coverage", "GL_EXT_fragment_shading_rate",
        "GL_EXT_mesh_shader", "GL_NV_mesh_shader",
        "GL_NV_conservative_rasterization", "GL_NV_conservative_raster_underestimation",
        "GL_EXT_conservative_rasterization", "GL_EXT_fragment_fully_covered",
        "GL_KHR_blend_equation_advanced", "GL_NV_blend_equation_advanced", "GL_EXT_blend_equation_advanced",
    };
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
        if (gl::parse_version_line(line)) continue;
        if (gl::parse_qual_stmt_line(line)) continue;
        {
            std::string_view lay_in, lay_dir;
            if (gl::parse_layout_dir_line(line, lay_in, lay_dir, false) &&
                (gl::layout_has_any_ident(lay_in, kFsLayoutKeys, sizeof(kFsLayoutKeys) / sizeof(kFsLayoutKeys[0])) ||
                 gl::layout_has_prefix(lay_in, "blend_support_"))) {
                continue;
            }
            if (gl::parse_layout_dir_line(line, lay_in, lay_dir, true)) {
                if (lay_dir == "out" && gl::layout_has_any_ident(lay_in, kXfbKeys, 2u)) continue;
                if ((gs_in_verts > 0 || out_arr_len > 0) &&
                    gl::layout_has_any_ident(lay_in, kGsLayoutKeys, sizeof(kGsLayoutKeys) / sizeof(kGsLayoutKeys[0]))) {
                    continue;
                }
            }
        }
        {
            std::string_view ext_nm;
            if (gl::parse_extension_line(line, ext_nm)) {
                bool drop = false;
                for (std::string_view de : kFsDropExts) { if (ext_nm == de) { drop = true; break; } }
                if (!drop) ext_ss << line << "\n";
                continue;
            }
        }
        if (gl::parse_per_vertex_line(line)) {
            if (!(line.find('}') != std::string::npos && line.find(';') != std::string::npos)) skip_perv_block = true;
            continue;
        }
        if (gl::parse_builtin_io_line(line, false)) continue;
        std::string_view io_dir;
        std::string io_decl;
        if (gl::parse_located_io_line(line, io_dir, io_decl, false) && io_dir == "in") {
            std::string decl = std::move(io_decl);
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
        if (gl::parse_located_io_line(line, io_dir, io_decl, false) && io_dir == "out") {
            std::string decl = std::move(io_decl);
            if (out_arr_len > 0) {
                size_t ub = decl.find("[]");
                if (ub != std::string::npos) decl.replace(ub, 2, "[" + std::to_string(out_arr_len) + "]");
            }
            oss << (shared_out ? "shared " : "") << decl << "; // lowered stage output\n";
            continue;
        }
        sm_strip_glsl_local_precise_line(line);
        oss << line << "\n";
    }
    out_exts = ext_ss.str();
    return oss.str();
}

std::string swiz(uint32_t vecsize) {
    if (vecsize == 1) return ".x";
    if (vecsize == 2) return ".xy";
    if (vecsize == 3) return ".xyz";
    return "";
}

std::string emit_attr_unpack(const ReflectedIO& io, const VkVertexInputAttributeDescription* attr, uint32_t divisor,
                             const std::string& bda_arr,
                             const std::string& bda_off_expr,
                             const std::string& bda_stride_expr,
                             const std::string& bda_inst_cond,
                             const std::string& bda_inst_expr) {
    std::ostringstream ss;
    uint32_t b = attr->binding;
    if (b >= SM_MAX_VTX_BINDINGS) b = 0;
    const bool use_bda = !bda_arr.empty();
    std::string vb_off = use_bda ? bda_off_expr
                       : ((b < 4)  ? ("sm_cur_vs.vtx_offsets[" + std::to_string(b) + "]")
                       : ((b < 8)  ? ("sm_cur_vs.vtx_offsets_hi[" + std::to_string(b - 4) + "]")
                       : ((b < 12) ? ("sm_cur_vs.vtx_offsets_ext0[" + std::to_string(b - 8) + "]")
                                   : ("sm_cur_vs.vtx_offsets_ext1[" + std::to_string(b - 12) + "]"))));
    std::string vb_str = use_bda ? bda_stride_expr
                       : ((b < 4)  ? ("sm_cur_vs.vtx_strides[" + std::to_string(b) + "]")
                       : ((b < 8)  ? ("sm_cur_vs.vtx_strides_hi[" + std::to_string(b - 4) + "]")
                       : ((b < 12) ? ("sm_cur_vs.vtx_strides_ext0[" + std::to_string(b - 8) + "]")
                                   : ("sm_cur_vs.vtx_strides_ext1[" + std::to_string(b - 12) + "]"))));
    std::string inst_expr = use_bda ? bda_inst_expr
                          : ((divisor == 0u) ? "uint(sm_base_instance)"
                          : ((divisor > 1u) ? ("(uint(sm_base_instance) + (inst_local + sm_cur_vs.base_inst_delta) / " + std::to_string(divisor) + "u)")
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
        // Hardware VFETCH delivers unpacked sub-32-bit UINT attributes (e.g. R8G8B8A8_UINT)
        // in opaque 32-bit uint registers; without an opaque 32-bit barrier here, exposing
        // `& 255u` lets NVIDIA OCG fold `float(u & 255u) - 127.0` into integer subtraction
        // instead of matching HW graphics FFMA contraction `(float(u) * inv127 - 1.0)`.
        // Adding the guaranteed-zero UBO word `sm_cur_vs._p2` (vs_pad2[2]) is an exact identity
        // (`x + 0 === x`) that preserves the hardware VFETCH register boundary.
        std::string vexpr = (!use_bda && io.basetype == SPVC_BASETYPE_UINT32)
                          ? ("((" + expr + ") + uvec4(sm_cur_vs._p2))")
                          : ("(" + expr + ")");
        if (io.basetype == SPVC_BASETYPE_UINT32)
            ss << "        " << io.name << " = " << vexpr << s << ";\n";
        else
            ss << "        " << io.name << " = " << io.glsl_type << "(" << vexpr << s << ");\n";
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

std::string pack_varying_to_vec4(const std::string& expr, spvc_basetype bt, uint32_t vecsize) {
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

void sm_apply_ir_clip_cull(const SmSpirvBuiltins& bi,
                                  bool& out_clip, bool& out_cull,
                                  uint32_t& out_clip_cnt, uint32_t& out_cull_cnt) {
    out_clip     = bi.uses_clip_distance;
    out_cull     = bi.uses_cull_distance;
    out_clip_cnt = bi.clip_distance_len;
    out_cull_cnt = bi.cull_distance_len;
}

void sm_emit_pack_clip_cull(std::ostringstream& ss, const char* ind,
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

void sm_emit_unpack_clip_cull(std::ostringstream& ss, const char* ind,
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


uint32_t sm_vk_vtx_attr_words(VkFormat fmt) {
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
