// spirv_lower_geom.cpp — Vertex / Geometry / Tessellation / Task / Mesh SPIR-V -> Compute Lowering
#include "smrast_spirv_lower_internal.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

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

    const SmSpirvBuiltins vs_bi = sm_spirv_reflect_builtins(in_spv);
    bool writes_ps = vs_bi.uses_point_size;
    bool writes_prim_vrs = vs_bi.uses_primitive_shading_rate;
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_apply_ir_clip_cull(vs_bi, writes_clip, writes_cull, clip_cnt, cull_cnt);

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
        out_meta->uses_push_constants = vs_bi.uses_push_constant;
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
    ss << "layout(local_size_x = 128) in;\n\n";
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
       << "    uint _p0; uint base_inst_delta; uint _p2;\n"
       << "    vec4 _p3[3];\n"
       << "    uvec4 _pad_tail[4];\n"
       << "};\n";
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
    ss << "    sm_base_instance = int(sm_cur_vs.instance_idx - sm_cur_vs.base_inst_delta);\n";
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

    ss << "void main() {\n";
    ss << "    if (sm_vs.vs_pad.x == 0u) {\n";
    ss << "        uint gid = gl_GlobalInvocationID.x;\n";
    ss << "        if (gid < sm_vs.vertex_count) {\n";
    ss << "            sm_cur_vs_slot = sm_vs._p0;\n";
    ss << "            sm_run_one_vert(gid, sm_vs.vs_pad.y);\n";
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

    const SmSpirvBuiltins gs_bi = sm_spirv_reflect_builtins(in_spv);
    bool writes_ps = gs_bi.uses_point_size;
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_apply_ir_clip_cull(gs_bi, writes_clip, writes_cull, clip_cnt, cull_cnt);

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
    bool writes_prim_id = gs_bi.writes_primitive_id;
    bool writes_layer   = gs_bi.uses_layer;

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
    if (meta.in_verts == 3u && meta.out_topo == 0u && meta.max_verts == 3u && meta.invocations == 1u &&
        writes_layer && !writes_ps && !writes_clip && !writes_cull && !writes_prim_id && !gs_bi.uses_viewport_index) {
        SmGsPassthroughLayerInfo pt = sm_detect_passthrough_layer_gs(in_spv);
        if (pt.ok && pt.loc < SM_MAX_VARYINGS) {
            meta.passthrough_layer = true;
            meta.layer_in_loc      = pt.loc;
            meta.layer_in_comp     = pt.comp;
        }
    }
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
        ss << "        bool _sm_stack = (sm_gs.flags & 0x200u) != 0u;\n";
        ss << "        uint _sm_sarg = (sm_gs.flags >> 16u) & 0xFFFFu;\n";
        ss << "        bool _sm_lok = _sm_stack ? (_sm_pl >= 0 && uint(_sm_pl) < _sm_sarg) : (((sm_gs.flags & 0x100u) == 0u) || (_sm_pl == int(_sm_sarg)));\n";
        ss << "        if (_sm_lok) {\n";
        ss << "            uint pslot = atomicAdd(sm_disp_cmds[14u], 1u);\n";
        ss << "            if (pslot < sm_gs.max_out_prims) {\n";
        ss << "                if (_sm_stack && pslot < 16384u) sm_disp_cmds[40960u + pslot] = uint(_sm_pl);\n";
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

    const SmSpirvBuiltins tess_bi = sm_spirv_reflect_builtins(in_spv);
    bool writes_ps = tess_bi.uses_point_size;
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_apply_ir_clip_cull(tess_bi, writes_clip, writes_cull, clip_cnt, cull_cnt);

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
    body = replace_ident(body, "gl_BuiltIn_14", "sm_ts.in_cp");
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

    const SmSpirvBuiltins tess_bi = sm_spirv_reflect_builtins(in_spv);
    bool writes_ps = tess_bi.uses_point_size;
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_apply_ir_clip_cull(tess_bi, writes_clip, writes_cull, clip_cnt, cull_cnt);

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
    body = replace_ident(body, "gl_BuiltIn_14", "sm_ts.out_cp");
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
    std::vector<SmSpirvSpecMapEntry> entries;
    if (spec_info && spec_info->pMapEntries && spec_info->mapEntryCount > 0u) {
        entries.reserve(spec_info->mapEntryCount);
        for (uint32_t e = 0u; e < spec_info->mapEntryCount; ++e) {
            entries.push_back({spec_info->pMapEntries[e].constantID,
                               spec_info->pMapEntries[e].offset,
                               spec_info->pMapEntries[e].size});
        }
    }
    sm_parse_spv_local_size_raw(in_spv,
                                entries.empty() ? nullptr : entries.data(),
                                (uint32_t)entries.size(),
                                spec_info ? spec_info->pData : nullptr,
                                spec_info ? spec_info->dataSize : 0u,
                                local_x, local_y, local_z);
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

    const SmSpirvBuiltins mesh_bi = sm_spirv_reflect_builtins(in_spv);
    bool writes_ps = mesh_bi.uses_point_size;
    bool writes_clip = false, writes_cull = false;
    uint32_t clip_cnt = 0, cull_cnt = 0;
    sm_apply_ir_clip_cull(mesh_bi, writes_clip, writes_cull, clip_cnt, cull_cnt);
    bool writes_prim_id = mesh_bi.uses_primitive_id;
    bool writes_layer   = mesh_bi.uses_layer;
    bool writes_vrs     = mesh_bi.uses_primitive_shading_rate;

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


