// spirv_lower_geom.cpp — Task / Mesh SPIR-V -> Compute Lowering
#include "smrast_spirv_lower_internal.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "smrast/spirv/glsl_rewriter.h"
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

// ============================================================================
// Wave A3: VK_EXT_mesh_shader (Task + Mesh -> gs_vert_buf -> Bin/Fine/Mode4/FS)
// ============================================================================
static std::string sm_extract_task_payload_decl(const std::string& glsl, std::string& out_type, std::string& out_name, std::string& out_arr) {
    std::istringstream iss(glsl);
    std::ostringstream oss;
    std::string line;
    while (std::getline(iss, line)) {
        if (smrast::spirv::glsl::parse_task_payload_line(line, out_type, out_name, out_arr)) {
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
        namespace gl = smrast::spirv::glsl;
        static constexpr std::string_view kDropExts[] = {
            "GL_EXT_mesh_shader", "GL_NV_mesh_shader", "GL_EXT_fragment_shading_rate",
            "GL_KHR_compute_shader_derivatives", "GL_NV_compute_shader_derivatives",
        };
        while (std::getline(iss, line)) {
            if (gl::parse_version_line(line)) continue;
            std::string_view lay, dir, ext_nm;
            if (gl::parse_layout_dir_line(line, lay, dir, true) && dir == "in" &&
                (gl::layout_has_prefix(lay, "local_size_") || gl::layout_has_prefix(lay, "derivative_group_"))) continue;
            if (gl::parse_extension_line(line, ext_nm)) {
                bool drop = false;
                for (std::string_view de : kDropExts) { if (ext_nm == de) { drop = true; break; } }
                if (!drop) exts << line << "\n";
                continue;
            }
            if (gl::parse_qual_stmt_line(line)) continue;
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
    body = smrast::spirv::glsl::replace_void_main(body, "sm_user_task_main");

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
        emit_fn << "                uint64_t pay_hdr = max(65536ul, (64ul + uint64_t(sm_gs.max_tasks) * 32ul + 255ul) & ~255ul); uint64_t pay_addr = packUint2x32(uvec2(sm_gs.task_pay_bda_lo, sm_gs.task_pay_bda_hi)) + pay_hdr + uint64_t(slot) * 16384ul;\n"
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
        namespace gl = smrast::spirv::glsl;
        static constexpr std::string_view kMoutKeys[] = {"max_vertices", "max_primitives", "triangles", "lines", "points"};
        static constexpr std::string_view kDropExts[] = {
            "GL_EXT_mesh_shader", "GL_NV_mesh_shader", "GL_EXT_fragment_shading_rate",
            "GL_KHR_compute_shader_derivatives", "GL_NV_compute_shader_derivatives",
        };
        bool skip_builtin_blk = false;
        while (std::getline(iss, line)) {
            if (skip_builtin_blk) {
                if (line.find('}') != std::string::npos && line.find(';') != std::string::npos) skip_builtin_blk = false;
                continue;
            }
            if (gl::parse_version_line(line)) continue;
            std::string_view lay, dir, ext_nm;
            if (gl::parse_layout_dir_line(line, lay, dir, true)) {
                if (dir == "in" && (gl::layout_has_prefix(lay, "local_size_") || gl::layout_has_prefix(lay, "derivative_group_"))) continue;
                if (dir == "out" && gl::layout_has_any_ident(lay, kMoutKeys, sizeof(kMoutKeys) / sizeof(kMoutKeys[0]))) continue;
            }
            if (gl::parse_extension_line(line, ext_nm)) {
                bool drop = false;
                for (std::string_view de : kDropExts) { if (ext_nm == de) { drop = true; break; } }
                if (!drop) exts << line << "\n";
                continue;
            }
            if (gl::parse_qual_stmt_line(line)) continue;
            if (gl::parse_builtin_block_line(line)) {
                if (!(line.find('}') != std::string::npos && line.find(';') != std::string::npos))
                    skip_builtin_blk = true;
                continue;
            }
            if (gl::parse_builtin_io_line(line, true)) continue;
            std::string decl;
            if (gl::parse_located_io_line(line, dir, decl, true) && dir == "out") {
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
    body = smrast::spirv::glsl::replace_void_main(body, "sm_user_mesh_main");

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
               << "        uint64_t pay_hdr = max(65536ul, (64ul + uint64_t(sm_gs.max_tasks) * 32ul + 255ul) & ~255ul); uint64_t pay_addr = packUint2x32(uvec2(sm_gs.task_pay_bda_lo, sm_gs.task_pay_bda_hi)) + pay_hdr + uint64_t(pslot) * 16384ul;\n"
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
            if (loc >= SM_MAX_VARYINGS) {
                static std::atomic<uint32_t> s_mesh_var_err{0};
                if (s_mesh_var_err.fetch_add(1, std::memory_order_relaxed) < 8u) {
                    fprintf(stderr, "[SmRast] ERROR: Mesh shader output varying `%s` at location %u exceeds SM_MAX_VARYINGS (%u); attribute dropped!\n",
                            io.name.c_str(), loc, SM_MAX_VARYINGS);
                }
                continue;
            }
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


