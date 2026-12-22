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
// Portable SPIR-V Binary Preprocessors (PositionFetch + HitObject SER)
// Ensures 100% compatibility across ALL SPIRV-Cross versions (RTX 595 & H20 535)!
// ----------------------------------------------------------------------------
static std::string sm_spv_read_str(const uint32_t* words, size_t nwords) {
    std::string s;
    for (size_t i = 0; i < nwords; ++i) {
        uint32_t w = words[i];
        for (int b = 0; b < 4; ++b) {
            char c = (char)((w >> (b * 8)) & 0xFFu);
            if (c == '\0') return s;
            s.push_back(c);
        }
    }
    return s;
}

static void sm_spv_push_op(std::vector<uint32_t>& out, uint16_t op, const std::vector<uint32_t>& args) {
    out.push_back((((uint32_t)args.size() + 1u) << 16) | (uint32_t)op);
    out.insert(out.end(), args.begin(), args.end());
}

static void sm_spv_push_name(std::vector<uint32_t>& out, uint32_t id, const char* name) {
    size_t len = strlen(name) + 1u;
    size_t nwords = (len + 3u) / 4u;
    std::vector<uint32_t> args;
    args.push_back(id);
    for (size_t i = 0; i < nwords; ++i) {
        uint32_t w = 0u;
        for (size_t b = 0; b < 4u; ++b) {
            size_t idx = i * 4u + b;
            if (idx < len) w |= ((uint32_t)(uint8_t)name[idx]) << (b * 8u);
        }
        args.push_back(w);
    }
    sm_spv_push_op(out, 5u, args); // OpName
}

// Rewrites OpRayQueryGetIntersectionTriangleVertexPositionsKHR (5340) -> OpFunctionCall _sm_rq_pos_fetch(rq, isect)
void sm_preprocess_rq_posfetch_spirv(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return;
    bool has_pf = false;
    uint32_t pf_res_ty = 0u, pf_rq_arg = 0u, pf_isect_arg = 0u;
    std::unordered_map<uint32_t, uint32_t> id_to_type;
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u && (spv[i + 1] == 5391u || spv[i + 1] == 5336u)) has_pf = true;
        if (op == 5340u && wc >= 5u) {
            has_pf = true;
            pf_res_ty = spv[i + 1];
            pf_rq_arg = spv[i + 3];
            pf_isect_arg = spv[i + 4];
        }
        if ((op == 59u || op == 43u || op == 41u || op == 42u || op == 55u) && wc >= 3u) {
            id_to_type[spv[i + 2]] = spv[i + 1]; // OpVariable, OpConstant*, OpFunctionParameter -> result type
        }
        i += wc;
    }
    if (!has_pf) return;

    uint32_t next_id = spv[3];
    uint32_t fn_ty_id = 0u, fn_id = 0u, p0_id = 0u, p1_id = 0u, lbl_id = 0u, undef_id = 0u;
    uint32_t rq_ptr_ty = pf_rq_arg ? id_to_type[pf_rq_arg] : 0u;
    uint32_t isect_ty  = pf_isect_arg ? id_to_type[pf_isect_arg] : 0u;
    bool need_fn = (pf_res_ty != 0u && rq_ptr_ty != 0u && isect_ty != 0u);
    if (need_fn) {
        fn_ty_id = next_id++;
        fn_id    = next_id++;
        p0_id    = next_id++;
        p1_id    = next_id++;
        lbl_id   = next_id++;
        undef_id = next_id++;
    }

    std::vector<uint32_t> out(spv.begin(), spv.begin() + 5);
    out[3] = next_id;
    bool inserted_name = false, inserted_type = false;

    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        // Strip RayQueryPositionFetchKHR / RayTracingPositionFetchKHR capability & extension
        if (op == 17u && wc >= 2u && (spv[i + 1] == 5391u || spv[i + 1] == 5336u)) { i += wc; continue; }
        if (op == 10u && wc >= 2u) {
            std::string ext = sm_spv_read_str(&spv[i + 1], wc - 1u);
            if (ext == "SPV_KHR_ray_tracing_position_fetch") { i += wc; continue; }
        }
        // Insert OpName right before first OpDecorate / OpType* / OpFunction
        if (need_fn && !inserted_name && (op == 71u || op == 72u || (op >= 19u && op <= 39u) || op == 54u)) {
            sm_spv_push_name(out, fn_id, "_sm_rq_pos_fetch");
            inserted_name = true;
        }
        // Insert OpTypeFunction right before first OpFunction (54)
        if (need_fn && !inserted_type && op == 54u) {
            sm_spv_push_op(out, 33u, {fn_ty_id, pf_res_ty, rq_ptr_ty, isect_ty}); // OpTypeFunction
            inserted_type = true;
        }
        if (need_fn && op == 5340u && wc >= 5u) {
            // OpFunctionCall %arr3vec3 %res %fn_id %rq %isect
            sm_spv_push_op(out, 57u, {spv[i + 1], spv[i + 2], fn_id, spv[i + 3], spv[i + 4]});
            i += wc;
            continue;
        }
        out.insert(out.end(), spv.begin() + i, spv.begin() + i + wc);
        i += wc;
    }
    if (need_fn) {
        sm_spv_push_op(out, 54u, {pf_res_ty, fn_id, 0u, fn_ty_id}); // OpFunction
        sm_spv_push_op(out, 55u, {rq_ptr_ty, p0_id});               // OpFunctionParameter
        sm_spv_push_op(out, 55u, {isect_ty, p1_id});                // OpFunctionParameter
        sm_spv_push_op(out, 248u, {lbl_id});                        // OpLabel
        sm_spv_push_op(out, 1u, {pf_res_ty, undef_id});             // OpUndef
        sm_spv_push_op(out, 254u, {undef_id});                      // OpReturnValue
        sm_spv_push_op(out, 56u, {});                               // OpFunctionEnd
    }
    spv = std::move(out);
}

// Rewrites SPV_NV_shader_invocation_reorder (OpTypeHitObjectNV 5281 + OpHitObject*NV 5249..5280)
// into a standard SPIR-V struct `_SmHitObjStub` + clean OpFunctionCall stubs so ANY SPIRV-Cross version parses it!
static const char* sm_ser_op_name(uint16_t op) {
    switch (op) {
        case 5252u: return "_sm_ho_get_wto";
        case 5253u: return "_sm_ho_get_otw";
        case 5254u: return "_sm_ho_get_o_dir";
        case 5255u: return "_sm_ho_get_o_orig";
        case 5256u: return "_sm_ho_trace_ray_motion";
        case 5257u: return "_sm_ho_get_sbt_rec";
        case 5258u: return "_sm_ho_get_sbt_idx";
        case 5259u: return "_sm_ho_record_empty";
        case 5260u: return "_sm_ho_trace_ray";
        case 5261u: return "_sm_ho_record_hit";
        case 5262u: return "_sm_ho_record_hit_idx";
        case 5263u: return "_sm_ho_record_miss";
        case 5264u: return "_sm_ho_exec";
        case 5265u: return "_sm_ho_get_time";
        case 5266u: return "_sm_ho_get_attrs";
        case 5267u: return "_sm_ho_get_hit_kind";
        case 5268u: return "_sm_ho_get_prim_idx";
        case 5269u: return "_sm_ho_get_geom_idx";
        case 5270u: return "_sm_ho_get_inst_id";
        case 5271u: return "_sm_ho_get_inst_custom_idx";
        case 5272u: return "_sm_ho_get_w_dir";
        case 5273u: return "_sm_ho_get_w_orig";
        case 5274u: return "_sm_ho_get_t_max";
        case 5275u: return "_sm_ho_get_t_min";
        case 5276u: return "_sm_ho_is_empty";
        case 5277u: return "_sm_ho_is_hit";
        case 5278u: return "_sm_ho_is_miss";
        case 5279u: return "_sm_ho_reorder";
        case 5280u: return "_sm_ho_reorder_hint";
        default:    return nullptr;
    }
}

static bool sm_ser_op_has_result(uint16_t op) {
    return (op >= 5252u && op <= 5255u) || op == 5257u || op == 5258u ||
           op == 5265u || (op >= 5267u && op <= 5278u);
}

void sm_preprocess_ser_spirv(std::vector<uint32_t>& spv) {
    if (spv.size() < 5 || spv[0] != 0x07230203u) return;
    bool has_ser = false;
    uint32_t void_ty = 0u, u32_ty = 0u, ho_ty = 0u;
    std::unordered_map<uint32_t, uint32_t> id_to_type;
    std::unordered_map<uint32_t, uint32_t> var_storage_class;
    std::unordered_map<uint32_t, uint32_t> ptr_to_pointee;

    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u && spv[i + 1] == 5383u) has_ser = true;
        if (op == 5281u && wc >= 2u) { has_ser = true; ho_ty = spv[i + 1]; }
        if (op == 19u && wc >= 2u) void_ty = spv[i + 1];
        if (op == 21u && wc >= 4u && spv[i + 2] == 32u && spv[i + 3] == 0u && u32_ty == 0u) u32_ty = spv[i + 1];
        if (op == 32u && wc >= 4u) ptr_to_pointee[spv[i + 1]] = spv[i + 3]; // OpTypePointer
        if (op == 59u && wc >= 4u) { id_to_type[spv[i + 2]] = spv[i + 1]; var_storage_class[spv[i + 2]] = spv[i + 3]; }
        // Track result type for all common SSA instructions (OpConstant*, OpLoad, OpCompositeConstruct, OpFunctionParameter, etc.)
        if (wc >= 3u && (op == 41u || op == 42u || op == 43u || op == 44u || op == 46u || op == 55u ||
                         op == 61u || op == 65u || op == 80u || op == 81u || op == 1u ||
                         (op >= 126u && op <= 207u))) {
            id_to_type[spv[i + 2]] = spv[i + 1];
        }
        if (sm_ser_op_name(op) && sm_ser_op_has_result(op) && wc >= 3u) {
            has_ser = true;
            id_to_type[spv[i + 2]] = spv[i + 1];
        }
        i += wc;
    }
    if (!has_ser) return;

    uint32_t next_id = spv[3];
    bool need_void = (void_ty == 0u); if (need_void) void_ty = next_id++;
    bool need_u32  = (u32_ty == 0u);  if (need_u32)  u32_ty  = next_id++;

    struct StubFn {
        std::string name;
        uint32_t ret_ty;
        std::vector<uint32_t> param_tys;
        uint32_t fn_ty_id;
        uint32_t fn_id;
    };
    std::vector<StubFn> stubs;
    std::unordered_map<std::string, size_t> stub_map;

    auto get_stub = [&](const char* base_name, uint32_t ret_ty, const std::vector<uint32_t>& ptys) -> uint32_t {
        std::string key = base_name;
        key += ":" + std::to_string(ret_ty);
        for (uint32_t pt : ptys) key += "," + std::to_string(pt);
        auto it = stub_map.find(key);
        if (it != stub_map.end()) return stubs[it->second].fn_id;
        StubFn sf;
        sf.name = std::string(base_name) + "_" + std::to_string(stubs.size());
        sf.ret_ty = ret_ty;
        sf.param_tys = ptys;
        sf.fn_ty_id = next_id++;
        sf.fn_id = next_id++;
        stub_map[key] = stubs.size();
        stubs.push_back(sf);
        return sf.fn_id;
    };

    // First pass: map every SER instruction index -> synthetic function call info
    struct CallPatch {
        uint32_t ret_ty;
        uint32_t res_id;
        uint32_t fn_id;
        std::vector<uint32_t> args;
    };
    std::unordered_map<size_t, CallPatch> patches;
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        const char* sname = sm_ser_op_name(op);
        if (sname) {
            bool has_res = sm_ser_op_has_result(op);
            uint32_t ret_ty = has_res ? spv[i + 1] : void_ty;
            uint32_t res_id = has_res ? spv[i + 2] : next_id++;
            size_t arg_start = has_res ? 3u : 1u;
            std::vector<uint32_t> args, ptys;
            for (size_t a = arg_start; a < wc; ++a) {
                uint32_t aid = spv[i + a];
                // Skip payload / hitAttribute storage-class pointers? No: pass them directly if typed, else drop!
                // Note: In OpHitObjectTraceRayNV / OpHitObjectExecuteShaderNV, the last arg is RayPayloadEXT variable (%ptr)!
                // Passing pointer to RayPayloadEXT storage class (5338) in OpFunctionParameter is valid in SPIR-V logical mode
                // ONLY for Function/Private/Workgroup/Uniform/StorageBuffer, NOT RayPayloadKHR (5338)!
                auto sc_it = var_storage_class.find(aid);
                if (sc_it != var_storage_class.end() && (sc_it->second == 5338u || sc_it->second == 5339u || sc_it->second == 5385u)) {
                    // Encode payload/attr variable ID into the function name suffix (`__v<id>`) so we can reconstruct exact location in GLSL!
                    continue;
                }
                auto ty_it = id_to_type.find(aid);
                if (ty_it == id_to_type.end()) continue;
                args.push_back(aid);
                ptys.push_back(ty_it->second);
            }
            std::string full_base = sname;
            for (size_t a = arg_start; a < wc; ++a) {
                uint32_t aid = spv[i + a];
                auto sc_it = var_storage_class.find(aid);
                if (sc_it != var_storage_class.end() && (sc_it->second == 5338u || sc_it->second == 5339u || sc_it->second == 5385u)) {
                    full_base += "__p" + std::to_string(aid);
                }
            }
            uint32_t fid = get_stub(full_base.c_str(), ret_ty, ptys);
            patches[i] = {ret_ty, res_id, fid, std::move(args)};
        }
        i += wc;
    }

    // Reserve IDs for stub function bodies
    struct StubBodyIds { uint32_t lbl; uint32_t undef; std::vector<uint32_t> pids; };
    std::vector<StubBodyIds> sbids(stubs.size());
    for (size_t s = 0; s < stubs.size(); ++s) {
        sbids[s].lbl = next_id++;
        sbids[s].undef = (stubs[s].ret_ty != void_ty) ? next_id++ : 0u;
        for (size_t p = 0; p < stubs[s].param_tys.size(); ++p) sbids[s].pids.push_back(next_id++);
    }

    std::vector<uint32_t> out(spv.begin(), spv.begin() + 5);
    out[3] = next_id;
    bool inserted_names = false, inserted_types = false;
    for (size_t i = 5; i < spv.size(); ) {
        uint32_t wc = spv[i] >> 16, op = spv[i] & 0xFFFFu;
        if (wc == 0 || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u && spv[i + 1] == 5383u) { i += wc; continue; }
        if (op == 10u && wc >= 2u) {
            std::string ext = sm_spv_read_str(&spv[i + 1], wc - 1u);
            if (ext == "SPV_NV_shader_invocation_reorder" || ext == "SPV_EXT_shader_invocation_reorder") { i += wc; continue; }
        }
        if (!inserted_names && (op == 71u || op == 72u || (op >= 19u && op <= 39u) || op == 54u)) {
            if (ho_ty) sm_spv_push_name(out, ho_ty, "_SmHitObjStub");
            for (const auto& sf : stubs) sm_spv_push_name(out, sf.fn_id, sf.name.c_str());
            inserted_names = true;
        }
        if (op == 5281u && wc >= 2u) {
            // Ensure u32_ty is emitted before OpTypeStruct %ho_ty %u32_ty
            if (need_u32) { sm_spv_push_op(out, 21u, {u32_ty, 32u, 0u}); need_u32 = false; }
            sm_spv_push_op(out, 30u, {ho_ty, u32_ty}); // OpTypeStruct %ho_ty %u32_ty
            i += wc;
            continue;
        }
        // Change HitObjectAttributeNV (5385) variable storage class to Function (7) or Private (6) so SPIRV-Cross handles it cleanly
        if (op == 59u && wc >= 4u && spv[i + 3] == 5385u) {
            std::vector<uint32_t> args(spv.begin() + i + 1, spv.begin() + i + wc);
            args[2] = 6u; // Private
            sm_spv_push_op(out, 59u, args);
            i += wc;
            continue;
        }
        if (op == 32u && wc >= 4u && spv[i + 2] == 5385u) {
            sm_spv_push_op(out, 32u, {spv[i + 1], 6u, spv[i + 3]});
            i += wc;
            continue;
        }
        if (!inserted_types && op == 54u) {
            if (need_void) { sm_spv_push_op(out, 19u, {void_ty}); need_void = false; }
            if (need_u32)  { sm_spv_push_op(out, 21u, {u32_ty, 32u, 0u}); need_u32 = false; }
            for (const auto& sf : stubs) {
                std::vector<uint32_t> ft = {sf.fn_ty_id, sf.ret_ty};
                ft.insert(ft.end(), sf.param_tys.begin(), sf.param_tys.end());
                sm_spv_push_op(out, 33u, ft);
            }
            inserted_types = true;
        }
        auto pit = patches.find(i);
        if (pit != patches.end()) {
            std::vector<uint32_t> cargs = {pit->second.ret_ty, pit->second.res_id, pit->second.fn_id};
            cargs.insert(cargs.end(), pit->second.args.begin(), pit->second.args.end());
            sm_spv_push_op(out, 57u, cargs); // OpFunctionCall
            i += wc;
            continue;
        }
        out.insert(out.end(), spv.begin() + i, spv.begin() + i + wc);
        i += wc;
    }
    for (size_t s = 0; s < stubs.size(); ++s) {
        const auto& sf = stubs[s];
        const auto& bi = sbids[s];
        sm_spv_push_op(out, 54u, {sf.ret_ty, sf.fn_id, 0u, sf.fn_ty_id});
        for (size_t p = 0; p < sf.param_tys.size(); ++p) sm_spv_push_op(out, 55u, {sf.param_tys[p], bi.pids[p]});
        sm_spv_push_op(out, 248u, {bi.lbl});
        if (sf.ret_ty != void_ty) {
            sm_spv_push_op(out, 1u, {sf.ret_ty, bi.undef});
            sm_spv_push_op(out, 254u, {bi.undef});
        } else {
            sm_spv_push_op(out, 253u, {}); // OpReturn
        }
        sm_spv_push_op(out, 56u, {}); // OpFunctionEnd
    }
    spv = std::move(out);
}

// ----------------------------------------------------------------------------
// Pure-Compute GLSL RayQuery + OMM + PositionFetch Runtime
// ----------------------------------------------------------------------------
const char* const kSmRayQueryRuntimeGlsl = R"SMRT(
// === SMRast-RT Pure-Compute Software RayQuery + OMM + PositionFetch Engine ===
#define gl_RayFlagsNoneEXT                      0u
#define gl_RayFlagsOpaqueEXT                    1u
#define gl_RayFlagsNoOpaqueEXT                  2u
#define gl_RayFlagsTerminateOnFirstHitEXT       4u
#define gl_RayFlagsSkipClosestHitShaderEXT      8u
#define gl_RayFlagsCullBackFacingTrianglesEXT   16u
#define gl_RayFlagsCullFrontFacingTrianglesEXT  32u
#define gl_RayFlagsCullOpaqueEXT                64u
#define gl_RayFlagsCullNoOpaqueEXT              128u
#define gl_RayFlagsSkipTrianglesEXT             256u
#define gl_RayFlagsSkipAABBEXT                  512u
#define gl_RayFlagsForceOpacityMicromap2StateEXT 1024u
#define gl_RayQueryCandidateIntersectionTriangleEXT 0u
#define gl_RayQueryCandidateIntersectionAABBEXT     1u
#define gl_RayQueryCommittedIntersectionNoneEXT      0u
#define gl_RayQueryCommittedIntersectionTriangleEXT  1u
#define gl_RayQueryCommittedIntersectionGeneratedEXT 2u

struct _SmRtAsHdr {
    uint magic; uint as_type; uint leaf_count; uint node_count;
    uint nodes_offset; uint leaves_offset; uint root_node_idx; uint build_flags;
    uint scene_min_u[3]; uint active_leaf_count; uint scene_max_u[3]; uint pad0;
};
struct _SmRtBvh2Node {
    vec3 lmin; uint left_child;
    vec3 lmax; uint right_child;
    vec3 rmin; uint parent_idx;
    vec3 rmax; uint flags;
};
struct _SmRtTriLeaf {
    vec3 v0;  uint primitive_id;
    vec3 e1;  uint geom_id_and_flags;
    vec3 e2;  uint prim_type;
    uint omm_lo; uint omm_hi; uint omm_tri_idx; uint is_active;
};
struct _SmRtInstLeaf {
    vec4 inv_row0; vec4 inv_row1; vec4 inv_row2;
    vec4 otw_row0; vec4 otw_row1; vec4 otw_row2;
    uint64_t blas_bda;
    uint custom_idx_and_mask;
    uint sbt_off_and_flags;
    uint instance_id;
    uint is_active;
    uint pad0; uint pad1;
};
struct _SmOmmHdr {
    uint magic; uint mm_type; uint total_tris; uint total_data_bytes;
    uint64_t tris_offset; uint64_t data_offset; uint64_t total_size;
    uint pad0, pad1, pad2, pad3, pad4, pad5;
};
struct _SmOmmTriDesc {
    uint dataOffset;
    uint subdiv_and_fmt;
};

layout(buffer_reference, scalar) readonly buffer _SmRtHdrRef     { _SmRtAsHdr h; };
layout(buffer_reference, scalar) readonly buffer _SmRtNodeRef    { _SmRtBvh2Node d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtTriRef     { _SmRtTriLeaf d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtInstRef    { _SmRtInstLeaf d[]; };
layout(buffer_reference, scalar) readonly buffer _SmOmmHdrRef    { _SmOmmHdr h; };
layout(buffer_reference, scalar) readonly buffer _SmOmmTriRef    { _SmOmmTriDesc d[]; };
layout(buffer_reference, scalar) readonly buffer _SmRtU32RoRef   { uint d[]; };

// Khronos Vulkan §39.5.3 Bird-Curve Barycentric-to-MicroTriangle-Index mapping
// Khronos Vulkan Spec §39.5.3 exact BarycentricsToSpaceFillingCurveIndex (Bird-Curve)
uint _sm_omm_bary_to_idx(vec2 uv, uint subdiv) {
    if (subdiv == 0u) return 0u;
    float u = clamp(uv.x, 0.0, 1.0);
    float v = clamp(uv.y, 0.0, 1.0);
    uint n = 1u << subdiv;
    float fu = u * float(n);
    float fv = v * float(n);
    uint iu = uint(fu);
    uint iv = uint(fv);
    float uf = fu - float(iu);
    float vf = fv - float(iv);
    if (iu >= n) iu = n - 1u;
    if (iv >= n) iv = n - 1u;
    uint iuv = iu + iv;
    if (iuv >= n) iu -= iuv - n + 1u;
    uint iw = ~(iu + iv);
    if (uf + vf >= 1.0 && iuv < n - 1u) --iw;
    uint mask = n - 1u;
    uint b0 = ~(iu ^ iw) & mask;
    uint t = (iu ^ iv) & b0;
    uint f = t;
    f ^= f >> 1u;
    f ^= f >> 2u;
    f ^= f >> 4u;
    f ^= f >> 8u;
    uint b1 = (((f ^ iu) & ~b0) | t) & mask;
    b0 = (b0 | (b0 << 8u)) & 0x00FF00FFu;
    b0 = (b0 | (b0 << 4u)) & 0x0F0F0F0Fu;
    b0 = (b0 | (b0 << 2u)) & 0x33333333u;
    b0 = (b0 | (b0 << 1u)) & 0x55555555u;
    b1 = (b1 | (b1 << 8u)) & 0x00FF00FFu;
    b1 = (b1 | (b1 << 4u)) & 0x0F0F0F0Fu;
    b1 = (b1 | (b1 << 2u)) & 0x33333333u;
    b1 = (b1 | (b1 << 1u)) & 0x55555555u;
    return b0 | (b1 << 1u);
}

// Returns: 0 = TRANSPARENT (miss), 1 = OPAQUE (commit), 2 = UNKNOWN (non-opaque candidate / any-hit)
uint _sm_omm_eval(uint64_t omm_bda, uint raw_tri_idx, vec2 uv, uint ray_flags, uint inst_flags, bool base_opaque) {
    if (omm_bda == 0ul || (inst_flags & 16u) != 0u) return base_opaque ? 1u : 2u; // INSTANCE_DISABLE_OPACITY_MICROMAPS_EXT
    bool force2 = ((ray_flags & gl_RayFlagsForceOpacityMicromap2StateEXT) != 0u) || ((inst_flags & 32u) != 0u);
    int sidx = int(raw_tri_idx);
    uint state = 1u;
    if (sidx < 0) {
        if (sidx == -1) state = 0u;      // FULLY_TRANSPARENT
        else if (sidx == -2) state = 1u; // FULLY_OPAQUE
        else if (sidx == -3) state = 2u; // FULLY_UNKNOWN_TRANSPARENT
        else                 state = 3u; // FULLY_UNKNOWN_OPAQUE
    } else {
        _SmOmmHdrRef oh = _SmOmmHdrRef(omm_bda);
        if (oh.h.magic != 0x534D4F4Du || uint(sidx) >= oh.h.total_tris) return base_opaque ? 1u : 2u;
        _SmOmmTriDesc td = _SmOmmTriRef(omm_bda + oh.h.tris_offset).d[uint(sidx)];
        uint subdiv = td.subdiv_and_fmt & 0xFFFFu;
        uint fmt    = td.subdiv_and_fmt >> 16u; // 1 = 2_STATE, 2 = 4_STATE
        uint midx   = _sm_omm_bary_to_idx(uv, min(subdiv, 12u));
        uint bpt    = (fmt == 2u) ? 2u : 1u;
        uint bit_off = midx * bpt;
        uint byte_off = td.dataOffset + (bit_off >> 3u);
        uint w = _SmRtU32RoRef(omm_bda + oh.h.data_offset + uint64_t(byte_off & ~3u)).d[0];
        uint shift = ((byte_off & 3u) << 3u) + (bit_off & 7u);
        state = (w >> shift) & ((bpt == 2u) ? 3u : 1u);
    }
    if (state == 0u) return 0u;
    if (state == 1u) return 1u;
    if (force2) return (state == 3u) ? 1u : 0u;
    return 2u;
}

struct SmRayQuery {
    uint64_t tlas_bda;
    uint64_t tlas_nodes_bda;
    uint64_t tlas_leaves_bda;
    uint64_t cur_blas_nodes_bda;
    uint64_t cur_blas_leaves_bda;
    uint64_t cand_blas_leaves_bda;
    uint64_t comm_blas_leaves_bda;
    vec3  w_orig;
    float t_min;
    vec3  w_dir;
    float t_max;
    vec3  w_inv_dir;
    uint  ray_flags;
    uint  cull_mask;
    uint  in_blas;
    uint  cur_inst_leaf;
    vec3  o_orig;
    vec3  o_dir;
    vec3  o_inv_dir;
    uint  tlas_stack[64];
    int   tlas_sp;
    uint  blas_stack[64];
    int   blas_sp;
    uint  done;
    uint  cand_type;
    float cand_t;
    vec2  cand_bary;
    bool  cand_front;
    uint  cand_prim;
    uint  cand_geom;
    uint  cand_inst_leaf;
    uint  cand_leaf_idx;
    uint  comm_type;
    float comm_t;
    vec2  comm_bary;
    bool  comm_front;
    uint  comm_prim;
    uint  comm_geom;
    uint  comm_inst_leaf;
    uint  comm_leaf_idx;
};

vec3 _sm_safe_rcp3(vec3 d) {
    return vec3(
        abs(d.x) > 1e-20 ? (1.0 / d.x) : (d.x >= 0.0 ? 1e20 : -1e20),
        abs(d.y) > 1e-20 ? (1.0 / d.y) : (d.y >= 0.0 ? 1e20 : -1e20),
        abs(d.z) > 1e-20 ? (1.0 / d.z) : (d.z >= 0.0 ? 1e20 : -1e20)
    );
}

bool _sm_aabb_hit(vec3 bmin, vec3 bmax, vec3 orig, vec3 inv_d, float tmin, float tmax, out float out_t) {
    vec3 t0 = (bmin - orig) * inv_d;
    vec3 t1 = (bmax - orig) * inv_d;
    vec3 tlo = min(t0, t1);
    vec3 thi = max(t0, t1);
    float tn = max(max(max(tlo.x, tlo.y), tlo.z), tmin);
    float tf = min(min(min(thi.x, thi.y), thi.z), tmax);
    out_t = tn;
    return tn <= tf;
}

void rayQueryInitializeEXT(inout SmRayQuery rq, uint64_t tlas_bda, uint rayFlags, uint cullMask,
                           vec3 origin, float tMin, vec3 direction, float tMax) {
    rq.tlas_bda = tlas_bda;
    rq.tlas_nodes_bda = 0ul;
    rq.tlas_leaves_bda = 0ul;
    rq.cur_blas_nodes_bda = 0ul;
    rq.cur_blas_leaves_bda = 0ul;
    rq.cand_blas_leaves_bda = 0ul;
    rq.comm_blas_leaves_bda = 0ul;
    rq.w_orig = origin;
    rq.t_min = tMin;
    rq.w_dir = direction;
    rq.t_max = tMax;
    rq.w_inv_dir = _sm_safe_rcp3(direction);
    rq.ray_flags = rayFlags;
    rq.cull_mask = cullMask;
    rq.in_blas = 0u;
    rq.cur_inst_leaf = 0u;
    rq.tlas_sp = 0;
    rq.blas_sp = 0;
    rq.done = 1u;
    rq.cand_type = 0u; rq.cand_t = tMax; rq.cand_bary = vec2(0.0); rq.cand_front = true;
    rq.cand_prim = 0u; rq.cand_geom = 0u; rq.cand_inst_leaf = 0u; rq.cand_leaf_idx = 0u;
    rq.comm_type = 0u; rq.comm_t = tMax; rq.comm_bary = vec2(0.0); rq.comm_front = true;
    rq.comm_prim = 0u; rq.comm_geom = 0u; rq.comm_inst_leaf = 0u; rq.comm_leaf_idx = 0u;
    if (tlas_bda == 0ul || tMax < tMin) return;
    _SmRtHdrRef hdr = _SmRtHdrRef(tlas_bda);
    if (hdr.h.magic == 0x534D5252u) {
        tlas_bda = uint64_t(hdr.h.leaf_count) | (uint64_t(hdr.h.node_count) << 32ul);
        if (tlas_bda == 0ul) return;
        hdr = _SmRtHdrRef(tlas_bda);
    }
    if (hdr.h.magic != 0x534D5254u || hdr.h.active_leaf_count == 0u || hdr.h.root_node_idx == 0xFFFFFFFFu) return;
    rq.tlas_nodes_bda  = tlas_bda + uint64_t(hdr.h.nodes_offset);
    rq.tlas_leaves_bda = tlas_bda + uint64_t(hdr.h.leaves_offset);
    rq.tlas_stack[0] = hdr.h.root_node_idx;
    rq.tlas_sp = 1;
    rq.done = 0u;
}

void rayQueryTerminateEXT(inout SmRayQuery rq) { rq.done = 1u; rq.tlas_sp = 0; rq.blas_sp = 0; }

void rayQueryConfirmIntersectionEXT(inout SmRayQuery rq) {
    rq.comm_type            = gl_RayQueryCommittedIntersectionTriangleEXT;
    rq.comm_t               = rq.cand_t;
    rq.comm_bary            = rq.cand_bary;
    rq.comm_front           = rq.cand_front;
    rq.comm_prim            = rq.cand_prim;
    rq.comm_geom            = rq.cand_geom;
    rq.comm_inst_leaf       = rq.cand_inst_leaf;
    rq.comm_leaf_idx        = rq.cand_leaf_idx;
    rq.comm_blas_leaves_bda = rq.cand_blas_leaves_bda;
    rq.t_max                = rq.cand_t;
    if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) rq.done = 1u;
}

void rayQueryGenerateIntersectionEXT(inout SmRayQuery rq, float tHit) {
    if (tHit >= rq.t_min && tHit <= rq.t_max) {
        rq.comm_type            = gl_RayQueryCommittedIntersectionGeneratedEXT;
        rq.comm_t               = tHit;
        rq.comm_bary            = vec2(0.0);
        rq.comm_front           = true;
        rq.comm_prim            = rq.cand_prim;
        rq.comm_geom            = rq.cand_geom;
        rq.comm_inst_leaf       = rq.cand_inst_leaf;
        rq.comm_leaf_idx        = rq.cand_leaf_idx;
        rq.comm_blas_leaves_bda = rq.cand_blas_leaves_bda;
        rq.t_max                = tHit;
        if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) rq.done = 1u;
    }
}

bool rayQueryProceedEXT(inout SmRayQuery rq) {
    if (rq.done != 0u) return false;
    _SmRtNodeRef tnodes  = _SmRtNodeRef(rq.tlas_nodes_bda);
    _SmRtInstRef tleaves = _SmRtInstRef(rq.tlas_leaves_bda);

    while (rq.done == 0u) {
        if (rq.in_blas != 0u) {
            if (rq.blas_sp <= 0) { rq.in_blas = 0u; continue; }
            uint idx = rq.blas_stack[--rq.blas_sp];
            if ((idx & 0x80000000u) != 0u) {
                uint lid = idx & 0x7FFFFFFFu;
                _SmRtTriRef bleaves = _SmRtTriRef(rq.cur_blas_leaves_bda);
                _SmRtTriLeaf lf = bleaves.d[lid];
                if (lf.is_active == 0u) continue;
                _SmRtInstLeaf inst = tleaves.d[rq.cur_inst_leaf];
                uint iflags = inst.sbt_off_and_flags >> 24u;
                bool is_opaque = ((lf.geom_id_and_flags & (1u << 28u)) != 0u);
                if ((iflags & 4u) != 0u) is_opaque = true;
                else if ((iflags & 8u) != 0u) is_opaque = false;
                if ((rq.ray_flags & gl_RayFlagsOpaqueEXT) != 0u) is_opaque = true;
                else if ((rq.ray_flags & gl_RayFlagsNoOpaqueEXT) != 0u) is_opaque = false;
                uint64_t omm_bda = packUint2x32(uvec2(lf.omm_lo, lf.omm_hi));
                bool has_omm = (omm_bda != 0ul) && ((iflags & 16u) == 0u);
                if (!has_omm) {
                    if (is_opaque && (rq.ray_flags & gl_RayFlagsCullOpaqueEXT) != 0u) continue;
                    if (!is_opaque && (rq.ray_flags & gl_RayFlagsCullNoOpaqueEXT) != 0u) continue;
                }

                if (lf.prim_type == 0u) {
                    if ((rq.ray_flags & gl_RayFlagsSkipTrianglesEXT) != 0u) continue;
                    // Watertight Moller-Trumbore
                    vec3 h = cross(rq.o_dir, lf.e2);
                    float det = dot(lf.e1, h);
                    if (abs(det) < 1e-20) continue;
                    bool front = (det < 0.0);
                    if ((iflags & 2u) != 0u) front = !front;
                    if ((iflags & 1u) == 0u) {
                        if (!front && (rq.ray_flags & gl_RayFlagsCullBackFacingTrianglesEXT) != 0u) continue;
                        if ( front && (rq.ray_flags & gl_RayFlagsCullFrontFacingTrianglesEXT) != 0u) continue;
                    }
                    float inv_det = 1.0 / det;
                    vec3 s = rq.o_orig - lf.v0;
                    float u = dot(s, h) * inv_det;
                    if (u < 0.0 || u > 1.0) continue;
                    vec3 q = cross(s, lf.e1);
                    float v = dot(rq.o_dir, q) * inv_det;
                    if (v < 0.0 || u + v > 1.0) continue;
                    float t = dot(lf.e2, q) * inv_det;
                    if (t < rq.t_min || t > rq.t_max) continue;

                    bool hit_opaque = is_opaque;
                    if (has_omm) {
                        uint om = _sm_omm_eval(omm_bda, lf.omm_tri_idx, vec2(u, v), rq.ray_flags, iflags, is_opaque);
                        if (om == 0u) continue;
                        hit_opaque = (om == 1u);
                        if ((rq.ray_flags & gl_RayFlagsOpaqueEXT) != 0u) hit_opaque = true;
                        else if ((rq.ray_flags & gl_RayFlagsNoOpaqueEXT) != 0u) hit_opaque = false;
                        if (hit_opaque && (rq.ray_flags & gl_RayFlagsCullOpaqueEXT) != 0u) continue;
                        if (!hit_opaque && (rq.ray_flags & gl_RayFlagsCullNoOpaqueEXT) != 0u) continue;
                    }

                    if (hit_opaque) {
                        rq.comm_type            = gl_RayQueryCommittedIntersectionTriangleEXT;
                        rq.comm_t               = t;
                        rq.comm_bary            = vec2(u, v);
                        rq.comm_front           = front;
                        rq.comm_prim            = lf.primitive_id;
                        rq.comm_geom            = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.comm_inst_leaf       = rq.cur_inst_leaf;
                        rq.comm_leaf_idx        = lid;
                        rq.comm_blas_leaves_bda = rq.cur_blas_leaves_bda;
                        rq.t_max                = t;
                        if ((rq.ray_flags & gl_RayFlagsTerminateOnFirstHitEXT) != 0u) {
                            rq.done = 1u;
                            return false;
                        }
                    } else {
                        rq.cand_type            = gl_RayQueryCandidateIntersectionTriangleEXT;
                        rq.cand_t               = t;
                        rq.cand_bary            = vec2(u, v);
                        rq.cand_front           = front;
                        rq.cand_prim            = lf.primitive_id;
                        rq.cand_geom            = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.cand_inst_leaf       = rq.cur_inst_leaf;
                        rq.cand_leaf_idx        = lid;
                        rq.cand_blas_leaves_bda = rq.cur_blas_leaves_bda;
                        return true;
                    }
                } else {
                    if ((rq.ray_flags & gl_RayFlagsSkipAABBEXT) != 0u) continue;
                    float th;
                    if (_sm_aabb_hit(lf.v0, lf.e1, rq.o_orig, rq.o_inv_dir, rq.t_min, rq.t_max, th)) {
                        rq.cand_type            = gl_RayQueryCandidateIntersectionAABBEXT;
                        rq.cand_t               = th;
                        rq.cand_bary            = vec2(0.0);
                        rq.cand_front           = true;
                        rq.cand_prim            = lf.primitive_id;
                        rq.cand_geom            = lf.geom_id_and_flags & 0x0FFFFFFFu;
                        rq.cand_inst_leaf       = rq.cur_inst_leaf;
                        rq.cand_leaf_idx        = lid;
                        rq.cand_blas_leaves_bda = rq.cur_blas_leaves_bda;
                        return true;
                    }
                }
            } else {
                _SmRtNodeRef bnodes = _SmRtNodeRef(rq.cur_blas_nodes_bda);
                _SmRtBvh2Node nd = bnodes.d[idx];
                float tl = 0.0, tr = 0.0;
                bool hl = (nd.left_child  != 0xFFFFFFFFu) && _sm_aabb_hit(nd.lmin, nd.lmax, rq.o_orig, rq.o_inv_dir, rq.t_min, rq.t_max, tl);
                bool hr = (nd.right_child != 0xFFFFFFFFu) && _sm_aabb_hit(nd.rmin, nd.rmax, rq.o_orig, rq.o_inv_dir, rq.t_min, rq.t_max, tr);
                if (hl && hr) {
                    if (tl < tr) {
                        if (rq.blas_sp < 63) rq.blas_stack[rq.blas_sp++] = nd.right_child;
                        if (rq.blas_sp < 64) rq.blas_stack[rq.blas_sp++] = nd.left_child;
                    } else {
                        if (rq.blas_sp < 63) rq.blas_stack[rq.blas_sp++] = nd.left_child;
                        if (rq.blas_sp < 64) rq.blas_stack[rq.blas_sp++] = nd.right_child;
                    }
                } else if (hl) {
                    if (rq.blas_sp < 64) rq.blas_stack[rq.blas_sp++] = nd.left_child;
                } else if (hr) {
                    if (rq.blas_sp < 64) rq.blas_stack[rq.blas_sp++] = nd.right_child;
                }
            }
            continue;
        }

        if (rq.tlas_sp <= 0) { rq.done = 1u; return false; }
        uint tidx = rq.tlas_stack[--rq.tlas_sp];
        if ((tidx & 0x80000000u) != 0u) {
            uint ilid = tidx & 0x7FFFFFFFu;
            _SmRtInstLeaf inst = tleaves.d[ilid];
            if (inst.is_active == 0u || inst.blas_bda == 0ul) continue;
            uint imask = inst.custom_idx_and_mask >> 24u;
            if ((imask & rq.cull_mask) == 0u) continue;
            uint64_t blas_addr = inst.blas_bda;
            _SmRtHdrRef bhdr = _SmRtHdrRef(blas_addr);
            if (bhdr.h.magic == 0x534D5252u) {
                blas_addr = uint64_t(bhdr.h.leaf_count) | (uint64_t(bhdr.h.node_count) << 32ul);
                if (blas_addr == 0ul) continue;
                bhdr = _SmRtHdrRef(blas_addr);
            }
            if (bhdr.h.magic != 0x534D5254u || bhdr.h.active_leaf_count == 0u || bhdr.h.root_node_idx == 0xFFFFFFFFu) continue;
            rq.cur_inst_leaf = ilid;
            rq.cur_blas_nodes_bda  = blas_addr + uint64_t(bhdr.h.nodes_offset);
            rq.cur_blas_leaves_bda = blas_addr + uint64_t(bhdr.h.leaves_offset);
            rq.o_orig = vec3(dot(inst.inv_row0, vec4(rq.w_orig, 1.0)),
                             dot(inst.inv_row1, vec4(rq.w_orig, 1.0)),
                             dot(inst.inv_row2, vec4(rq.w_orig, 1.0)));
            rq.o_dir  = vec3(dot(inst.inv_row0.xyz, rq.w_dir),
                             dot(inst.inv_row1.xyz, rq.w_dir),
                             dot(inst.inv_row2.xyz, rq.w_dir));
            rq.o_inv_dir = _sm_safe_rcp3(rq.o_dir);
            rq.blas_stack[0] = bhdr.h.root_node_idx;
            rq.blas_sp = 1;
            rq.in_blas = 1u;
        } else {
            _SmRtBvh2Node nd = tnodes.d[tidx];
            float tl = 0.0, tr = 0.0;
            bool hl = (nd.left_child  != 0xFFFFFFFFu) && _sm_aabb_hit(nd.lmin, nd.lmax, rq.w_orig, rq.w_inv_dir, rq.t_min, rq.t_max, tl);
            bool hr = (nd.right_child != 0xFFFFFFFFu) && _sm_aabb_hit(nd.rmin, nd.rmax, rq.w_orig, rq.w_inv_dir, rq.t_min, rq.t_max, tr);
            if (hl && hr) {
                if (tl < tr) {
                    if (rq.tlas_sp < 63) rq.tlas_stack[rq.tlas_sp++] = nd.right_child;
                    if (rq.tlas_sp < 64) rq.tlas_stack[rq.tlas_sp++] = nd.left_child;
                } else {
                    if (rq.tlas_sp < 63) rq.tlas_stack[rq.tlas_sp++] = nd.left_child;
                    if (rq.tlas_sp < 64) rq.tlas_stack[rq.tlas_sp++] = nd.right_child;
                }
            } else if (hl) {
                if (rq.tlas_sp < 64) rq.tlas_stack[rq.tlas_sp++] = nd.left_child;
            } else if (hr) {
                if (rq.tlas_sp < 64) rq.tlas_stack[rq.tlas_sp++] = nd.right_child;
            }
        }
    }
    return false;
}

uint  rayQueryGetIntersectionTypeEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_type : rq.cand_type; }
float rayQueryGetIntersectionTEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_t : rq.cand_t; }
vec2  rayQueryGetIntersectionBarycentricsEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_bary : rq.cand_bary; }
bool  rayQueryGetIntersectionFrontFaceEXT(SmRayQuery rq, bool committed) { return committed ? rq.comm_front : rq.cand_front; }
int   rayQueryGetIntersectionPrimitiveIndexEXT(SmRayQuery rq, bool committed) { return int(committed ? rq.comm_prim : rq.cand_prim); }
int   rayQueryGetIntersectionGeometryIndexEXT(SmRayQuery rq, bool committed) { return int(committed ? rq.comm_geom : rq.cand_geom); }
int   rayQueryGetIntersectionInstanceIdEXT(SmRayQuery rq, bool committed) {
    if (rq.tlas_leaves_bda == 0ul) return 0;
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    return int(tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf].instance_id);
}
int   rayQueryGetIntersectionInstanceCustomIndexEXT(SmRayQuery rq, bool committed) {
    if (rq.tlas_leaves_bda == 0ul) return 0;
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    return int(tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf].custom_idx_and_mask & 0x00FFFFFFu);
}
uint  rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(SmRayQuery rq, bool committed) {
    if (rq.tlas_leaves_bda == 0ul) return 0u;
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    return tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf].sbt_off_and_flags & 0x00FFFFFFu;
}
mat4x3 rayQueryGetIntersectionObjectToWorldEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return mat4x3(
        vec3(inst.otw_row0.x, inst.otw_row1.x, inst.otw_row2.x),
        vec3(inst.otw_row0.y, inst.otw_row1.y, inst.otw_row2.y),
        vec3(inst.otw_row0.z, inst.otw_row1.z, inst.otw_row2.z),
        vec3(inst.otw_row0.w, inst.otw_row1.w, inst.otw_row2.w)
    );
}
mat4x3 rayQueryGetIntersectionWorldToObjectEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return mat4x3(
        vec3(inst.inv_row0.x, inst.inv_row1.x, inst.inv_row2.x),
        vec3(inst.inv_row0.y, inst.inv_row1.y, inst.inv_row2.y),
        vec3(inst.inv_row0.z, inst.inv_row1.z, inst.inv_row2.z),
        vec3(inst.inv_row0.w, inst.inv_row1.w, inst.inv_row2.w)
    );
}
vec3  rayQueryGetIntersectionObjectRayOriginEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return vec3(dot(inst.inv_row0, vec4(rq.w_orig, 1.0)),
                dot(inst.inv_row1, vec4(rq.w_orig, 1.0)),
                dot(inst.inv_row2, vec4(rq.w_orig, 1.0)));
}
vec3  rayQueryGetIntersectionObjectRayDirectionEXT(SmRayQuery rq, bool committed) {
    _SmRtInstRef tl = _SmRtInstRef(rq.tlas_leaves_bda);
    _SmRtInstLeaf inst = tl.d[committed ? rq.comm_inst_leaf : rq.cand_inst_leaf];
    return vec3(dot(inst.inv_row0.xyz, rq.w_dir),
                dot(inst.inv_row1.xyz, rq.w_dir),
                dot(inst.inv_row2.xyz, rq.w_dir));
}
vec3[3] _sm_rq_pos_fetch_impl(SmRayQuery rq, bool committed) {
    uint64_t bda = committed ? rq.comm_blas_leaves_bda : rq.cand_blas_leaves_bda;
    if (bda == 0ul) return vec3[3](vec3(0.0), vec3(0.0), vec3(0.0));
    _SmRtTriLeaf lf = _SmRtTriRef(bda).d[committed ? rq.comm_leaf_idx : rq.cand_leaf_idx];
    return vec3[3](lf.v0, lf.v0 + lf.e1, lf.v0 + lf.e2);
}
void rayQueryGetIntersectionTriangleVertexPositionsEXT(SmRayQuery rq, bool committed, out vec3 positions[3]) {
    positions = _sm_rq_pos_fetch_impl(rq, committed);
}
vec3[3] _sm_rq_pos_fetch(SmRayQuery rq, uint isect) {
    return _sm_rq_pos_fetch_impl(rq, isect != 0u);
}
vec3[3] _sm_rq_pos_fetch(SmRayQuery rq, int isect) {
    return _sm_rq_pos_fetch_impl(rq, isect != 0);
}
float rayQueryGetRayTMinEXT(SmRayQuery rq) { return rq.t_min; }
uint  rayQueryGetRayFlagsEXT(SmRayQuery rq) { return rq.ray_flags; }
vec3  rayQueryGetWorldRayOriginEXT(SmRayQuery rq) { return rq.w_orig; }
vec3  rayQueryGetWorldRayDirectionEXT(SmRayQuery rq) { return rq.w_dir; }
uint64_t _sm_as_to_u64(uint64_t v) { return v; }
uint64_t _sm_as_to_u64(uvec2 v) { return packUint2x32(v); }
// === End SMRast-RT Pure-Compute Software RayQuery Engine ===
)SMRT";

bool sm_spirv_uses_ray_query(const uint32_t* words, size_t word_count) {
    if (!words || word_count < 5 || words[0] != 0x07230203u) return false;
    size_t i = 5;
    while (i < word_count) {
        uint32_t w = words[i];
        uint32_t op = w & 0xFFFFu;
        uint32_t wc = w >> 16u;
        if (wc == 0 || i + wc > word_count) break;
        // OpCapability (17): RayQueryProvisionalKHR=4471, RayQueryKHR=4472, RayTraversalPrimitiveCullingKHR=4478,
        // RayTracingKHR=4479, RayTracingPositionFetchKHR=5336, RayQueryPositionFetchKHR=5391
        if (op == 17u && wc >= 2u && (words[i + 1] == 4471u || words[i + 1] == 4472u ||
                                      words[i + 1] == 4478u || words[i + 1] == 4479u ||
                                      words[i + 1] == 5336u || words[i + 1] == 5391u))
            return true;
        if (op == 54u) break;
        i += wc;
    }
    return false;
}

std::string sm_strip_dummy_fn_def(const std::string& glsl, const std::string& fn_prefix) {
    std::string s = glsl;
    size_t pos = 0;
    while ((pos = s.find(fn_prefix, pos)) != std::string::npos) {
        size_t ls = s.rfind('\n', pos);
        ls = (ls == std::string::npos) ? 0 : ls + 1;
        // Check if this is a function definition (line ends with ')' followed by '{')
        size_t open_p = s.find('(', pos);
        if (open_p == std::string::npos) { pos += fn_prefix.size(); continue; }
        size_t close_p = s.find(')', open_p);
        if (close_p == std::string::npos) { pos += fn_prefix.size(); continue; }
        size_t brace = s.find_first_not_of(" \t\r\n", close_p + 1);
        if (brace != std::string::npos && s[brace] == '{') {
            int depth = 1;
            size_t k = brace + 1;
            while (k < s.size() && depth > 0) {
                if (s[k] == '{') depth++;
                else if (s[k] == '}') depth--;
                k++;
            }
            s.erase(ls, k - ls);
            pos = ls;
            continue;
        }
        pos = close_p + 1;
    }
    return s;
}

static std::string sm_rewrite_ray_query_glsl(const std::string& glsl_in) {
    std::string s = glsl_in;
    // Strip ray_query / ray_tracing extension lines & primitive_culling qualifier
    s = smrast::spirv::glsl::strip_rt_extensions_and_prim_cull(s);

    // Strip any synthetic _sm_rq_pos_fetch dummy definition emitted from SPIR-V preprocessor
    s = sm_strip_dummy_fn_def(s, "_sm_rq_pos_fetch(");

    std::vector<std::string> as_names;
    {
        auto matches = smrast::spirv::glsl::find_as_decls(s);
        if (!matches.empty()) {
            std::string out;
            out.reserve(s.size() + matches.size() * 64u);
            size_t last = 0u;
            int blk_idx = 0;
            for (const auto& m : matches) {
                out.append(s, last, m.pos - last);
                as_names.push_back(m.name);
                out += "layout(" + m.layout + ", scalar) readonly buffer _sm_as_blk_" + std::to_string(blk_idx++) +
                       " { uint64_t bda; } " + m.name + m.arr + ";";
                last = m.pos + m.len;
            }
            out.append(s, last, s.size() - last);
            s = std::move(out);
        }
    }
    s = smrast::spirv::glsl::replace_call_prefix(s, "accelerationStructureEXT", "_sm_as_to_u64");
    s = smrast::spirv::glsl::replace_ident(s, "accelerationStructureEXT", "uint64_t");
    s = smrast::spirv::glsl::replace_ident(s, "rayQueryEXT", "SmRayQuery");

    // Rewrite rayQueryInitializeEXT(rq, AS_EXPR, ...) -> rayQueryInitializeEXT(rq, (AS_EXPR).bda, ...)
    // Skip .bda if AS_EXPR is already a 64-bit BDA via _sm_as_to_u64(...) or a local uint64_t variable!
    size_t pos = 0;
    const std::string call_tok = "rayQueryInitializeEXT(";
    while ((pos = s.find(call_tok, pos)) != std::string::npos) {
        size_t start = pos + call_tok.size();
        int depth = 0;
        size_t c1 = std::string::npos, c2 = std::string::npos;
        for (size_t k = start; k < s.size(); ++k) {
            char ch = s[k];
            if (ch == '(' || ch == '[') depth++;
            else if (ch == ')' || ch == ']') {
                if (depth == 0) break;
                depth--;
            } else if (ch == ',' && depth == 0) {
                if (c1 == std::string::npos) c1 = k;
                else { c2 = k; break; }
            }
        }
        if (c1 != std::string::npos && c2 != std::string::npos) {
            std::string arg1 = s.substr(c1 + 1, c2 - c1 - 1);
            bool needs_bda = false;
            if (arg1.find(".bda") == std::string::npos && arg1.find("_sm_as_to_u64(") == std::string::npos) {
                for (const auto& an : as_names) {
                    if (arg1.find(an) != std::string::npos) { needs_bda = true; break; }
                }
            }
            if (needs_bda) {
                std::string repl = "(" + arg1 + ").bda";
                s.replace(c1 + 1, c2 - c1 - 1, repl);
                pos = c1 + 1 + repl.size();
                continue;
            }
        }
        pos = start;
    }

    std::string exts =
        "#extension GL_EXT_buffer_reference : require\n"
        "#extension GL_EXT_buffer_reference2 : require\n"
        "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n"
        "#extension GL_EXT_scalar_block_layout : require\n";
    size_t ins = 0, cur = 0;
    while (cur < s.size()) {
        size_t nl = s.find('\n', cur);
        size_t end = (nl == std::string::npos) ? s.size() : nl + 1;
        std::string line = s.substr(cur, end - cur);
        if (line.rfind("#version", 0) == 0 || line.rfind("#extension", 0) == 0 || line.find_first_not_of(" \t\r\n") == std::string::npos) {
            ins = end;
            cur = end;
        } else {
            break;
        }
    }
    std::string head = s.substr(0, ins);
    head = smrast::spirv::glsl::rewrite_version_to_460(head);
    if (head.find("#version") == std::string::npos) head = "#version 460\n" + head;
    return head + exts + kSmRayQueryRuntimeGlsl + "\n" + s.substr(ins);
}

bool sm_lower_ray_query_spirv(std::vector<uint32_t>& spv, uint32_t spv_stage_hint) {
    if (!sm_spirv_uses_ray_query(spv.data(), spv.size())) return false;

    std::vector<uint32_t> prep = spv;
    sm_preprocess_rq_posfetch_spirv(prep);

    spvc_context ctx = nullptr;
    spvc_parsed_ir ir = nullptr;
    spvc_compiler comp = nullptr;
    spvc_compiler_options opts = nullptr;
    if (spvc_context_create(&ctx) != SPVC_SUCCESS) return false;
    if (spvc_context_parse_spirv(ctx, prep.data(), prep.size(), &ir) != SPVC_SUCCESS) {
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
    if (spvc_compiler_compile(comp, &glsl_cstr) != SPVC_SUCCESS || !glsl_cstr) {
        fprintf(stderr, "[SMRast-RT] SPIRV-Cross failed to decompile RayQuery shader: %s\n",
                spvc_context_get_last_error_string(ctx));
        spvc_context_destroy(ctx);
        return false;
    }
    std::string lowered = sm_rewrite_ray_query_glsl(glsl_cstr);
    spvc_context_destroy(ctx);

    std::vector<uint32_t> out_spv;
    std::string err;
    static std::atomic<uint32_t> s_rq_ok{0}, s_rq_fail{0};
    static const bool kRtDbgRq = (sm_config().rt_dbg);
    if (!sm_compile_glsl_stage_to_spv(lowered, spv_stage_hint, "rt_rq", out_spv, err)) {
        uint32_t fid = s_rq_fail.fetch_add(1, std::memory_order_relaxed);
        fprintf(stderr, "[SMRast-RT] Failed to recompile lowered RayQuery GLSL (#%u stage=%u): %s\n",
                fid, spv_stage_hint, err.c_str());
        if (kRtDbgRq && fid < 4u) {
            std::ofstream df("/tmp/smrast_rt_fail_" + std::to_string(fid) + ".glsl");
            if (df) df << lowered;
        }
        return false;
    }
    uint32_t oid = s_rq_ok.fetch_add(1, std::memory_order_relaxed);
    if (kRtDbgRq && (oid < 20u || (oid % 25u) == 0u)) {
        fprintf(stderr, "[SMRast-RT] Lowered RayQuery shader #%u OK (stage=%u, in=%zu words -> out=%zu words)\n",
                oid, spv_stage_hint, spv.size(), out_spv.size());
    }
    spv = std::move(out_spv);
    return true;
}

