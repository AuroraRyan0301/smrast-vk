#pragma once

// ============================================================================
// smrast_spirv_lower_internal.h — Shared Internal Helpers for SPIR-V Lowerers
// (spirv_lower.cpp, spirv_lower_geom.cpp, spirv_lower_frag.cpp)
// ============================================================================

#include "smrast_internal.h"
#include <spirv_cross/spirv_cross_c.h>
#include <shaderc/shaderc.h>
#if __has_include(<spirv-tools/optimizer.hpp>)
#include <spirv-tools/optimizer.hpp>
#define SM_HAS_SPV_OPT 1
#else
#define SM_HAS_SPV_OPT 0
#endif

#include <pthread.h>
#include <sstream>
#include <string>
#include <vector>

// Prevent Wine thread teardown (pthread_cancel -> __forced_unwind) from firing inside
// libspirv-cross-c-shared / libshaderc C++ catch(...) blocks.
struct SmCancelDisableGuard {
    int old_state = PTHREAD_CANCEL_ENABLE;
    SmCancelDisableGuard()  { pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_state); }
    ~SmCancelDisableGuard() { pthread_setcancelstate(old_state, nullptr); }
};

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

bool compile_glsl_to_spv(const std::string& glsl, const char* tag,
                         std::vector<uint32_t>& out_spv, std::string& err,
                         bool quiet_on_fail = false);

std::string glsl_type_str(spvc_basetype bt, uint32_t vecsize);

void emit_io_type_exts(std::ostringstream& ss, const std::string& user_exts,
                       const std::vector<ReflectedIO>& ins, const std::vector<ReflectedIO>& outs);

bool decompile_spirv(const std::vector<uint32_t>& spv,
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
                     const char* name_prefix = nullptr);

bool rewrite_block_to_ssbo_unpack(std::string& body,
                                  const ReflectedBlock& blk,
                                  bool is_push,
                                  const std::string& struct_name,
                                  const std::string& buf_var,
                                  const std::string& base_word_expr,
                                  std::string& out_init_code,
                                  const std::string& pre_init_decl = std::string(),
                                  std::string* out_inst_name = nullptr);

bool rewrite_ubo_to_bda_ref(std::string& body,
                            const ReflectedBlock& blk,
                            uint32_t ubo_slot,
                            std::string& out_init_code,
                            uint32_t& out_min_bytes,
                            uint32_t mat_word_base = 16u);

bool rewrite_readonly_ssbos_to_bda_ref(std::string& body,
                                       bool has_op_array_length,
                                       const std::vector<SmDynUboDesc>* dyn_ubos,
                                       const std::vector<SmBindlessSlot>* pinned_bl,
                                       uint32_t& io_ubo_cnt,
                                       std::vector<SmBindlessSlot>& io_slots,
                                       std::string& io_init_code);

std::string replace_ident(const std::string& src, const std::string& from, const std::string& to);
std::string rewrite_texture_calls(const std::string& src);

std::string strip_version_and_stage_io(const std::string& glsl, std::string& out_exts,
                                       uint32_t gs_in_verts = 0, uint32_t out_arr_len = 0, bool shared_out = false);

std::string swiz(uint32_t vecsize);

std::string emit_attr_unpack(const ReflectedIO& io, const VkVertexInputAttributeDescription* attr, uint32_t divisor,
                             const std::string& bda_arr = std::string(),
                             const std::string& bda_off_expr = std::string(),
                             const std::string& bda_stride_expr = std::string(),
                             const std::string& bda_inst_cond = std::string(),
                             const std::string& bda_inst_expr = std::string());

std::string pack_varying_to_vec4(const std::string& expr, spvc_basetype bt, uint32_t vecsize);

void sm_apply_ir_clip_cull(const SmSpirvBuiltins& bi,
                           bool& out_clip, bool& out_cull,
                           uint32_t& out_clip_cnt, uint32_t& out_cull_cnt);

void sm_emit_pack_clip_cull(std::ostringstream& ss, const char* ind,
                            const std::string& dst13, const std::string& dst14,
                            const std::string& clip_arr, const std::string& cull_arr,
                            uint32_t clip_cnt, uint32_t cull_cnt);

void sm_emit_unpack_clip_cull(std::ostringstream& ss, const char* ind,
                              const std::string& src13, const std::string& src14,
                              const std::string& in_cc_expr,
                              const std::string& clip_arr, const std::string& cull_arr);

uint32_t sm_vk_vtx_attr_words(VkFormat fmt);

uint32_t sm_tess_srow_half_for_stride(uint32_t out_stride_vec4);
void sm_emit_hw_tessellator_shared(std::ostringstream& ss, uint32_t out_stride_vec4, bool use_ring_cache);
void sm_emit_hw_tessellator_helpers(std::ostringstream& ss);
void sm_emit_hw_tessellator_tri_main(std::ostringstream& ss, uint32_t srow_half);
void sm_emit_hw_tessellator_quad_main(std::ostringstream& ss, uint32_t srow_half);
