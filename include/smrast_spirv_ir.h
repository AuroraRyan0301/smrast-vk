#pragma once

// ============================================================================
// smrast_spirv_ir.h — Pure SPIR-V Binary IR Passes & Analyzers
//
// Zero Vulkan, zero SPIRV-Cross, zero shaderc dependencies.
// Operates directly on SPIR-V uint32_t word streams with fail-closed header
// and instruction-length validation so every pass can be unit-tested on CPU
// under ASan/UBSan without a GPU.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <vector>

static constexpr uint32_t SM_SPIRV_MAGIC = 0x07230203u;

// Wave A4 SPIR-V extension lowering bitmask
static constexpr uint32_t SM_A4_LOWER_CS_DERIV      = (1u << 0u);
static constexpr uint32_t SM_A4_LOWER_QUAD_CTRL     = (1u << 1u);
static constexpr uint32_t SM_A4_LOWER_MAX_RECONV    = (1u << 2u);
static constexpr uint32_t SM_A4_LOWER_FLOAT_CTRL2   = (1u << 3u);
static constexpr uint32_t SM_A4_LOWER_SUBGRP_ROT    = (1u << 4u);
static constexpr uint32_t SM_A4_LOWER_EXPECT_ASSUME = (1u << 5u);
static constexpr uint32_t SM_A4_LOWER_COOP_MAT      = (1u << 6u);
static constexpr uint32_t SM_A4_LOWER_ALL_NON_COOP  = 0x3Fu;
static constexpr uint32_t SM_A4_LOWER_ALL           = 0x7Fu;

// Fail-closed structural validation of SPIR-V header and instruction word stream.
bool sm_spirv_validate_stream(const std::vector<uint32_t>& spv);

// Sink cross-block OpSampledImage instructions immediately before their consumers
// (VUID-StandaloneSpirv-OpSampledImage-04651 / 06671).
void sm_sink_op_sampled_image(std::vector<uint32_t>& spv);

// Strip explicit Bias (bit 0) from OpImageSample*ExplicitLod instructions (invalid per SPIR-V spec).
void sm_strip_explicit_lod_bias(std::vector<uint32_t>& spv);

// Promote uniform buffer descriptor arrays to storage buffer arrays for bindless compatibility.
bool sm_promote_ubo_array_to_ssbo(std::vector<uint32_t>& spv);

// Pure IR pass for sanitizing divergent Workgroup OpControlBarrier instructions on Warp32 GPUs.
// Returns true if the SPIR-V word stream was modified.
bool sm_sanitize_divergent_workgroup_barrier_ir(std::vector<uint32_t>& spv);

// Lower multisampled OpTypeImage (MS=1) and multisample image ops to single-sampled (MS=0)
// with optional 2x2 spatial sample packing (enabled by default unless SMRAST_NO_MSAA4=1).
bool sm_lower_msaa_image_to_1x_ex(std::vector<uint32_t>& spv, bool enable_spatial_pack);
bool sm_lower_msaa_image_to_1x(std::vector<uint32_t>& spv);

// Lower Wave A4 Vulkan 1.3/1.4 SPIR-V extensions (derivatives, quad control, maximal reconvergence,
// float controls 2, subgroup rotate, expect/assume, cooperative matrix) directly in binary SPIR-V IR.
bool sm_lower_wave_a4_spirv(std::vector<uint32_t>& spv, uint32_t lower_mask);

// Check whether a Vertex Shader SPIR-V module is pure/side-effect-free and texture-read-free
// so it can safely execute inside the 1-dispatch Fused VS+FS Quad kernel.
bool sm_spirv_vs_fused_quad_safe(const std::vector<uint32_t>& spv);

// Vulkan-independent specialization constant map entry (ABI-compatible fields with VkSpecializationMapEntry).
struct SmSpirvSpecMapEntry {
    uint32_t constant_id = 0u;
    uint32_t offset      = 0u;
    size_t   size        = 0u;
};

// Extract compute/task/mesh local workgroup size from OpExecutionMode(LocalSize) or
// OpExecutionModeId(LocalSizeId), resolving SpecConstant overrides when provided.
void sm_parse_spv_local_size_raw(const std::vector<uint32_t>& in_spv,
                                 const SmSpirvSpecMapEntry* entries,
                                 uint32_t entry_count,
                                 const void* spec_data,
                                 size_t spec_data_size,
                                 uint32_t& local_x,
                                 uint32_t& local_y,
                                 uint32_t& local_z);

// Pure SPIR-V IR pass: NOP OpStore instructions targeting write-only color Output variables.
// - If `all_color_outputs == true`: strips stores to all non-BuiltIn Output variables (Mode 5 alpha-test slice).
// - If `all_color_outputs == false`: strips stores to scalar/vector Output variables at Location < max_mrt
//   whose bit in `active_write_mask_bits` is 0 (dead-MRT slice, fail-closed on array/struct outputs).
// Returns the number of OpStore instructions replaced with OpNop (0 if none or fail-closed).
uint32_t sm_spirv_nop_color_output_stores(std::vector<uint32_t>& spv,
                                          bool all_color_outputs,
                                          uint32_t active_write_mask_bits,
                                          uint32_t max_mrt,
                                          bool require_kill_op);

// Pure SPIR-V IR reflection of actively referenced BuiltIn variables, PushConstants,
// and FragmentShaderInterlock operations — replaces fragile GLSL text `body.find("gl_...")` scans.
struct SmSpirvBuiltins {
    bool     valid                     = false;
    bool     uses_clip_distance        = false;
    bool     uses_cull_distance        = false;
    uint32_t clip_distance_len         = 0u; // 0 if unused, else clamped to [1..8]
    uint32_t cull_distance_len         = 0u; // 0 if unused, else clamped to [1..8 - clip_distance_len]
    bool     uses_frag_depth           = false;
    bool     uses_point_size           = false;
    bool     uses_primitive_id         = false;
    bool     writes_primitive_id       = false; // Output-only BuiltIn PrimitiveId (distinguishes GS gl_PrimitiveID vs gl_PrimitiveIDIn)
    bool     uses_layer                = false;
    bool     uses_viewport_index       = false;
    bool     uses_primitive_shading_rate = false;
    bool     uses_shading_rate         = false;
    bool     uses_bary_coord           = false;
    bool     uses_fully_covered        = false;
    bool     uses_invocation_interlock = false;
    bool     uses_push_constant        = false;
};

SmSpirvBuiltins sm_spirv_reflect_builtins(const std::vector<uint32_t>& spv);

// Check whether a SPIR-V module contains any OpArrayLength (opcode 68) instruction
// (replaces fragile GLSL text `body.find(".length()")` checks when promoting SSBOs to BDA).
bool sm_spirv_has_op_array_length(const std::vector<uint32_t>& spv);

// Inspect highest declared Location decoration among Input or Output variables in a SPIR-V module.
// Returns true and sets out_max_loc (0xFFFFFFFFu if no Location-decorated vars exist).
bool sm_spirv_max_io_location(const std::vector<uint32_t>& spv, bool is_output, uint32_t& out_max_loc);

// Named bit flags packed into bits [12..15] of uvec4.a in inline Hardware Instance-ID MRT:
//   uvec4.r = h_cur32   (bit-exact 32-bit FNV-1a hash of current-frame world transform M_cur, or persistent L2 ID)
//   uvec4.g = h_prev32  (bit-exact 32-bit FNV-1a hash of previous-frame world transform M_prev; == h_cur32 when static)
//   uvec4.b = (uint16_t)pos_x_cm | ((uint16_t)pos_y_cm << 16) when SM_INST_FLAG_WORLD_POS, else raw_inst_id
//   uvec4.a = ((uint16_t)pos_z_cm << 16) | (flags_4 << 12) | (pipe_tag & 0xFFFu)
inline constexpr uint32_t SM_INST_FLAG_DUAL_MAT  = 1u << 0u; // M_cur & M_prev both extracted -> bit-exact H_prev(t)==H_cur(t-1)
inline constexpr uint32_t SM_INST_FLAG_STATIC    = 1u << 1u; // Static transform or persistent L2 table ID (H_prev==H_cur)
inline constexpr uint32_t SM_INST_FLAG_WORLD_POS = 1u << 2u; // uvec4.b (xy) & uvec4.a[31:16] (z) hold 1cm-quantized world pos
inline constexpr uint32_t SM_INST_FLAG_MESH_EXT  = 1u << 3u; // Emitted by Mesh Shader (PerPrimitiveEXT)

// Universal SPIR-V VS/MS Instance-ID extraction result.
struct SmSpirvInstPatchResult {
    bool     patched          = false;
    bool     has_raw_inst_id  = false;
    bool     has_l1_mat_idx   = false;
    bool     has_l2_pivot     = false;
    bool     has_dual_mat     = false;
    bool     has_world_pos    = false;
};

// Universal SPIR-V GBuffer Fragment Shader Normal MRT reflection result.
struct SmSpirvFsNormalInfo {
    int32_t normal_loc           = -1;    // Output Location (0..7) writing world/view normal, or -1 if none
    bool    is_octahedral        = false; // True when normal_loc stores octahedral-encoded normal
    bool    is_packed_velocity[8]{};      // True for MRTs packing nonlinear velocity / nibble-split 12+12 fields
};

// Pure SPIR-V IR reflection: inspects all Output Location 0..7 OpStore chains in a GBuffer Fragment Shader
// to universally identify which MRT writes the normal-mapped surface normal (e.g. N*0.5+0.5 or octahedral)
// while rejecting packed velocity / nibble-split auxiliary attachments.
SmSpirvFsNormalInfo sm_spirv_detect_fs_normal_mrt(const std::vector<uint32_t>& spv);

// Pure SPIR-V IR pass for Vertex Shaders (ExecutionModel Vertex):
// Traces universal per-instance input (Location==inst_input_loc or BuiltIn InstanceIndex/DrawIndex)
// through arbitrary-depth SSBO indirection to extract exact (M_cur, M_prev) world transform hashes
// and 1cm world position (or dominating L2 persistent table index), emitting `flat out uvec4` at `out_loc`.
SmSpirvInstPatchResult sm_spirv_patch_vs_emit_instance_id(std::vector<uint32_t>& spv,
                                                          uint32_t out_loc,
                                                          uint32_t inst_input_loc,
                                                          uint32_t pipe_tag);

// Pure SPIR-V IR pass for Mesh Shaders (ExecutionModel MeshEXT):
// Automatically traces WorkgroupId -> L1 cluster/instance table -> L2 transform-table index feeding
// floating-point transform loads from another SSBO, and writes `PerPrimitiveEXT out uvec4[MaxPrimitives]` at `out_loc`.
SmSpirvInstPatchResult sm_spirv_patch_ms_emit_instance_id(std::vector<uint32_t>& spv,
                                                          uint32_t out_loc,
                                                          uint32_t pipe_tag);

// Pure SPIR-V IR pass for Fragment Shaders (ExecutionModel Fragment):
// Preserves 100% of original FS logic (including OpDemoteToHelperInvocationEXT / OpKill /
// EarlyFragmentTests / existing MRT outputs 0..N-1) and appends:
//   - when has_vs_in_loc==true: `flat in uvec4` (or `PerPrimitiveEXT`) at `in_loc` -> `out uvec4` at `out_inst_loc`
//   - when has_vs_in_loc==false: writes `uvec4(0, 0, 0, fallback_pipe_tag)` to `out_inst_loc`
//   - optionally (when emit_draw_mrt==true) `out vec4` at `out_draw_loc` = vec4(1.0) for BlendConstants draw_id.
bool sm_spirv_patch_fs_append_id_mrt(std::vector<uint32_t>& spv,
                                     uint32_t in_loc,
                                     uint32_t out_inst_loc,
                                     uint32_t out_draw_loc,
                                     bool emit_draw_mrt,
                                     bool has_vs_in_loc = true,
                                     uint32_t fallback_pipe_tag = 0u,
                                     bool per_primitive_in = false);

// Universal SPIR-V IR pass for Deferred Visibility-Buffer Material Resolve Fragment Shaders
// (e.g. Nanite / Micropolygon GBuffer Resolve where VS is a screen-space tile quad and FS fetches
// vis_id via OpImageFetch(FragCoord) -> L1 VisibleCluster SSBO -> L2 persistent object ID -> L3 transform floats):
// Extracts the persistent L2 object ID directly inside FS and writes `out uvec4` (SM_INST_FLAG_STATIC|MESH_EXT)
// at `out_inst_loc` + optional `out vec4(1.0)` at `out_draw_loc`. Returns patched=false if not a VisBuf Resolve FS.
SmSpirvInstPatchResult sm_spirv_patch_fs_visbuf_id_mrt(std::vector<uint32_t>& spv,
                                                       uint32_t out_inst_loc,
                                                       uint32_t out_draw_loc,
                                                       bool emit_draw_mrt,
                                                       uint32_t pipe_tag);

// Universal SPIR-V IR pass for Track B Pixel-Level Asset Provenance (engine-agnostic, DX11/DX12/Vulkan):
// Traces standard 2D float OpImageSample* instructions feeding non-normal/non-velocity GBuffer color outputs
// (handling both classic single-texture bindings and Bindless runtime arrays, across any control flow via
// Function-scope locals) and appends `out uvec4` at `out_asset_loc`:
//   uvec4(tex0_idx, (1<<31)|(set0<<16)|bind0, tex1_idx, (1<<31)|(set1<<16)|bind1).
struct SmSpirvAssetTexPatchResult {
    bool     patched        = false;
    bool     has_tex_sample = false;
    uint32_t num_captured   = 0u; // 0, 1, or 2 distinct 2D sampled textures captured
};

SmSpirvAssetTexPatchResult sm_spirv_patch_fs_append_asset_mrt(std::vector<uint32_t>& spv,
                                                              uint32_t out_asset_loc);

// Transform Feedback (VK_EXT_transform_feedback) reflected output attribute descriptor.
struct SmXfbAttr {
    uint32_t src_vec4 = 0u; // 0=gl_Position, 1+loc=varying loc
    uint32_t src_comp = 0u; // 0..3
    uint32_t dst_buf  = 0u; // 0..3
    uint32_t n_comps  = 4u; // 1..4
    uint32_t dst_off  = 0u; // byte offset within vertex stride
};

// Pure SPIR-V binary IR reflection for VK_EXT_transform_feedback output attributes and buffer strides.
bool sm_reflect_xfb_spirv(const std::vector<uint32_t>& spv,
                          std::vector<SmXfbAttr>& out_attrs,
                          uint32_t out_strides[4]);
