#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace smrast::spirv::glsl {

inline bool is_ident_start(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
inline bool is_ident_char(char c) noexcept {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}
inline bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}
inline bool is_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

std::string_view trim(std::string_view s) noexcept;
size_t skip_comment_or_string(std::string_view s, size_t i) noexcept;
size_t skip_ws(std::string_view s, size_t i) noexcept;
size_t find_matching(std::string_view s, size_t open_pos, char open_ch, char close_ch) noexcept;
bool read_ident(std::string_view s, size_t& i, std::string_view& out) noexcept;
bool read_u32(std::string_view s, size_t& i, uint32_t& out) noexcept;
bool contains_ident(std::string_view s, std::string_view ident) noexcept;

bool layout_get_u32(std::string_view hdr, std::string_view key, uint32_t& out) noexcept;
bool layout_has_u32(std::string_view hdr, std::string_view key, uint32_t val) noexcept;
bool layout_has_ident(std::string_view hdr, std::string_view key) noexcept;
bool layout_has_prefix(std::string_view hdr, std::string_view prefix) noexcept;
bool layout_has_any_ident(std::string_view hdr, const std::string_view* keys, size_t n) noexcept;
uint32_t collect_layout_sets(std::string_view src) noexcept;
bool find_layout_set_binding(std::string_view line, uint32_t& out_set, uint32_t& out_binding) noexcept;

std::string replace_void_main(std::string_view src, std::string_view new_name);
std::string replace_ident(std::string_view src, std::string_view from, std::string_view to);
std::string replace_call_prefix(std::string_view src, std::string_view from, std::string_view to);
std::string replace_zero_arg_call(std::string_view src, std::string_view fn, std::string_view repl, bool consume_semi = false);
std::string replace_u32_arg_call(std::string_view src, std::string_view fn, std::string_view repl);
std::string replace_keyword_stmt(std::string_view src, std::string_view kw, std::string_view repl);
std::string replace_interlock_stmts(std::string_view src, std::string_view repl);
std::string rewrite_subpass_inputs(std::string_view src);
std::string guard_side_effect_stmts(std::string_view src);
std::string strip_rt_extensions_and_prim_cull(std::string_view src);
std::string rewrite_version_to_460(std::string_view head);

bool wrap_nonuniform_descriptor_indices(std::string& src, std::string_view push_inst);
bool has_sampler_formal_param(std::string_view src) noexcept;

struct UniformResDecl {
    uint32_t set = 0u;
    uint32_t binding = 0u;
    std::string type;
    std::string name;
};
bool parse_uniform_res_decl(std::string_view line, UniformResDecl& out);

struct TexelBufDecl {
    size_t pos = 0u;
    size_t len = 0u;
    uint32_t set = 0u;
    uint32_t binding = 0u;
    std::string type;
    std::string name;
};
std::vector<TexelBufDecl> find_texel_buffer_decls(std::string_view src);

struct Vec4ArrayMember {
    std::string type;
    std::string name;
    uint32_t count = 0u;
};
bool parse_vec4_array_member(std::string_view inner, Vec4ArrayMember& out);

bool parse_trivial_frag_depth(std::string_view main_slice, std::string& out_var, char& out_swiz);

bool parse_version_line(std::string_view line) noexcept;
bool parse_extension_line(std::string_view line, std::string_view& out_ext) noexcept;
bool parse_qual_stmt_line(std::string_view line) noexcept;
bool parse_layout_dir_line(std::string_view line, std::string_view& out_layout,
                           std::string_view& out_dir, bool require_empty_body) noexcept;
bool parse_per_vertex_line(std::string_view line) noexcept;
bool parse_builtin_io_line(std::string_view line, bool allow_mesh_quals) noexcept;
bool parse_builtin_block_line(std::string_view line) noexcept;
bool parse_located_io_line(std::string_view line, std::string_view& out_dir,
                           std::string& out_decl, bool allow_mesh_quals);
bool parse_task_payload_line(std::string_view line, std::string& out_type,
                             std::string& out_name, std::string& out_arr);

struct AsDeclMatch {
    size_t pos = 0u;
    size_t len = 0u;
    std::string layout;
    std::string name;
    std::string arr;
};
std::vector<AsDeclMatch> find_as_decls(std::string_view src);
bool parse_as_decl_line(std::string_view line, AsDeclMatch& out);

struct HoCallMatch {
    size_t pos = 0u;
    size_t open_paren_after = 0u;
    std::string base;
    bool has_pay = false;
    uint32_t pay_id = 0u;
    uint32_t idx = 0u;
};
std::vector<HoCallMatch> find_ho_calls(std::string_view src);

bool parse_rt_loc_var_line(std::string_view line, std::string_view kw, bool allow_in_suffix,
                           int& out_loc, std::string& out_type, std::string& out_name);
bool parse_hit_attr_line(std::string_view line, std::string& out_type, std::string& out_name);
bool parse_struct_decl_line(std::string_view line, std::string& out_name);
bool parse_field_name_before_semi(std::string_view line, std::string& out_name);

} // namespace smrast::spirv::glsl
