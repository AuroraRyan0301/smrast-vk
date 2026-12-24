#include "smrast/spirv/glsl_rewriter.h"
#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smrast::spirv::glsl {
namespace {

bool in_list(std::string_view v, const std::string_view* arr, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        if (v == arr[i]) return true;
    }
    return false;
}

constexpr std::string_view kSamplerTypes[] = {
    "sampler2D", "texture2DArray", "texture2D", "utexture2D",
    "texture3D", "utexture3D", "textureCubeArray", "textureCube",
    "sampler", "samplerBuffer", "usamplerBuffer", "isamplerBuffer",
};
constexpr std::string_view kPrecisionQuals[] = {"highp", "mediump", "lowp"};
constexpr std::string_view kSideEffectFns[] = {
    "imageStore", "atomicAdd", "atomicMin", "atomicMax", "atomicAnd",
    "atomicOr", "atomicXor", "atomicExchange", "atomicCompSwap",
    "imageAtomicAdd", "imageAtomicMin", "imageAtomicMax", "imageAtomicAnd",
    "imageAtomicOr", "imageAtomicXor", "imageAtomicExchange", "imageAtomicCompSwap",
};
constexpr std::string_view kInterlockFns[] = {
    "beginInvocationInterlock", "beginInvocationInterlockARB", "beginInvocationInterlockNV",
    "SPIRV_Cross_beginInvocationInterlock", "SPIRV_Cross_beginInvocationInterlockARB", "SPIRV_Cross_beginInvocationInterlockNV",
    "endInvocationInterlock", "endInvocationInterlockARB", "endInvocationInterlockNV",
    "SPIRV_Cross_endInvocationInterlock", "SPIRV_Cross_endInvocationInterlockARB", "SPIRV_Cross_endInvocationInterlockNV",
    "beginFragmentShaderOrderingINTEL",
};
constexpr std::string_view kRtDropExts[] = {
    "GL_EXT_ray_query", "GL_EXT_ray_tracing", "GL_EXT_ray_flags_primitive_culling",
    "GL_EXT_ray_tracing_position_fetch", "GL_EXT_opacity_micromap",
};
constexpr std::string_view kPreIoQuals[] = {
    "patch", "pervertexEXT", "pervertexNV", "perprimitiveEXT", "perprimitiveNV",
};
constexpr std::string_view kPostIoQuals[] = {
    "flat", "noperspective", "smooth", "centroid", "sample", "invariant", "precise",
    "patch", "pervertexEXT", "pervertexNV", "perprimitiveEXT", "perprimitiveNV",
};
constexpr std::string_view kBuiltinBlockNames[] = {
    "gl_MeshPerVertexEXT", "gl_MeshPerVertexNV",
    "gl_MeshPerPrimitiveEXT", "gl_MeshPerPrimitiveNV",
    "gl_PerVertex",
};

bool consume_char(std::string_view s, size_t& i, char ch) noexcept {
    size_t p = skip_ws(s, i);
    if (p < s.size() && s[p] == ch) {
        i = p + 1u;
        return true;
    }
    return false;
}

bool consume_layout(std::string_view s, size_t& i, std::string_view& out_inner) noexcept {
    size_t p = i;
    std::string_view id;
    if (!read_ident(s, p, id) || id != "layout") return false;
    p = skip_ws(s, p);
    if (p >= s.size() || s[p] != '(') return false;
    size_t rp = find_matching(s, p, '(', ')');
    if (rp == std::string_view::npos) return false;
    out_inner = s.substr(p + 1u, rp - p - 1u);
    i = rp + 1u;
    return true;
}

std::string strip_input_attachment_index(std::string_view hdr) {
    std::string out;
    size_t start = 0u;
    int depth = 0;
    bool first = true;
    auto emit_item = [&](std::string_view raw) {
        std::string_view t = trim(raw);
        if (t.empty()) return;
        size_t p = 0u;
        std::string_view k;
        uint32_t v = 0u;
        if (read_ident(t, p, k) && k == "input_attachment_index" &&
            consume_char(t, p, '=') && read_u32(t, p, v) && skip_ws(t, p) == t.size()) {
            return;
        }
        if (!first) out += ", ";
        out.append(t.data(), t.size());
        first = false;
    };
    for (size_t i = 0u; i < hdr.size(); ) {
        size_t sk = skip_comment_or_string(hdr, i);
        if (sk != i) { i = sk; continue; }
        char c = hdr[i];
        if (c == '(' || c == '[') depth++;
        else if (c == ')' || c == ']') depth--;
        else if (c == ',' && depth == 0) {
            emit_item(hdr.substr(start, i - start));
            start = i + 1u;
        }
        ++i;
    }
    emit_item(hdr.substr(start));
    return out;
}

bool is_descriptor_res_type(std::string_view ty) noexcept {
    constexpr std::string_view kPrefixes[] = {
        "sampler", "isampler", "usampler",
        "texture", "itexture", "utexture",
        "image", "iimage", "uimage", "i64image", "u64image",
        "subpassInput", "isubpassInput", "usubpassInput",
        "accelerationStructure",
    };
    for (std::string_view p : kPrefixes) {
        if (ty.size() >= p.size() && ty.substr(0u, p.size()) == p) return true;
    }
    return false;
}

} // namespace

std::string_view trim(std::string_view s) noexcept {
    size_t a = 0u;
    while (a < s.size() && is_space(s[a])) ++a;
    size_t b = s.size();
    while (b > a && is_space(s[b - 1u])) --b;
    return s.substr(a, b - a);
}

size_t skip_comment_or_string(std::string_view s, size_t i) noexcept {
    const size_t n = s.size();
    if (i >= n) return i;
    if (s[i] == '/' && i + 1u < n) {
        if (s[i + 1u] == '/') {
            i += 2u;
            while (i < n && s[i] != '\n') ++i;
            return i;
        }
        if (s[i + 1u] == '*') {
            i += 2u;
            while (i + 1u < n && !(s[i] == '*' && s[i + 1u] == '/')) ++i;
            return (i + 1u < n) ? (i + 2u) : n;
        }
    } else if (s[i] == '"') {
        ++i;
        while (i < n) {
            if (s[i] == '\\' && i + 1u < n) { i += 2u; continue; }
            if (s[i] == '"') return i + 1u;
            ++i;
        }
        return n;
    }
    return i;
}

size_t skip_ws(std::string_view s, size_t i) noexcept {
    const size_t n = s.size();
    while (i < n) {
        if (is_space(s[i])) { ++i; continue; }
        if (s[i] == '/' && i + 1u < n && (s[i + 1u] == '/' || s[i + 1u] == '*')) {
            i = skip_comment_or_string(s, i);
            continue;
        }
        break;
    }
    return i;
}

size_t find_matching(std::string_view s, size_t open_pos, char open_ch, char close_ch) noexcept {
    if (open_pos >= s.size() || s[open_pos] != open_ch) return std::string_view::npos;
    int depth = 1;
    size_t i = open_pos + 1u;
    const size_t n = s.size();
    while (i < n) {
        size_t sk = skip_comment_or_string(s, i);
        if (sk != i) { i = sk; continue; }
        if (s[i] == open_ch) ++depth;
        else if (s[i] == close_ch) {
            if (--depth == 0) return i;
        }
        ++i;
    }
    return std::string_view::npos;
}

bool read_ident(std::string_view s, size_t& i, std::string_view& out) noexcept {
    size_t p = skip_ws(s, i);
    if (p >= s.size() || !is_ident_start(s[p])) return false;
    size_t e = p + 1u;
    while (e < s.size() && is_ident_char(s[e])) ++e;
    out = s.substr(p, e - p);
    i = e;
    return true;
}

bool read_u32(std::string_view s, size_t& i, uint32_t& out) noexcept {
    size_t p = skip_ws(s, i);
    if (p >= s.size() || !is_digit(s[p])) return false;
    uint64_t val = 0ull;
    while (p < s.size() && is_digit(s[p])) {
        val = val * 10ull + static_cast<uint64_t>(s[p] - '0');
        if (val > UINT32_MAX) return false;
        ++p;
    }
    if (p < s.size() && is_ident_start(s[p])) return false;
    out = static_cast<uint32_t>(val);
    i = p;
    return true;
}

bool contains_ident(std::string_view s, std::string_view ident) noexcept {
    if (ident.empty()) return false;
    const size_t n = s.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(s, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(s[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(s[e])) ++e;
            if (s.substr(i, e - i) == ident) return true;
            i = e;
            continue;
        }
        ++i;
    }
    return false;
}

bool layout_get_u32(std::string_view hdr, std::string_view key, uint32_t& out) noexcept {
    const size_t n = hdr.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(hdr, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(hdr[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(hdr[e])) ++e;
            if (hdr.substr(i, e - i) == key) {
                size_t p = skip_ws(hdr, e);
                if (p < n && hdr[p] == '=') {
                    ++p;
                    uint32_t v = 0u;
                    if (read_u32(hdr, p, v)) {
                        out = v;
                        return true;
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    return false;
}

bool layout_has_u32(std::string_view hdr, std::string_view key, uint32_t val) noexcept {
    uint32_t v = 0u;
    return layout_get_u32(hdr, key, v) && v == val;
}

bool layout_has_ident(std::string_view hdr, std::string_view key) noexcept {
    return contains_ident(hdr, key);
}

bool layout_has_prefix(std::string_view hdr, std::string_view prefix) noexcept {
    if (prefix.empty()) return false;
    const size_t n = hdr.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(hdr, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(hdr[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(hdr[e])) ++e;
            std::string_view tok = hdr.substr(i, e - i);
            if (tok.size() >= prefix.size() && tok.substr(0u, prefix.size()) == prefix) return true;
            i = e;
            continue;
        }
        ++i;
    }
    return false;
}

bool layout_has_any_ident(std::string_view hdr, const std::string_view* keys, size_t count) noexcept {
    const size_t n = hdr.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(hdr, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(hdr[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(hdr[e])) ++e;
            if (in_list(hdr.substr(i, e - i), keys, count)) return true;
            i = e;
            continue;
        }
        ++i;
    }
    return false;
}

uint32_t collect_layout_sets(std::string_view src) noexcept {
    uint32_t mask = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == "layout") {
                size_t p = skip_ws(src, e);
                if (p < n && src[p] == '(') {
                    size_t rp = find_matching(src, p, '(', ')');
                    if (rp != std::string_view::npos) {
                        uint32_t s = 0u;
                        if (layout_get_u32(src.substr(p + 1u, rp - p - 1u), "set", s) && s < 32u) {
                            mask |= (1u << s);
                        }
                        i = rp + 1u;
                        continue;
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    return mask;
}

bool find_layout_set_binding(std::string_view line, uint32_t& out_set, uint32_t& out_binding) noexcept {
    const size_t n = line.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(line, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(line[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(line[e])) ++e;
            if (line.substr(i, e - i) == "layout") {
                size_t p = skip_ws(line, e);
                if (p < n && line[p] == '(') {
                    size_t rp = find_matching(line, p, '(', ')');
                    if (rp != std::string_view::npos) {
                        std::string_view inner = line.substr(p + 1u, rp - p - 1u);
                        uint32_t s = 0u, b = 0u;
                        if (layout_get_u32(inner, "set", s) && layout_get_u32(inner, "binding", b)) {
                            out_set = s;
                            out_binding = b;
                            return true;
                        }
                        i = rp + 1u;
                        continue;
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    return false;
}

std::string replace_void_main(std::string_view src, std::string_view new_name) {
    if (src.find("main") == std::string_view::npos) return std::string(src);
    std::string out;
    out.reserve(src.size() + 32u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == "void") {
                size_t p = e;
                std::string_view m;
                if (read_ident(src, p, m) && m == "main" && consume_char(src, p, '(') && consume_char(src, p, ')')) {
                    out.append(src.data() + last, i - last);
                    out += "void ";
                    out.append(new_name.data(), new_name.size());
                    out += "()";
                    last = p;
                    i = p;
                    continue;
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string replace_ident(std::string_view src, std::string_view from, std::string_view to) {
    if (from.empty() || src.find(from) == std::string_view::npos) return std::string(src);
    std::string out;
    out.reserve(src.size() + 32u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == from) {
                out.append(src.data() + last, i - last);
                out.append(to.data(), to.size());
                last = e;
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string replace_call_prefix(std::string_view src, std::string_view from, std::string_view to) {
    if (from.empty() || src.find(from) == std::string_view::npos) return std::string(src);
    std::string out;
    out.reserve(src.size() + 32u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == from) {
                size_t p = skip_ws(src, e);
                if (p < n && src[p] == '(') {
                    out.append(src.data() + last, i - last);
                    out.append(to.data(), to.size());
                    out.push_back('(');
                    last = p + 1u;
                    i = p + 1u;
                    continue;
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string replace_zero_arg_call(std::string_view src, std::string_view fn, std::string_view repl, bool consume_semi) {
    if (fn.empty() || src.find(fn) == std::string_view::npos) return std::string(src);
    std::string out;
    out.reserve(src.size() + 32u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == fn) {
                size_t p = e;
                if (consume_char(src, p, '(') && consume_char(src, p, ')') &&
                    (!consume_semi || consume_char(src, p, ';'))) {
                    out.append(src.data() + last, i - last);
                    out.append(repl.data(), repl.size());
                    last = p;
                    i = p;
                    continue;
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string replace_u32_arg_call(std::string_view src, std::string_view fn, std::string_view repl) {
    if (fn.empty() || src.find(fn) == std::string_view::npos) return std::string(src);
    std::string out;
    out.reserve(src.size() + 32u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == fn) {
                size_t p = e;
                uint32_t dummy = 0u;
                if (consume_char(src, p, '(') && read_u32(src, p, dummy) && consume_char(src, p, ')')) {
                    out.append(src.data() + last, i - last);
                    out.append(repl.data(), repl.size());
                    last = p;
                    i = p;
                    continue;
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string replace_keyword_stmt(std::string_view src, std::string_view kw, std::string_view repl) {
    if (kw.empty() || src.find(kw) == std::string_view::npos) return std::string(src);
    std::string out;
    out.reserve(src.size() + 64u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == kw) {
                size_t p = e;
                if (consume_char(src, p, ';')) {
                    out.append(src.data() + last, i - last);
                    out.append(repl.data(), repl.size());
                    last = p;
                    i = p;
                    continue;
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string replace_interlock_stmts(std::string_view src, std::string_view repl) {
    if (src.find("InvocationInterlock") == std::string_view::npos &&
        src.find("beginFragmentShaderOrderingINTEL") == std::string_view::npos) {
        return std::string(src);
    }
    std::string out;
    out.reserve(src.size() + 64u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (in_list(src.substr(i, e - i), kInterlockFns, sizeof(kInterlockFns) / sizeof(kInterlockFns[0]))) {
                size_t p = e;
                if (consume_char(src, p, '(') && consume_char(src, p, ')') && consume_char(src, p, ';')) {
                    out.append(src.data() + last, i - last);
                    out.append(repl.data(), repl.size());
                    last = p;
                    i = p;
                    continue;
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string rewrite_subpass_inputs(std::string_view src) {
    std::string out;
    out.reserve(src.size() + 64u);
    size_t last = 0u;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            std::string_view tok = src.substr(i, e - i);
            if (tok == "layout") {
                size_t p = skip_ws(src, e);
                if (p < n && src[p] == '(') {
                    size_t rp = find_matching(src, p, '(', ')');
                    if (rp != std::string_view::npos) {
                        std::string_view inner = src.substr(p + 1u, rp - p - 1u);
                        if (inner.find("input_attachment_index") != std::string_view::npos) {
                            out.append(src.data() + last, p + 1u - last);
                            out += strip_input_attachment_index(inner);
                            last = rp;
                        }
                        i = rp + 1u;
                        continue;
                    }
                }
            } else if (tok == "subpassInput" || tok == "subpassInputMS") {
                out.append(src.data() + last, i - last);
                out += "texture2D";
                last = e;
            } else if (tok == "isubpassInput" || tok == "isubpassInputMS") {
                out.append(src.data() + last, i - last);
                out += "itexture2D";
                last = e;
            } else if (tok == "usubpassInput" || tok == "usubpassInputMS") {
                out.append(src.data() + last, i - last);
                out += "utexture2D";
                last = e;
            } else if (tok == "subpassLoad") {
                size_t p = skip_ws(src, e);
                if (p < n && src[p] == '(') {
                    size_t rp = find_matching(src, p, '(', ')');
                    if (rp != std::string_view::npos) {
                        int depth = 0;
                        size_t comma = rp;
                        for (size_t k = p + 1u; k < rp; ) {
                            size_t csk = skip_comment_or_string(src, k);
                            if (csk != k) { k = csk; continue; }
                            if (src[k] == '(' || src[k] == '[' || src[k] == '{') ++depth;
                            else if (src[k] == ')' || src[k] == ']' || src[k] == '}') --depth;
                            else if (src[k] == ',' && depth == 0) { comma = k; break; }
                            ++k;
                        }
                        std::string_view arg0 = trim(src.substr(p + 1u, comma - p - 1u));
                        out.append(src.data() + last, i - last);
                        out += "texelFetch(";
                        out.append(arg0.data(), arg0.size());
                        out += ", ivec2(sm_gl_FragCoord.xy), 0)";
                        last = rp + 1u;
                        i = rp + 1u;
                        continue;
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    out.append(src.data() + last, n - last);
    return out;
}

std::string guard_side_effect_stmts(std::string_view src) {
    auto is_ctrl_kw = [](std::string_view id) noexcept -> bool {
        return id == "if" || id == "else" || id == "for" || id == "while" ||
               id == "do" || id == "switch" || id == "case" || id == "default" ||
               id == "return" || id == "const" || id == "in" || id == "out" || id == "inout" ||
               id == "discard" || id == "demote" || id == "break" || id == "continue";
    };
    auto is_lvalue_expr = [&](std::string_view lhs) noexcept -> bool {
        size_t pos = 0u;
        std::string_view root_id;
        if (!read_ident(lhs, pos, root_id) || is_ctrl_kw(root_id)) return false;
        while (pos < lhs.size()) {
            pos = skip_ws(lhs, pos);
            if (pos >= lhs.size()) break;
            if (lhs[pos] == '.') {
                ++pos;
                std::string_view fld;
                if (!read_ident(lhs, pos, fld)) return false;
            } else if (lhs[pos] == '[') {
                size_t rb = find_matching(lhs, pos, '[', ']');
                if (rb == std::string_view::npos || skip_ws(lhs, pos + 1u) == rb) return false;
                pos = rb + 1u;
            } else {
                return false;
            }
        }
        return true;
    };

    // Pass 0: collect writable SSBO roots, writable buffer_reference types, and BDA pointer vars.
    std::unordered_set<std::string> writable_ssbo_roots;
    std::unordered_set<std::string> writable_bda_types;
    std::unordered_set<std::string> writable_bda_vars;
    std::unordered_set<std::string> bda_holding_structs;
    std::unordered_map<std::string, std::string> struct_field_types;
    std::unordered_map<std::string, std::string> block_member_types;
    std::unordered_map<std::string, std::string> var_struct_types;
    {
        const size_t n = src.size();
        int brace_depth = 0;
        size_t decl_start = 0u;
        for (size_t i = 0u; i < n; ) {
            size_t sk = skip_comment_or_string(src, i);
            if (sk != i) { i = sk; continue; }
            char ch = src[i];
            if (ch == '#' && brace_depth == 0) {
                while (i < n && src[i] != '\n') ++i;
                if (i < n) ++i;
                decl_start = i;
                continue;
            }
            if (ch == '{') { ++brace_depth; ++i; continue; }
            if (ch == '}') {
                if (brace_depth > 0) --brace_depth;
                ++i;
                if (brace_depth == 0) decl_start = i;
                continue;
            }
            if (ch == ';' && brace_depth == 0) { ++i; decl_start = i; continue; }
            if (brace_depth == 0 && is_ident_start(ch)) {
                size_t e = i + 1u;
                while (e < n && is_ident_char(src[e])) ++e;
                std::string_view id = src.substr(i, e - i);
                if (id == "buffer") {
                    size_t p = skip_ws(src, e);
                    std::string_view blk_name;
                    if (read_ident(src, p, blk_name)) {
                        size_t lb = skip_ws(src, p);
                        if (lb < n && src[lb] == '{') {
                            size_t rb = find_matching(src, lb, '{', '}');
                            if (rb != std::string_view::npos) {
                                std::string_view prefix = src.substr(decl_start, i - decl_start);
                                bool is_readonly = false;
                                bool is_bda_ref = false;
                                for (size_t k = 0u; k < prefix.size(); ) {
                                    size_t ksk = skip_comment_or_string(prefix, k);
                                    if (ksk != k) { k = ksk; continue; }
                                    if (is_ident_start(prefix[k])) {
                                        size_t ke = k + 1u;
                                        while (ke < prefix.size() && is_ident_char(prefix[ke])) ++ke;
                                        std::string_view tok = prefix.substr(k, ke - k);
                                        if (tok == "readonly") is_readonly = true;
                                        else if (tok == "buffer_reference") is_bda_ref = true;
                                        k = ke;
                                        continue;
                                    }
                                    ++k;
                                }
                                size_t after = skip_ws(src, rb + 1u);
                                std::string_view inst_name;
                                bool has_inst = false;
                                if (after < n && is_ident_start(src[after])) {
                                    size_t tmp = after;
                                    if (read_ident(src, tmp, inst_name)) {
                                        has_inst = true;
                                        after = tmp;
                                    }
                                }
                                if (!is_readonly) {
                                    if (is_bda_ref) {
                                        writable_bda_types.emplace(blk_name);
                                    } else if (has_inst) {
                                        writable_ssbo_roots.emplace(inst_name);
                                    } else {
                                        // Instance-less writable SSBO: collect top-level member names.
                                        std::string_view body_blk = src.substr(lb + 1u, rb - lb - 1u);
                                        size_t m_start = 0u;
                                        int mb_depth = 0;
                                        for (size_t m = 0u; m < body_blk.size(); ) {
                                            size_t msk = skip_comment_or_string(body_blk, m);
                                            if (msk != m) { m = msk; continue; }
                                            if (body_blk[m] == '{') { ++mb_depth; ++m; continue; }
                                            if (body_blk[m] == '}') { if (mb_depth > 0) --mb_depth; ++m; continue; }
                                            if (body_blk[m] == ';' && mb_depth == 0) {
                                                std::string_view decl = trim(body_blk.substr(m_start, m - m_start));
                                                // Strip trailing array dims `[...]`
                                                while (!decl.empty() && decl.back() == ']') {
                                                    int bd = 0;
                                                    size_t j = decl.size();
                                                    while (j > 0u) {
                                                        --j;
                                                        if (decl[j] == ']') ++bd;
                                                        else if (decl[j] == '[') { if (--bd == 0) break; }
                                                    }
                                                    if (bd != 0) break;
                                                    decl = trim(decl.substr(0u, j));
                                                }
                                                size_t j = decl.size();
                                                while (j > 0u && is_ident_char(decl[j - 1u])) --j;
                                                if (j < decl.size() && is_ident_start(decl[j])) {
                                                    std::string_view mname = decl.substr(j);
                                                    if (!is_ctrl_kw(mname)) {
                                                        writable_ssbo_roots.emplace(mname);
                                                    }
                                                }
                                                m_start = m + 1u;
                                            }
                                            ++m;
                                        }
                                    }
                                }
                                // Advance past block closing `;`
                                size_t semi = src.find(';', after);
                                if (semi != std::string_view::npos) {
                                    i = semi + 1u;
                                    decl_start = i;
                                } else {
                                    i = rb + 1u;
                                    decl_start = i;
                                }
                                continue;
                            }
                        }
                    }
                }
                i = e;
                continue;
            }
            ++i;
        }
        // Collect struct/uniform/push_constant/buffer fields and local/param BDA variables,
        // transitively propagating writable buffer_reference types through nested structs.
        if (!writable_bda_types.empty()) {
            struct RawField { std::string owner; std::string type; std::string name; };
            std::unordered_set<std::string> all_structs;
            std::vector<RawField> raw_struct_fields;
            std::vector<RawField> raw_block_fields;
            std::vector<RawField> raw_bare_block_fields;
            int bd = 0;
            for (size_t i = 0u; i < n; ) {
                size_t sk = skip_comment_or_string(src, i);
                if (sk != i) { i = sk; continue; }
                char c = src[i];
                if (c == '{') { ++bd; ++i; continue; }
                if (c == '}') { if (bd > 0) --bd; ++i; continue; }
                if (bd == 0 && is_ident_start(c)) {
                    size_t e = i + 1u;
                    while (e < n && is_ident_char(src[e])) ++e;
                    std::string_view kw = src.substr(i, e - i);
                    if (kw == "uniform" || kw == "struct" || kw == "buffer") {
                        size_t p = skip_ws(src, e);
                        std::string_view bname;
                        if (read_ident(src, p, bname)) {
                            size_t lb = skip_ws(src, p);
                            if (lb < n && src[lb] == '{') {
                                size_t rb = find_matching(src, lb, '{', '}');
                                if (rb != std::string_view::npos) {
                                    if (kw == "struct") all_structs.emplace(bname);
                                    size_t after = skip_ws(src, rb + 1u);
                                    std::string_view inst;
                                    bool has_inst = false;
                                    if (after < n && is_ident_start(src[after])) {
                                        size_t tmp = after;
                                        if (read_ident(src, tmp, inst)) { has_inst = true; after = tmp; }
                                    }
                                    std::string_view inner = src.substr(lb + 1u, rb - lb - 1u);
                                    size_t m_start = 0u;
                                    int mb_depth = 0;
                                    for (size_t m = 0u; m < inner.size(); ) {
                                        size_t msk = skip_comment_or_string(inner, m);
                                        if (msk != m) { m = msk; continue; }
                                        if (inner[m] == '{') { ++mb_depth; ++m; continue; }
                                        if (inner[m] == '}') { if (mb_depth > 0) --mb_depth; ++m; continue; }
                                        if (inner[m] == ';' && mb_depth == 0) {
                                            std::string_view fdecl = trim(inner.substr(m_start, m - m_start));
                                            while (!fdecl.empty() && fdecl.back() == ']') {
                                                int ad = 0;
                                                size_t j = fdecl.size();
                                                while (j > 0u) {
                                                    --j;
                                                    if (fdecl[j] == ']') ++ad;
                                                    else if (fdecl[j] == '[') { if (--ad == 0) break; }
                                                }
                                                if (ad != 0) break;
                                                fdecl = trim(fdecl.substr(0u, j));
                                            }
                                            size_t fe = fdecl.size();
                                            while (fe > 0u && is_ident_char(fdecl[fe - 1u])) --fe;
                                            std::string_view fname = (fe < fdecl.size() && is_ident_start(fdecl[fe])) ? fdecl.substr(fe) : std::string_view{};
                                            std::string_view fhead = trim(fdecl.substr(0u, fe));
                                            // Strip trailing array dims on type if `Type[N] name`
                                            while (!fhead.empty() && fhead.back() == ']') {
                                                int ad = 0;
                                                size_t j = fhead.size();
                                                while (j > 0u) {
                                                    --j;
                                                    if (fhead[j] == ']') ++ad;
                                                    else if (fhead[j] == '[') { if (--ad == 0) break; }
                                                }
                                                if (ad != 0) break;
                                                fhead = trim(fhead.substr(0u, j));
                                            }
                                            size_t te = fhead.size();
                                            while (te > 0u && is_ident_char(fhead[te - 1u])) --te;
                                            std::string_view ftype = (te < fhead.size() && is_ident_start(fhead[te])) ? fhead.substr(te) : std::string_view{};
                                            if (!fname.empty() && !ftype.empty() && !is_ctrl_kw(fname)) {
                                                if (kw == "struct") {
                                                    raw_struct_fields.push_back({std::string(bname), std::string(ftype), std::string(fname)});
                                                } else if (has_inst) {
                                                    raw_block_fields.push_back({std::string(inst), std::string(ftype), std::string(fname)});
                                                } else {
                                                    raw_bare_block_fields.push_back({std::string(bname), std::string(ftype), std::string(fname)});
                                                }
                                            }
                                            m_start = m + 1u;
                                        }
                                        ++m;
                                    }
                                    size_t semi = src.find(';', after);
                                    i = (semi != std::string_view::npos) ? (semi + 1u) : (rb + 1u);
                                    continue;
                                }
                            }
                        }
                    }
                    i = e;
                    continue;
                }
                ++i;
            }
            // Fixed-point: identify structs that transitively contain a writable BDA reference.
            bool changed = true;
            while (changed) {
                changed = false;
                for (const auto& rf : raw_struct_fields) {
                    if (bda_holding_structs.count(rf.owner)) continue;
                    if (writable_bda_types.count(rf.type) || bda_holding_structs.count(rf.type)) {
                        bda_holding_structs.insert(rf.owner);
                        changed = true;
                    }
                }
            }
            for (const auto& rf : raw_struct_fields) {
                if (writable_bda_types.count(rf.type) || bda_holding_structs.count(rf.type)) {
                    struct_field_types[rf.owner + "." + rf.name] = rf.type;
                }
            }
            for (const auto& rf : raw_block_fields) {
                if (writable_bda_types.count(rf.type) || bda_holding_structs.count(rf.type)) {
                    block_member_types[rf.owner + "." + rf.name] = rf.type;
                }
            }
            for (const auto& rf : raw_bare_block_fields) {
                if (writable_bda_types.count(rf.type)) writable_bda_vars.insert(rf.name);
                else if (bda_holding_structs.count(rf.type)) var_struct_types[rf.name] = rf.type;
            }
            // Scan function bodies / signatures for local/param BDA or BDA-holding struct variables.
            for (size_t i = 0u; i < n; ) {
                size_t sk = skip_comment_or_string(src, i);
                if (sk != i) { i = sk; continue; }
                if (is_ident_start(src[i])) {
                    size_t e = i + 1u;
                    while (e < n && is_ident_char(src[e])) ++e;
                    std::string_view id = src.substr(i, e - i);
                    if (id == "struct" || id == "uniform" || id == "buffer") {
                        size_t p = skip_ws(src, e);
                        std::string_view bn;
                        if (read_ident(src, p, bn)) {
                            size_t lb = skip_ws(src, p);
                            if (lb < n && src[lb] == '{') {
                                size_t rb = find_matching(src, lb, '{', '}');
                                if (rb != std::string_view::npos) {
                                    i = rb + 1u;
                                    continue;
                                }
                            }
                        }
                    }
                    std::string id_s(id);
                    const bool is_bt = writable_bda_types.count(id_s) != 0u;
                    const bool is_st = !is_bt && bda_holding_structs.count(id_s) != 0u;
                    if (is_bt || is_st) {
                        size_t p = skip_ws(src, e);
                        std::string_view var_name;
                        if (p < n && is_ident_start(src[p]) && read_ident(src, p, var_name) && !is_ctrl_kw(var_name)) {
                            size_t nxt = skip_ws(src, p);
                            if (nxt < n && (src[nxt] == '=' || src[nxt] == ';' || src[nxt] == ',' ||
                                            src[nxt] == ')' || src[nxt] == '[')) {
                                if (is_bt) writable_bda_vars.emplace(var_name);
                                else var_struct_types[std::string(var_name)] = id_s;
                            }
                        }
                    }
                    i = e;
                    continue;
                }
                ++i;
            }
        }
    }

    const bool has_fn_se = (src.find("imageStore") != std::string_view::npos ||
                            src.find("atomic") != std::string_view::npos ||
                            src.find("imageAtomic") != std::string_view::npos);
    if (!has_fn_se && writable_ssbo_roots.empty() && writable_bda_types.empty()) {
        return std::string(src);
    }

    auto is_writable_target_lvalue = [&](std::string_view raw_lhs) -> bool {
        std::string_view lhs = trim(raw_lhs);
        if (lhs.empty()) return false;
        while (lhs.size() >= 2u && lhs.front() == '(' &&
               find_matching(lhs, 0u, '(', ')') == lhs.size() - 1u) {
            lhs = trim(lhs.substr(1u, lhs.size() - 2u));
        }
        size_t pos = 0u;
        std::string_view root_id;
        if (!read_ident(lhs, pos, root_id) || is_ctrl_kw(root_id)) return false;
        std::string root_s(root_id);
        const bool is_ssbo = writable_ssbo_roots.count(root_s) != 0u;
        bool on_bda = !is_ssbo && writable_bda_vars.count(root_s) != 0u;
        if (!is_ssbo && !on_bda && writable_bda_types.count(root_s) != 0u) {
            size_t lp = skip_ws(lhs, pos);
            if (lp < lhs.size() && lhs[lp] == '(') {
                size_t rp = find_matching(lhs, lp, '(', ')');
                if (rp != std::string_view::npos) {
                    pos = rp + 1u;
                    on_bda = true;
                }
            }
        }
        std::string cur_struct;
        if (!is_ssbo && !on_bda && !var_struct_types.empty()) {
            auto vsit = var_struct_types.find(root_s);
            if (vsit != var_struct_types.end()) cur_struct = vsit->second;
        }
        size_t bda_derefs = 0u;
        bool checked_block_root = false;
        while (pos < lhs.size()) {
            pos = skip_ws(lhs, pos);
            if (pos >= lhs.size()) break;
            if (lhs[pos] == '.') {
                ++pos;
                std::string_view fld;
                if (!read_ident(lhs, pos, fld)) return false;
                if (is_ssbo) continue;
                if (on_bda) {
                    ++bda_derefs;
                } else if (!cur_struct.empty()) {
                    auto fit = struct_field_types.find(cur_struct + "." + std::string(fld));
                    if (fit == struct_field_types.end()) return false;
                    if (writable_bda_types.count(fit->second)) {
                        on_bda = true;
                        cur_struct.clear();
                    } else {
                        cur_struct = fit->second;
                    }
                } else if (!checked_block_root && !block_member_types.empty()) {
                    checked_block_root = true;
                    auto bit = block_member_types.find(root_s + "." + std::string(fld));
                    if (bit == block_member_types.end()) return false;
                    if (writable_bda_types.count(bit->second)) {
                        on_bda = true;
                    } else {
                        cur_struct = bit->second;
                    }
                } else {
                    return false;
                }
            } else if (lhs[pos] == '[') {
                size_t rb = find_matching(lhs, pos, '[', ']');
                if (rb == std::string_view::npos || skip_ws(lhs, pos + 1u) == rb) return false;
                pos = rb + 1u;
                if (on_bda) ++bda_derefs;
            } else {
                return false;
            }
        }
        if (is_ssbo) return true;
        // BDA pointers/casts only write memory when dereferenced (not `p = MyPtr(addr)` or `h = other`).
        return on_bda && bda_derefs > 0u;
    };

    auto is_writable_mem_stmt = [&](std::string_view stmt) -> bool {
        if (writable_ssbo_roots.empty() && writable_bda_types.empty()) return false;
        stmt = trim(stmt);
        if (stmt.empty()) return false;
        // Prefix ++/--
        if (stmt.size() > 2u && ((stmt[0] == '+' && stmt[1] == '+') || (stmt[0] == '-' && stmt[1] == '-'))) {
            return is_writable_target_lvalue(stmt.substr(2u));
        }
        // Postfix ++/--
        if (stmt.size() > 2u && ((stmt[stmt.size() - 2u] == '+' && stmt[stmt.size() - 1u] == '+') ||
                                 (stmt[stmt.size() - 2u] == '-' && stmt[stmt.size() - 1u] == '-'))) {
            return is_writable_target_lvalue(stmt.substr(0u, stmt.size() - 2u));
        }
        // Top-level assignment or compound assignment: =, +=, -=, *=, /=, %=, &=, |=, ^=, <<=, >>=
        int pd = 0, bd = 0;
        for (size_t k = 0u; k < stmt.size(); ) {
            size_t sk = skip_comment_or_string(stmt, k);
            if (sk != k) { k = sk; continue; }
            char c = stmt[k];
            if (c == '(') { ++pd; ++k; continue; }
            if (c == ')') { if (pd > 0) --pd; ++k; continue; }
            if (c == '[') { ++bd; ++k; continue; }
            if (c == ']') { if (bd > 0) --bd; ++k; continue; }
            if (pd == 0 && bd == 0 && c == '=') {
                // Reject ==, !=, <=, >=
                if (k + 1u < stmt.size() && stmt[k + 1u] == '=') { k += 2u; continue; }
                char prev = (k > 0u) ? stmt[k - 1u] : '\0';
                if (prev == '!' || prev == '=') { ++k; continue; }
                size_t lhs_end = k;
                if (prev == '<' || prev == '>') {
                    if (k >= 2u && stmt[k - 2u] == prev) {
                        lhs_end = k - 2u; // <<= or >>=
                    } else {
                        ++k;
                        continue; // <= or >=
                    }
                } else if (prev == '+' || prev == '-' || prev == '*' || prev == '/' ||
                           prev == '%' || prev == '&' || prev == '|' || prev == '^') {
                    lhs_end = k - 1u;
                }
                return is_writable_target_lvalue(stmt.substr(0u, lhs_end));
            }
            ++k;
        }
        return false;
    };

    // Recursively rewrite any value-returning atomic*/imageAtomic* call inside an expression
    // into `(!sm_gl_HelperInvocation ? fn(args...) : sm_se_zero(last_arg))`.
    std::function<std::string(std::string_view)> rewrite_nested_atomics =
        [&](std::string_view seg) -> std::string {
        if (seg.find("atomic") == std::string_view::npos &&
            seg.find("imageAtomic") == std::string_view::npos) {
            return std::string(seg);
        }
        std::string r;
        r.reserve(seg.size() + 64u);
        size_t rlast = 0u;
        const size_t sn = seg.size();
        for (size_t j = 0u; j < sn; ) {
            size_t sk = skip_comment_or_string(seg, j);
            if (sk != j) { j = sk; continue; }
            if (is_ident_start(seg[j])) {
                size_t je = j + 1u;
                while (je < sn && is_ident_char(seg[je])) ++je;
                std::string_view id = seg.substr(j, je - j);
                if (id != "imageStore" &&
                    in_list(id, kSideEffectFns, sizeof(kSideEffectFns) / sizeof(kSideEffectFns[0]))) {
                    size_t p = skip_ws(seg, je);
                    if (p < sn && seg[p] == '(') {
                        size_t rp = find_matching(seg, p, '(', ')');
                        if (rp != std::string_view::npos) {
                            std::string_view args_inner = seg.substr(p + 1u, rp - p - 1u);
                            // Find the last top-level comma-separated argument (exact return type `data`).
                            size_t last_arg_start = 0u;
                            int apd = 0, abd = 0;
                            for (size_t a = 0u; a < args_inner.size(); ) {
                                size_t ask = skip_comment_or_string(args_inner, a);
                                if (ask != a) { a = ask; continue; }
                                char ac = args_inner[a];
                                if (ac == '(') ++apd;
                                else if (ac == ')') { if (apd > 0) --apd; }
                                else if (ac == '[') ++abd;
                                else if (ac == ']') { if (abd > 0) --abd; }
                                else if (ac == ',' && apd == 0 && abd == 0) last_arg_start = a + 1u;
                                ++a;
                            }
                            std::string_view last_arg = trim(args_inner.substr(last_arg_start));
                            if (!last_arg.empty()) {
                                std::string rw_args = rewrite_nested_atomics(args_inner);
                                std::string rw_last = rewrite_nested_atomics(last_arg);
                                r.append(seg.data() + rlast, j - rlast);
                                r += "(!sm_gl_HelperInvocation ? ";
                                r.append(id.data(), id.size());
                                r.push_back('(');
                                r += rw_args;
                                r += ") : sm_se_zero(";
                                r += rw_last;
                                r += "))";
                                rlast = rp + 1u;
                                j = rp + 1u;
                                continue;
                            }
                        }
                    }
                }
                j = je;
                continue;
            }
            ++j;
        }
        r.append(seg.data() + rlast, sn - rlast);
        return r;
    };

    auto append_unguarded = [&](std::string& dst, std::string_view seg) {
        if (seg.empty()) return;
        if (has_fn_se) {
            dst += rewrite_nested_atomics(seg);
        } else {
            dst.append(seg.data(), seg.size());
        }
    };

    auto needs_dangling_else_braces = [&](size_t pos) noexcept -> bool {
        size_t p = pos;
        while (p > 0u && is_space(src[p - 1u])) --p;
        return p > 0u && src[p - 1u] == ')';
    };

    std::string out;
    out.reserve(src.size() + 256u);
    size_t last = 0u;
    size_t stmt_base = 0u;
    bool stmt_has_tok = false;
    bool ctrl_paren = false;
    bool stmt_is_case_label = false;
    int pdepth = 0;
    int bdepth = 0;
    const size_t n = src.size();

    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) {
            if (!stmt_has_tok) stmt_base = sk;
            i = sk;
            continue;
        }
        char ch = src[i];
        if (is_space(ch)) { ++i; continue; }
        if (ch == '#' && !stmt_has_tok) {
            while (i < n && src[i] != '\n') ++i;
            if (i < n) ++i;
            stmt_base = i;
            continue;
        }
        if (is_ident_start(ch)) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            std::string_view ident = src.substr(i, e - i);
            if (has_fn_se && in_list(ident, kSideEffectFns, sizeof(kSideEffectFns) / sizeof(kSideEffectFns[0]))) {
                size_t p = skip_ws(src, e);
                if (p < n && src[p] == '(') {
                    size_t rp = find_matching(src, p, '(', ')');
                    if (rp != std::string_view::npos) {
                        size_t q = rp + 1u;
                        if (consume_char(src, q, ';')) {
                            size_t prev = i;
                            while (prev > 0u && is_space(src[prev - 1u])) --prev;
                            if (pdepth == 0 && bdepth == 0 && !stmt_has_tok) {
                                append_unguarded(out, src.substr(last, i - last));
                                const bool wrap_br = (prev > 0u && src[prev - 1u] == ')');
                                if (wrap_br) out += "{ ";
                                out += "if (!sm_gl_HelperInvocation) { ";
                                out.append(src.data() + i, q - i);
                                out += " }";
                                if (wrap_br) out += " }";
                                last = q;
                                i = q;
                                stmt_base = q;
                                stmt_has_tok = false;
                                ctrl_paren = false;
                                stmt_is_case_label = false;
                                continue;
                            }
                            if (pdepth == 0 && bdepth == 0 && prev > 0u && src[prev - 1u] == '=') {
                                const size_t eq = prev - 1u;
                                const char b2 = (eq > 0u) ? src[eq - 1u] : '\0';
                                const bool plain_eq = (b2 != '=' && b2 != '!' && b2 != '<' && b2 != '>' &&
                                                       b2 != '+' && b2 != '-' && b2 != '*' && b2 != '/' &&
                                                       b2 != '%' && b2 != '&' && b2 != '|' && b2 != '^');
                                const size_t sb = (stmt_base > last) ? stmt_base : last;
                                if (plain_eq && eq > sb) {
                                    size_t stmt_pos = skip_ws(src, sb);
                                    size_t lhs_end = eq;
                                    while (lhs_end > stmt_pos && is_space(src[lhs_end - 1u])) --lhs_end;
                                    if (stmt_pos >= last && lhs_end > stmt_pos) {
                                        std::string_view lhs = src.substr(stmt_pos, lhs_end - stmt_pos);
                                        std::string_view call_stmt = src.substr(i, q - i);
                                        // Case A: [const] [prec] Type var = fn(...);
                                        size_t tp = 0u;
                                        std::string_view tok;
                                        std::string quals;
                                        bool is_decl = false;
                                        std::string_view ty_id, var_id;
                                        while (read_ident(lhs, tp, tok)) {
                                            if (tok == "const") continue;
                                            if (tok == "highp" || tok == "mediump" || tok == "lowp") {
                                                quals.append(tok);
                                                quals.push_back(' ');
                                                continue;
                                            }
                                            ty_id = tok;
                                            if (!is_ctrl_kw(ty_id) && read_ident(lhs, tp, var_id) &&
                                                !is_ctrl_kw(var_id) && skip_ws(lhs, tp) == lhs.size()) {
                                                is_decl = true;
                                            }
                                            break;
                                        }
                                        if (is_decl) {
                                            append_unguarded(out, src.substr(last, stmt_pos - last));
                                            out += quals;
                                            out.append(ty_id);
                                            out.push_back(' ');
                                            out.append(var_id);
                                            out += " = ";
                                            out.append(ty_id);
                                            out += "(0); if (!sm_gl_HelperInvocation) { ";
                                            out.append(var_id);
                                            out += " = ";
                                            out.append(call_stmt);
                                            out += " }";
                                            last = q;
                                            i = q;
                                            stmt_base = q;
                                            stmt_has_tok = false;
                                            ctrl_paren = false;
                                            stmt_is_case_label = false;
                                            continue;
                                        }
                                        // Case B: lvalue = fn(...); (including BDA cast LHS)
                                        if (is_lvalue_expr(lhs) || is_writable_target_lvalue(lhs)) {
                                            append_unguarded(out, src.substr(last, stmt_pos - last));
                                            const bool wrap_br = needs_dangling_else_braces(stmt_pos);
                                            if (wrap_br) out += "{ ";
                                            out += "if (!sm_gl_HelperInvocation) { ";
                                            out.append(lhs);
                                            out += " = ";
                                            out.append(call_stmt);
                                            out += " }";
                                            if (wrap_br) out += " }";
                                            last = q;
                                            i = q;
                                            stmt_base = q;
                                            stmt_has_tok = false;
                                            ctrl_paren = false;
                                            stmt_is_case_label = false;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (!stmt_has_tok) {
                if (ident == "else") {
                    stmt_base = e;
                    ctrl_paren = false;
                    stmt_is_case_label = false;
                } else {
                    stmt_has_tok = true;
                    ctrl_paren = (ident == "if" || ident == "while" || ident == "for" || ident == "switch");
                    stmt_is_case_label = (ident == "case" || ident == "default");
                }
            }
            i = e;
            continue;
        }
        if (ch == '(') { ++pdepth; stmt_has_tok = true; }
        else if (ch == ')') {
            if (pdepth > 0) --pdepth;
            if (pdepth == 0 && bdepth == 0 && ctrl_paren) {
                stmt_base = i + 1u;
                stmt_has_tok = false;
                ctrl_paren = false;
                stmt_is_case_label = false;
            }
        } else if (ch == '[') { ++bdepth; stmt_has_tok = true; }
        else if (ch == ']') { if (bdepth > 0) --bdepth; stmt_has_tok = true; }
        else if (ch == ';' && pdepth == 0 && bdepth == 0) {
            const size_t sb = (stmt_base > last) ? stmt_base : last;
            size_t stmt_pos = skip_ws(src, sb);
            if (stmt_has_tok && stmt_pos >= last && stmt_pos < i) {
                std::string_view stmt = src.substr(stmt_pos, i - stmt_pos);
                if (is_writable_mem_stmt(stmt)) {
                    append_unguarded(out, src.substr(last, stmt_pos - last));
                    const bool wrap_br = needs_dangling_else_braces(stmt_pos);
                    if (wrap_br) out += "{ ";
                    out += "if (!sm_gl_HelperInvocation) { ";
                    out.append(src.data() + stmt_pos, (i + 1u) - stmt_pos);
                    out += " }";
                    if (wrap_br) out += " }";
                    last = i + 1u;
                }
            }
            stmt_base = i + 1u;
            stmt_has_tok = false;
            ctrl_paren = false;
            stmt_is_case_label = false;
        } else if (ch == '{' || ch == '}') {
            stmt_base = i + 1u;
            stmt_has_tok = false;
            ctrl_paren = false;
            stmt_is_case_label = false;
            pdepth = 0;
            bdepth = 0;
        } else if (ch == ':' && pdepth == 0 && bdepth == 0 && stmt_is_case_label) {
            stmt_base = i + 1u;
            stmt_has_tok = false;
            ctrl_paren = false;
            stmt_is_case_label = false;
        } else {
            stmt_has_tok = true;
        }
        ++i;
    }
    append_unguarded(out, src.substr(last, n - last));
    return out;
}

std::string strip_rt_extensions_and_prim_cull(std::string_view src) {
    std::string out;
    out.reserve(src.size());
    size_t pos = 0u;
    const size_t n = src.size();
    while (pos < n) {
        size_t nl = src.find('\n', pos);
        size_t end = (nl == std::string_view::npos) ? n : (nl + 1u);
        std::string_view line = src.substr(pos, (nl == std::string_view::npos) ? (n - pos) : (nl - pos));
        std::string_view ext;
        bool drop = false;
        if (parse_extension_line(line, ext) &&
            in_list(ext, kRtDropExts, sizeof(kRtDropExts) / sizeof(kRtDropExts[0]))) {
            drop = true;
        } else {
            size_t p = 0u;
            std::string_view inner, id;
            if (consume_layout(line, p, inner) && consume_char(line, p, ';') && skip_ws(line, p) == line.size()) {
                size_t ip = 0u;
                if (read_ident(inner, ip, id) && id == "primitive_culling" && skip_ws(inner, ip) == inner.size()) {
                    drop = true;
                }
            }
        }
        if (!drop) out.append(src.data() + pos, end - pos);
        pos = end;
    }
    return out;
}

std::string rewrite_version_to_460(std::string_view head) {
    std::string out;
    out.reserve(head.size() + 8u);
    size_t pos = 0u;
    const size_t n = head.size();
    while (pos < n) {
        size_t nl = head.find('\n', pos);
        size_t end = (nl == std::string_view::npos) ? n : (nl + 1u);
        std::string_view line = head.substr(pos, (nl == std::string_view::npos) ? (n - pos) : (nl - pos));
        size_t p0 = skip_ws(line, 0u);
        size_t p = p0;
        if (p < line.size() && line[p] == '#') {
            ++p;
            std::string_view kw;
            uint32_t ver = 0u;
            if (read_ident(line, p, kw) && kw == "version" && read_u32(line, p, ver)) {
                out.append(line.data(), p0);
                out += "#version 460";
                out.append(line.data() + p, line.size() - p);
                if (nl != std::string_view::npos) out.push_back('\n');
                pos = end;
                continue;
            }
        }
        out.append(head.data() + pos, end - pos);
        pos = end;
    }
    return out;
}

bool wrap_nonuniform_descriptor_indices(std::string& src, std::string_view push_inst) {
    if (push_inst.empty() || src.find(push_inst) == std::string::npos) return false;
    std::string_view sv(src);
    std::unordered_set<std::string_view> desc_arrays;
    const size_t n = sv.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(sv, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(sv[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(sv[e])) ++e;
            if (sv.substr(i, e - i) == "layout") {
                size_t p = i;
                std::string_view inner;
                if (consume_layout(sv, p, inner) && layout_has_ident(inner, "set") && layout_has_ident(inner, "binding")) {
                    std::string_view kw;
                    bool is_desc = false;
                    while (read_ident(sv, p, kw)) {
                        if (kw == "uniform" || kw == "buffer") { is_desc = true; break; }
                        if (kw != "readonly" && kw != "writeonly" && kw != "coherent" &&
                            kw != "volatile" && kw != "restrict" &&
                            !in_list(kw, kPrecisionQuals, sizeof(kPrecisionQuals) / sizeof(kPrecisionQuals[0]))) {
                            break;
                        }
                    }
                    if (is_desc) {
                        std::string_view ty;
                        size_t q = p;
                        while (read_ident(sv, q, ty) && in_list(ty, kPrecisionQuals, sizeof(kPrecisionQuals) / sizeof(kPrecisionQuals[0]))) {
                            p = q;
                        }
                        if (read_ident(sv, p, ty)) {
                            size_t after_ty = skip_ws(sv, p);
                            if (after_ty < n && sv[after_ty] == '{') {
                                size_t rb = find_matching(sv, after_ty, '{', '}');
                                if (rb != std::string_view::npos) {
                                    size_t np = rb + 1u;
                                    std::string_view nm;
                                    if (read_ident(sv, np, nm) && consume_char(sv, np, '[')) {
                                        desc_arrays.insert(nm);
                                    }
                                    i = rb + 1u;
                                    continue;
                                }
                            } else if (is_descriptor_res_type(ty)) {
                                std::string_view nm;
                                if (read_ident(sv, p, nm) && consume_char(sv, p, '[')) {
                                    desc_arrays.insert(nm);
                                }
                            }
                        }
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    // Propagate SSA taint from the lowered batched push-constant struct `push_inst`:
    //   - `any_push`: locals whose RHS depends on `push_inst` (for nonuniformEXT descriptor indexing).
    //   - `pure_push`: single-assignment locals whose RHS is a pure function of `push_inst` & constants
    //     (dynamically uniform per draw, non-uniform across draws in a multi-draw batch -> safe & required
    //     to eliminate `subgroupBroadcastFirst(...)` on them!).
    auto is_pure_push_helper = [](std::string_view id) -> bool {
        static constexpr std::string_view kOps[] = {
            "uint", "int", "float", "bool",
            "uvec2", "uvec3", "uvec4", "ivec2", "ivec3", "ivec4", "vec2", "vec3", "vec4",
            "min", "max", "clamp", "abs", "bitfieldExtract", "bitfieldInsert",
            "floatBitsToUint", "uintBitsToFloat", "intBitsToFloat", "floatBitsToInt",
            "subgroupBroadcastFirst"
        };
        return in_list(id, kOps, sizeof(kOps) / sizeof(kOps[0]));
    };
    struct SsaDef {
        std::string_view name;
        std::string_view rhs;
    };
    std::vector<SsaDef> ssa_defs;
    std::unordered_map<std::string_view, uint32_t> write_cnt;
    static constexpr std::string_view kIntScalarTypes[] = {
        "uint", "int", "uvec2", "uvec3", "uvec4", "ivec2", "ivec3", "ivec4"
    };
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(sv, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(sv[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(sv[e])) ++e;
            std::string_view tok = sv.substr(i, e - i);
            if (in_list(tok, kIntScalarTypes, sizeof(kIntScalarTypes) / sizeof(kIntScalarTypes[0]))) {
                size_t p = e;
                std::string_view vname;
                if (read_ident(sv, p, vname)) {
                    size_t eq = skip_ws(sv, p);
                    if (eq < n && sv[eq] == '=' && (eq + 1u >= n || sv[eq + 1u] != '=')) {
                        size_t semi = eq + 1u;
                        int par = 0, brk = 0;
                        while (semi < n) {
                            size_t s2 = skip_comment_or_string(sv, semi);
                            if (s2 != semi) { semi = s2; continue; }
                            char c = sv[semi];
                            if (c == '(') ++par;
                            else if (c == ')') { if (par > 0) --par; }
                            else if (c == '[') ++brk;
                            else if (c == ']') { if (brk > 0) --brk; }
                            else if (c == ';' && par == 0 && brk == 0) break;
                            ++semi;
                        }
                        if (semi < n && sv[semi] == ';') {
                            ssa_defs.push_back({vname, trim(sv.substr(eq + 1u, semi - eq - 1u))});
                            write_cnt[vname]++;
                            i = semi + 1u;
                            continue;
                        }
                    }
                }
            } else {
                // Count any subsequent mutation of a local (v = ..., v += ..., v++, ++v, etc.)
                size_t p = skip_ws(sv, e);
                bool is_mod = false;
                if (p < n) {
                    char c = sv[p];
                    char c2 = (p + 1u < n) ? sv[p + 1u] : '\0';
                    if ((c == '=' && c2 != '=') ||
                        ((c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '&' || c == '|' || c == '^') && c2 == '=') ||
                        ((c == '+' && c2 == '+') || (c == '-' && c2 == '-')) ||
                        ((c == '<' && c2 == '<' && p + 2u < n && sv[p + 2u] == '=') ||
                         (c == '>' && c2 == '>' && p + 2u < n && sv[p + 2u] == '='))) {
                        is_mod = true;
                    }
                }
                if (is_mod) write_cnt[tok]++;
            }
            i = e;
            continue;
        }
        ++i;
    }

    std::unordered_set<std::string_view> any_push;
    std::unordered_set<std::string_view> pure_push;
    any_push.insert(push_inst);
    pure_push.insert(push_inst);

    auto expr_uses_set = [](std::string_view expr, const std::unordered_set<std::string_view>& s) -> bool {
        const size_t en = expr.size();
        for (size_t i = 0u; i < en; ) {
            size_t sk = skip_comment_or_string(expr, i);
            if (sk != i) { i = sk; continue; }
            if (expr[i] >= '0' && expr[i] <= '9') {
                size_t e = i + 1u;
                while (e < en && (is_ident_char(expr[e]) || expr[e] == '.')) ++e;
                i = e;
                continue;
            }
            if (is_ident_start(expr[i])) {
                size_t e = i + 1u;
                while (e < en && is_ident_char(expr[e])) ++e;
                bool is_member = (i > 0u && expr[i - 1u] == '.');
                if (!is_member && s.count(expr.substr(i, e - i)) != 0u) return true;
                i = e;
                continue;
            }
            ++i;
        }
        return false;
    };
    auto expr_is_pure_push = [&](std::string_view expr) -> bool {
        const size_t en = expr.size();
        bool saw_push = false;
        for (size_t i = 0u; i < en; ) {
            size_t sk = skip_comment_or_string(expr, i);
            if (sk != i) { i = sk; continue; }
            if (expr[i] >= '0' && expr[i] <= '9') {
                size_t e = i + 1u;
                while (e < en && (is_ident_char(expr[e]) || expr[e] == '.')) ++e;
                i = e;
                continue;
            }
            if (is_ident_start(expr[i])) {
                size_t e = i + 1u;
                while (e < en && is_ident_char(expr[e])) ++e;
                bool is_member = (i > 0u && expr[i - 1u] == '.');
                if (!is_member) {
                    std::string_view id = expr.substr(i, e - i);
                    if (pure_push.count(id) != 0u) {
                        saw_push = true;
                    } else if (!is_pure_push_helper(id)) {
                        return false;
                    }
                }
                i = e;
                continue;
            }
            // Reject array indexing or non-arithmetic side effects inside pure push expression
            if (expr[i] == '[') return false;
            ++i;
        }
        return saw_push;
    };

    for (int pass = 0; pass < 8; ++pass) {
        bool progressed = false;
        for (const auto& def : ssa_defs) {
            if (write_cnt[def.name] != 1u) continue;
            if (any_push.count(def.name) == 0u && expr_uses_set(def.rhs, any_push)) {
                any_push.insert(def.name);
                progressed = true;
            }
            if (pure_push.count(def.name) == 0u && expr_is_pure_push(def.rhs)) {
                pure_push.insert(def.name);
                progressed = true;
            }
        }
        if (!progressed) break;
    }

    std::string out;
    size_t last = 0u;
    bool changed = false;
    bool added_nu = false;
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(sv, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(sv[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(sv[e])) ++e;
            std::string_view tok = sv.substr(i, e - i);
            if (tok == "subgroupBroadcastFirst") {
                size_t lp = skip_ws(sv, e);
                if (lp < n && sv[lp] == '(') {
                    size_t rp = find_matching(sv, lp, '(', ')');
                    if (rp != std::string_view::npos) {
                        std::string_view expr = trim(sv.substr(lp + 1u, rp - lp - 1u));
                        if (!expr.empty() && expr_is_pure_push(expr)) {
                            if (!changed) {
                                out.reserve(src.size() + 64u);
                                changed = true;
                            }
                            out.append(src.data() + last, i - last);
                            out.push_back('(');
                            out.append(expr.data(), expr.size());
                            out.push_back(')');
                            last = rp + 1u;
                            i = rp + 1u;
                            continue;
                        }
                    }
                }
            }
            if (desc_arrays.count(tok) != 0u) {
                size_t lb = skip_ws(sv, e);
                if (lb < n && sv[lb] == '[') {
                    size_t rb = find_matching(sv, lb, '[', ']');
                    if (rb != std::string_view::npos) {
                        std::string_view expr = trim(sv.substr(lb + 1u, rb - lb - 1u));
                        size_t ep = 0u;
                        std::string_view first_id;
                        bool already = (read_ident(expr, ep, first_id) && first_id == "nonuniformEXT" &&
                                        consume_char(expr, ep, '('));
                        if (!already && !expr.empty() && expr_uses_set(expr, any_push)) {
                            if (!changed) {
                                out.reserve(src.size() + 64u);
                                changed = true;
                            }
                            added_nu = true;
                            out.append(src.data() + last, lb + 1u - last);
                            out += "nonuniformEXT(";
                            out.append(expr.data(), expr.size());
                            out.push_back(')');
                            last = rb;
                        }
                        i = rb + 1u;
                        continue;
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    if (!changed) return false;
    out.append(src.data() + last, n - last);
    src = std::move(out);
    return added_nu;
}

bool has_sampler_formal_param(std::string_view src) noexcept {
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (src[i] == '(') {
            size_t rp = find_matching(src, i, '(', ')');
            if (rp == std::string_view::npos) break;
            std::string_view inner = src.substr(i + 1u, rp - i - 1u);
            for (size_t j = 0u; j < inner.size(); ) {
                size_t isk = skip_comment_or_string(inner, j);
                if (isk != j) { j = isk; continue; }
                if (is_ident_start(inner[j])) {
                    size_t e = j + 1u;
                    while (e < inner.size() && is_ident_char(inner[e])) ++e;
                    if (in_list(inner.substr(j, e - j), kSamplerTypes, sizeof(kSamplerTypes) / sizeof(kSamplerTypes[0]))) {
                        size_t p = e;
                        std::string_view pname;
                        if (read_ident(inner, p, pname)) return true;
                    }
                    j = e;
                    continue;
                }
                ++j;
            }
            i = rp + 1u;
            continue;
        }
        ++i;
    }
    return false;
}

bool parse_uniform_res_decl(std::string_view line, UniformResDecl& out) {
    size_t p = 0u;
    std::string_view inner, kw, ty, nm;
    if (!consume_layout(line, p, inner)) return false;
    size_t ip = 0u;
    std::string_view k1, k2;
    uint32_t s = 0u, b = 0u;
    if (!read_ident(inner, ip, k1) || k1 != "set" || !consume_char(inner, ip, '=') || !read_u32(inner, ip, s)) return false;
    if (!consume_char(inner, ip, ',')) return false;
    if (!read_ident(inner, ip, k2) || k2 != "binding" || !consume_char(inner, ip, '=') || !read_u32(inner, ip, b)) return false;
    if (skip_ws(inner, ip) != inner.size()) return false;
    if (!read_ident(line, p, kw) || kw != "uniform") return false;
    if (!read_ident(line, p, ty)) return false;
    if (in_list(ty, kPrecisionQuals, sizeof(kPrecisionQuals) / sizeof(kPrecisionQuals[0]))) {
        if (!read_ident(line, p, ty)) return false;
    }
    if (!in_list(ty, kSamplerTypes, sizeof(kSamplerTypes) / sizeof(kSamplerTypes[0]))) return false;
    if (!read_ident(line, p, nm)) return false;
    if (!consume_char(line, p, ';')) return false;
    if (skip_ws(line, p) != line.size()) return false;
    out = UniformResDecl{s, b, std::string(ty), std::string(nm)};
    return true;
}

std::vector<TexelBufDecl> find_texel_buffer_decls(std::string_view src) {
    std::vector<TexelBufDecl> res;
    if (src.find("samplerBuffer") == std::string_view::npos) return res;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == "layout") {
                size_t p = i;
                std::string_view inner, kw, ty, nm;
                if (consume_layout(src, p, inner) && read_ident(src, p, kw) && kw == "uniform" && read_ident(src, p, ty)) {
                    if (in_list(ty, kPrecisionQuals, sizeof(kPrecisionQuals) / sizeof(kPrecisionQuals[0]))) {
                        if (!read_ident(src, p, ty)) { i = e; continue; }
                    }
                    if ((ty == "samplerBuffer" || ty == "usamplerBuffer" || ty == "isamplerBuffer") &&
                        read_ident(src, p, nm) && consume_char(src, p, ';')) {
                        uint32_t s = 0u, b = 0u;
                        if (layout_get_u32(inner, "set", s) && layout_get_u32(inner, "binding", b)) {
                            res.push_back(TexelBufDecl{i, p - i, s, b, std::string(ty), std::string(nm)});
                        }
                        i = p;
                        continue;
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    return res;
}

bool parse_vec4_array_member(std::string_view inner, Vec4ArrayMember& out) {
    size_t p = 0u;
    std::string_view lay;
    consume_layout(inner, p, lay);
    std::string_view ty, nm;
    uint32_t cnt = 0u;
    if (!read_ident(inner, p, ty) || (ty != "vec4" && ty != "uvec4" && ty != "ivec4")) return false;
    if (!read_ident(inner, p, nm)) return false;
    if (!consume_char(inner, p, '[') || !read_u32(inner, p, cnt) || !consume_char(inner, p, ']')) return false;
    if (!consume_char(inner, p, ';') || skip_ws(inner, p) != inner.size()) return false;
    out = Vec4ArrayMember{std::string(ty), std::string(nm), cnt};
    return true;
}

bool parse_trivial_frag_depth(std::string_view main_slice, std::string& out_var, char& out_swiz) {
    size_t p = 0u;
    std::string_view lhs, rhs;
    if (!consume_char(main_slice, p, '{')) return false;
    if (!read_ident(main_slice, p, lhs) || lhs != "sm_gl_FragDepth") return false;
    if (!consume_char(main_slice, p, '=')) return false;
    if (!read_ident(main_slice, p, rhs)) return false;
    constexpr std::string_view kPfx = "sm_io_in_";
    if (rhs.size() <= kPfx.size() || rhs.substr(0u, kPfx.size()) != kPfx) return false;
    for (size_t k = kPfx.size(); k < rhs.size(); ++k) {
        if (!is_digit(rhs[k])) return false;
    }
    char sw = '\0';
    size_t q = skip_ws(main_slice, p);
    if (q < main_slice.size() && main_slice[q] == '.') {
        ++q;
        if (q >= main_slice.size()) return false;
        char c = main_slice[q];
        if (c != 'x' && c != 'y' && c != 'z' && c != 'w') return false;
        sw = c;
        p = q + 1u;
    }
    if (!consume_char(main_slice, p, ';') || !consume_char(main_slice, p, '}') || skip_ws(main_slice, p) != main_slice.size()) {
        return false;
    }
    out_var.assign(rhs.data(), rhs.size());
    out_swiz = sw;
    return true;
}

bool parse_version_line(std::string_view line) noexcept {
    size_t p = skip_ws(line, 0u);
    if (p >= line.size() || line[p] != '#') return false;
    ++p;
    if (p >= line.size() || !is_ident_start(line[p])) return false;
    size_t e = p + 1u;
    while (e < line.size() && is_ident_char(line[e])) ++e;
    return line.substr(p, e - p) == "version";
}

bool parse_extension_line(std::string_view line, std::string_view& out_ext) noexcept {
    size_t p = skip_ws(line, 0u);
    if (p >= line.size() || line[p] != '#') return false;
    ++p;
    if (p >= line.size() || !is_ident_start(line[p])) return false;
    size_t e = p + 1u;
    while (e < line.size() && is_ident_char(line[e])) ++e;
    if (line.substr(p, e - p) != "extension") return false;
    size_t q = skip_ws(line, e);
    size_t qe = q;
    while (qe < line.size() && is_ident_char(line[qe])) ++qe;
    out_ext = line.substr(q, qe - q);
    return true;
}

bool parse_qual_stmt_line(std::string_view line) noexcept {
    size_t p = 0u;
    std::string_view q, nm;
    if (!read_ident(line, p, q) || (q != "invariant" && q != "precise")) return false;
    if (!read_ident(line, p, nm)) return false;
    return consume_char(line, p, ';') && skip_ws(line, p) == line.size();
}

bool parse_layout_dir_line(std::string_view line, std::string_view& out_layout,
                           std::string_view& out_dir, bool require_empty_body) noexcept {
    size_t p = 0u;
    std::string_view inner, dir;
    if (!consume_layout(line, p, inner)) return false;
    if (!read_ident(line, p, dir) || (dir != "in" && dir != "out")) return false;
    if (require_empty_body) {
        if (!consume_char(line, p, ';') || skip_ws(line, p) != line.size()) return false;
    } else {
        std::string_view t = trim(line.substr(p));
        if (t.empty() || t.back() != ';') return false;
    }
    out_layout = inner;
    out_dir = dir;
    return true;
}

bool parse_per_vertex_line(std::string_view line) noexcept {
    size_t p = 0u;
    std::string_view dir, nm;
    return read_ident(line, p, dir) && (dir == "in" || dir == "out") &&
           read_ident(line, p, nm) && nm == "gl_PerVertex";
}

bool parse_builtin_block_line(std::string_view line) noexcept {
    size_t p = 0u;
    std::string_view inner;
    consume_layout(line, p, inner);
    std::string_view tok;
    while (read_ident(line, p, tok)) {
        if (tok == "perprimitiveEXT" || tok == "perprimitiveNV") continue;
        if (tok == "in" || tok == "out") {
            std::string_view nm;
            return read_ident(line, p, nm) &&
                   in_list(nm, kBuiltinBlockNames, sizeof(kBuiltinBlockNames) / sizeof(kBuiltinBlockNames[0]));
        }
        return false;
    }
    return false;
}

bool parse_builtin_io_line(std::string_view line, bool allow_mesh_quals) noexcept {
    size_t p = 0u;
    std::string_view inner;
    consume_layout(line, p, inner);
    std::string_view tok;
    bool saw_dir = false;
    while (read_ident(line, p, tok)) {
        if (tok == "in" || tok == "out") { saw_dir = true; break; }
        if (tok == "flat" || tok == "noperspective" || tok == "smooth" ||
            tok == "centroid" || tok == "sample" || tok == "invariant" || tok == "precise") continue;
        if (!allow_mesh_quals && tok == "patch") continue;
        if (allow_mesh_quals && (tok == "perprimitiveEXT" || tok == "perprimitiveNV")) continue;
        return false;
    }
    if (!saw_dir) return false;
    std::string_view rest = trim(line.substr(p));
    if (rest.empty() || rest.back() != ';') return false;
    bool has_gl = false;
    for (size_t i = 0u; i + 1u < rest.size(); ) {
        size_t sk = skip_comment_or_string(rest, i);
        if (sk != i) { i = sk; continue; }
        if (rest[i] == '{' || rest[i] == ';') return false;
        if (is_ident_start(rest[i])) {
            size_t e = i + 1u;
            while (e < rest.size() && is_ident_char(rest[e])) ++e;
            std::string_view id = rest.substr(i, e - i);
            if (id.size() > 3u && id.substr(0u, 3u) == "gl_") has_gl = true;
            i = e;
            continue;
        }
        ++i;
    }
    return has_gl;
}

bool parse_located_io_line(std::string_view line, std::string_view& out_dir,
                           std::string& out_decl, bool allow_mesh_quals) {
    size_t p = 0u;
    size_t save = p;
    std::string_view pre;
    if (read_ident(line, p, pre)) {
        bool ok_pre = allow_mesh_quals ? (pre == "perprimitiveEXT" || pre == "perprimitiveNV")
                                       : in_list(pre, kPreIoQuals, sizeof(kPreIoQuals) / sizeof(kPreIoQuals[0]));
        if (!ok_pre) p = save;
    }
    std::string_view inner;
    if (!consume_layout(line, p, inner)) return false;
    uint32_t loc = 0u;
    if (!layout_get_u32(inner, "location", loc)) return false;
    std::string_view tok;
    while (read_ident(line, p, tok)) {
        if (tok == "in" || tok == "out") {
            size_t ds = skip_ws(line, p);
            std::string_view rest = trim(line.substr(ds));
            if (rest.size() < 2u || rest.back() != ';') return false;
            out_dir = tok;
            std::string_view decl = rest.substr(0u, rest.size() - 1u);
            out_decl.assign(decl.data(), decl.size());
            return true;
        }
        if (!in_list(tok, kPostIoQuals, sizeof(kPostIoQuals) / sizeof(kPostIoQuals[0]))) return false;
    }
    return false;
}

bool parse_task_payload_line(std::string_view line, std::string& out_type,
                             std::string& out_name, std::string& out_arr) {
    size_t p = 0u;
    std::string_view kw, ty, nm;
    if (!read_ident(line, p, kw) || kw != "taskPayloadSharedEXT") return false;
    if (!read_ident(line, p, ty) || !read_ident(line, p, nm)) return false;
    std::string arr;
    size_t q = skip_ws(line, p);
    if (q < line.size() && line[q] == '[') {
        size_t rb = find_matching(line, q, '[', ']');
        if (rb == std::string_view::npos) return false;
        arr.assign(line.data() + p, rb + 1u - p);
        p = rb + 1u;
    }
    if (!consume_char(line, p, ';') || skip_ws(line, p) != line.size()) return false;
    out_type.assign(ty.data(), ty.size());
    out_name.assign(nm.data(), nm.size());
    out_arr = std::move(arr);
    return true;
}

std::vector<AsDeclMatch> find_as_decls(std::string_view src) {
    std::vector<AsDeclMatch> res;
    if (src.find("accelerationStructureEXT") == std::string_view::npos) return res;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            if (src.substr(i, e - i) == "layout") {
                size_t p = i;
                std::string_view inner, kw, ty, nm;
                if (consume_layout(src, p, inner) &&
                    read_ident(src, p, kw) && kw == "uniform" &&
                    read_ident(src, p, ty) && ty == "accelerationStructureEXT" &&
                    read_ident(src, p, nm)) {
                    std::string arr;
                    size_t q = skip_ws(src, p);
                    if (q < n && src[q] == '[') {
                        size_t rb = find_matching(src, q, '[', ']');
                        if (rb == std::string_view::npos) { i = e; continue; }
                        arr.assign(src.data() + p, rb + 1u - p);
                        p = rb + 1u;
                    }
                    if (consume_char(src, p, ';')) {
                        res.push_back(AsDeclMatch{i, p - i, std::string(inner), std::string(nm), std::move(arr)});
                        i = p;
                        continue;
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    return res;
}

bool parse_as_decl_line(std::string_view line, AsDeclMatch& out) {
    size_t p = skip_ws(line, 0u);
    std::string_view inner, kw, ty, nm;
    if (!consume_layout(line, p, inner)) return false;
    if (!read_ident(line, p, kw) || kw != "uniform") return false;
    if (!read_ident(line, p, ty) || ty != "accelerationStructureEXT") return false;
    if (!read_ident(line, p, nm)) return false;
    std::string arr;
    size_t q = skip_ws(line, p);
    if (q < line.size() && line[q] == '[') {
        size_t rb = find_matching(line, q, '[', ']');
        if (rb == std::string_view::npos) return false;
        arr.assign(line.data() + p, rb + 1u - p);
        p = rb + 1u;
    }
    if (!consume_char(line, p, ';') || skip_ws(line, p) != line.size()) return false;
    out = AsDeclMatch{0u, line.size(), std::string(inner), std::string(nm), std::move(arr)};
    return true;
}

std::vector<HoCallMatch> find_ho_calls(std::string_view src) {
    std::vector<HoCallMatch> res;
    constexpr std::string_view kPfx = "_sm_ho_";
    if (src.find(kPfx) == std::string_view::npos) return res;
    const size_t n = src.size();
    for (size_t i = 0u; i < n; ) {
        size_t sk = skip_comment_or_string(src, i);
        if (sk != i) { i = sk; continue; }
        if (is_ident_start(src[i])) {
            size_t e = i + 1u;
            while (e < n && is_ident_char(src[e])) ++e;
            std::string_view tok = src.substr(i, e - i);
            if (tok.size() > kPfx.size() + 2u && tok.substr(0u, kPfx.size()) == kPfx) {
                size_t lp = skip_ws(src, e);
                if (lp < n && src[lp] == '(') {
                    size_t d_end = tok.size();
                    size_t d_start = d_end;
                    while (d_start > kPfx.size() && is_digit(tok[d_start - 1u])) --d_start;
                    if (d_start < d_end && d_start > kPfx.size() && tok[d_start - 1u] == '_') {
                        uint32_t idx = 0u;
                        size_t tmp = 0u;
                        if (read_u32(tok.substr(d_start, d_end - d_start), tmp, idx)) {
                            size_t stem_end = d_start - 1u;
                            bool has_pay = false;
                            uint32_t pay_id = 0u;
                            size_t pd_start = stem_end;
                            while (pd_start > kPfx.size() && is_digit(tok[pd_start - 1u])) --pd_start;
                            if (pd_start < stem_end && pd_start > kPfx.size() + 1u && tok[pd_start - 1u] == 'p') {
                                size_t us_start = pd_start - 1u;
                                while (us_start > kPfx.size() && tok[us_start - 1u] == '_') --us_start;
                                if (us_start < pd_start - 1u && us_start > kPfx.size()) {
                                    uint32_t pid = 0u;
                                    size_t ptmp = 0u;
                                    if (read_u32(tok.substr(pd_start, stem_end - pd_start), ptmp, pid)) {
                                        has_pay = true;
                                        pay_id = pid;
                                        stem_end = us_start;
                                    }
                                }
                            }
                            bool base_ok = (stem_end > kPfx.size());
                            for (size_t k = kPfx.size(); k < stem_end && base_ok; ++k) {
                                if (!((tok[k] >= 'a' && tok[k] <= 'z') || tok[k] == '_')) base_ok = false;
                            }
                            if (base_ok) {
                                res.push_back(HoCallMatch{i, lp + 1u, std::string(tok.substr(0u, stem_end)), has_pay, pay_id, idx});
                                i = lp + 1u;
                                continue;
                            }
                        }
                    }
                }
            }
            i = e;
            continue;
        }
        ++i;
    }
    return res;
}

bool parse_rt_loc_var_line(std::string_view line, std::string_view kw, bool allow_in_suffix,
                           int& out_loc, std::string& out_type, std::string& out_name) {
    size_t p = 0u;
    std::string_view inner, q, ty, nm;
    if (!consume_layout(line, p, inner)) return false;
    uint32_t loc = 0u;
    if (!layout_get_u32(inner, "location", loc)) return false;
    if (!read_ident(line, p, q)) return false;
    bool match = (q.size() >= kw.size() + 3u && q.substr(0u, kw.size()) == kw &&
                  (q.substr(kw.size()) == "EXT" || (allow_in_suffix && q.substr(kw.size()) == "InEXT")));
    if (!match) return false;
    if (!read_ident(line, p, ty) || !read_ident(line, p, nm)) return false;
    if (!consume_char(line, p, ';') || skip_ws(line, p) != line.size()) return false;
    out_loc = static_cast<int>(loc);
    out_type.assign(ty.data(), ty.size());
    out_name.assign(nm.data(), nm.size());
    return true;
}

bool parse_hit_attr_line(std::string_view line, std::string& out_type, std::string& out_name) {
    size_t p = 0u;
    std::string_view kw, ty, nm;
    if (!read_ident(line, p, kw) || kw != "hitAttributeEXT") return false;
    if (!read_ident(line, p, ty) || !read_ident(line, p, nm)) return false;
    if (!consume_char(line, p, ';') || skip_ws(line, p) != line.size()) return false;
    out_type.assign(ty.data(), ty.size());
    out_name.assign(nm.data(), nm.size());
    return true;
}

bool parse_struct_decl_line(std::string_view line, std::string& out_name) {
    size_t p = 0u;
    std::string_view kw, nm;
    if (!read_ident(line, p, kw) || kw != "struct") return false;
    if (!read_ident(line, p, nm)) return false;
    out_name.assign(nm.data(), nm.size());
    return true;
}

bool parse_field_name_before_semi(std::string_view line, std::string& out_name) {
    size_t semi = line.find(';');
    if (semi == std::string_view::npos) return false;
    size_t end = semi;
    while (end > 0u && is_space(line[end - 1u])) --end;
    if (end > 0u && line[end - 1u] == ']') {
        size_t lb = line.rfind('[', end - 1u);
        if (lb == std::string_view::npos) return false;
        end = lb;
        while (end > 0u && is_space(line[end - 1u])) --end;
    }
    size_t start = end;
    while (start > 0u && is_ident_char(line[start - 1u])) --start;
    if (start == end || !is_ident_start(line[start])) return false;
    out_name.assign(line.data() + start, end - start);
    return true;
}

} // namespace smrast::spirv::glsl
