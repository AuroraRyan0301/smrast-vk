// frag_lower_shade.cpp — Fragment lowering RT pack/store & shade body emitters
#include "frag_lower_internal.h"

namespace smrast::spirv {

bool FragLowerCtx::sm_body_uses_ident(const std::string& id) {
        if (id.empty()) return true;
        auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
        size_t fn_start = body.find("void sm_user_fs_main()");
        if (fn_start == std::string::npos) fn_start = 0;
        // Also scan any helper functions declared before sm_user_fs_main() by checking inside function bodies (depth > 0 after ')')
        size_t pos = fn_start;
        while (pos < body.size()) {
            size_t f = body.find(id, pos);
            if (f == std::string::npos) break;
            bool lb = (f == 0) || (!is_id(body[f - 1]) && body[f - 1] != '.');
            bool rb = (f + id.size() >= body.size()) || !is_id(body[f + id.size()]);
            if (lb && rb) return true;
            pos = f + 1;
        }
        // Check if any helper function precedes sm_user_fs_main()
        if (fn_start > 0 && body.find('(', 0) < fn_start) {
            int depth = 0;
            bool after_paren = false;
            for (size_t i = 0; i < fn_start; ++i) {
                char c = body[i];
                if (c == ')') after_paren = true;
                else if (c == ';') after_paren = false;
                else if (c == '{') { if (after_paren || depth > 0) depth++; }
                else if (c == '}') { if (depth > 0) { depth--; if (depth == 0) after_paren = false; } }
                else if (depth > 0 && i + id.size() <= fn_start && body.compare(i, id.size(), id) == 0) {
                    bool lb = (i == 0) || (!is_id(body[i - 1]) && body[i - 1] != '.');
                    bool rb = (i + id.size() >= fn_start) || !is_id(body[i + id.size()]);
                    if (lb && rb) return true;
                }
            }
        }
        return false;
}

void FragLowerCtx::emit_rt_pack_write(int rt_i, int kfc, uint32_t kwm, const std::string& buf, const std::string& ind, bool f16_rn) {
        auto apply_u32_lop = [&](const std::string& sw_expr, bool bgra_order) {
            if (!hints.logic_op_en) {
                ss << ind << buf << "[rpidx] = " << sw_expr << ";\n";
            } else {
                uint32_t bmask = 0;
                if (!bgra_order) {
                    if (kwm & 1u) bmask |= 0x000000FFu;
                    if (kwm & 2u) bmask |= 0x0000FF00u;
                    if (kwm & 4u) bmask |= 0x00FF0000u;
                    if (kwm & 8u) bmask |= 0xFF000000u;
                } else {
                    if (kwm & 4u) bmask |= 0x000000FFu;
                    if (kwm & 2u) bmask |= 0x0000FF00u;
                    if (kwm & 1u) bmask |= 0x00FF0000u;
                    if (kwm & 8u) bmask |= 0xFF000000u;
                }
                ss << ind << "{ uint sw = " << sw_expr << "; uint dw = " << buf << "[rpidx]; uint lw = sm_logic_op(" << hints.logic_op << "u, sw, dw); "
                   << buf << "[rpidx] = (dw & ~" << bmask << "u) | (lw & " << bmask << "u); }\n";
            }
        };
        if (kfc >= 0) {
            if (kfc == 0)      apply_u32_lop("sm_pack_unorm4x8_hw(out_c)", false);
            else if (kfc == 1) apply_u32_lop("sm_pack_unorm4x8_hw(out_c.bgra)", true);
            else if (kfc == 2) apply_u32_lop("sm_pack_srgb4x8_hw(out_c, false)", false);
            else if (kfc == 3) apply_u32_lop("sm_pack_srgb4x8_hw(out_c, true)", true);
            else if (kfc == 4) {
                const char* pf = f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz";
                ss << ind << "{ vec4 s16 = sm_safe_f16(out_c); " << buf << "[rpidx*2u] = " << pf << "(s16.rg); " << buf << "[rpidx*2u+1u] = " << pf << "(s16.ba); }\n";
            }
            else if (kfc == 5) ss << ind << buf << "[rpidx] = sm_f32_to_uf11(out_c.r) | (sm_f32_to_uf11(out_c.g) << 11u) | (sm_f32_to_uf10(out_c.b) << 22u);\n";
            else if (kfc == 6) ss << ind << buf << "[rpidx] = floatBitsToUint((isnan(out_c.r) || isinf(out_c.r)) ? 0.0 : out_c.r);\n";
            else if (kfc == 7) ss << ind << buf << "[rpidx] = " << (f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz") << "(sm_safe_f16(out_c).rg);\n";
            else if (kfc == 8) ss << ind << buf << "[rpidx*4u]=floatBitsToUint(out_c.r); " << buf << "[rpidx*4u+1u]=floatBitsToUint(out_c.g); " << buf << "[rpidx*4u+2u]=floatBitsToUint(out_c.b); " << buf << "[rpidx*4u+3u]=floatBitsToUint(out_c.a);\n";
            else if (kfc == 9) { ss << ind << "{ vec4 cl = clamp(out_c, 0.0, 1.0); uint sw9 = sm_unorm10_hw(cl.r)|(sm_unorm10_hw(cl.g)<<10u)|(sm_unorm10_hw(cl.b)<<20u)|(uint(round(cl.a*3.0))<<30u);\n";
                if (hints.logic_op_en) ss << ind << buf << "[rpidx] = sm_logic_op(" << hints.logic_op << "u, sw9, " << buf << "[rpidx]); }\n";
                else ss << ind << buf << "[rpidx] = sw9; }\n"; }
            else if (kfc == 10) ss << ind << buf << "[rpidx*2u] = floatBitsToUint(out_c.r); " << buf << "[rpidx*2u+1u] = floatBitsToUint(out_c.g);\n";
            else if (kfc == 12) apply_u32_lop("packSnorm4x8(clamp(out_c, -1.0, 1.0))", false);
            else if (kfc == 13) { uint32_t m13 = ((kwm&1u)?0xFFFFu:0u)|((kwm&2u)?0xFFFF0000u:0u);
                if (hints.logic_op_en) ss << ind << "{ uint sw=packUnorm2x16(clamp(out_c.rg,0.0,1.0)); uint dw=" << buf << "[rpidx]; " << buf << "[rpidx]=(dw&~" << m13 << "u)|(sm_logic_op(" << hints.logic_op << "u,sw,dw)&" << m13 << "u); }\n";
                else ss << ind << buf << "[rpidx] = packUnorm2x16(clamp(out_c.rg, 0.0, 1.0));\n"; }
            else if (kfc == 14) { uint32_t m14 = ((kwm&1u)?0xFFFFu:0u)|((kwm&2u)?0xFFFF0000u:0u);
                if (hints.logic_op_en) ss << ind << "{ uint sw=packSnorm2x16(clamp(out_c.rg,-1.0,1.0)); uint dw=" << buf << "[rpidx]; " << buf << "[rpidx]=(dw&~" << m14 << "u)|(sm_logic_op(" << hints.logic_op << "u,sw,dw)&" << m14 << "u); }\n";
                else ss << ind << buf << "[rpidx] = packSnorm2x16(clamp(out_c.rg, -1.0, 1.0));\n"; }
            else if (kfc == 15) {
                if (hints.logic_op_en) ss << ind << buf << "[rpidx*2u]=sm_logic_op(" << hints.logic_op << "u,packUnorm2x16(clamp(out_c.rg,0.0,1.0))," << buf << "[rpidx*2u]); " << buf << "[rpidx*2u+1u]=sm_logic_op(" << hints.logic_op << "u,packUnorm2x16(clamp(out_c.ba,0.0,1.0))," << buf << "[rpidx*2u+1u]);\n";
                else ss << ind << buf << "[rpidx*2u] = packUnorm2x16(clamp(out_c.rg, 0.0, 1.0)); " << buf << "[rpidx*2u+1u] = packUnorm2x16(clamp(out_c.ba, 0.0, 1.0));\n"; }
            else if (kfc == 16) {
                if (hints.logic_op_en) ss << ind << buf << "[rpidx*2u]=sm_logic_op(" << hints.logic_op << "u,packSnorm2x16(clamp(out_c.rg,-1.0,1.0))," << buf << "[rpidx*2u]); " << buf << "[rpidx*2u+1u]=sm_logic_op(" << hints.logic_op << "u,packSnorm2x16(clamp(out_c.ba,-1.0,1.0))," << buf << "[rpidx*2u+1u]);\n";
                else ss << ind << buf << "[rpidx*2u] = packSnorm2x16(clamp(out_c.rg, -1.0, 1.0)); " << buf << "[rpidx*2u+1u] = packSnorm2x16(clamp(out_c.ba, -1.0, 1.0));\n"; }
            else if (kfc == 17) ss << ind << "{ uint sh=(rpidx&3u)<<3u; uint v8=sm_unorm8_hw(out_c.r)&0xFFu; " << (hints.logic_op_en ? ("v8=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v8,(" + buf + "[rpidx>>2u]>>sh)&0xFFu)&0xFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>2u],~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u],v8<<sh); }\n";
            else if (kfc == 21) ss << ind << "{ uint sh=(rpidx&3u)<<3u; uint v8=uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu; " << (hints.logic_op_en ? ("v8=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v8,(" + buf + "[rpidx>>2u]>>sh)&0xFFu)&0xFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>2u],~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u],v8<<sh); }\n";
            else if (kfc == 18) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=(sm_unorm8_hw(out_c.r)&0xFFu)|((sm_unorm8_hw(out_c.g)&0xFFu)<<8u); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 22) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=(uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu)|((uint(int(round(clamp(out_c.g,-1.0,1.0)*127.0)))&0xFFu)<<8u); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 19) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=" << (f16_rn ? "packHalf2x16(vec2(sm_safe_f16(out_c).r, 0.0))" : "sm_f32_to_f16_rtz(sm_safe_f16(out_c).r)") << "&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 20) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=uint(round(clamp(out_c.r,0.0,1.0)*65535.0))&0xFFFFu; " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 23) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=uint(int(round(clamp(out_c.r,-1.0,1.0)*32767.0)))&0xFFFFu; " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 31) ss << ind << "{ uint sh=(rpidx&1u)<<4u; vec3 c=clamp(out_c.rgb,0.0,1.0); uint v16=(uint(round(c.r*31.0))<<11u)|(uint(round(c.g*63.0))<<5u)|uint(round(c.b*31.0)); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 32) ss << ind << "{ uint sh=(rpidx&1u)<<4u; vec4 c=clamp(out_c,0.0,1.0); uint v16=(uint(round(c.r*15.0))<<12u)|(uint(round(c.g*15.0))<<8u)|(uint(round(c.b*15.0))<<4u)|uint(round(c.a*15.0)); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
        } else {
            const char* pf = f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz";
            ss << ind << "if (fc == 4u)       { vec4 s16 = sm_safe_f16(out_c); " << buf << "[rpidx*2u] = " << pf << "(s16.rg); " << buf << "[rpidx*2u+1u] = " << pf << "(s16.ba); }\n";
            ss << ind << "else if (fc == 10u) { " << buf << "[rpidx*2u] = floatBitsToUint(out_c.r); " << buf << "[rpidx*2u+1u] = floatBitsToUint(out_c.g); }\n";
            ss << ind << "else if (fc == 15u) { " << buf << "[rpidx*2u] = packUnorm2x16(clamp(out_c.rg,0.0,1.0)); " << buf << "[rpidx*2u+1u] = packUnorm2x16(clamp(out_c.ba,0.0,1.0)); }\n";
            ss << ind << "else if (fc == 16u) { " << buf << "[rpidx*2u] = packSnorm2x16(clamp(out_c.rg,-1.0,1.0)); " << buf << "[rpidx*2u+1u] = packSnorm2x16(clamp(out_c.ba,-1.0,1.0)); }\n";
            ss << ind << "else if (fc == 8u)  { " << buf << "[rpidx*4u]=floatBitsToUint(out_c.r); " << buf << "[rpidx*4u+1u]=floatBitsToUint(out_c.g); " << buf << "[rpidx*4u+2u]=floatBitsToUint(out_c.b); " << buf << "[rpidx*4u+3u]=floatBitsToUint(out_c.a); }\n";
            ss << ind << "else if (fc == 17u) { uint sh=(rpidx&3u)<<3u; uint v8=sm_unorm8_hw(out_c.r)&0xFFu; atomicAnd(" << buf << "[rpidx>>2u], ~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u], v8<<sh); }\n";
            ss << ind << "else if (fc == 21u) { uint sh=(rpidx&3u)<<3u; uint v8=uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu; atomicAnd(" << buf << "[rpidx>>2u], ~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u], v8<<sh); }\n";
            ss << ind << "else if (fc == 18u) { uint sh=(rpidx&1u)<<4u; uint v16=(sm_unorm8_hw(out_c.r)&0xFFu)|((sm_unorm8_hw(out_c.g)&0xFFu)<<8u); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 22u) { uint sh=(rpidx&1u)<<4u; uint v16=(uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu)|((uint(int(round(clamp(out_c.g,-1.0,1.0)*127.0)))&0xFFu)<<8u); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 19u) { uint sh=(rpidx&1u)<<4u; uint v16=" << (f16_rn ? "packHalf2x16(vec2(sm_safe_f16(out_c).r, 0.0))" : "sm_f32_to_f16_rtz(sm_safe_f16(out_c).r)") << "&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 20u) { uint sh=(rpidx&1u)<<4u; uint v16=uint(round(clamp(out_c.r,0.0,1.0)*65535.0))&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 23u) { uint sh=(rpidx&1u)<<4u; uint v16=uint(int(round(clamp(out_c.r,-1.0,1.0)*32767.0)))&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 31u) { uint sh=(rpidx&1u)<<4u; vec3 c=clamp(out_c.rgb,0.0,1.0); uint v16=(uint(round(c.r*31.0))<<11u)|(uint(round(c.g*63.0))<<5u)|uint(round(c.b*31.0)); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 32u) { uint sh=(rpidx&1u)<<4u; vec4 c=clamp(out_c,0.0,1.0); uint v16=(uint(round(c.r*15.0))<<12u)|(uint(round(c.g*15.0))<<8u)|(uint(round(c.b*15.0))<<4u)|uint(round(c.a*15.0)); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            if (hints.logic_op_en) {
                ss << ind << "else { uint sw = sm_pack_u32_fmt(out_c, fc); uint dw = " << buf << "[rpidx]; uint lw = sm_logic_op(" << hints.logic_op << "u, sw, dw);\n"
                   << ind << "       bool bgr = (fc == 1u || fc == 3u); uint bm = (bgr ? (((wm&4u)!=0u?0xFFu:0u)|((wm&2u)!=0u?0xFF00u:0u)|((wm&1u)!=0u?0xFF0000u:0u)) : (((wm&1u)!=0u?0xFFu:0u)|((wm&2u)!=0u?0xFF00u:0u)|((wm&4u)!=0u?0xFF0000u:0u))) | ((wm&8u)!=0u?0xFF000000u:0u);\n"
                   << ind << "       " << buf << "[rpidx] = (dw & ~bm) | (lw & bm); }\n";
            } else {
                ss << ind << "else { " << buf << "[rpidx] = sm_pack_u32_fmt(out_c, fc); }\n";
            }
        }
}

void FragLowerCtx::emit_rt_bacc_clamp(int kfc, const std::string& ind) {
        if (kfc >= 0) {
            if (kfc == 0 || kfc == 1)
                ss << ind << "out_c = vec4((min(uvec4(4095u), uvec4(clamp(out_c, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u) * (1.0 / 255.0);\n";
            else if (kfc == 2 || kfc == 3)
                ss << ind << "out_c = vec4(sm_srgb_to_lin(float(sm_srgb8_hw(out_c.r)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.g)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.b)) * (1.0 / 255.0)), float(sm_srgb_alpha_hw(out_c.a)) * (1.0 / 255.0));\n";
            else if (kfc <= 3 || kfc == 9 || kfc == 13 || kfc == 15 || kfc == 17 || kfc == 18 || kfc == 20 || kfc == 31 || kfc == 32)
                ss << ind << "out_c = clamp(out_c, 0.0, 1.0);\n";
            else if (kfc == 12 || kfc == 14 || kfc == 16 || kfc == 21 || kfc == 22 || kfc == 23)
                ss << ind << "out_c = clamp(out_c, -1.0, 1.0);\n";
            else if (kfc == 4 || kfc == 7 || kfc == 19)
                ss << ind << "{ vec4 _b16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(packHalf2x16(_b16.rg)), unpackHalf2x16(packHalf2x16(_b16.ba))); }\n";
            else if (kfc == 5)
                ss << ind << "out_c = vec4(sm_uf11_to_f32(sm_f32_to_uf11(out_c.r)), sm_uf11_to_f32(sm_f32_to_uf11(out_c.g)), sm_uf10_to_f32(sm_f32_to_uf10(out_c.b)), 1.0);\n";
        } else {
            ss << ind << "if (fc == 0u || fc == 1u) out_c = vec4((min(uvec4(4095u), uvec4(clamp(out_c, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u) * (1.0 / 255.0);\n";
            ss << ind << "else if (fc == 2u || fc == 3u) out_c = vec4(sm_srgb_to_lin(float(sm_srgb8_hw(out_c.r)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.g)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.b)) * (1.0 / 255.0)), float(sm_srgb_alpha_hw(out_c.a)) * (1.0 / 255.0));\n";
            ss << ind << "else if (fc == 9u || fc == 13u || fc == 15u || fc == 17u || fc == 18u || fc == 20u || fc == 31u || fc == 32u) out_c = clamp(out_c, 0.0, 1.0);\n";
            ss << ind << "else if (fc == 12u || fc == 14u || fc == 16u || fc == 21u || fc == 22u || fc == 23u) out_c = clamp(out_c, -1.0, 1.0);\n";
            ss << ind << "else if (fc == 4u || fc == 7u || fc == 19u) { vec4 _b16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(packHalf2x16(_b16.rg)), unpackHalf2x16(packHalf2x16(_b16.ba))); }\n";
            ss << ind << "else if (fc == 5u) out_c = vec4(sm_uf11_to_f32(sm_f32_to_uf11(out_c.r)), sm_uf11_to_f32(sm_f32_to_uf11(out_c.g)), sm_uf10_to_f32(sm_f32_to_uf10(out_c.b)), 1.0);\n";
        }
}

void FragLowerCtx::emit_rt_store(int rt_i, const ReflectedIO& io, bool reg_bacc_ctx, bool pf_sample1) {
        std::string buf = "sm_col" + std::to_string(rt_i);
        std::string rts = std::to_string(rt_i) + "u";
        auto u4 = [&](const char* f) -> std::string {
            return std::string("sm_fs.") + f + "[" + std::to_string(rt_i >> 2) + "u]." + "xyzw"[rt_i & 3];
        };
        auto bf_or = [&](int8_t kv, const char* f) -> std::string {
            return (kv >= 0) ? (std::to_string((int)kv) + "u") : u4(f);
        };
        int kfc = hints.rt_fmt[rt_i];
        bool ben = hints.blend_en[rt_i] && !hints.logic_op_en;
        uint32_t kwm = hints.write_mask[rt_i] & 0xFu;
        if (kwm == 0u) return;

        ss << "        if ((sm_fs.rt_active_mask & (1u << " << rts << ")) != 0u) {\n";
        if (vsfs_can_dclr && rt_i == 0 && !pf_sample1) ss << "            sm_wrote_rt0 = true;\n";
        ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x" << (pf_sample1 ? " + 1u" : "") << ";\n";
        bool is_int_io = (io.basetype == SPVC_BASETYPE_UINT32 || io.basetype == SPVC_BASETYPE_INT32 ||
                          kfc == 11 || (kfc >= 24 && kfc <= 30));
        if (is_int_io) {
            ss << "            uvec4 iv = ";
            if (io.vecsize == 4)      ss << "uvec4(" << io.name << ");\n";
            else if (io.vecsize == 3) ss << "uvec4(" << io.name << ", 0u);\n";
            else if (io.vecsize == 2) ss << "uvec4(" << io.name << ", 0u, 0u);\n";
            else                      ss << "uvec4(uint(" << io.name << "), 0u, 0u, 0u);\n";
            ss << "            uint ifc = " << (kfc >= 0 ? (std::to_string(kfc) + "u") : u4("rt_fmt")) << ";\n";
            auto lop_w = [&](const std::string& sw, const std::string& dw) -> std::string {
                if (!hints.logic_op_en) return sw;
                return "sm_logic_op(" + std::to_string(hints.logic_op) + "u, " + sw + ", " + dw + ")";
            };
            const bool int_full_wm = (kfc >= 0 && kwm == 0xFu);
            if (!int_full_wm) {
                ss << "            uint iwm = " << (kfc >= 0 ? (std::to_string(kwm) + "u") : (u4("rt_write_mask") + " & 0xFu")) << ";\n";
            }
            auto store_u32_m = [&](const std::string& idx_e, const std::string& sw_e, const char* bm_e) {
                if (int_full_wm) {
                    ss << "                " << buf << "[" << idx_e << "] = " << lop_w(sw_e, buf + "[" + idx_e + "]") << ";\n";
                } else {
                    ss << "                { uint _bm = " << bm_e << "; if (_bm == 0xFFFFFFFFu) { "
                       << buf << "[" << idx_e << "] = " << lop_w(sw_e, buf + "[" + idx_e + "]") << "; } "
                       << "else if (_bm != 0u) { uint _dw = " << buf << "[" << idx_e << "]; uint _rw = "
                       << lop_w(sw_e, "_dw") << "; " << buf << "[" << idx_e << "] = (_dw & ~_bm) | (_rw & _bm); } }\n";
                }
            };
            ss << "            if (ifc == 17u) {\n"
               << (int_full_wm ? "" : "                if ((iwm & 1u) != 0u) {\n")
               << "                uint sh = (rpidx & 3u) << 3u; uint dw = (" << buf << "[rpidx >> 2u] >> sh) & 0xFFu;\n"
               << "                uint v8 = (" << lop_w("iv.x & 0xFFu", "dw") << ") & 0xFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 2u], ~(0xFFu << sh)); atomicOr(" << buf << "[rpidx >> 2u], v8 << sh);\n"
               << (int_full_wm ? "" : "                }\n")
               << "            } else if (ifc == 20u) {\n"
               << (int_full_wm ? "" : "                if ((iwm & 1u) != 0u) {\n")
               << "                uint sh = (rpidx & 1u) << 4u; uint dw = (" << buf << "[rpidx >> 1u] >> sh) & 0xFFFFu;\n"
               << "                uint v16 = (" << lop_w("iv.x & 0xFFFFu", "dw") << ") & 0xFFFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 1u], ~(0xFFFFu << sh)); atomicOr(" << buf << "[rpidx >> 1u], v16 << sh);\n"
               << (int_full_wm ? "" : "                }\n")
               << "            } else if (ifc == 24u) {\n";
            if (int_full_wm) {
                ss << "                uint sh = (rpidx & 1u) << 4u; uint dw = (" << buf << "[rpidx >> 1u] >> sh) & 0xFFFFu;\n"
                   << "                uint sw = (iv.x & 0xFFu) | ((iv.y & 0xFFu) << 8u);\n"
                   << "                uint v16 = (" << lop_w("sw", "dw") << ") & 0xFFFFu;\n"
                   << "                atomicAnd(" << buf << "[rpidx >> 1u], ~(0xFFFFu << sh)); atomicOr(" << buf << "[rpidx >> 1u], v16 << sh);\n";
            } else {
                ss << "                uint _bm = (((iwm & 1u) != 0u) ? 0x00FFu : 0u) | (((iwm & 2u) != 0u) ? 0xFF00u : 0u);\n"
                   << "                if (_bm != 0u) {\n"
                   << "                uint sh = (rpidx & 1u) << 4u; uint dw = (" << buf << "[rpidx >> 1u] >> sh) & 0xFFFFu;\n"
                   << "                uint sw = (iv.x & 0xFFu) | ((iv.y & 0xFFu) << 8u);\n"
                   << "                uint v16 = (" << lop_w("sw", "dw") << ") & _bm;\n"
                   << "                atomicAnd(" << buf << "[rpidx >> 1u], ~(_bm << sh)); atomicOr(" << buf << "[rpidx >> 1u], v16 << sh);\n"
                   << "                }\n";
            }
            ss << "            } else if (ifc == 25u) {\n"
               << "                uint sw = (iv.x & 0xFFu) | ((iv.y & 0xFFu) << 8u) | ((iv.z & 0xFFu) << 16u) | ((iv.w & 0xFFu) << 24u);\n";
            store_u32_m("rpidx", "sw", "(((iwm & 1u) != 0u) ? 0x000000FFu : 0u) | (((iwm & 2u) != 0u) ? 0x0000FF00u : 0u) | (((iwm & 4u) != 0u) ? 0x00FF0000u : 0u) | (((iwm & 8u) != 0u) ? 0xFF000000u : 0u)");
            ss << "            } else if (ifc == 26u) {\n"
               << "                uint sw = (iv.x & 0xFFFFu) | ((iv.y & 0xFFFFu) << 16u);\n";
            store_u32_m("rpidx", "sw", "(((iwm & 1u) != 0u) ? 0x0000FFFFu : 0u) | (((iwm & 2u) != 0u) ? 0xFFFF0000u : 0u)");
            ss << "            } else if (ifc == 30u) {\n"
               << "                uint sw = (iv.x & 1023u) | ((iv.y & 1023u) << 10u) | ((iv.z & 1023u) << 20u) | ((iv.w & 3u) << 30u);\n";
            store_u32_m("rpidx", "sw", "(((iwm & 1u) != 0u) ? 0x000003FFu : 0u) | (((iwm & 2u) != 0u) ? 0x000FFC00u : 0u) | (((iwm & 4u) != 0u) ? 0x3FF00000u : 0u) | (((iwm & 8u) != 0u) ? 0xC0000000u : 0u)");
            ss << "            } else if (ifc == 27u) {\n"
               << "                uint sw0 = (iv.x & 0xFFFFu) | ((iv.y & 0xFFFFu) << 16u), sw1 = (iv.z & 0xFFFFu) | ((iv.w & 0xFFFFu) << 16u);\n";
            store_u32_m("rpidx*2u", "sw0", "(((iwm & 1u) != 0u) ? 0x0000FFFFu : 0u) | (((iwm & 2u) != 0u) ? 0xFFFF0000u : 0u)");
            store_u32_m("rpidx*2u+1u", "sw1", "(((iwm & 4u) != 0u) ? 0x0000FFFFu : 0u) | (((iwm & 8u) != 0u) ? 0xFFFF0000u : 0u)");
            ss << "            } else if (ifc == 28u) {\n"
               << (int_full_wm ? "" : "                if ((iwm & 1u) != 0u) ")
               << buf << "[rpidx*2u] = " << lop_w("iv.x", buf + "[rpidx*2u]") << ";\n"
               << (int_full_wm ? "" : "                if ((iwm & 2u) != 0u) ")
               << buf << "[rpidx*2u+1u] = " << lop_w("iv.y", buf + "[rpidx*2u+1u]") << ";\n"
               << "            } else if (ifc == 29u) {\n"
               << (int_full_wm ? "" : "                if ((iwm & 1u) != 0u) ")
               << buf << "[rpidx*4u+0u] = " << lop_w("iv.x", buf + "[rpidx*4u+0u]") << ";\n"
               << (int_full_wm ? "" : "                if ((iwm & 2u) != 0u) ")
               << buf << "[rpidx*4u+1u] = " << lop_w("iv.y", buf + "[rpidx*4u+1u]") << ";\n"
               << (int_full_wm ? "" : "                if ((iwm & 4u) != 0u) ")
               << buf << "[rpidx*4u+2u] = " << lop_w("iv.z", buf + "[rpidx*4u+2u]") << ";\n"
               << (int_full_wm ? "" : "                if ((iwm & 8u) != 0u) ")
               << buf << "[rpidx*4u+3u] = " << lop_w("iv.w", buf + "[rpidx*4u+3u]") << ";\n"
               << "            } else {\n"
               << (int_full_wm ? "" : "                if ((iwm & 1u) != 0u) ")
               << buf << "[rpidx] = " << lop_w("iv.x", buf + "[rpidx]") << ";\n"
               << "            }\n";
            ss << "        }\n";
            return;
        }
        const bool reg_bacc = (reg_bacc_ctx && ben && !is_int_io);
        const std::string bacc_var = (pf_sample1 ? "sm_bacc1_" : "sm_bacc_") + std::to_string(rt_i);
        const std::string bacc_v   = (pf_sample1 ? "sm_bacc1_v_" : "sm_bacc_v_") + std::to_string(rt_i);
        ss << "            vec4 out_c = ";
        if (io.vecsize == 4) ss << "vec4(" << io.name << ");\n";
        else if (io.vecsize == 3) ss << "vec4(" << io.name << ", 1.0);\n";
        else if (io.vecsize == 2) ss << "vec4(" << io.name << ", 0.0, 1.0);\n";
        else ss << "vec4(float(" << io.name << "), 0.0, 0.0, 1.0);\n";
        if (hints.line_smooth) {
            ss << "            if ((sm_fs.line_stipple_cfg & (1u << 26u)) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n"
               << "                float _v0 = sm_clip_verts[vi0 + 15u].y;\n"
               << "                float _vp = _v0 + (sm_clip_verts[vi1 + 15u].y - _v0) * l1 + (sm_clip_verts[vi2 + 15u].y - _v0) * l2;\n"
               << "                float _hw = sm_clip_verts[vi0 + 15u].w;\n"
               << "                float _cov = clamp((_hw + 0.6 - abs(_vp)) / 1.2, 0.0, 1.0);\n"
               << "                out_c.a *= _cov;\n"
               << "            }\n";
        }
        if (hints.alpha_to_one) {
            ss << "            if ((sm_fs.extra_cfg2 & 2u) != 0u) out_c.a = 1.0;\n";
        }
        if (ben) {
            ss << "            vec4 src1_c = ";
            if (rt_i == 0 && dual_src1) {
                if (dual_src1->vecsize == 4)      ss << "vec4(" << dual_src1->name << ");\n";
                else if (dual_src1->vecsize == 3) ss << "vec4(" << dual_src1->name << ", 1.0);\n";
                else if (dual_src1->vecsize == 2) ss << "vec4(" << dual_src1->name << ", 0.0, 1.0);\n";
                else                              ss << "vec4(float(" << dual_src1->name << "), 0.0, 0.0, 1.0);\n";
            } else {
                ss << "vec4(0.0);\n";
            }
        }

        const bool do_direct_img0 = (fs_direct_rt0_en && rt_i == 0 && !hints.logic_op_en);
        if (do_direct_img0) {
            ss << "            if ((sm_fs.extra_cfg & 0x80000000u) != 0u) {\n"
               << "                vec4 sm_dc = out_c;\n"
               << "                uint sm_dfc = sm_fs.rt_fmt[0].x;\n"
               << "                if (sm_dfc == 4u || sm_dfc == 7u || sm_dfc == 19u) sm_dc = sm_safe_f16(sm_dc);\n"
               << "                else if (sm_dfc == 6u) sm_dc.r = (isnan(sm_dc.r) || isinf(sm_dc.r)) ? 0.0 : sm_dc.r;\n"
               << "                imageStore(sm_direct_rt0, ivec2(p), sm_dc);\n"
               << "            } else {\n";
        }
        if (kfc >= 0) {
            bool need_wm = (kwm != 0xFu);
            bool need_rmw = ben || (need_wm && !hints.logic_op_en);
            if (need_rmw) {
                ss << "            vec4 dst_c;\n";
                if (reg_bacc) {
                    ss << "            if (sm_sp_blend && !sm_nanite_blay && " << bacc_v << ") {\n"
                       << "                dst_c = " << bacc_var << ";\n"
                       << "            } else {\n";
                }
                if (kfc == 4)       ss << "            dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx*2u]), unpackHalf2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 10) ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*2u]), uintBitsToFloat(" << buf << "[rpidx*2u+1u]), 0.0, 1.0);\n";
                else if (kfc == 15) ss << "            dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx*2u]), unpackUnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 16) ss << "            dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx*2u]), unpackSnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 8)  ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*4u]), uintBitsToFloat(" << buf << "[rpidx*4u+1u]), uintBitsToFloat(" << buf << "[rpidx*4u+2u]), uintBitsToFloat(" << buf << "[rpidx*4u+3u]));\n";
                else if (kfc == 5)  ss << "            { uint pk = " << buf << "[rpidx]; dst_c = vec4(sm_uf11_to_f32(pk&0x7FFu), sm_uf11_to_f32((pk>>11u)&0x7FFu), sm_uf10_to_f32((pk>>22u)&0x3FFu), 1.0); }\n";
                else if (kfc == 6)  ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx]), 0.0, 0.0, 1.0);\n";
                else if (kfc == 7)  ss << "            dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 9)  ss << "            { uint pk = " << buf << "[rpidx]; dst_c = vec4(float(pk&1023u)/1023.0, float((pk>>10u)&1023u)/1023.0, float((pk>>20u)&1023u)/1023.0, float((pk>>30u)&3u)/3.0); }\n";
                else if (kfc == 12) ss << "            dst_c = unpackSnorm4x8(" << buf << "[rpidx]);\n";
                else if (kfc == 13) ss << "            dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 14) ss << "            dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 17) ss << "            { uint b8 = (" << buf << "[rpidx >> 2u] >> ((rpidx & 3u) << 3u)) & 0xFFu; dst_c = vec4(float(b8)/255.0, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 21) ss << "            { int s8 = bitfieldExtract(int(" << buf << "[rpidx >> 2u]), int((rpidx & 3u) << 3u), 8); dst_c = vec4(max(float(s8)/127.0, -1.0), 0.0, 0.0, 1.0); }\n";
                else if (kfc == 18) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float(w16&255u)/255.0, float((w16>>8u)&255u)/255.0, 0.0, 1.0); }\n";
                else if (kfc == 22) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,8))/127.0,-1.0), max(float(bitfieldExtract(int(w16),8,8))/127.0,-1.0), 0.0, 1.0); }\n";
                else if (kfc == 19) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(unpackHalf2x16(w16).x, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 20) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float(w16)/65535.0, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 23) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,16))/32767.0,-1.0), 0.0, 0.0, 1.0); }\n";
                else if (kfc == 31) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float((w16>>11u)&31u)/31.0, float((w16>>5u)&63u)/63.0, float(w16&31u)/31.0, 1.0); }\n";
                else if (kfc == 32) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float((w16>>12u)&15u)/15.0, float((w16>>8u)&15u)/15.0, float((w16>>4u)&15u)/15.0, float(w16&15u)/15.0); }\n";
                else if (kfc == 1)  ss << "            dst_c = unpackUnorm4x8(" << buf << "[rpidx]).bgra;\n";
                else if (kfc == 2)  ss << "            { dst_c = unpackUnorm4x8(" << buf << "[rpidx]); dst_c.rgb = vec3(sm_srgb_to_lin(dst_c.r), sm_srgb_to_lin(dst_c.g), sm_srgb_to_lin(dst_c.b)); }\n";
                else if (kfc == 3)  ss << "            { dst_c = unpackUnorm4x8(" << buf << "[rpidx]).bgra; dst_c.rgb = vec3(sm_srgb_to_lin(dst_c.r), sm_srgb_to_lin(dst_c.g), sm_srgb_to_lin(dst_c.b)); }\n";
                else                ss << "            dst_c = unpackUnorm4x8(" << buf << "[rpidx]);\n";
                if (reg_bacc) {
                    ss << "            }\n";
                }
                if (ben) {
                    const bool kfc_unorm = (kfc <= 3 || kfc == 9 || kfc == 13 || kfc == 15 || kfc == 17 || kfc == 18 || kfc == 20 || kfc == 31 || kfc == 32);
                    const bool kfc_snorm = (kfc == 12 || kfc == 14 || kfc == 16 || kfc == 21 || kfc == 22 || kfc == 23);
                    if (kfc_unorm) {
                        ss << "            out_c = clamp(out_c, 0.0, 1.0);\n";
                        if (rt_i == 0 && dual_src1) ss << "            src1_c = clamp(src1_c, 0.0, 1.0);\n";
                    } else if (kfc_snorm) {
                        ss << "            out_c = clamp(out_c, -1.0, 1.0);\n";
                        if (rt_i == 0 && dual_src1) ss << "            src1_c = clamp(src1_c, -1.0, 1.0);\n";
                    } else if (kfc == 4 || kfc == 7 || kfc == 19) {
                        ss << "            { vec4 _s16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(sm_pack_f16x2_rtz(_s16.rg)), unpackHalf2x16(sm_pack_f16x2_rtz(_s16.ba))); }\n";
                    }
                    if (hints.has_adv_blend) {
                        ss << "            uint _bop = " << u4("rt_blend_op") << ";\n"
                           << "            if (_bop >= 16u) {\n";
                        if (kfc <= 3) ss << "                out_c = roundEven(clamp(out_c, 0.0, 1.0) * 255.0) * (1.0 / 255.0);\n";
                        ss << "                out_c = sm_adv_blend(_bop - 16u, out_c, dst_c, sm_fs.adv_blend_cfg);\n"
                           << "            } else {\n";
                    }
                    if (kfc == 0 || kfc == 1 || kfc == 17 || kfc == 18) {
                        ss << "            ivec4 _su = sm_u8_q4(out_c), _du = ivec4(clamp(dst_c, 0.0, 1.0) * 255.0 + 0.5), _s1u = sm_u8_q4(src1_c), _bcu = sm_u8_q4(sm_fs.blend_const);\n";
                        ss << "            ivec3 _sfr = sm_bf_u8(" << bf_or(hints.src_blend[rt_i], "rt_src_blend") << ", _su, _du, _s1u, _bcu).rgb;\n";
                        ss << "            ivec3 _dfr = sm_bf_u8(" << bf_or(hints.dst_blend[rt_i], "rt_dst_blend") << ", _su, _du, _s1u, _bcu).rgb;\n";
                        ss << "            int   _sfa = sm_bf_u8(" << bf_or(hints.src_alpha[rt_i], "rt_src_alpha") << ", _su, _du, _s1u, _bcu).a;\n";
                        ss << "            int   _dfa = sm_bf_u8(" << bf_or(hints.dst_alpha[rt_i], "rt_dst_alpha") << ", _su, _du, _s1u, _bcu).a;\n";
                        ss << "            out_c = vec4(sm_bc3_u8(" << bf_or(hints.blend_op[rt_i], "rt_blend_op") << ", _su.rgb, _du.rgb, _sfr, _dfr), "
                           << "sm_bc1_u8(" << bf_or(hints.alpha_op[rt_i], "rt_alpha_op") << ", _su.a, _du.a, _sfa, _dfa)) * (1.0 / 255.0);\n";
                    } else {
                        ss << "            vec3 sf_rgb = sm_blend_factor(" << bf_or(hints.src_blend[rt_i], "rt_src_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                        ss << "            vec3 df_rgb = sm_blend_factor(" << bf_or(hints.dst_blend[rt_i], "rt_dst_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                        ss << "            float sf_a  = sm_blend_factor(" << bf_or(hints.src_alpha[rt_i], "rt_src_alpha") << ", out_c, dst_c, src1_c).a;\n";
                        ss << "            float df_a  = sm_blend_factor(" << bf_or(hints.dst_alpha[rt_i], "rt_dst_alpha") << ", out_c, dst_c, src1_c).a;\n";
                        if (kfc_unorm) {
                            ss << "            sf_rgb = clamp(sf_rgb, 0.0, 1.0); df_rgb = clamp(df_rgb, 0.0, 1.0); sf_a = clamp(sf_a, 0.0, 1.0); df_a = clamp(df_a, 0.0, 1.0);\n";
                        } else if (kfc_snorm) {
                            ss << "            sf_rgb = clamp(sf_rgb, -1.0, 1.0); df_rgb = clamp(df_rgb, -1.0, 1.0); sf_a = clamp(sf_a, -1.0, 1.0); df_a = clamp(df_a, -1.0, 1.0);\n";
                        }
                        ss << "            out_c = vec4(sm_blend_combine3(" << bf_or(hints.blend_op[rt_i], "rt_blend_op") << ", out_c.rgb, dst_c.rgb, sf_rgb, df_rgb), "
                           << "sm_blend_combine1(" << bf_or(hints.alpha_op[rt_i], "rt_alpha_op") << ", out_c.a, dst_c.a, sf_a, df_a));\n";
                    }
                    if (hints.has_adv_blend) ss << "            }\n";
                }
                if (need_wm && !hints.logic_op_en) {
                    ss << "            out_c = mix(dst_c, out_c, bvec4("
                       << ((kwm & 1u) ? "true" : "false") << ", "
                       << ((kwm & 2u) ? "true" : "false") << ", "
                       << ((kwm & 4u) ? "true" : "false") << ", "
                       << ((kwm & 8u) ? "true" : "false") << "));\n";
                }
            }
            if (reg_bacc) {
                ss << "            if (sm_sp_blend && !sm_nanite_blay) {\n";
                emit_rt_bacc_clamp(kfc, "                ");
                ss << "                " << bacc_var << " = out_c;\n"
                   << "                " << bacc_v << " = true;\n"
                   << "            } else {\n";
                emit_rt_pack_write(rt_i, kfc, kwm, buf, "                ", ben);
                ss << "            }\n";
            } else {
                emit_rt_pack_write(rt_i, kfc, kwm, buf, "            ", ben);
            }
        } else {
            ss << "            uint fc = " << u4("rt_fmt") << ";\n";
            ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            ss << "            if (wm != 0u) {\n";
            ss << "                bool do_bl = (" << u4("rt_blend_en") << " != 0u)" << (hints.logic_op_en ? " && false" : "") << ";\n";
            ss << "                if (do_bl || wm != 0xFu) {\n";
            ss << "                    vec4 dst_c;\n";
            if (reg_bacc) {
                ss << "                    if (sm_sp_blend && !sm_nanite_blay && " << bacc_v << ") {\n"
                   << "                        dst_c = " << bacc_var << ";\n"
                   << "                    } else {\n";
            }
            ss << "                    if (fc == 4u)       dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx*2u]), unpackHalf2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 10u) dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*2u]), uintBitsToFloat(" << buf << "[rpidx*2u+1u]), 0.0, 1.0);\n";
            ss << "                    else if (fc == 15u) dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx*2u]), unpackUnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 16u) dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx*2u]), unpackSnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 8u)  dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*4u]), uintBitsToFloat(" << buf << "[rpidx*4u+1u]), uintBitsToFloat(" << buf << "[rpidx*4u+2u]), uintBitsToFloat(" << buf << "[rpidx*4u+3u]));\n";
            ss << "                    else if (fc == 17u) { uint b8 = (" << buf << "[rpidx>>2u] >> ((rpidx&3u)<<3u)) & 0xFFu; dst_c = vec4(float(b8)/255.0, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 21u) { int s8 = bitfieldExtract(int(" << buf << "[rpidx>>2u]), int((rpidx&3u)<<3u), 8); dst_c = vec4(max(float(s8)/127.0, -1.0), 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 18u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float(w16&255u)/255.0, float((w16>>8u)&255u)/255.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 22u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,8))/127.0,-1.0), max(float(bitfieldExtract(int(w16),8,8))/127.0,-1.0), 0.0, 1.0); }\n";
            ss << "                    else if (fc == 19u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(unpackHalf2x16(w16).x, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 20u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float(w16)/65535.0, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 23u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,16))/32767.0,-1.0), 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 31u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float((w16>>11u)&31u)/31.0, float((w16>>5u)&63u)/63.0, float(w16&31u)/31.0, 1.0); }\n";
            ss << "                    else if (fc == 32u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float((w16>>12u)&15u)/15.0, float((w16>>8u)&15u)/15.0, float((w16>>4u)&15u)/15.0, float(w16&15u)/15.0); }\n";
            ss << "                    else dst_c = sm_unpack_u32_fmt(" << buf << "[rpidx], fc);\n";
            if (reg_bacc) {
                ss << "                    }\n";
            }
            if (ben) {
                ss << "                    if (do_bl) {\n";
                ss << "                        bool _bl_unorm = (fc <= 3u || fc == 9u || fc == 13u || fc == 15u || fc == 17u || fc == 18u || fc == 20u || fc == 31u || fc == 32u);\n";
                ss << "                        bool _bl_snorm = (!_bl_unorm) && (fc == 12u || fc == 14u || fc == 16u || fc == 21u || fc == 22u || fc == 23u);\n";
                ss << "                        if (_bl_unorm) { out_c = clamp(out_c, 0.0, 1.0);";
                if (rt_i == 0 && dual_src1) ss << " src1_c = clamp(src1_c, 0.0, 1.0);";
                ss << " }\n";
                ss << "                        else if (_bl_snorm) { out_c = clamp(out_c, -1.0, 1.0);";
                if (rt_i == 0 && dual_src1) ss << " src1_c = clamp(src1_c, -1.0, 1.0);";
                ss << " }\n";
                ss << "                        else if (fc == 4u || fc == 7u || fc == 19u) { vec4 _s16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(sm_pack_f16x2_rtz(_s16.rg)), unpackHalf2x16(sm_pack_f16x2_rtz(_s16.ba))); }\n";
                if (hints.has_adv_blend) {
                    ss << "                        uint _bop = " << u4("rt_blend_op") << ";\n"
                       << "                        if (_bop >= 16u) {\n"
                       << "                            if (fc <= 3u) out_c = roundEven(clamp(out_c, 0.0, 1.0) * 255.0) * (1.0 / 255.0);\n"
                       << "                            out_c = sm_adv_blend(_bop - 16u, out_c, dst_c, sm_fs.adv_blend_cfg);\n"
                       << "                        } else {\n";
                }
                ss << "                        if (fc == 0u || fc == 1u || fc == 17u || fc == 18u) {\n";
                ss << "                            ivec4 _su = sm_u8_q4(out_c), _du = ivec4(clamp(dst_c, 0.0, 1.0) * 255.0 + 0.5), _s1u = sm_u8_q4(src1_c), _bcu = sm_u8_q4(sm_fs.blend_const);\n";
                ss << "                            ivec3 _sfr = sm_bf_u8(" << bf_or(hints.src_blend[rt_i], "rt_src_blend") << ", _su, _du, _s1u, _bcu).rgb;\n";
                ss << "                            ivec3 _dfr = sm_bf_u8(" << bf_or(hints.dst_blend[rt_i], "rt_dst_blend") << ", _su, _du, _s1u, _bcu).rgb;\n";
                ss << "                            int   _sfa = sm_bf_u8(" << bf_or(hints.src_alpha[rt_i], "rt_src_alpha") << ", _su, _du, _s1u, _bcu).a;\n";
                ss << "                            int   _dfa = sm_bf_u8(" << bf_or(hints.dst_alpha[rt_i], "rt_dst_alpha") << ", _su, _du, _s1u, _bcu).a;\n";
                ss << "                            out_c = vec4(sm_bc3_u8(" << bf_or(hints.blend_op[rt_i], "rt_blend_op") << ", _su.rgb, _du.rgb, _sfr, _dfr), "
                   << "sm_bc1_u8(" << bf_or(hints.alpha_op[rt_i], "rt_alpha_op") << ", _su.a, _du.a, _sfa, _dfa)) * (1.0 / 255.0);\n";
                ss << "                        } else {\n";
                ss << "                            vec3 sf_rgb = sm_blend_factor(" << bf_or(hints.src_blend[rt_i], "rt_src_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                ss << "                            vec3 df_rgb = sm_blend_factor(" << bf_or(hints.dst_blend[rt_i], "rt_dst_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                ss << "                            float sf_a  = sm_blend_factor(" << bf_or(hints.src_alpha[rt_i], "rt_src_alpha") << ", out_c, dst_c, src1_c).a;\n";
                ss << "                            float df_a  = sm_blend_factor(" << bf_or(hints.dst_alpha[rt_i], "rt_dst_alpha") << ", out_c, dst_c, src1_c).a;\n";
                ss << "                            if (_bl_unorm) { sf_rgb = clamp(sf_rgb, 0.0, 1.0); df_rgb = clamp(df_rgb, 0.0, 1.0); sf_a = clamp(sf_a, 0.0, 1.0); df_a = clamp(df_a, 0.0, 1.0); }\n";
                ss << "                            else if (_bl_snorm) { sf_rgb = clamp(sf_rgb, -1.0, 1.0); df_rgb = clamp(df_rgb, -1.0, 1.0); sf_a = clamp(sf_a, -1.0, 1.0); df_a = clamp(df_a, -1.0, 1.0); }\n";
                ss << "                            out_c = vec4(sm_blend_combine3(" << bf_or(hints.blend_op[rt_i], "rt_blend_op") << ", out_c.rgb, dst_c.rgb, sf_rgb, df_rgb), "
                   << "sm_blend_combine1(" << bf_or(hints.alpha_op[rt_i], "rt_alpha_op") << ", out_c.a, dst_c.a, sf_a, df_a));\n";
                ss << "                        }\n";
                if (hints.has_adv_blend) ss << "                        }\n";
                ss << "                    }\n";
            }
            if (!hints.logic_op_en)
                ss << "                    if (wm != 0xFu) out_c = mix(dst_c, out_c, bvec4((wm&1u)!=0u, (wm&2u)!=0u, (wm&4u)!=0u, (wm&8u)!=0u));\n";
            ss << "                }\n";
            if (reg_bacc) {
                ss << "                if (sm_sp_blend && !sm_nanite_blay) {\n";
                emit_rt_bacc_clamp(-1, "                    ");
                ss << "                    " << bacc_var << " = out_c;\n"
                   << "                    " << bacc_v << " = true;\n"
                   << "                } else {\n";
                emit_rt_pack_write(rt_i, -1, 0xFu, buf, "                    ", ben);
                ss << "                }\n";
            } else {
                emit_rt_pack_write(rt_i, -1, 0xFu, buf, "                ", ben);
            }
            ss << "            }\n";
        }
        if (do_direct_img0) ss << "            }\n";
        ss << "        }\n";
}

void FragLowerCtx::emit_shade_body(const char* eff_tri_expr, bool is_quad_mode, bool is_full_cov, bool use_shared_q, bool in_m4, bool quad_occ, bool in_m5) {
        const bool in_m4_ded = in_m4;
        const bool fb_smem   = (in_m4 || in_m5);
        if (fb_smem) {
            ss << "        uvec4 _fidx = sm_fb_idx[" << eff_tri_expr << "];\n";
            ss << "        vec4  _fzi  = sm_fb_zinv[" << eff_tri_expr << "];\n";
            ss << "        vec4  _fiw  = sm_fb_invw[" << eff_tri_expr << "];\n";
        } else if (use_shared_q) {
            ss << "        SmTriSetup ts = sm_qt[" << eff_tri_expr << "];\n";
        } else {
            ss << "        SmTriSetup ts = sm_tris[" << eff_tri_expr << "];\n";
        }
        if (is_quad_mode) {
            ss << "        uint sm_draw_id = 0u;\n";
        } else if (fb_smem) {
            ss << "        uint sm_draw_id = (_fidx.w >> 16u) & 0xFFFu;\n";
        } else {
            ss << "        uint sm_draw_id = (ts.idx.w >> 16u) & 0xFFFu;\n";
        }
        if (use_bindless_set) ss << "        sm_bl_mat_base = (sm_fs.batch_push_base + sm_draw_id) * 64u;\n";
        if (batched_push || fused_shared_push) ss << push_init_code;
        if (batched_dyn_ubo)  ss << dyn_ubo_init_code;
        if (use_bindless_bda) ss << bindless_ubo_init_code;
        if (fb_smem) {
            if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_PrimitiveID"))
                ss << "        sm_gl_PrimitiveID = int((_fidx.x >> 23u) | ((_fidx.y >> 23u) << 9u) | ((_fidx.z >> 23u) << 18u));\n";
            if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_Layer"))
                ss << "        sm_gl_Layer = (sm_fs.fs_ext_pad.x != 0u) ? int(p.y / sm_fs.fs_ext_pad.x) : int(sm_fs.view_index);\n";
            if (sm_body_uses_ident("sm_gl_FrontFacing"))
                ss << "        sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
            else if (in_m4_ded)
                ss << "        if (SM_M4_STENCIL) sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
            else if (!in_m5)
                ss << "        sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
        } else {
            ss << "        sm_gl_PrimitiveID = int((ts.idx.x >> 23u) | ((ts.idx.y >> 23u) << 9u) | ((ts.idx.z >> 23u) << 18u));\n";
            ss << "        sm_gl_Layer = (sm_fs.fs_ext_pad.x != 0u) ? int(p.y / sm_fs.fs_ext_pad.x) : int(sm_fs.view_index);\n";
            ss << "        sm_gl_FrontFacing = (ts.idx.w & 0x80000000u) != 0u;\n";
        }
        if (in_m5) {
            ss << "        float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n";
            ss << "        bool sm_m2_ctr = false;\n";
            ss << "        float vfx = fx, vfy = fy;\n";
        } else if (in_m4_ded) {
            ss << "        float fx = qfx, fy = qfy;\n";
            if (hints.has_vrs) {
                ss << "        float _sm_vrs_fx = fx, _sm_vrs_fy = fy;\n"
                   << "        if (sm_vrs_coarse && (sm_vrs_rw > 1u || sm_vrs_rh > 1u)) { fx = sm_vrs_cxy.x; fy = sm_vrs_cxy.y; }\n";
            }
            ss << "        bool sm_m2_ctr = (SM_M4_MSAA >= 2u) && ((sm_fs.extra_cfg & 0x07000000u) == 0x05000000u);\n";
            ss << "        float vfx = fx, vfy = fy;\n";
            ss << "        if ((SM_M4_MSAA >= 2u) && sm_m2_ctr) {\n";
            ss << "            float _bx = float(p.x & ~1u), _by = float(p.y & ~1u);\n";
            ss << "            vfx = _bx + (((p.y & 1u) != 0u && (p.x & 1u) == 0u) ? 3.0 : 1.0);\n";
            ss << "            vfy = _by + (((p.y & 1u) != 0u && (p.x & 1u) != 0u) ? 3.0 : 1.0);\n";
            ss << "        }\n";
        } else {
            ss << "        float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n";
            ss << "        if ((sm_fs.extra_cfg2 & 2048u) != 0u) {\n";
            ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "                uint _sl_id = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
            ss << "                vec2 _sl = sm_fs.sample_locs[_sl_id];\n";
            ss << "                fx = float(p.x & ~1u) + _sl.x * 2.0;\n";
            ss << "                fy = float(p.y & ~1u) + _sl.y * 2.0;\n";
            ss << "            } else {\n";
            ss << "                fx = float(p.x) + sm_fs.sample_locs[0].x;\n";
            ss << "                fy = float(p.y) + sm_fs.sample_locs[0].y;\n";
            ss << "            }\n";
            ss << "        } else if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "            if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
            ss << "                fx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
            ss << "                fy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
            ss << "            } else {\n";
            ss << "                fx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
            ss << "                fy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
            ss << "            }\n";
            ss << "        }\n";
            ss << "        bool sm_m2_ctr = ((sm_fs.extra_cfg & 0x07000000u) == 0x05000000u);\n";
            ss << "        float vfx = fx, vfy = fy;\n";
            ss << "        if (sm_m2_ctr) {\n";
            ss << "            float _bx = float(p.x & ~1u), _by = float(p.y & ~1u);\n";
            ss << "            vfx = _bx + (((p.y & 1u) != 0u && (p.x & 1u) == 0u) ? 3.0 : 1.0);\n";
            ss << "            vfy = _by + (((p.y & 1u) != 0u && (p.x & 1u) != 0u) ? 3.0 : 1.0);\n";
            ss << "        }\n";
        }
        ss << "        precise float l0, l1, l2, pz;\n";
        ss << "        precise float vl0, vl1, vl2, vpz;\n";
        if ((in_m4_ded || (!is_quad_mode && !in_m5)) && (hints.depth_write_en || hints.stencil_en || uses_frag_depth))
            ss << "        precise float pz1 = 0.0;\n";
        ss << "        float b0, b1, b2, wsum;\n";
        if (use_shared_q && !is_full_cov) {
            ss << "        SmTriSetup pe_b = sm_qe[" << eff_tri_expr << "];\n";
            ss << "        if ((pe_b.idx.w & 1u) != 0u) {\n";
            ss << "            vec3 _qpt = vec3(fx, fy, 1.0);\n";
            ss << "            precise float _he0 = dot(pe_b.v0.xyz, _qpt), _he1 = dot(pe_b.v1.xyz, _qpt), _he2 = dot(pe_b.v2.xyz, _qpt);\n";
            ss << "            precise float _hs = (_he0 + _he1) + _he2;\n";
            ss << "            precise float _ihs = (abs(_hs) > 1e-12) ? (1.0 / _hs) : 0.0;\n";
            ss << "            b0 = _he0 * _ihs; b1 = _he1 * _ihs; b2 = _he2 * _ihs;\n";
            ss << "            vec4 _hc0 = sm_qhom_c0[" << eff_tri_expr << "], _hc1 = sm_qhom_c1[" << eff_tri_expr << "], _hc2 = sm_qhom_c2[" << eff_tri_expr << "];\n";
            ss << "            precise float _hw = fma(b2, _hc2.w, fma(b1, _hc1.w, b0 * _hc0.w));\n";
            ss << "            precise float _ihw = (_hw > 1e-7) ? (1.0 / _hw) : 1.0;\n";
            ss << "            wsum = _ihw;\n";
            ss << "            l0 = b0 * _hc0.w * _ihw; l1 = b1 * _hc1.w * _ihw; l2 = b2 * _hc2.w * _ihw;\n";
            ss << "            precise float _hndc_z = fma(b2, _hc2.z, fma(b1, _hc1.z, b0 * _hc0.z)) * _ihw;\n";
            ss << "            pz = clamp(fma(_hndc_z, sm_fs.quad_z.y - sm_fs.quad_z.x, sm_fs.quad_z.x), 0.0, 1.0);\n";
            ss << "            if (sm_m2_ctr) {\n";
            ss << "                vec3 _vqpt = vec3(vfx, vfy, 1.0);\n";
            ss << "                precise float _vhe0 = dot(pe_b.v0.xyz, _vqpt), _vhe1 = dot(pe_b.v1.xyz, _vqpt), _vhe2 = dot(pe_b.v2.xyz, _vqpt);\n";
            ss << "                precise float _vhs = (_vhe0 + _vhe1) + _vhe2;\n";
            ss << "                precise float _vihs = (abs(_vhs) > 1e-12) ? (1.0 / _vhs) : 0.0;\n";
            ss << "                b0 = _vhe0 * _vihs; b1 = _vhe1 * _vihs; b2 = _vhe2 * _vihs;\n";
            ss << "                precise float _vhw = fma(b2, _hc2.w, fma(b1, _hc1.w, b0 * _hc0.w));\n";
            ss << "                precise float _vihw = (_vhw > 1e-7) ? (1.0 / _vhw) : 1.0;\n";
            ss << "                wsum = _vihw;\n";
            ss << "                vl0 = b0 * _hc0.w * _vihw; vl1 = b1 * _hc1.w * _vihw; vl2 = b2 * _hc2.w * _vihw;\n";
            ss << "                precise float _vhndc_z = fma(b2, _hc2.z, fma(b1, _hc1.z, b0 * _hc0.z)) * _vihw;\n";
            ss << "                vpz = clamp(fma(_vhndc_z, sm_fs.quad_z.y - sm_fs.quad_z.x, sm_fs.quad_z.x), 0.0, 1.0);\n";
            ss << "            } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            ss << "        } else {\n";
            ss << "            precise float _ev0 = sm_kahan_edge(pe_b.v0, fx, fy);\n";
            ss << "            precise float _ev1 = sm_kahan_edge(pe_b.v1, fx, fy);\n";
            ss << "            precise float _ev2 = sm_kahan_edge(pe_b.v2, fx, fy);\n";
            ss << "            precise float _is = sm_rcp_rn((_ev0 + _ev1) + _ev2);\n";
            ss << "            l0 = _ev0 * _is;\n";
            ss << "            l1 = _ev1 * _is;\n";
            ss << "            l2 = _ev2 * _is;\n";
            ss << "            pz = clamp(sm_interp_depth_inv(_ev0, _ev1, _ev2, ts.v0.z, ts.v1.z, ts.v2.z, _is), 0.0, 1.0);\n";
            ss << "            if (sm_m2_ctr) {\n";
            ss << "                precise float _ve0 = sm_kahan_edge(pe_b.v0, vfx, vfy);\n";
            ss << "                precise float _ve1 = sm_kahan_edge(pe_b.v1, vfx, vfy);\n";
            ss << "                precise float _ve2 = sm_kahan_edge(pe_b.v2, vfx, vfy);\n";
            ss << "                precise float _vis = sm_rcp_rn((_ve0 + _ve1) + _ve2);\n";
            ss << "                vl0 = _ve0 * _vis; vl1 = _ve1 * _vis; vl2 = _ve2 * _vis;\n";
            ss << "                vpz = clamp(sm_interp_depth_inv(_ve0, _ve1, _ve2, ts.v0.z, ts.v1.z, ts.v2.z, _vis), 0.0, 1.0);\n";
            ss << "            } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            ss << "            if (ts.v0.w == ts.v1.w && ts.v0.w == ts.v2.w) {\n";
            ss << "                wsum = ts.v0.w; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "            } else {\n";
            ss << "                float w0 = vl0 * ts.v0.w, w1 = vl1 * ts.v1.w, w2 = vl2 * ts.v2.w;\n";
            ss << "                wsum = w0 + w1 + w2;\n";
            ss << "                if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "                else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "            }\n";
            ss << "        }\n";
        } else if (fb_smem) {
            ss << "        precise float _fe0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], fx, fy);\n";
            ss << "        precise float _fe1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], fx, fy);\n";
            ss << "        precise float _fe2 = sm_kahan_edge(sm_fb_e2[" << eff_tri_expr << "], fx, fy);\n";
            ss << "        precise float _fis = sm_rcp_rn((_fe0 + _fe1) + _fe2);\n";
            ss << "        l0 = _fe0 * _fis;\n";
            ss << "        l1 = _fe1 * _fis;\n";
            ss << "        l2 = _fe2 * _fis;\n";
            ss << "        pz = clamp(sm_interp_depth_inv(_fe0, _fe1, _fe2, _fzi.x, _fzi.y, _fzi.z, _fis), 0.0, 1.0);\n";
            if (in_m4 && is_wave_a2_shader) {
                ss << "        if (((sm_fs.extra_cfg2 >> 12u) & 3u) == 1u) {\n"
                   << "            float _czmn = clamp(min(_fzi.x, min(_fzi.y, _fzi.z)), 0.0, 1.0);\n"
                   << "            float _czmx = clamp(max(_fzi.x, max(_fzi.y, _fzi.z)), 0.0, 1.0);\n"
                   << "            pz = clamp(pz, _czmn, _czmx);\n"
                   << "        }\n";
            }
            if (in_m4 && hints.has_vrs) {
                ss << "        if (sm_vrs_coarse) {\n"
                   << "            precise float _vfe0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], _sm_vrs_fx, _sm_vrs_fy);\n"
                   << "            precise float _vfe1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], _sm_vrs_fx, _sm_vrs_fy);\n"
                   << "            precise float _vfe2 = sm_kahan_edge(sm_fb_e2[" << eff_tri_expr << "], _sm_vrs_fx, _sm_vrs_fy);\n"
                   << "            pz = clamp(sm_interp_depth(_vfe0, _vfe1, _vfe2, _fzi.x, _fzi.y, _fzi.z), 0.0, 1.0);\n"
                   << "        }\n";
            }
            if (!in_m5) {
                ss << "        if (" << (in_m4_ded ? "(SM_M4_MSAA >= 2u) && " : "") << "sm_m2_ctr) {\n";
                ss << "            precise float _vfe0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], vfx, vfy);\n";
                ss << "            precise float _vfe1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], vfx, vfy);\n";
                ss << "            precise float _vfe2 = sm_kahan_edge(sm_fb_e2[" << eff_tri_expr << "], vfx, vfy);\n";
                ss << "            precise float _vfis = sm_rcp_rn((_vfe0 + _vfe1) + _vfe2);\n";
                ss << "            vl0 = _vfe0 * _vfis; vl1 = _vfe1 * _vfis; vl2 = _vfe2 * _vfis;\n";
                ss << "            vpz = clamp(sm_interp_depth_inv(_vfe0, _vfe1, _vfe2, _fzi.x, _fzi.y, _fzi.z, _vfis), 0.0, 1.0);\n";
                if (in_m4_ded && (hints.depth_write_en || hints.stencil_en || uses_frag_depth)) {
                    ss << "            if (SM_M4_MSAA == 2u) {\n";
                    ss << "                precise float _s1e0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], fx - 1.0, fy - 1.0);\n";
                    ss << "                precise float _s1e1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], fx - 1.0, fy - 1.0);\n";
                    ss << "                precise float _s1e2 = sm_kahan_edge(sm_fb_e2[" << eff_tri_expr << "], fx - 1.0, fy - 1.0);\n";
                    ss << "                pz1 = clamp(sm_interp_depth(_s1e0, _s1e1, _s1e2, _fzi.x, _fzi.y, _fzi.z), 0.0, 1.0);\n";
                    ss << "            }\n";
                }
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            } else {
                ss << "        vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz;\n";
            }
            ss << "        if (_fiw.x == _fiw.y && _fiw.x == _fiw.z) {\n";
            ss << "            wsum = _fiw.x; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "        } else {\n";
            ss << "            float w0 = vl0 * _fiw.x, w1 = vl1 * _fiw.y, w2 = vl2 * _fiw.z;\n";
            ss << "            wsum = w0 + w1 + w2;\n";
            ss << "            if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "            else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "        }\n";
        } else {
            if (is_quad_mode) {
                if (use_shared_q) {
                    ss << "        SmTriSetup pe_b = sm_qe[" << eff_tri_expr << "];\n";
                } else if (is_full_cov) {
                    ss << "        SmTriSetup pe_b = sm_tris[17u];\n";
                } else {
                    ss << "        SmTriSetup pe_b = sm_tris[17u + " << eff_tri_expr << "];\n";
                }
                ss << "        precise float _ev0 = sm_kahan_edge(pe_b.v0, fx, fy);\n";
                ss << "        precise float _ev1 = sm_kahan_edge(pe_b.v1, fx, fy);\n";
                ss << "        precise float _ev2 = sm_kahan_edge(pe_b.v2, fx, fy);\n";
                ss << "        precise float _is = sm_rcp_rn((_ev0 + _ev1) + _ev2);\n";
                ss << "        l0 = _ev0 * _is;\n";
                ss << "        l1 = _ev1 * _is;\n";
                ss << "        l2 = _ev2 * _is;\n";
                ss << "        precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
                ss << "        pz = clamp(sm_interp_depth_inv(_ev0, _ev1, _ev2, ts.v0.z, ts.v1.z, ts.v2.z, _is), 0.0, 1.0);\n";
                ss << "        if (sm_m2_ctr) {\n";
                ss << "            vl0 = sm_kahan_edge(pe_b.v0, vfx, vfy) * ts.area.x;\n";
                ss << "            vl1 = sm_kahan_edge(pe_b.v1, vfx, vfy) * ts.area.x;\n";
                ss << "            vl2 = (1.0 - vl0) - vl1;\n";
                ss << "            vpz = clamp(fma(vl2, _dz2, fma(vl1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            } else {
                ss << "        vec2 s0 = ts.v0.xy, s1 = ts.v1.xy, s2 = ts.v2.xy;\n";
                ss << "        precise float _ev0 = sm_edge_eval(s1, s2, fx, fy);\n";
                ss << "        precise float _ev1 = sm_edge_eval(s2, s0, fx, fy);\n";
                ss << "        precise float _ev2 = sm_edge_eval(s0, s1, fx, fy);\n";
                ss << "        precise float _is = sm_rcp_rn((_ev0 + _ev1) + _ev2);\n";
                ss << "        l0 = _ev0 * _is;\n";
                ss << "        l1 = _ev1 * _is;\n";
                ss << "        l2 = _ev2 * _is;\n";
                const bool visbuf_skip_pz = (!in_m4 && !in_m5 && !uses_frag_depth && !early_stencil &&
                                             !hints.stencil_en && !sm_body_uses_ident("sm_gl_FragCoord") &&
                                             !sm_body_uses_ident("sm_gl_FragDepth"));
                if (visbuf_skip_pz) {
                    ss << "        pz = (sm_fs.depth_write != 0u) ? clamp(sm_interp_depth_inv(_ev0, _ev1, _ev2, ts.v0.z, ts.v1.z, ts.v2.z, _is), 0.0, 1.0) : 0.0;\n";
                } else {
                    ss << "        pz = clamp(sm_interp_depth_inv(_ev0, _ev1, _ev2, ts.v0.z, ts.v1.z, ts.v2.z, _is), 0.0, 1.0);\n";
                }
                ss << "        if (sm_m2_ctr) {\n";
                ss << "            precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
                ss << "            vl0 = sm_edge_eval(s1, s2, vfx, vfy) * ts.area.x;\n";
                ss << "            vl1 = sm_edge_eval(s2, s0, vfx, vfy) * ts.area.x;\n";
                ss << "            vl2 = (1.0 - vl0) - vl1;\n";
                ss << "            vpz = clamp(fma(vl2, _dz2, fma(vl1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                if (!is_quad_mode && !in_m4 && !in_m5 && (hints.depth_write_en || hints.stencil_en || uses_frag_depth)) {
                    ss << "            if (sm_pf_msaa2) {\n";
                    ss << "                precise float _l0s1 = sm_edge_eval(s1, s2, fx - 1.0, fy - 1.0) * ts.area.x;\n";
                    ss << "                precise float _l1s1 = sm_edge_eval(s2, s0, fx - 1.0, fy - 1.0) * ts.area.x;\n";
                    ss << "                precise float _l2s1 = (1.0 - _l0s1) - _l1s1;\n";
                    ss << "                pz1 = clamp(fma(_l2s1, _dz2, fma(_l1s1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                    ss << "            }\n";
                }
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            }
            ss << "        if (ts.v0.w == ts.v1.w && ts.v0.w == ts.v2.w) {\n";
            ss << "            wsum = ts.v0.w; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "        } else {\n";
            ss << "            float w0 = vl0 * ts.v0.w, w1 = vl1 * ts.v1.w, w2 = vl2 * ts.v2.w;\n";
            ss << "            wsum = w0 + w1 + w2;\n";
            ss << "            if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "            else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "        }\n";
        }
        if (in_m5) {
            if (sm_body_uses_ident("sm_gl_FragCoord"))
                ss << "        sm_gl_FragCoord = vec4(fx, (sm_fs.fs_ext_pad.x != 0u) ? (fy - float(p.y - (p.y % sm_fs.fs_ext_pad.x))) : fy, pz, wsum);\n";
        } else if (in_m4_ded) {
            const bool need_fc = sm_body_uses_ident("sm_gl_FragCoord");
            const bool need_sid = sm_body_uses_ident("sm_gl_SampleID");
            const bool need_spos = sm_body_uses_ident("sm_gl_SamplePosition");
            if (need_fc || need_sid || need_spos) {
                ss << "        if (SM_M4_MSAA != 0u && (SM_M4_MSAA != 3u || (sm_fs.extra_cfg & 0x01000000u) != 0u)) {\n";
                if (need_sid) {
                    ss << "            uint _sid = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
                    ss << "            sm_gl_SampleID = int(_sid);\n";
                }
                if (need_spos)
                    ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[((p.y & 1u) << 1u) | (p.x & 1u)] : vec2(fx * 0.5 - float(p.x >> 1u), fy * 0.5 - float(p.y >> 1u));\n";
                if (need_fc)
                    ss << "            sm_gl_FragCoord = ((SM_M4_MSAA >= 2u) && sm_m2_ctr) ? vec4(vfx * 0.5, vfy * 0.5, vpz, wsum) : (((sm_fs.extra_cfg & 0x02000000u) != 0u) ? vec4(fx * 0.5, fy * 0.5, pz, wsum) : vec4(float(p.x >> 1u) + 0.5, float(p.y >> 1u) + 0.5, pz, wsum));\n";
                ss << "        }";
                if (need_fc || need_spos) {
                    ss << " else {\n";
                    if (need_spos) ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[0] : vec2(0.5);\n";
                    if (need_fc)   ss << "            sm_gl_FragCoord = vec4(fx, (sm_fs.fs_ext_pad.x != 0u) ? (fy - float(p.y - (p.y % sm_fs.fs_ext_pad.x))) : fy, pz, wsum);\n";
                    ss << "        }\n";
                } else {
                    ss << "\n";
                }
            }
        } else {
            const bool need_fc = !is_fused_vsfs || sm_body_uses_ident("sm_gl_FragCoord");
            const bool need_sid = !is_fused_vsfs || sm_body_uses_ident("sm_gl_SampleID");
            const bool need_spos = !is_fused_vsfs || sm_body_uses_ident("sm_gl_SamplePosition");
            if (need_fc || need_sid || need_spos) {
                ss << "        if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
                if (need_sid) {
                    ss << "            uint _sid = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
                    ss << "            sm_gl_SampleID = int(_sid);\n";
                }
                if (need_spos)
                    ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[((p.y & 1u) << 1u) | (p.x & 1u)] : vec2(fx * 0.5 - float(p.x >> 1u), fy * 0.5 - float(p.y >> 1u));\n";
                if (need_fc)
                    ss << "            sm_gl_FragCoord = sm_m2_ctr ? vec4(vfx * 0.5, vfy * 0.5, vpz, wsum) : (((sm_fs.extra_cfg & 0x02000000u) != 0u) ? vec4(fx * 0.5, fy * 0.5, pz, wsum) : vec4(float(p.x >> 1u) + 0.5, float(p.y >> 1u) + 0.5, pz, wsum));\n";
                ss << "        }";
                if (need_fc || need_spos) {
                    ss << " else {\n";
                    if (need_spos) ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[0] : vec2(0.5);\n";
                    if (need_fc)   ss << "            sm_gl_FragCoord = vec4(fx, (sm_fs.fs_ext_pad.x != 0u) ? (fy - float(p.y - (p.y % sm_fs.fs_ext_pad.x))) : fy, pz, wsum);\n";
                    ss << "        }\n";
                } else {
                    ss << "\n";
                }
            }
            if (!is_fused_vsfs || uses_frag_depth || hints.depth_write_en || sm_body_uses_ident("sm_gl_FragDepth"))
                ss << "        sm_gl_FragDepth = pz;\n";
        }
        const std::string vbuf_name = is_fused_vsfs ? "sm_qv_smem" : "sm_clip_verts";
        const std::string vstr_expr = is_fused_vsfs ? (std::to_string(fused_stride) + "u") : "sm_fs.vert_stride_vec4";
        if (fb_smem) {
            ss << "        uint vi0 = (_fidx.x & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi1 = (_fidx.y & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi2 = (_fidx.z & 0x7FFFFFu) * " << vstr_expr << ";\n";
        } else {
            ss << "        uint vi0 = (ts.idx.x & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi1 = (ts.idx.y & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi2 = (ts.idx.z & 0x7FFFFFu) * " << vstr_expr << ";\n";
        }
        if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_BaryCoord") || sm_body_uses_ident("sm_gl_BaryCoordNoPersp") ||
            std::any_of(inputs.begin(), inputs.end(), [](const ReflectedIO& x){ return x.is_pervertex; })) {
            ss << "        bool _sm_bary_sw = (sm_gl_FrontFacing != ((sm_fs.extra_cfg2 & 1u) != 0u));\n";
            ss << "        bool _sm_bary_ur = ((sm_fs.extra_cfg2 & 32768u) != 0u);\n";
            ss << "        vec3 _sm_bp = _sm_bary_sw ? vec3(b0, b2, b1)   : vec3(b0, b1, b2);\n";
            ss << "        vec3 _sm_bn = _sm_bary_sw ? vec3(vl0, vl2, vl1) : vec3(vl0, vl1, vl2);\n";
            ss << "        sm_gl_BaryCoord        = _sm_bary_ur ? _sm_bp.yzx : _sm_bp;\n";
            ss << "        sm_gl_BaryCoordNoPersp = _sm_bary_ur ? _sm_bn.yzx : _sm_bn;\n";
        }

        if (reads_clip_dist || reads_cull_dist) {
            ss << "        if (sm_fs.vert_stride_vec4 >= 15u) {\n";
            ss << "            vec4 _ca0 = sm_clip_verts[vi0 + 13u], _cb0 = sm_clip_verts[vi0 + 14u];\n";
            ss << "            vec4 cda = _ca0 + (sm_clip_verts[vi1 + 13u] - _ca0) * b1 + (sm_clip_verts[vi2 + 13u] - _ca0) * b2;\n";
            ss << "            vec4 cdb = _cb0 + (sm_clip_verts[vi1 + 14u] - _cb0) * b1 + (sm_clip_verts[vi2 + 14u] - _cb0) * b2;\n";
            sm_emit_unpack_clip_cull(ss, "            ", "cda", "cdb", "((sm_fs.extra_cfg >> 16u) & 15u)",
                                     "sm_gl_ClipDistance", "sm_gl_CullDistance");
            ss << "        }\n";
        }

        bool _has_q_np = false;
        if (is_quad_mode) {
            for (const auto& _io : inputs) { if (_io.is_noperspective && !_io.is_flat) { _has_q_np = true; break; } }
            if (_has_q_np) {
                const char* hom_ok = (use_shared_q && !is_full_cov) ? "((pe_b.idx.w & 1u) == 0u)" : "true";
                ss << "        float _ix1 = ts.v1.x - ts.v0.x, _iy1 = ts.v1.y - ts.v0.y, _ix2 = ts.v2.x - ts.v0.x, _iy2 = ts.v2.y - ts.v0.y;\n"
                   << "        float _ia = " << hom_ok << " ? sm_det2_kahan(_ix1, _iy2, _ix2, _iy1) : 0.0;\n";
                if (!is_full_cov)
                    ss << "        bool _ipa_uni = (_ia != 0.0) && subgroupAllEqual(vi0) && subgroupAllEqual(vi1) && subgroupAllEqual(vi2);\n";
            }
        }
        for (const auto& io : inputs) {
            if (io.is_pervertex) {
                uint32_t pv_inner = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
                bool pv_is_2d = (io.num_array_dims >= 2);
                uint32_t pv_vcount = (io.num_array_dims >= 2 && io.array_size2 > 0) ? io.array_size2 : ((io.array_size > 0) ? io.array_size : 3u);
                if (pv_vcount > 3u) pv_vcount = 3u;
                std::string s;
                if (io.component == 0) {
                    s = swiz(io.vecsize);
                } else {
                    s = ".";
                    for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c];
                }
                ss << "        {\n"
                   << "            uint _pva = vi0, _pvb = _sm_bary_sw ? vi2 : vi1, _pvc = _sm_bary_sw ? vi1 : vi2;\n"
                   << "            uint _pvi[3] = _sm_bary_ur ? uint[3](_pvb, _pvc, _pva) : uint[3](_pva, _pvb, _pvc);\n";
                for (uint32_t v = 0; v < pv_vcount; ++v) {
                    for (uint32_t a = 0; a < pv_inner; ++a) {
                        uint32_t loc = io.location + a;
                        if (loc >= SM_MAX_VARYINGS) continue;
                        uint32_t off = 1u + loc;
                        std::string dst_var = pv_is_2d
                            ? (io.name + "[" + std::to_string(v) + "][" + std::to_string(a) + "]")
                            : (io.name + "[" + std::to_string(v) + "]");
                        std::string src_e = vbuf_name + "[_pvi[" + std::to_string(v) + "u] + " + std::to_string(off) + "u]" + s;
                        if (io.basetype == SPVC_BASETYPE_INT32)
                            ss << "            " << dst_var << " = floatBitsToInt(" << src_e << ");\n";
                        else if (io.basetype == SPVC_BASETYPE_UINT32)
                            ss << "            " << dst_var << " = floatBitsToUint(" << src_e << ");\n";
                        else if (io.basetype == SPVC_BASETYPE_INT16)
                            ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToInt(" << src_e << "));\n";
                        else if (io.basetype == SPVC_BASETYPE_UINT16)
                            ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToUint(" << src_e << "));\n";
                        else {
                            std::string cp = (io.basetype == SPVC_BASETYPE_FP16 || io.basetype == SPVC_BASETYPE_FP64)
                                ? (glsl_type_str(io.basetype, io.vecsize) + "(") : "";
                            std::string cs = cp.empty() ? "" : ")";
                            ss << "            " << dst_var << " = " << cp << src_e << cs << ";\n";
                        }
                    }
                }
                ss << "        }\n";
                continue;
            }
            if ((in_m5 || in_m4_ded || is_fused_vsfs || is_quad_mode) && !sm_body_uses_ident(io.name)) continue;
            uint32_t elems = (io.array_size > 0) ? io.array_size : std::max(1u, io.columns);
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc >= SM_MAX_VARYINGS) continue;
                uint32_t off = 1u + loc;
                std::string dst_var = (io.array_size > 0 || io.columns > 1u) ? (io.name + "[" + std::to_string(a) + "]") : io.name;
                std::string s;
                if (io.component == 0) {
                    s = swiz(io.vecsize);
                } else {
                    s = ".";
                    for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c];
                }
                ss << "        {\n";
                if (io.basetype == SPVC_BASETYPE_INT32) {
                    ss << "            " << dst_var << " = floatBitsToInt(" << vbuf_name << "[vi0 + " << off << "u]" << s << ");\n";
                } else if (io.basetype == SPVC_BASETYPE_UINT32) {
                    ss << "            " << dst_var << " = floatBitsToUint(" << vbuf_name << "[vi0 + " << off << "u]" << s << ");\n";
                } else if (io.basetype == SPVC_BASETYPE_INT16) {
                    ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToInt(" << vbuf_name << "[vi0 + " << off << "u]" << s << "));\n";
                } else if (io.basetype == SPVC_BASETYPE_UINT16) {
                    ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToUint(" << vbuf_name << "[vi0 + " << off << "u]" << s << "));\n";
                } else {
                    std::string cp = (io.basetype == SPVC_BASETYPE_FP16 || io.basetype == SPVC_BASETYPE_FP64)
                        ? (glsl_type_str(io.basetype, io.vecsize) + "(") : "";
                    std::string cs = cp.empty() ? "" : ")";
                    if (io.is_flat) {
                        ss << "            " << dst_var << " = " << cp << vbuf_name << "[vi0 + " << off << "u]" << s << cs << ";\n";
                    } else if (is_quad_mode && io.is_noperspective) {
                        ss << "            vec4 _v0 = " << vbuf_name << "[vi0 + " << off << "u];\n"
                           << "            vec4 _v1 = " << vbuf_name << "[vi1 + " << off << "u];\n"
                           << "            vec4 _v2 = " << vbuf_name << "[vi2 + " << off << "u];\n"
                           << "            vec4 interp = vec4(0.0);\n"
                           << "            if (_ia != 0.0) {\n";
                        if (is_full_cov) {
                            for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4u; ++c) {
                                char ch = comps[io.component + c];
                                ss << "                vec3 _p" << ch << " = vec3(0.0); if (subgroupElect()) _p" << ch
                                   << " = sm_ipa_rtz_plane(_v0." << ch << ", _v1." << ch << ", _v2." << ch
                                   << ", ts.v0.xy, _ix1, _iy1, _ix2, _iy2, _ia); _p" << ch << " = subgroupBroadcastFirst(_p" << ch << ");\n"
                                   << "                interp." << ch << " = sm_ipa_rtz_eval(_p" << ch << ", vfx, vfy);\n";
                            }
                        } else {
                            ss << "                bool _ipa_do = (!_ipa_uni) || subgroupElect();\n";
                            for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4u; ++c) {
                                char ch = comps[io.component + c];
                                ss << "                vec3 _p" << ch << " = vec3(0.0); if (_ipa_do) _p" << ch
                                   << " = sm_ipa_rtz_plane(_v0." << ch << ", _v1." << ch << ", _v2." << ch
                                   << ", ts.v0.xy, _ix1, _iy1, _ix2, _iy2, _ia); if (_ipa_uni) _p" << ch << " = subgroupBroadcastFirst(_p" << ch << ");\n"
                                   << "                interp." << ch << " = sm_ipa_rtz_eval(_p" << ch << ", vfx, vfy);\n";
                            }
                        }
                        ss << "            } else { interp" << s << " = _v0" << s << " + (_v1" << s << " - _v0" << s << ") * vl1"
                           << " + (_v2" << s << " - _v0" << s << ") * vl2; }\n"
                           << "            " << dst_var << " = " << cp << "interp" << s << cs << ";\n";
                    } else if (io.is_noperspective) {
                        ss << "            vec4 _v0 = " << vbuf_name << "[vi0 + " << off << "u];\n"
                           << "            vec4 interp = _v0 + (" << vbuf_name << "[vi1 + " << off << "u] - _v0) * vl1 + "
                           << "(" << vbuf_name << "[vi2 + " << off << "u] - _v0) * vl2;\n";
                        ss << "            " << dst_var << " = " << cp << "interp" << s << cs << ";\n";
                    } else {
                        ss << "            vec4 _v0 = " << vbuf_name << "[vi0 + " << off << "u];\n"
                           << "            vec4 interp = _v0 + (" << vbuf_name << "[vi1 + " << off << "u] - _v0) * b1 + "
                           << "(" << vbuf_name << "[vi2 + " << off << "u] - _v0) * b2;\n";
                        ss << "            " << dst_var << " = " << cp << "interp" << s << cs << ";\n";
                    }
                }
                ss << "        }\n";
            }
        }

        if (hints.has_discard_rects) {
            ss << "        if (lane_active && (sm_fs.extra_cfg2 & 4u) != 0u) {\n"
               << "            ivec2 _drp = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? ivec2(p >> 1u) : ivec2(p);\n"
               << "            uint _drn = min((sm_fs.extra_cfg2 >> 4u) & 15u, 8u);\n"
               << "            bool _dr_excl = (sm_fs.extra_cfg2 & 8u) != 0u;\n"
               << "            bool _dr_hit = false;\n"
               << "            for (uint _di = 0u; _di < _drn; ++_di) {\n"
               << "                ivec4 _dr = sm_fs.discard_rects[_di];\n"
               << "                if (_drp.x >= _dr.x && _drp.x < _dr.z && _drp.y >= _dr.y && _drp.y < _dr.w) { _dr_hit = true; break; }\n"
               << "            }\n"
               << "            bool _dr_pass = _dr_excl ? !_dr_hit : _dr_hit;\n"
               << "            if (!_dr_pass) { lane_active = false; sm_gl_HelperInvocation = true; }\n"
               << "        }\n";
        }

        if (early_stencil) {
            if (in_m4_ded) {
                ss << "        if (SM_M4_MSAA == 2u) {\n";
                ss << "            if (SM_M4_DTEST && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "                if (((sm_pf_mask & 1u) != 0u) && (fb_ref_d  < sm_fs.depth_bounds.x || fb_ref_d  > sm_fs.depth_bounds.y)) sm_pf_mask &= ~1u;\n";
                ss << "                if (((sm_pf_mask & 2u) != 0u) && (fb_ref_d1 < sm_fs.depth_bounds.x || fb_ref_d1 > sm_fs.depth_bounds.y)) sm_pf_mask &= ~2u;\n";
                ss << "            }\n";
                ss << "            if (SM_M4_STENCIL && !fb_ro_stn && sm_pf_mask != 0u && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "                uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "                uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "                uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    uint _epidx = pidx + _es;\n";
                ss << "                    uint old_s = sm_stencil_px[_epidx] & 0xFFu;\n";
                ss << "                    bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "                    bool dpass = true;\n";
                ss << "                    if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                        uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                        dpass = sm_depth_cmp((_es == 0u) ? pz : pz1, uintBitsToFloat(sm_depth_px[_epidx]), dop);\n";
                ss << "                    }\n";
                ss << "                    uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "                    uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "                    if (wmask != 0u) sm_stencil_px[_epidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "                    if (!spass || !dpass) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            lane_active = (sm_pf_mask != 0u); sm_gl_HelperInvocation = !lane_active;\n";
                ss << "        } else {\n";
            } else if (!is_quad_mode && !in_m5) {
                ss << "        if (sm_pf_msaa2) {\n";
                ss << "            if ((sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    float db_z = uintBitsToFloat(sm_depth_px[pidx + _es]);\n";
                ss << "                    if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            if (sm_pf_mask != 0u && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "                uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "                uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "                uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    uint _epidx = pidx + _es;\n";
                ss << "                    uint old_s = sm_stencil_px[_epidx] & 0xFFu;\n";
                ss << "                    bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "                    bool dpass = true;\n";
                ss << "                    if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                        uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                        dpass = sm_depth_cmp((_es == 0u) ? pz : pz1, uintBitsToFloat(sm_depth_px[_epidx]), dop);\n";
                ss << "                    }\n";
                ss << "                    uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "                    uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "                    if (wmask != 0u) sm_stencil_px[_epidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "                    if (!spass || !dpass) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            lane_active = (sm_pf_mask != 0u); sm_gl_HelperInvocation = !lane_active;\n";
                ss << "        } else {\n";
            }
            if (in_m4_ded) ss << "        if (SM_M4_DTEST) {\n";
            ss << "        if (lane_active && (sm_fs.extra_cfg & 512u) != 0u) {\n";
            ss << "            float db_z = " << (in_m4 ? "fb_ref_d" : "uintBitsToFloat(sm_depth_px[pidx])") << ";\n";
            ss << "            if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
            if (in_m4_ded) ss << "        }\n";
            if (in_m4_ded) ss << "        if (SM_M4_STENCIL) {\n";
            ss << "        if (lane_active && " << (in_m4_ded ? "!fb_ro_stn && " : "") << "(sm_fs.stencil_enable & 3u) == 3u) {\n";
            ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
            ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
            ss << "            uint cmask = (scfg >> 16u) & 0xFFu;\n";
            ss << "            uint wmask = (scfg >> 24u) & 0xFFu;\n";
            ss << "            uint old_s = sm_stencil_px[pidx] & 0xFFu;\n";
            ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
            ss << "            bool dpass = true;\n";
            ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
            ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
            ss << "                dpass = sm_depth_cmp(pz, uintBitsToFloat(sm_depth_px[pidx]), dop);\n";
            ss << "            }\n";
            ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
            ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
            ss << "            if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
            ss << "            if (!spass || !dpass) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
            if (in_m4_ded) ss << "        }\n";
            if (in_m4_ded || (!is_quad_mode && !in_m5)) ss << "        }\n";
            if (in_m4 && is_wave_a2_shader) {
                ss << "        if ((sm_fs.extra_cfg2 & 1024u) != 0u && (sm_fs.extra_cfg & 0x01000000u) != 0u) {\n"
                   << "            uint _sb2 = lane_active ? (1u << sm_quad_lane) : 0u;\n"
                   << "            uint _sm2 = _sb2 | subgroupQuadSwapHorizontal(_sb2); _sm2 |= subgroupQuadSwapVertical(_sm2);\n"
                   << "            sm_gl_SampleMaskIn[0] = int(_sm2);\n"
                   << "        }\n";
            }
        }
        // v1.5 Inline Read-Only Early-Z for Fused Quad FS (skybox, deferred lighting, fog, SSAO, SSR quads!)
        if (is_quad_mode && !uses_frag_depth && hints.depth_test_en) {
            ss << "        if (lane_active && (sm_fs.extra_cfg & 32u) != 0u) {\n";
            ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "            if (!sm_depth_cmp(pz, uintBitsToFloat(sm_depth_px[pidx]), fq_dop)) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
        }
        // Zero-init non-array output globals to eliminate loop-carried PHI shared-mem spills on Hopper!
        if (!in_m5) {
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.columns <= 1u) {
                    if (io.location < SM_MAX_MRT && (hints.write_mask[io.location] & 0xFu) == 0u) continue;
                    ss << "        " << io.name << " = " << glsl_type_str(io.basetype, io.vecsize) << "(0);\n";
                }
            }
        }
        if (!in_m4_ded || uses_frag_depth || sm_body_uses_ident("sm_gl_FragDepth"))
            ss << "        sm_gl_FragDepth = pz;\n";
        else
            ss << "        if (SM_M4_DWRITE) sm_gl_FragDepth = pz;\n";
        ss << "        sm_discarded = false;\n";
        const char* fs_fn_call = "sm_user_fs_main();";
        if (enable_pstats_bda) {
            ss << "        if (" << (in_m4_ded ? "SM_M4_PSTATS && " : "") << "(sm_fs.extra_cfg2 & 256u) != 0u) {\n"
               << "            uint _pfs_c = subgroupBallotBitCount(subgroupBallot(lane_active));\n"
               << "            if (subgroupElect() && _pfs_c > 0u) {\n"
               << "                SmQ64Buf _pq = SmQ64Buf(packUint2x32(uvec2(sm_fs.pstats_bda_lo, sm_fs.pstats_bda_hi)));\n"
               << "                atomicAdd(_pq.v[sm_fs.pstats_query_slot], uint64_t(_pfs_c));\n"
               << "            }\n"
               << "        }\n";
        }
        if (in_m4 && hints.has_vrs) {
            ss << "        if (sm_vrs_coarse) {\n"
               << "            if (sm_vrs_is_ldr) {\n"
               << "                sm_user_fs_main();\n"
               << "                sm_vrs_ldr[sm_vrs_bid] = sm_discarded ? 0u : 1u;\n";
            if (uses_frag_depth) ss << "                sm_vrs_dep[sm_vrs_bid] = sm_gl_FragDepth;\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    ss << "                sm_vrs_out_" << io.location << "[sm_vrs_bid] = "
                       << pack_varying_to_vec4(io.name, io.basetype, io.vecsize) << ";\n";
                }
            }
            ss << "            }\n"
               << "            barrier();\n"
               << "            if (lane_active) {\n"
               << "                sm_discarded = (sm_vrs_ldr[sm_vrs_bid] == 0u);\n";
            if (uses_frag_depth) ss << "                sm_gl_FragDepth = sm_vrs_dep[sm_vrs_bid];\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    std::string sv = "sm_vrs_out_" + std::to_string(io.location) + "[sm_vrs_bid]" + swiz(io.vecsize);
                    if (io.basetype == SPVC_BASETYPE_INT32)
                        ss << "                " << io.name << " = floatBitsToInt(" << sv << ");\n";
                    else if (io.basetype == SPVC_BASETYPE_UINT32)
                        ss << "                " << io.name << " = floatBitsToUint(" << sv << ");\n";
                    else if (io.basetype == SPVC_BASETYPE_FP16)
                        ss << "                " << io.name << " = " << glsl_type_str(io.basetype, io.vecsize) << "(" << sv << ");\n";
                    else
                        ss << "                " << io.name << " = " << sv << ";\n";
                }
            }
            ss << "            }\n"
               << "            barrier();\n"
               << "        } else {\n";
            if (!fs_needs_quad_helpers) ss << "            if (lane_active) { sm_user_fs_main(); }\n";
            else                        ss << "            if (subgroupAny(lane_active)) { sm_user_fs_main(); }\n";
            ss << "        }\n";
        } else if (fb_smem) {
            if (!fs_needs_quad_helpers) {
                if (early_stencil && in_m4_ded) ss << "        if (!(SM_M4_STENCIL || SM_M4_DTEST) || lane_active) { " << fs_fn_call << " }\n";
                else if (early_stencil)     ss << "        if (lane_active) { " << fs_fn_call << " }\n";
                else                        ss << "        " << fs_fn_call << "\n";
            } else {
                if (early_stencil && in_m4_ded) {
                    ss << "        if (SM_M4_STENCIL || SM_M4_DTEST) { uint _ql2 = lane_active ? 1u : 0u; _ql2 |= subgroupQuadSwapHorizontal(_ql2); _ql2 |= subgroupQuadSwapVertical(_ql2); if (_ql2 != 0u) { " << fs_fn_call << " } } else { " << fs_fn_call << " }\n";
                } else if (early_stencil) {
                    ss << "        { uint _ql2 = lane_active ? 1u : 0u; _ql2 |= subgroupQuadSwapHorizontal(_ql2); _ql2 |= subgroupQuadSwapVertical(_ql2); if (_ql2 != 0u) { " << fs_fn_call << " } }\n";
                } else {
                    ss << "        " << fs_fn_call << "\n";
                }
            }
        } else if (!fs_needs_quad_helpers) {
            ss << "        if (lane_active) { " << fs_fn_call << " }\n";
        } else {
            ss << "        if (subgroupAny(lane_active)) { " << fs_fn_call << " }\n";
        }
        if (!is_quad_mode && hints.line_stipple) {
            ss << "        if (lane_active && !sm_discarded && (sm_fs.line_stipple_cfg & (1u << 25u)) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n"
               << "            float _u0 = sm_clip_verts[vi0 + 15u].x;\n"
               << "            float _u = _u0 + (sm_clip_verts[vi1 + 15u].x - _u0) * l1 + (sm_clip_verts[vi2 + 15u].x - _u0) * l2;\n"
               << "            uint _sf = max((sm_fs.line_stipple_cfg >> 16u) & 0x1FFu, 1u);\n"
               << "            uint _sp = sm_fs.line_stipple_cfg & 0xFFFFu;\n"
               << "            uint _sc = uint(max(_u, 0.0));\n"
               << "            uint _sb = (_sc / _sf) & 15u;\n"
               << "            if (((_sp >> _sb) & 1u) == 0u) sm_discarded = true;\n"
               << "        }\n";
        }
        if (in_m5) return;
        if (!is_quad_mode && !in_m4 && has_discard) {
            ss << "        if (lane_active && (sm_fs.mat_filter_id & 0x10000000u) != 0u) {\n";
            ss << "            sm_vis_px[pidx] = sm_discarded ? 0xFFFFFFFFFFFFFFFEul : 0xFFFFFFFFFFFFFFFFul;\n";
            ss << "        }\n";
            ss << "        if (lane_active && sm_discarded && sm_fs.peel_out_hdr != 0u) {\n";
            ss << "            sm_vis_px[pidx] = orig_vis;\n";
            ss << "            atomicOr(sm_peel_any, 1u);\n";
            ss << "        }\n";
        }
        if (in_m4_ded) {
            auto emit_m4_sample_commit = [&](bool s1) {
                const char* kvar = s1 ? "sm_keep1" : "sm_keep0";
                const char* pid_e = s1 ? "(pidx + 1u)" : "pidx";
                const char* rd_v  = s1 ? "fb_ref_d1" : "fb_ref_d";
                const char* dd_v  = s1 ? "fb_depth_dirty1" : "fb_depth_dirty";
                const char* pe_v  = s1 ? "fb_px_en1" : "fb_px_en";
                const char* pz_e  = uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : (s1 ? "pz1" : "pz");
                ss << "        bool " << kvar << " = ((sm_pf_mask & " << (s1 ? "2u" : "1u") << ") != 0u) && !sm_discarded;\n";
                if (!early_stencil) {
                    if (hints.depth_bounds_en) {
                        ss << "        if (SM_M4_DTEST && " << kvar << " && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                        ss << "            if (" << rd_v << " < sm_fs.depth_bounds.x || " << rd_v << " > sm_fs.depth_bounds.y) " << kvar << " = false;\n";
                        ss << "        }\n";
                    }
                    if (hints.stencil_en) {
                        ss << "        if (SM_M4_STENCIL && " << kvar << " && !fb_ro_stn && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                        ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                        ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                        ss << "            uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                        ss << "            uint old_s = sm_stencil_px[" << pid_e << "] & 0xFFu;\n";
                        ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                        ss << "            bool dpass = true;\n";
                        ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                        ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                        ss << "                dpass = sm_depth_cmp(" << pz_e << ", uintBitsToFloat(sm_depth_px[" << pid_e << "]), dop);\n";
                        ss << "            }\n";
                        ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                        ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                        ss << "            if (wmask != 0u) sm_stencil_px[" << pid_e << "] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                        ss << "            if (!spass || !dpass) " << kvar << " = false;\n";
                        ss << "        }\n";
                    }
                }
                if (uses_frag_depth && hints.depth_test_en) {
                    ss << "        if (SM_M4_DTEST && " << kvar << " && (sm_fs.extra_cfg & 32u) != 0u && (sm_fs.stencil_enable & 3u) != 3u) {\n";
                    ss << "            uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
                    ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), " << rd_v << ", ldop)) " << kvar << " = false;\n";
                    ss << "        }\n";
                }
                ss << "        if (" << kvar << ") {\n";
                ss << "            sm_occ_cnt += 1u;\n";
                if (hints.depth_write_en) {
                    ss << "            if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
                    ss << "                " << rd_v << " = " << pz_e << ";\n";
                    ss << "                m4_d_changed = true;\n";
                    ss << "                if (fb_db_en) " << pe_v << " = " << pe_v << " && (" << rd_v << " >= sm_fs.depth_bounds.x && " << rd_v << " <= sm_fs.depth_bounds.y);\n";
                    if (!fs_has_side_effects) {
                        ss << "                if (!SM_M4_STENCIL || fb_yslice) { " << dd_v << " = true; }\n";
                        ss << "                else { sm_depth_px[" << pid_e << "] = floatBitsToUint(" << rd_v << "); }\n";
                    } else {
                        ss << "                sm_depth_px[" << pid_e << "] = floatBitsToUint(" << rd_v << ");\n";
                    }
                    ss << "            }\n";
                }
                for (const auto& io : outputs) {
                    if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) emit_rt_store((int)io.location, io, !bacc_rts.empty(), s1);
                }
                ss << "        }\n";
            };
            ss << "        if (SM_M4_MSAA == 2u) {\n";
            emit_m4_sample_commit(false);
            emit_m4_sample_commit(true);
            ss << "        } else {\n";
        } else if (!is_quad_mode) {
            ss << "        uint _pf_n = sm_pf_msaa2 ? 2u : 1u;\n";
            ss << "        uint _sav_px = p.x, _sav_pidx = pidx; float _sav_pz = pz;\n";
            ss << "        for (uint _pfs = 0u; _pfs < _pf_n; ++_pfs) {\n";
            ss << "        if (sm_pf_msaa2) { p.x = _sav_px + _pfs; pidx = _sav_pidx + _pfs; if (_pfs == 1u) pz = " << ((hints.depth_write_en || hints.stencil_en || uses_frag_depth) ? "pz1" : "_sav_pz") << "; }\n";
        }
        ss << "        bool sm_keep = " << ((!is_quad_mode && !in_m4) ? "(sm_pf_msaa2 ? ((sm_pf_mask & (1u << _pfs)) != 0u) : lane_active)" : "lane_active") << " && !sm_discarded;\n";
        if (!early_stencil) {
            if (hints.depth_bounds_en) {
                ss << "        if (" << (in_m4_ded ? "SM_M4_DTEST && " : "") << "sm_keep && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "            float db_z = " << (in_m4 ? "fb_ref_d" : "uintBitsToFloat(sm_depth_px[pidx])") << ";\n";
                ss << "            if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) sm_keep = false;\n";
                ss << "        }\n";
            }
            if (!is_mode5_only && hints.stencil_en) {
                ss << "        if (" << (in_m4_ded ? "SM_M4_STENCIL && " : "") << "sm_keep && " << (in_m4_ded ? "!fb_ro_stn && " : "") << "(sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "            uint cmask = (scfg >> 16u) & 0xFFu;\n";
                ss << "            uint wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "            uint old_s = sm_stencil_px[pidx] & 0xFFu;\n";
                ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "            bool dpass = true;\n";
                ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                float fz = " << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ";\n";
                ss << "                dpass = sm_depth_cmp(fz, uintBitsToFloat(sm_depth_px[pidx]), dop);\n";
                ss << "            }\n";
                ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "            if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "            if (!spass || !dpass) sm_keep = false;\n";
                ss << "        }\n";
            }
        }
        if (uses_frag_depth && hints.depth_test_en) {
            ss << "        if (" << (in_m4_ded ? "SM_M4_DTEST && " : "") << "sm_keep && (sm_fs.extra_cfg & 32u) != 0u && (sm_fs.stencil_enable & 3u) != 3u) {\n";
            ss << "            uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            if (in_m4) {
                ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), fb_ref_d, ldop)) sm_keep = false;\n";
            } else {
                ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), uintBitsToFloat(sm_depth_px[pidx]), ldop)) sm_keep = false;\n";
            }
            ss << "        }\n";
        }
        ss << "        if (sm_keep) {\n";
        if (!is_quad_mode) {
            ss << "            sm_occ_cnt += 1u;\n";
            if (sp_peel_capable || in_m4) ss << "            sm_px_kept = true;\n";
            if (hints.depth_write_en) {
                if (in_m4_ded && !fs_has_side_effects) {
                    ss << "            if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
                    ss << "                if (!SM_M4_STENCIL || fb_yslice) {\n";
                    ss << "                    fb_depth_dirty = true;\n";
                    ss << "                } else {\n";
                    ss << "                    sm_depth_px[pidx] = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                    ss << "                }\n";
                    ss << "            }\n";
                } else {
                    ss << "            if (" << (in_m4_ded ? "SM_M4_DWRITE && " : "") << "sm_fs.depth_write != 0u) {\n";
                    ss << "                uint sm_zu = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                    ss << "                if ((sm_fs.mat_filter_id & 0x40000000u) != 0u) {\n";
                    ss << "                    if ((sm_fs.mat_filter_id & 0x20000000u) != 0u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
                    ss << "                    else                                           atomicMin(sm_depth_px[pidx], sm_zu);\n";
                    ss << "                } else {\n";
                    ss << "                    sm_depth_px[pidx] = sm_zu;\n";
                    ss << "                }\n";
                    ss << "            }\n";
                }
            }
        } else {
            if (quad_occ) ss << "            sm_passed_occ = true;\n";
            if (hints.depth_write_en) {
                ss << "            if (sm_fs.depth_write != 0u) {\n";
                ss << "                sm_depth_px[pidx] = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                ss << "            }\n";
            }
        }
        for (const auto& io : outputs) {
            if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) emit_rt_store((int)io.location, io, !is_quad_mode && !bacc_rts.empty());
        }
        ss << "        }\n";
        if (in_m4_ded) {
            ss << "        }\n";
        } else if (!is_quad_mode) {
            ss << "        }\n";
            ss << "        if (sm_pf_msaa2) { p.x = _sav_px; pidx = _sav_pidx; pz = _sav_pz; }\n";
        }
}

} // namespace smrast::spirv
