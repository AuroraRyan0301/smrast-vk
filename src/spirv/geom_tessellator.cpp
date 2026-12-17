// geom_tessellator.cpp — 1:1 D3D11 / Vulkan 1.3 Fixed-Function Patch Tessellator (GLSL Compute Emitter)
//
// Derived from Microsoft's MIT-licensed reference CHWTessellator (D3D11 Functional Spec / Mesa
// src/gallium/auxiliary/tessellator/tessellator.cpp), Copyright (c) Microsoft Corporation.
// Implements exact 15.16 fixed-point domain placement, ruler-function StitchTransition, and
// StitchRegular connectivity up to maxTessellationGenerationLevel = 64 across Equal, FractionalEven,
// and FractionalOdd spacing for Triangles, Quads, and Isolines (CW / CCW / PointMode).
//
// Execution model: 64-thread workgroup per patch using 2-ring ping-pong storage in shared memory
// (<= 256 vertices/ring, <= 512 triangles/ring). Ring vertices are evaluated in parallel across all
// 64 lanes into an SMEM vertex cache whenever ring_len <= srow_half, and fall back seamlessly to
// direct evaluation into sm_out_verts when a ring exceeds the SMEM budget (zero truncation).

#include "smrast_spirv_lower_internal.h"

#include <algorithm>
#include <sstream>

uint32_t sm_tess_srow_half_for_stride(uint32_t out_stride_vec4) {
    // Keep sm_srow (2 * srow_half * out_stride * 16 B) within 30 KiB so total WG SMEM stays <= 38 KiB.
    const uint32_t bytes_per_pair = 2u * 16u * std::max(1u, out_stride_vec4);
    const uint32_t cap = (30u * 1024u) / bytes_per_pair;
    return std::min<uint32_t>(256u, std::max<uint32_t>(4u, cap));
}

void sm_emit_hw_tessellator_shared(std::ostringstream& ss, uint32_t out_stride_vec4, bool use_ring_cache) {
    ss << "shared uint  sm_sbase_prim;\n";
    ss << "shared uint  sm_rtri_cnt;\n";
    ss << "shared uvec2 sm_ring_uv[2][256];\n";
    ss << "shared uint  sm_rtri[512];\n";
    if (use_ring_cache) {
        const uint32_t srow_half = sm_tess_srow_half_for_stride(out_stride_vec4);
        ss << "shared vec4  sm_srow[" << (2u * srow_half * out_stride_vec4) << "u];\n";
    }
}

void sm_emit_hw_tessellator_helpers(std::ostringstream& ss) {
    ss << R"GLSL(
// --- Exact CHWTessellator 15.16 Fixed-Point Helpers (MIT, Microsoft Corp.) ---
const uint SM_FXP_ONE       = 65536u;
const uint SM_FXP_ONE_HALF  = 32768u;
const uint SM_FXP_ONE_THIRD = 0x5555u;
const uint SM_FXP_TWO_THIRD = 0xaaaau;
const uint SM_FXP_FRAC_MASK = 0xffffu;
const uint SM_FXP_INT_MASK  = 0x7fff0000u;

const uint SM_FIXED_RCP[65] = uint[65](
    0xffffffffu,
    0x10000u, 0x8000u, 0x5555u, 0x4000u,
    0x3333u,  0x2aabu, 0x2492u, 0x2000u,
    0x1c72u,  0x199au, 0x1746u, 0x1555u,
    0x13b1u,  0x1249u, 0x1111u, 0x1000u,
    0xf0fu,   0xe39u,  0xd79u,  0xccdu,
    0xc31u,   0xba3u,  0xb21u,  0xaabu,
    0xa3du,   0x9d9u,  0x97bu,  0x925u,
    0x8d4u,   0x889u,  0x842u,  0x800u,
    0x7c2u,   0x788u,  0x750u,  0x71cu,
    0x6ebu,   0x6bdu,  0x690u,  0x666u,
    0x63eu,   0x618u,  0x5f4u,  0x5d1u,
    0x5b0u,   0x591u,  0x572u,  0x555u,
    0x539u,   0x51fu,  0x505u,  0x4ecu,
    0x4d5u,   0x4beu,  0x4a8u,  0x492u,
    0x47eu,   0x46au,  0x457u,  0x444u,
    0x432u,   0x421u,  0x410u,  0x400u
);

const int SM_FINAL_POS[33] = int[33](
    0, 32, 16, 8, 17, 4, 18, 9, 19, 2, 20, 10, 21, 5, 22, 11, 23,
    1, 24, 12, 25, 6, 26, 13, 27, 3, 28, 14, 29, 7, 30, 15, 31
);
const int SM_LOOP_START[33] = int[33](
    1, 1, 17, 9, 9, 5, 5, 5, 5, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2
);
const int SM_LOOP_END[33] = int[33](
    0, 0, 17, 17, 25, 25, 25, 25, 29, 29, 29, 29, 29, 29, 29, 29,
    31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 32
);

struct SmTfCtx {
    uint fxpInvFloor;
    uint fxpInvCeil;
    uint fxpHalfFrac;
    int  numHalfPts;
    int  splitPt;
};

uint sm_fxp_ceil(uint x) {
    return ((x & SM_FXP_FRAC_MASK) != 0u) ? ((x & SM_FXP_INT_MASK) + SM_FXP_ONE) : x;
}
uint sm_fxp_floor(uint x) { return x & SM_FXP_INT_MASK; }
uint sm_f2fxp(float x) { return uint(roundEven(clamp(x, 0.0, 64.0) * 65536.0)); }
float sm_tf_clamp(float x, float lo, float hi) {
    if (isnan(x) || x < lo) return lo;
    if (x > hi) return hi;
    return x;
}
int sm_remove_msb(int v) {
    if (v <= 0) return 0;
    return v & ~(1 << findMSB(v));
}

int sm_num_pts_tf(uint fxpTf, bool odd) {
    if (odd) return int((sm_fxp_ceil(SM_FXP_ONE_HALF + ((fxpTf + 1u) >> 1u)) << 1u) >> 16u);
    return int((sm_fxp_ceil((fxpTf + 1u) >> 1u) << 1u) >> 16u) + 1;
}

SmTfCtx sm_compute_tf_ctx(uint fxpTf, bool odd) {
    SmTfCtx c;
    uint halfTf = (fxpTf + 1u) >> 1u;
    if (odd || halfTf == SM_FXP_ONE_HALF) halfTf += SM_FXP_ONE_HALF;
    uint fl = sm_fxp_floor(halfTf);
    uint cl = sm_fxp_ceil(halfTf);
    c.fxpHalfFrac = halfTf - fl;
    c.numHalfPts = int(cl >> 16u);
    if (cl == fl) {
        c.splitPt = c.numHalfPts + 1;
    } else if (odd) {
        c.splitPt = (fl == SM_FXP_ONE) ? 0 : ((sm_remove_msb(int(fl >> 16u) - 1) << 1) + 1);
    } else {
        c.splitPt = (sm_remove_msb(int(fl >> 16u)) << 1) + 1;
    }
    int nFl = int((fl << 1u) >> 16u) - (odd ? 1 : 0);
    int nCl = int((cl << 1u) >> 16u) - (odd ? 1 : 0);
    c.fxpInvFloor = SM_FIXED_RCP[clamp(nFl, 1, 64)];
    c.fxpInvCeil  = SM_FIXED_RCP[clamp(nCl, 1, 64)];
    return c;
}

uint sm_place_pt_1d(SmTfCtx c, bool odd, int pt) {
    bool flip = false;
    if (pt >= c.numHalfPts) {
        pt = (c.numHalfPts << 1) - pt - (odd ? 1 : 0);
        flip = true;
    }
    if (pt == c.numHalfPts) return SM_FXP_ONE_HALF;
    uint iCl = uint(pt);
    uint iFl = (pt > c.splitPt) ? (iCl - 1u) : iCl;
    uint locFl = iFl * c.fxpInvFloor;
    uint locCl = iCl * c.fxpInvCeil;
    uint loc = locFl * (SM_FXP_ONE - c.fxpHalfFrac) + locCl * c.fxpHalfFrac;
    loc = (loc + SM_FXP_ONE_HALF) >> 16u;
    return flip ? (SM_FXP_ONE - loc) : loc;
}

// Local index patch contexts (used only by lid == 0u inside a single ring's stitch).
int sm_patch_mode = 0; // 0=none, 1=wrap-around, 2=invert
int sm_p1_in_delta = 0, sm_p1_in_bad = 0, sm_p1_in_rep = 0;
int sm_p1_out_base = 0, sm_p1_out_delta = 0, sm_p1_out_bad = 0, sm_p1_out_rep = 0;
int sm_p2_base_inv = 0, sm_p2_inv_end = 0, sm_p2_bad = -1, sm_p2_rep = 0;

int sm_patch_idx(int idx) {
    if (sm_patch_mode == 1) {
        if (idx >= sm_p1_out_base) {
            return (idx == sm_p1_out_bad) ? sm_p1_out_rep : (idx + sm_p1_out_delta);
        }
        return (idx == sm_p1_in_bad) ? sm_p1_in_rep : (idx + sm_p1_in_delta);
    } else if (sm_patch_mode == 2) {
        if (idx >= sm_p2_base_inv) {
            return (idx == sm_p2_bad) ? sm_p2_rep : (sm_p2_inv_end - idx);
        } else if (idx == sm_p2_bad) {
            return sm_p2_rep;
        }
    }
    return idx;
}

// Note: vk_ccw (sm_ts.flags bit 0) is CCW in lower-left (v-up) domain space (= D3D11/Vulkan UPPER_LEFT CW,
// flipped by draw_ubos.cpp when domainOrigin is UPPER_LEFT). Indices 0..255 = outer ring; 256..511 = inner ring.
void sm_push_rtri(int a, int b, int c, bool vk_ccw) {
    uint ia = uint(sm_patch_idx(a)) & 511u;
    uint ib = uint(sm_patch_idx(b)) & 511u;
    uint ic = uint(sm_patch_idx(c)) & 511u;
    uint slot = sm_rtri_cnt;
    if (slot < 512u) {
        sm_rtri[slot] = vk_ccw ? (ia | (ib << 9u) | (ic << 18u))
                               : (ia | (ic << 9u) | (ib << 18u));
    }
    sm_rtri_cnt = slot + 1u;
}

void sm_stitch_regular(bool trap, int diag, int nIn, int inOff, int outOff, bool vk_ccw) {
    int ip = inOff, op = outOff;
    if (trap) { sm_push_rtri(op, op + 1, ip, vk_ccw); op++; }
    if (diag == 0) { // DIAGONALS_INSIDE_TO_OUTSIDE
        for (int p = 0; p < nIn - 1; ++p) {
            sm_push_rtri(ip, op, op + 1, vk_ccw);
            sm_push_rtri(ip, op + 1, ip + 1, vk_ccw);
            ip++; op++;
        }
    } else if (diag == 1) { // DIAGONALS_INSIDE_TO_OUTSIDE_EXCEPT_MIDDLE
        int p = 0;
        for (; p < (nIn / 2) - 1; ++p) {
            sm_push_rtri(op, op + 1, ip, vk_ccw);
            sm_push_rtri(ip, op + 1, ip + 1, vk_ccw);
            ip++; op++;
        }
        sm_push_rtri(op, ip + 1, ip, vk_ccw);
        sm_push_rtri(op, op + 1, ip + 1, vk_ccw);
        ip++; op++; p += 2;
        for (; p < nIn; ++p) {
            sm_push_rtri(op, op + 1, ip, vk_ccw);
            sm_push_rtri(ip, op + 1, ip + 1, vk_ccw);
            ip++; op++;
        }
    } else { // DIAGONALS_MIRRORED
        int p = 0;
        for (; p < (nIn / 2); ++p) {
            sm_push_rtri(op, ip + 1, ip, vk_ccw);
            sm_push_rtri(op, op + 1, ip + 1, vk_ccw);
            ip++; op++;
        }
        for (; p < nIn - 1; ++p) {
            sm_push_rtri(ip, op, op + 1, vk_ccw);
            sm_push_rtri(ip, op + 1, ip + 1, vk_ccw);
            ip++; op++;
        }
    }
    if (trap) { sm_push_rtri(op, op + 1, ip, vk_ccw); }
}

void sm_stitch_transition(int inOff, int inHalf, bool inOdd, int outOff, int outHalf, bool outOdd, bool vk_ccw) {
    if (inOdd) inHalf -= 1;
    if (outOdd) outHalf -= 1;
    int op = outOff, ip = inOff;
    int iS = min(SM_LOOP_START[inHalf], SM_LOOP_START[outHalf]);
    int iE = max(SM_LOOP_END[inHalf], SM_LOOP_END[outHalf]);
    if (SM_FINAL_POS[0] < outHalf) { sm_push_rtri(op, op + 1, ip, vk_ccw); op++; }
    for (int i = iS; i <= iE; ++i) {
        if (SM_FINAL_POS[i] < inHalf)  { sm_push_rtri(ip, op, ip + 1, vk_ccw); ip++; }
        if (SM_FINAL_POS[i] < outHalf) { sm_push_rtri(op, op + 1, ip, vk_ccw); op++; }
    }
    if ((inOdd != outOdd) || inOdd) {
        if (inOdd == outOdd) {
            sm_push_rtri(ip, op, ip + 1, vk_ccw);
            sm_push_rtri(ip + 1, op, op + 1, vk_ccw);
            ip++; op++;
        } else if (!inOdd) {
            sm_push_rtri(ip, op, op + 1, vk_ccw);
            op++;
        } else {
            sm_push_rtri(ip, op, ip + 1, vk_ccw);
            ip++;
        }
    }
    for (int i = iE; i >= iS; --i) {
        if (SM_FINAL_POS[i] < outHalf) { sm_push_rtri(op, op + 1, ip, vk_ccw); op++; }
        if (SM_FINAL_POS[i] < inHalf)  { sm_push_rtri(ip, op, ip + 1, vk_ccw); ip++; }
    }
    if (SM_FINAL_POS[0] < outHalf) { sm_push_rtri(op, op + 1, ip, vk_ccw); op++; }
}

void sm_emit_ring_vert(uint enc, uint dst_v, uint out_bank, uint in_bank, bool out_cached, bool in_cached, uint srow_half, bool is_tri) {
    bool is_in = (enc >= 256u);
    uint idx = is_in ? (enc - 256u) : enc;
    uint bank = is_in ? in_bank : out_bank;
    if (is_in ? in_cached : out_cached) {
        sm_copy_srow_vert(bank * srow_half + idx, dst_v);
    } else {
        uvec2 uv = sm_ring_uv[bank][idx];
        float fu = float(uv.x) * (1.0 / 65536.0);
        float fv = float(uv.y) * (1.0 / 65536.0);
        float fw = is_tri ? float(max(0, 65536 - int(uv.x) - int(uv.y))) * (1.0 / 65536.0) : 0.0;
        sm_eval_and_store(vec3(fu, fv, fw), dst_v);
    }
}

void sm_eval_ring_bank(uint bank, uint len, uint srow_half, bool is_tri, uint lid, out bool cached) {
    cached = (len <= srow_half);
    if (!cached) return;
    for (uint i = lid; i < len; i += 64u) {
        uvec2 uv = sm_ring_uv[bank][i];
        float fu = float(uv.x) * (1.0 / 65536.0);
        float fv = float(uv.y) * (1.0 / 65536.0);
        float fw = is_tri ? float(max(0, 65536 - int(uv.x) - int(uv.y))) * (1.0 / 65536.0) : 0.0;
        sm_eval_to_srow(vec3(fu, fv, fw), bank * srow_half + i);
    }
}

void sm_flush_ring_tris(uint base_p, uint out_bank, uint in_bank, bool out_cached, bool in_cached, uint srow_half, bool is_tri, uint lid) {
    uint cnt = sm_rtri_cnt;
    for (uint t = lid; t < cnt; t += 64u) {
        uint dp = base_p + t;
        if (dp < sm_ts.max_out_prims) {
            uint pk = sm_rtri[t];
            sm_emit_ring_vert(pk & 511u,           dp * 3u + 0u, out_bank, in_bank, out_cached, in_cached, srow_half, is_tri);
            sm_emit_ring_vert((pk >> 9u) & 511u,   dp * 3u + 1u, out_bank, in_bank, out_cached, in_cached, srow_half, is_tri);
            sm_emit_ring_vert((pk >> 18u) & 511u,  dp * 3u + 2u, out_bank, in_bank, out_cached, in_cached, srow_half, is_tri);
        }
    }
}
)GLSL";
}

void sm_emit_hw_tessellator_tri_main(std::ostringstream& ss, uint32_t srow_half) {
    ss << "    const uint SROW_HALF = " << srow_half << "u;\n";
    ss << R"GLSL(
    if (!(sm_tess_outer[0] > 0.0 && sm_tess_outer[1] > 0.0 && sm_tess_outer[2] > 0.0)) { if (sm_tess_count_only) sm_tess_patch[pbase + 1u].z = 0.0; return; }
    bool is_int = (sm_ts.spacing == 0u);
    bool orig_odd = (sm_ts.spacing == 2u);
    float lo = (sm_ts.spacing == 1u) ? 2.0 : 1.0;
    float hi = orig_odd ? 63.0 : 64.0;
    float tfO0 = sm_tf_clamp(sm_tess_outer[0], lo, hi);
    float tfO1 = sm_tf_clamp(sm_tess_outer[1], lo, hi);
    float tfO2 = sm_tf_clamp(sm_tess_outer[2], lo, hi);
    if (is_int) { tfO0 = ceil(tfO0); tfO1 = ceil(tfO1); tfO2 = ceil(tfO2); }
    const float SM_EPS = 1.0 / 65536.0;
    float inLo = lo;
    if (orig_odd && (tfO0 > 1.0 + 0.5 * SM_EPS || tfO1 > 1.0 + 0.5 * SM_EPS || tfO2 > 1.0 + 0.5 * SM_EPS)) {
        inLo = 1.0 + SM_EPS;
    }
    float tfIn = sm_tf_clamp(sm_tess_inner[0], inLo, hi);
    if (is_int) tfIn = ceil(tfIn);

    bool oOdd[3];
    if (is_int) {
        oOdd[0] = (int(tfO0) & 1) != 0;
        oOdd[1] = (int(tfO1) & 1) != 0;
        oOdd[2] = (int(tfO2) & 1) != 0;
    } else {
        oOdd[0] = orig_odd; oOdd[1] = orig_odd; oOdd[2] = orig_odd;
    }
    bool inOdd = is_int ? ((int(tfIn) & 1) != 0 && tfIn != 1.0) : orig_odd;

    uint fO[3]; fO[0] = sm_f2fxp(tfO0); fO[1] = sm_f2fxp(tfO1); fO[2] = sm_f2fxp(tfO2);
    uint fIn = sm_f2fxp(tfIn);
    bool vk_ccw = (sm_ts.flags & 1u) != 0u;

    if ((is_int || inOdd) && fIn == SM_FXP_ONE && fO[0] == SM_FXP_ONE && fO[1] == SM_FXP_ONE && fO[2] == SM_FXP_ONE) {
        if (sm_tess_count_only) { sm_tess_patch[pbase + 1u].z = uintBitsToFloat(1u); return; }
        if (lid == 0u) sm_sbase_prim = sm_tess_det_base ? floatBitsToUint(sm_tess_patch[pbase + 1u].w) : atomicAdd(sm_disp_cmds[14u], 1u);
        barrier();
        uint dp = sm_sbase_prim;
        if (dp < sm_ts.max_out_prims) {
            if (lid == 0u) sm_eval_and_store(vec3(0.0, 1.0, 0.0), dp * 3u + 0u);
            else if (lid == 1u) sm_eval_and_store(vk_ccw ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0), dp * 3u + 1u);
            else if (lid == 2u) sm_eval_and_store(vk_ccw ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0), dp * 3u + 2u);
        }
        return;
    }

    SmTfCtx oCtx[3];
    for (int e = 0; e < 3; ++e) oCtx[e] = sm_compute_tf_ctx(fO[e], oOdd[e]);
    SmTfCtx inCtx = sm_compute_tf_ctx(fIn, inOdd);

    int nO[3];
    for (int e = 0; e < 3; ++e) nO[e] = sm_num_pts_tf(fO[e], oOdd[e]);
    int nIn = max(inOdd ? 4 : 3, sm_num_pts_tf(fIn, inOdd));

    int numConnRings = (nIn + 1) >> 1;
    // Exact upfront primitive count (1 atomicAdd per patch).
    uint total_prims = 0u;
    {
        int nOut0 = nO[0], nOut1 = nO[1], nOut2 = nO[2];
        for (int r = 1; r < numConnRings; ++r) {
            int nIE = nIn - 2 * r;
            total_prims += uint((nIE + nOut0 - 2) + (nIE + nOut1 - 2) + (nIE + nOut2 - 2));
            nOut0 = nIE; nOut1 = nIE; nOut2 = nIE;
        }
        if (inOdd) total_prims += 1u;
    }
    if (sm_tess_count_only) { sm_tess_patch[pbase + 1u].z = uintBitsToFloat(total_prims); return; }
    if (lid == 0u) sm_sbase_prim = sm_tess_det_base ? floatBitsToUint(sm_tess_patch[pbase + 1u].w) : atomicAdd(sm_disp_cmds[14u], total_prims);
    barrier();
    uint base_p = sm_sbase_prim;
    if (base_p >= sm_ts.max_out_prims) return;

    // Generate ring 0 (exterior) in parallel across 64 lanes into bank 0.
    int eOff0 = 0;
    int eOff1 = nO[0] - 1;
    int eOff2 = eOff1 + (nO[1] - 1);
    uint out_len = uint(eOff2 + (nO[2] - 1));
    uint out_bank = 0u;
    for (uint i = lid; i < out_len; i += 64u) {
        int ii = int(i);
        int e = (ii < eOff1) ? 0 : ((ii < eOff2) ? 1 : 2);
        int p = ii - ((e == 0) ? 0 : ((e == 1) ? eOff1 : eOff2));
        int ep = nO[e] - 1;
        int q = (e == 1) ? p : (ep - p);
        uint fxp = sm_place_pt_1d(oCtx[e], oOdd[e], q);
        if (e == 0) sm_ring_uv[0][i] = uvec2(0u, fxp);
        else        sm_ring_uv[0][i] = uvec2(fxp, (e == 2) ? (SM_FXP_ONE - fxp) : 0u);
    }
    barrier();
    bool out_cached = false;
    sm_eval_ring_bank(out_bank, out_len, SROW_HALF, true, lid, out_cached);
    barrier();

    int nPtRings = nIn >> 1;
    int curNO[3]; curNO[0] = nO[0]; curNO[1] = nO[1]; curNO[2] = nO[2];
    uint prim_cursor = base_p;

    for (int r = 1; r < numConnRings; ++r) {
        uint in_bank = 1u - out_bank;
        int nIE = nIn - 2 * r;
        uint in_len = 0u;
        if (r < nPtRings) {
            int nSide = nIE - 1;
            int endPt = nIn - 1 - r;
            in_len = uint(3 * nSide);
            uint perp = sm_place_pt_1d(inCtx, inOdd, r);
            perp = (perp * SM_FXP_TWO_THIRD + SM_FXP_ONE_HALF) >> 16u;
            uint halfPerp = (perp + 1u) >> 1u;
            for (uint i = lid; i < in_len; i += 64u) {
                int ii = int(i);
                int e = ii / nSide;
                int p = ii - e * nSide;
                int q = (e == 1) ? (r + p) : (endPt - p);
                uint fxp = sm_place_pt_1d(inCtx, inOdd, q);
                uint sh = fxp - halfPerp;
                if (e == 0)      sm_ring_uv[in_bank][i] = uvec2(perp, sh);
                else if (e == 1) sm_ring_uv[in_bank][i] = uvec2(sh, perp);
                else             sm_ring_uv[in_bank][i] = uvec2(sh, SM_FXP_ONE - sh - perp);
            }
        } else {
            // Even parity center point.
            in_len = 1u;
            if (lid == 0u) sm_ring_uv[in_bank][0] = uvec2(SM_FXP_ONE_THIRD, SM_FXP_ONE_THIRD);
        }
        barrier();
        bool in_cached = false;
        sm_eval_ring_bank(in_bank, in_len, SROW_HALF, true, lid, in_cached);
        if (lid == 0u) {
            sm_rtri_cnt = 0u;
            int inEdgeOff = 256;
            int outEdgeOff = 0;
            for (int e = 0; e < 3; ++e) {
                int inB = inEdgeOff;
                int outB = outEdgeOff;
                if (e == 2) {
                    sm_patch_mode = 1;
                    sm_p1_in_delta = inEdgeOff;
                    sm_p1_in_bad   = nIE - 1;
                    sm_p1_in_rep   = 256;
                    sm_p1_out_base = sm_p1_in_bad + 1;
                    sm_p1_out_delta = outEdgeOff - sm_p1_out_base;
                    sm_p1_out_bad   = sm_p1_out_base + curNO[e] - 1;
                    sm_p1_out_rep   = 0;
                    inB = 0;
                    outB = sm_p1_out_base;
                } else {
                    sm_patch_mode = 0;
                }
                if (r == 1) {
                    sm_stitch_transition(inB, inCtx.numHalfPts, inOdd, outB, oCtx[e].numHalfPts, oOdd[e], vk_ccw);
                } else {
                    sm_stitch_regular(true, 2, nIE, inB, outB, vk_ccw);
                }
                sm_patch_mode = 0;
                outEdgeOff += curNO[e] - 1;
                inEdgeOff  += nIE - 1;
            }
        }
        barrier();
        sm_flush_ring_tris(prim_cursor, out_bank, in_bank, out_cached, in_cached, SROW_HALF, true, lid);
        prim_cursor += sm_rtri_cnt;
        barrier();
        curNO[0] = nIE; curNO[1] = nIE; curNO[2] = nIE;
        out_bank = in_bank;
        out_len = in_len;
        out_cached = in_cached;
    }
    if (inOdd) {
        if (lid == 0u) {
            sm_rtri_cnt = 0u;
            sm_patch_mode = 0;
            sm_push_rtri(0, 1, 2, vk_ccw);
        }
        barrier();
        sm_flush_ring_tris(prim_cursor, out_bank, out_bank, out_cached, out_cached, SROW_HALF, true, lid);
    }
)GLSL";
}

void sm_emit_hw_tessellator_quad_main(std::ostringstream& ss, uint32_t srow_half) {
    ss << "    const uint SROW_HALF = " << srow_half << "u;\n";
    ss << R"GLSL(
    if (!(sm_tess_outer[0] > 0.0 && sm_tess_outer[1] > 0.0 && sm_tess_outer[2] > 0.0 && sm_tess_outer[3] > 0.0)) { if (sm_tess_count_only) sm_tess_patch[pbase + 1u].z = 0.0; return; }
    bool is_int = (sm_ts.spacing == 0u);
    bool orig_odd = (sm_ts.spacing == 2u);
    float lo = (sm_ts.spacing == 1u) ? 2.0 : 1.0;
    float hi = orig_odd ? 63.0 : 64.0;
    float tfO[4];
    for (int e = 0; e < 4; ++e) {
        tfO[e] = sm_tf_clamp(sm_tess_outer[e], lo, hi);
        if (is_int) tfO[e] = ceil(tfO[e]);
    }
    const float SM_EPS = 1.0 / 65536.0;
    float inLo = lo;
    if (orig_odd && (tfO[0] > 1.0 + 0.5 * SM_EPS || tfO[1] > 1.0 + 0.5 * SM_EPS ||
                     tfO[2] > 1.0 + 0.5 * SM_EPS || tfO[3] > 1.0 + 0.5 * SM_EPS ||
                     sm_tess_inner[0] > 1.0 + 0.5 * SM_EPS || sm_tess_inner[1] > 1.0 + 0.5 * SM_EPS)) {
        inLo = 1.0 + SM_EPS;
    }
    float tfIn[2];
    for (int a = 0; a < 2; ++a) {
        tfIn[a] = sm_tf_clamp(sm_tess_inner[a], inLo, hi);
        if (is_int) tfIn[a] = ceil(tfIn[a]);
    }
    bool oOdd[4];
    for (int e = 0; e < 4; ++e) oOdd[e] = is_int ? ((int(tfO[e]) & 1) != 0) : orig_odd;
    bool inOdd[2];
    for (int a = 0; a < 2; ++a) inOdd[a] = is_int ? ((int(tfIn[a]) & 1) != 0 && tfIn[a] != 1.0) : orig_odd;

    uint fO[4]; for (int e = 0; e < 4; ++e) fO[e] = sm_f2fxp(tfO[e]);
    uint fIn[2]; for (int a = 0; a < 2; ++a) fIn[a] = sm_f2fxp(tfIn[a]);
    bool vk_ccw = (sm_ts.flags & 1u) != 0u;

    if ((is_int || orig_odd) && fIn[0] == SM_FXP_ONE && fIn[1] == SM_FXP_ONE &&
        fO[0] == SM_FXP_ONE && fO[1] == SM_FXP_ONE && fO[2] == SM_FXP_ONE && fO[3] == SM_FXP_ONE) {
        if (sm_tess_count_only) { sm_tess_patch[pbase + 1u].z = uintBitsToFloat(2u); return; }
        if (lid == 0u) sm_sbase_prim = sm_tess_det_base ? floatBitsToUint(sm_tess_patch[pbase + 1u].w) : atomicAdd(sm_disp_cmds[14u], 2u);
        barrier();
        uint dp = sm_sbase_prim;
        if (dp + 0u < sm_ts.max_out_prims) {
            if (lid == 0u) sm_eval_and_store(vec3(0.0, 0.0, 0.0), dp * 3u + 0u);
            else if (lid == 1u) sm_eval_and_store(vk_ccw ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0), dp * 3u + 1u);
            else if (lid == 2u) sm_eval_and_store(vk_ccw ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), dp * 3u + 2u);
        }
        if (dp + 1u < sm_ts.max_out_prims) {
            if (lid == 3u) sm_eval_and_store(vec3(1.0, 0.0, 0.0), (dp + 1u) * 3u + 0u);
            else if (lid == 4u) sm_eval_and_store(vk_ccw ? vec3(1.0, 1.0, 0.0) : vec3(0.0, 1.0, 0.0), (dp + 1u) * 3u + 1u);
            else if (lid == 5u) sm_eval_and_store(vk_ccw ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 1.0, 0.0), (dp + 1u) * 3u + 2u);
        }
        return;
    }

    SmTfCtx oCtx[4]; for (int e = 0; e < 4; ++e) oCtx[e] = sm_compute_tf_ctx(fO[e], oOdd[e]);
    SmTfCtx inCtx[2]; for (int a = 0; a < 2; ++a) inCtx[a] = sm_compute_tf_ctx(fIn[a], inOdd[a]);
    int nO[4]; for (int e = 0; e < 4; ++e) nO[e] = sm_num_pts_tf(fO[e], oOdd[e]);
    int nIn[2]; for (int a = 0; a < 2; ++a) nIn[a] = max(inOdd[a] ? 4 : 3, sm_num_pts_tf(fIn[a], inOdd[a]));

    int rowsU = (nIn[0] + 1) >> 1;
    int rowsV = (nIn[1] + 1) >> 1;
    int numConnRings = min(rowsU, rowsV);
    int numPtRings = min(nIn[0], nIn[1]) >> 1;
    int degRing[2];
    degRing[0] = (!inOdd[1]) ? (rowsV - 1) : -1;
    degRing[1] = (!inOdd[0]) ? (rowsU - 1) : -1;

    uint total_prims = 0u;
    {
        int cno[4]; for (int e = 0; e < 4; ++e) cno[e] = nO[e];
        for (int r = 1; r < numConnRings; ++r) {
            int nie0 = nIn[0] - 2 * r;
            int nie1 = nIn[1] - 2 * r;
            total_prims += uint((nie1 + cno[0] - 2) + (nie0 + cno[1] - 2) + (nie1 + cno[2] - 2) + (nie0 + cno[3] - 2));
            cno[0] = nie1; cno[1] = nie0; cno[2] = nie1; cno[3] = nie0;
        }
        if (nIn[0] > nIn[1] && inOdd[1]) {
            int sq = (((nIn[0] >> 1) - (nIn[1] >> 1)) << 1) + ((!inOdd[0]) ? 2 : 1);
            total_prims += uint(sq * 2);
        } else if (nIn[1] >= nIn[0] && inOdd[0]) {
            int sq = (((nIn[1] >> 1) - (nIn[0] >> 1)) << 1) + ((!inOdd[1]) ? 2 : 1);
            total_prims += uint(sq * 2);
        }
    }
    if (sm_tess_count_only) { sm_tess_patch[pbase + 1u].z = uintBitsToFloat(total_prims); return; }
    if (lid == 0u) sm_sbase_prim = sm_tess_det_base ? floatBitsToUint(sm_tess_patch[pbase + 1u].w) : atomicAdd(sm_disp_cmds[14u], total_prims);
    barrier();
    uint base_p = sm_sbase_prim;
    if (base_p >= sm_ts.max_out_prims) return;

    int eOff[4];
    eOff[0] = 0;
    eOff[1] = nO[0] - 1;
    eOff[2] = eOff[1] + (nO[1] - 1);
    eOff[3] = eOff[2] + (nO[2] - 1);
    uint out_len = uint(eOff[3] + (nO[3] - 1));
    uint out_bank = 0u;
    for (uint i = lid; i < out_len; i += 64u) {
        int ii = int(i);
        int e = (ii < eOff[1]) ? 0 : ((ii < eOff[2]) ? 1 : ((ii < eOff[3]) ? 2 : 3));
        int p = ii - eOff[e];
        int ep = nO[e] - 1;
        int q = (e == 1 || e == 2) ? p : (ep - p);
        uint fxp = sm_place_pt_1d(oCtx[e], oOdd[e], q);
        if ((e & 1) != 0) sm_ring_uv[0][i] = uvec2(fxp, (e == 3) ? SM_FXP_ONE : 0u);
        else              sm_ring_uv[0][i] = uvec2((e == 2) ? SM_FXP_ONE : 0u, fxp);
    }
    barrier();
    bool out_cached = false;
    sm_eval_ring_bank(out_bank, out_len, SROW_HALF, false, lid, out_cached);
    barrier();

    int curNO[4]; for (int e = 0; e < 4; ++e) curNO[e] = nO[e];
    uint prim_cursor = base_p;

    for (int r = 1; r < numConnRings; ++r) {
        uint in_bank = 1u - out_bank;
        int nIE[2]; nIE[0] = nIn[0] - 2 * r; nIE[1] = nIn[1] - 2 * r;
        uint in_len = 0u;
        if (r < numPtRings) {
            int ep[2]; ep[0] = nIn[0] - 1 - r; ep[1] = nIn[1] - 1 - r;
            int s0 = ep[1] - r;
            int s1 = ep[0] - r;
            int ieOff[4]; ieOff[0] = 0; ieOff[1] = s0; ieOff[2] = s0 + s1; ieOff[3] = s0 + s1 + s0;
            in_len = uint(2 * (s0 + s1));
            for (uint i = lid; i < in_len; i += 64u) {
                int ii = int(i);
                int e = (ii < ieOff[1]) ? 0 : ((ii < ieOff[2]) ? 1 : ((ii < ieOff[3]) ? 2 : 3));
                int p = r + (ii - ieOff[e]);
                int p0 = e & 1, p1 = (e + 1) & 1;
                int perpPt = (e < 2) ? r : ep[p0];
                uint fxpPerp = sm_place_pt_1d(inCtx[p0], inOdd[p0], perpPt);
                int q = (e == 1 || e == 2) ? p : (ep[p1] - (p - r));
                uint fxp = sm_place_pt_1d(inCtx[p1], inOdd[p1], q);
                sm_ring_uv[in_bank][i] = (p1 != 0) ? uvec2(fxpPerp, fxp) : uvec2(fxp, fxpPerp);
            }
        } else if (nIn[0] > nIn[1] && !inOdd[1]) {
            int ep = nIn[0] - 1 - r;
            in_len = uint(ep - r + 1);
            for (uint i = lid; i < in_len; i += 64u) {
                uint fxp = sm_place_pt_1d(inCtx[0], inOdd[0], r + int(i));
                sm_ring_uv[in_bank][i] = uvec2(fxp, SM_FXP_ONE_HALF);
            }
        } else {
            int ep = nIn[1] - 1 - r;
            in_len = uint(ep - r + 1);
            for (uint i = lid; i < in_len; i += 64u) {
                uint fxp = sm_place_pt_1d(inCtx[1], inOdd[1], ep - int(i));
                sm_ring_uv[in_bank][i] = uvec2(SM_FXP_ONE_HALF, fxp);
            }
        }
        barrier();
        bool in_cached = false;
        sm_eval_ring_bank(in_bank, in_len, SROW_HALF, false, lid, in_cached);
        if (lid == 0u) {
            sm_rtri_cnt = 0u;
            int inEdgeOff = 256;
            int outEdgeOff = 0;
            for (int e = 0; e < 4; ++e) {
                int par = (e + 1) & 1;
                int inB = inEdgeOff, outB = outEdgeOff;
                if (e == 3) {
                    if (r == degRing[par]) {
                        sm_patch_mode = 2;
                        sm_p2_base_inv = inEdgeOff + 1;
                        sm_p2_bad = outEdgeOff + curNO[e] - 1;
                        sm_p2_rep = 0;
                        sm_p2_inv_end = (sm_p2_base_inv << 1) - 1;
                        inB = sm_p2_base_inv;
                    } else {
                        sm_patch_mode = 1;
                        sm_p1_in_delta = inEdgeOff;
                        sm_p1_in_bad   = nIE[par] - 1;
                        sm_p1_in_rep   = 256;
                        sm_p1_out_base = sm_p1_in_bad + 1;
                        sm_p1_out_delta = outEdgeOff - sm_p1_out_base;
                        sm_p1_out_bad   = sm_p1_out_base + curNO[e] - 1;
                        sm_p1_out_rep   = 0;
                        inB = 0;
                        outB = sm_p1_out_base;
                    }
                } else if (e == 2 && r == degRing[par]) {
                    sm_patch_mode = 2;
                    sm_p2_base_inv = inEdgeOff;
                    sm_p2_bad = -1;
                    sm_p2_inv_end = sm_p2_base_inv << 1;
                    inB = sm_p2_base_inv;
                } else {
                    sm_patch_mode = 0;
                }
                if (r == 1) {
                    sm_stitch_transition(inB, inCtx[par].numHalfPts, inOdd[par], outB, oCtx[e].numHalfPts, oOdd[e], vk_ccw);
                } else {
                    sm_stitch_regular(true, 2, nIE[par], inB, outB, vk_ccw);
                }
                sm_patch_mode = 0;
                outEdgeOff += curNO[e] - 1;
                if (e == 2 && r == degRing[par]) inEdgeOff -= nIE[par] - 1;
                else                             inEdgeOff += nIE[par] - 1;
            }
        }
        barrier();
        sm_flush_ring_tris(prim_cursor, out_bank, in_bank, out_cached, in_cached, SROW_HALF, false, lid);
        prim_cursor += sm_rtri_cnt;
        barrier();
        curNO[0] = nIE[1]; curNO[1] = nIE[0]; curNO[2] = nIE[1]; curNO[3] = nIE[0];
        out_bank = in_bank;
        out_len = in_len;
        out_cached = in_cached;
    }

    if (nIn[0] > nIn[1] && inOdd[1]) {
        if (lid == 0u) {
            sm_rtri_cnt = 0u;
            int sq = (((nIn[0] >> 1) - (nIn[1] >> 1)) << 1) + ((!inOdd[0]) ? 2 : 1);
            sm_patch_mode = 2;
            sm_p2_base_inv = sq + 2;
            sm_p2_bad = sm_p2_base_inv;
            sm_p2_rep = 0;
            sm_p2_inv_end = sm_p2_base_inv * 2 + sq;
            sm_stitch_regular(false, 0, sq + 1, sm_p2_base_inv, 1, vk_ccw);
            sm_patch_mode = 0;
        }
        barrier();
        sm_flush_ring_tris(prim_cursor, out_bank, out_bank, out_cached, out_cached, SROW_HALF, false, lid);
    } else if (nIn[1] >= nIn[0] && inOdd[0]) {
        if (lid == 0u) {
            sm_rtri_cnt = 0u;
            int sq = (((nIn[1] >> 1) - (nIn[0] >> 1)) << 1) + ((!inOdd[1]) ? 2 : 1);
            sm_patch_mode = 2;
            sm_p2_base_inv = sq + 1;
            sm_p2_bad = -1;
            sm_p2_inv_end = sm_p2_base_inv * 2 + sq;
            sm_stitch_regular(false, (!inOdd[1]) ? 0 : 1, sq + 1, sm_p2_base_inv, 0, vk_ccw);
            sm_patch_mode = 0;
        }
        barrier();
        sm_flush_ring_tris(prim_cursor, out_bank, out_bank, out_cached, out_cached, SROW_HALF, false, lid);
    }
)GLSL";
}
