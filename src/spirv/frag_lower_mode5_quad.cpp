// frag_lower_mode5_quad.cpp — Fragment lowering Mode-5 alpha-test & Fused-Quad emitters
#include "frag_lower_internal.h"

namespace smrast::spirv {

bool FragLowerCtx::emit_mode5() {
        // Wave 3C-2 / 3E-1: Lean-VGPR Mode 5 + Associative Interleaved-Chunk Hot-Tile Splitting (0B spill, 50% MaxOcc, 8-16x straggler speedup!)
        ss << "    uint _m5_raw_tid = ((sm_fs.extra_cfg2 & 65536u) != 0u) ? gl_WorkGroupID.x : sm_active_tiles[sm_fs.peel_in_base + gl_WorkGroupID.x];\n";
        ss << "    uint sm_tile_id = _m5_raw_tid & 0x3FFFFFu;\n";
        ss << "    uint fb_sub = tid >> 5u;\n";
        ss << "    uint fb_wq  = (tid >> 2u) & 7u;\n";
        ss << "    uvec2 p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (((fb_sub & 1u) << 3u) | ((fb_wq & 3u) << 1u) | (sm_quad_lane & 1u)),\n";
        ss << "                    (sm_tile_id / sm_fs.tiles_x) * 16u + (((fb_sub >> 1u) << 2u) | ((fb_wq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)));\n";
        ss << "    bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "    bool m5_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "    uint m5_my_mat   = sm_fs.mat_filter_id & 0x7Fu;\n";
        ss << "    bool m5_vis_mode = (sm_fs.extra_cfg & 0x08000000u) != 0u;\n";
        ss << "    bool m5_ro_depth = m5_vis_mode && ((sm_fs.extra_cfg & 8388608u) != 0u);\n";
        ss << "    if (tid == 0u) {\n";
        ss << "        sm_m5_sl_idx = (_m5_raw_tid >> 22u) & 15u;\n";
        ss << "        sm_m5_sl_cnt = ((_m5_raw_tid >> 26u) & 15u) + 1u;\n";
        ss << "        SmFbU32RW _tc0 = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "        sm_q_ntri = min(_tc0.w[sm_tile_id], sm_fs.qv_vb0_stride);\n";
        ss << "        if (!m5_mat_filt && sm_m5_sl_cnt == 1u) {\n";
        ss << "            _tc0.w[sm_tile_id] = 0u;\n";
        ss << "            _tc0.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    barrier();\n";
        ss << "    if (sm_q_ntri == 0u) return;\n";
        ss << "    bool m5_direct_slice = (!m5_mat_filt) || (sm_q_ntri <= 4096u);\n";
        ss << "    if (m5_direct_slice) {\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            if (!m5_mat_filt) {\n";
        ss << "                sm_m5_lo = 0u; sm_m5_hi = sm_q_ntri;\n";
        ss << "            } else {\n";
        ss << "                SmFbU32RO _tb0 = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _bb0 = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                uint lo = 0u, hi = sm_q_ntri;\n";
        ss << "                while (lo < hi) {\n";
        ss << "                    uint mid = (lo + hi) >> 1u;\n";
        ss << "                    if ((_tb0.w[_bb0 + mid] >> 24u) < m5_my_mat) lo = mid + 1u;\n";
        ss << "                    else hi = mid;\n";
        ss << "                }\n";
        ss << "                uint slo = lo;\n";
        ss << "                hi = sm_q_ntri;\n";
        ss << "                while (lo < hi) {\n";
        ss << "                    uint mid = (lo + hi) >> 1u;\n";
        ss << "                    if ((_tb0.w[_bb0 + mid] >> 24u) <= m5_my_mat) lo = mid + 1u;\n";
        ss << "                    else hi = mid;\n";
        ss << "                }\n";
        ss << "                sm_m5_lo = slo; sm_m5_hi = lo;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        if (sm_m5_lo >= sm_m5_hi) return;\n";
        ss << "    }\n";
        ss << "    bool fb_gw = (((sm_fs.qv_vcount >> 4u) & 7u) == 4u || ((sm_fs.qv_vcount >> 4u) & 7u) == 6u);\n";
        ss << "    bool fb_tie_last = (((sm_fs.qv_vcount >> 4u) & 7u) == 3u || ((sm_fs.qv_vcount >> 4u) & 7u) == 6u);\n";
        ss << "    float fb_ref_d = in_bounds ? uintBitsToFloat(sm_depth_px[p.y * sm_fs.width + p.x]) : (fb_gw ? 1.0 : 0.0);\n";
        ss << "    bool fb_px_en = in_bounds && (((sm_fs.qv_vcount & 262144u) == 0u) || (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y));\n";
        ss << "    float fb_best_d = fb_ref_d;\n";
        ss << "    bool fb_d_hit = false;\n";
        ss << "    uint64_t fb_best_vis = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "    float _m5_qr = fb_px_en ? sm_quant_depth(fb_ref_d) : 0.0;\n";
        ss << "    float fb_w_zmin = subgroupMin(fb_px_en ? _m5_qr : 1e30);\n";
        ss << "    float fb_w_zmax = subgroupMax(fb_px_en ? _m5_qr : -1e30);\n";
        ss << "    if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "    barrier();\n";
        ss << "    if (tid == 0u) {\n";
        ss << "        float mn = 1e30, mx = -1e30;\n";
        ss << "        for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "        sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "    }\n";
        ss << "    barrier();\n";
        ss << "    if (sm_fb_tzmin > sm_fb_tzmax) return;\n";
        ss << "    uint m5_wstart = m5_direct_slice ? sm_m5_lo : (sm_m5_sl_idx * 256u);\n";
        ss << "    uint m5_wend   = m5_direct_slice ? sm_m5_hi : sm_q_ntri;\n";
        ss << "    uint m5_wstep  = m5_direct_slice ? max(sm_m5_hi - sm_m5_lo, 1u) : (sm_m5_sl_cnt * 256u);\n";
        ss << "    for (uint wbase = m5_wstart; wbase < m5_wend; wbase += m5_wstep) {\n";
        ss << "        if (wbase > m5_wstart) barrier();\n";
        ss << "        uint mcnt = m5_direct_slice ? (sm_m5_hi - wbase) : min(256u, sm_q_ntri - wbase);\n";
        ss << "        if (!m5_direct_slice) {\n";
        ss << "            if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "            barrier();\n";
        ss << "            if (tid < mcnt) {\n";
        ss << "                SmFbU32RO _tbf = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint raw = _tbf.w[sm_tile_id * sm_fs.qv_vb0_stride + wbase + tid];\n";
        ss << "                if ((raw >> 24u) == m5_my_mat) {\n";
        ss << "                    uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                    sm_m5_filt[dst] = raw & 0x00FFFFFFu;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            mcnt = sm_fb_wcnt;\n";
        ss << "            barrier();\n";
        ss << "            if (mcnt == 0u) continue;\n";
        ss << "        }\n";
        ss << "        uint m5_cstart = m5_direct_slice ? (sm_m5_sl_idx << 6u) : 0u;\n";
        ss << "        uint m5_cstep  = m5_direct_slice ? (sm_m5_sl_cnt << 6u) : 64u;\n";
        ss << "        uint m5_nchunks = (mcnt > m5_cstart) ? (((mcnt - 1u - m5_cstart) / m5_cstep) + 1u) : 0u;\n";
        ss << "        for (uint _m5_ci = 0u; _m5_ci < m5_nchunks; ++_m5_ci) {\n";
        ss << "            uint cbase = m5_ro_depth ? (m5_cstart + (m5_nchunks - 1u - _m5_ci) * m5_cstep) : (m5_cstart + _m5_ci * m5_cstep);\n";
        ss << "            bool m5_tightened = !m5_ro_depth && ((wbase > m5_wstart) || (_m5_ci > 0u));\n";
        ss << "            if (m5_tightened) {\n";
        ss << "                if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "                barrier();\n";
        ss << "                if (tid == 0u) {\n";
        ss << "                    float mn = 1e30, mx = -1e30;\n";
        ss << "                    for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                    sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            else if (_m5_ci > 0u) { barrier(); }\n";
        ss << "            uint fb_cnt = min(64u, mcnt - cbase);\n";
        ss << "            if (tid < 16u) sm_fb_sub[tid >> 1u][tid & 1u] = 0u;\n";
        ss << "            barrier();\n";
        // Wave 3A/3C-2: Single-pass cooperative SmTriSetup load (BDA + tile Hi-Z localized to load block!)
        ss << "            if (tid < fb_cnt) {\n";
        ss << "                SmFbU32RO _tbl = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _btid = m5_direct_slice ? (_tbl.w[sm_tile_id * sm_fs.qv_vb0_stride + wbase + cbase + tid] & 0x00FFFFFFu) : sm_m5_filt[cbase + tid];\n";
        ss << "                SmTriSetup bt = sm_tris[_btid];\n";
        ss << "                bool bok = true;\n";
        ss << "                float tmn = sm_quant_depth(clamp(min(bt.v0.z, min(bt.v1.z, bt.v2.z)), 0.0, 1.0));\n";
        ss << "                float tmx = sm_quant_depth(clamp(max(bt.v0.z, max(bt.v1.z, bt.v2.z)), 0.0, 1.0));\n";
        ss << "                uint _dop0 = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "                float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
        ss << "                if (m5_vis_mode && m5_tightened) {\n";
        ss << "                    if (fb_gw) { if (tmx < _tz0) bok = false; }\n";
        ss << "                    else       { if (tmn > _tz1) bok = false; }\n";
        ss << "                } else {\n";
        ss << "                    if (_dop0 == 1u)      { if (tmn >= _tz1) bok = false; }\n";
        ss << "                    else if (_dop0 == 2u) { if (tmx < _tz0 || tmn > _tz1) bok = false; }\n";
        ss << "                    else if (_dop0 == 3u) { if (tmn >  _tz1) bok = false; }\n";
        ss << "                    else if (_dop0 == 4u) { if (tmx <= _tz0) bok = false; }\n";
        ss << "                    else if (_dop0 == 6u) { if (tmx <  _tz0) bok = false; }\n";
        ss << "                }\n";
        ss << "                int fb_tile_x0 = int((sm_tile_id % sm_fs.tiles_x) * 16u);\n";
        ss << "                int fb_tile_y0 = int((sm_tile_id / sm_fs.tiles_x) * 16u);\n";
        ss << "                float b_x0 = bt.area.y, b_y0 = bt.area.z, b_x1 = bt.area.w + 1.0, b_y1 = float(bt.idx.w & 0xFFFFu) + 1.0;\n";
        ss << "                if (bok && !(b_x1 + 1.5 < float(fb_tile_x0) || b_x0 - 1.5 > float(fb_tile_x0 + 16) || b_y1 + 1.5 < float(fb_tile_y0) || b_y0 - 1.5 > float(fb_tile_y0 + 16))) {\n";
        ss << "                    sm_fb_chunk_tids[tid] = _btid;\n";
        ss << "                    sm_fb_idx[tid]  = bt.idx;\n";
        ss << "                    sm_fb_invw[tid] = vec4(bt.v0.w, bt.v1.w, bt.v2.w, 0.0);\n";
        ss << "                    vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
        ss << "                    sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
        ss << "                    sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
        ss << "                    sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
        ss << "                    sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z, bt.v2.z, bt.area.x);\n";
        ss << "                    sm_fb_bb[tid]   = vec4(b_x0, b_y0, b_x1, b_y1);\n";
        ss << "                    sm_fb_zmm[tid]  = vec2(tmn, tmx);\n";
        ss << "                    sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
        ss << "                    int rx0 = clamp(int(floor(b_x0 - 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
        ss << "                    int rx1 = clamp(int(ceil(b_x1 + 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
        ss << "                    int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
        ss << "                    int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
        ss << "                    uint widx = tid >> 5u;\n";
        ss << "                    uint wbit = 1u << (tid & 31u);\n";
        ss << "                    for (int ry = ry0; ry <= ry1; ++ry)\n";
        ss << "                        for (int rx = rx0; rx <= rx1; ++rx)\n";
        ss << "                            atomicOr(sm_fb_sub[(ry << 1) | rx][widx], wbit);\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            if ((sm_fb_sub[fb_sub][0] | sm_fb_sub[fb_sub][1]) != 0u) {\n";
        ss << "                uvec2 m5_hmask = uvec2(0u);\n";
        ss << "                {\n";
        ss << "                float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
        ss << "                uint _dop1 = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
        ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "                for (uint fb_ph = 0u; fb_ph < 2u; ++fb_ph) {\n";
        ss << "                    uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
        ss << "                    uint fb_kb = fb_ph << 5u;\n";
        ss << "                    while (fb_msk != 0u) {\n";
        ss << "                        uint bk = fb_kb + uint(findLSB(fb_msk));\n";
        ss << "                        fb_msk &= (fb_msk - 1u);\n";
        ss << "                        vec2 zmm = sm_fb_zmm[bk];\n";
        ss << "                        if (m5_vis_mode && m5_tightened) {\n";
        ss << "                            if (fb_gw) { if (zmm.y < fb_w_zmin) continue; }\n";
        ss << "                            else       { if (zmm.x > fb_w_zmax) continue; }\n";
        ss << "                        } else {\n";
        ss << "                            if (_dop1 == 1u)      { if (zmm.x >= fb_w_zmax) continue; }\n";
        ss << "                            else if (_dop1 == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
        ss << "                            else if (_dop1 == 3u) { if (zmm.x >  fb_w_zmax) continue; }\n";
        ss << "                            else if (_dop1 == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
        ss << "                            else if (_dop1 == 6u) { if (zmm.y <  fb_w_zmin) continue; }\n";
        ss << "                        }\n";
        ss << "                        vec4 bb = sm_fb_bb[bk];\n";
        ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        ss << "                        if (fb_px_en && (!m5_ro_depth || uint64_t(~sm_fb_chunk_tids[bk]) < fb_best_vis) && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                        float m5_fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
        ss << "                                        bool m5_ok = false;\n";
        ss << "                                        if (m5_vis_mode) {\n";
        ss << "                                            if (sm_depth_cmp(m5_fd, fb_ref_d, _dop1)) {\n";
        ss << "                                                uint m5_cur_tid = sm_fb_chunk_tids[bk];\n";
        ss << "                                                uint64_t m5_ckey = m5_ro_depth ? uint64_t(~m5_cur_tid) : ((uint64_t(sm_depth_key(m5_fd, fb_gw)) << 32) | uint64_t(fb_tie_last ? (~m5_cur_tid) : m5_cur_tid));\n";
        ss << "                                                m5_ok = (m5_ckey < fb_best_vis);\n";
        ss << "                                            }\n";
        ss << "                                        } else {\n";
        ss << "                                            m5_ok = fb_gw ? (sm_quant_depth(m5_fd) > sm_quant_depth(fb_best_d)) : (sm_quant_depth(m5_fd) < sm_quant_depth(fb_best_d));\n";
        ss << "                                        }\n";
        ss << "                                        if (m5_ok) {\n";
        ss << "                                            if (bk < 32u) m5_hmask.x |= (1u << bk);\n";
        ss << "                                            else          m5_hmask.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                }\n";
            if (fs_needs_quad_helpers) {
                ss << "                bool m5_best_changed = false;\n";
                ss << "                uvec2 m5_qmask = m5_hmask;\n";
                ss << "                m5_qmask.x |= subgroupQuadSwapHorizontal(m5_qmask.x);\n";
                ss << "                m5_qmask.x |= subgroupQuadSwapVertical(m5_qmask.x);\n";
                ss << "                m5_qmask.y |= subgroupQuadSwapHorizontal(m5_qmask.y);\n";
                ss << "                m5_qmask.y |= subgroupQuadSwapVertical(m5_qmask.y);\n";
                ss << "                while (subgroupAny((m5_qmask.x | m5_qmask.y) != 0u)) {\n";
                ss << "                    bool quad_has = ((m5_qmask.x | m5_qmask.y) != 0u);\n";
                ss << "                    uint eff_tri = 0u;\n";
                ss << "                    bool lane_active = false;\n";
                ss << "                    if (quad_has) {\n";
                ss << "                        eff_tri = m5_ro_depth ? ((m5_qmask.y != 0u) ? (32u + uint(findMSB(m5_qmask.y))) : uint(findMSB(m5_qmask.x))) : ((m5_qmask.x != 0u) ? uint(findLSB(m5_qmask.x)) : (32u + uint(findLSB(m5_qmask.y))));\n";
                ss << "                        if (eff_tri < 32u) {\n";
                ss << "                            uint _mb = 1u << eff_tri;\n";
                ss << "                            m5_qmask.x &= ~_mb;\n";
                ss << "                            lane_active = ((m5_hmask.x & _mb) != 0u);\n";
                ss << "                        } else {\n";
                ss << "                            uint _mb = 1u << (eff_tri - 32u);\n";
                ss << "                            m5_qmask.y &= ~_mb;\n";
                ss << "                            lane_active = ((m5_hmask.y & _mb) != 0u);\n";
                ss << "                        }\n";
                ss << "                        if (lane_active && m5_best_changed) {\n";
                ss << "                            if (m5_ro_depth) {\n";
                ss << "                                lane_active = (uint64_t(~sm_fb_chunk_tids[eff_tri]) < fb_best_vis);\n";
                ss << "                            } else {\n";
                ss << "                                vec4 zi = sm_fb_zinv[eff_tri];\n";
                ss << "                                float _qfx = float(p.x) + 0.5, _qfy = float(p.y) + 0.5;\n";
                ss << "                                precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], _qfx, _qfy);\n";
                ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], _qfx, _qfy);\n";
                ss << "                                precise float e2 = sm_kahan_edge(sm_fb_e2[eff_tri], _qfx, _qfy);\n";
                ss << "                                float m5_fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
                ss << "                                if (m5_vis_mode) {\n";
                ss << "                                    uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                    uint d_u32 = sm_depth_key(m5_fd, fb_gw);\n";
                ss << "                                    uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                                    lane_active = (ckey < fb_best_vis);\n";
                ss << "                                } else {\n";
                ss << "                                    lane_active = fb_gw ? (sm_quant_depth(m5_fd) > sm_quant_depth(fb_best_d)) : (sm_quant_depth(m5_fd) < sm_quant_depth(fb_best_d));\n";
                ss << "                                }\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                        uint _ql4 = lane_active ? 1u : 0u;\n";
                ss << "                        _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
                ss << "                        _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
                ss << "                        quad_has = (_ql4 != 0u);\n";
                ss << "                    }\n";
                ss << "                    if (quad_has) {\n";
                ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
                ss << "                        sm_gl_SampleMask[0] = 1;\n";
                emit_shade_body("eff_tri", false, false, false, false, false, true);
                ss << "                        if (lane_active && !sm_discarded) {\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint64_t ckey = m5_ro_depth ? uint64_t(~ctid) : ((uint64_t(sm_depth_key(pz, fb_gw)) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid));\n";
                ss << "                                if (ckey < fb_best_vis) { fb_best_vis = ckey; if (!m5_ro_depth) fb_best_d = pz; m5_best_changed = true; }\n";
                ss << "                            } else if (fb_gw ? (sm_quant_depth(pz) > sm_quant_depth(fb_best_d)) : (sm_quant_depth(pz) < sm_quant_depth(fb_best_d))) {\n";
                ss << "                                fb_best_d = pz; fb_d_hit = true; m5_best_changed = true;\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
                ss << "                }\n";
            } else {
                ss << "                bool m5_best_changed = false;\n";
                ss << "                while (subgroupAny((m5_hmask.x | m5_hmask.y) != 0u)) {\n";
                ss << "                    uint my_bk = 0xFFFFFFFFu;\n";
                ss << "                    float _qfx = float(p.x) + 0.5, _qfy = float(p.y) + 0.5;\n";
                ss << "                    while ((m5_hmask.x | m5_hmask.y) != 0u) {\n";
                ss << "                        uint cand = m5_ro_depth ? ((m5_hmask.y != 0u) ? (32u + uint(findMSB(m5_hmask.y))) : uint(findMSB(m5_hmask.x))) : ((m5_hmask.x != 0u) ? uint(findLSB(m5_hmask.x)) : (32u + uint(findLSB(m5_hmask.y))));\n";
                ss << "                        if (cand < 32u) m5_hmask.x &= ~(1u << cand);\n";
                ss << "                        else            m5_hmask.y &= ~(1u << (cand - 32u));\n";
                ss << "                        if (!m5_best_changed) { my_bk = cand; break; }\n";
                ss << "                        if (m5_ro_depth) {\n";
                ss << "                            if (uint64_t(~sm_fb_chunk_tids[cand]) < fb_best_vis) { my_bk = cand; break; }\n";
                ss << "                            continue;\n";
                ss << "                        }\n";
                ss << "                        vec4 zi = sm_fb_zinv[cand];\n";
                ss << "                        precise float e0 = sm_kahan_edge(sm_fb_e0[cand], _qfx, _qfy);\n";
                ss << "                        precise float e1 = sm_kahan_edge(sm_fb_e1[cand], _qfx, _qfy);\n";
                ss << "                        precise float e2 = sm_kahan_edge(sm_fb_e2[cand], _qfx, _qfy);\n";
                ss << "                        float m5_fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
                ss << "                        bool ok = false;\n";
                ss << "                        if (m5_vis_mode) {\n";
                ss << "                            uint ctid = sm_fb_chunk_tids[cand];\n";
                ss << "                            uint d_u32 = sm_depth_key(m5_fd, fb_gw);\n";
                ss << "                            uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                            ok = (ckey < fb_best_vis);\n";
                ss << "                        } else {\n";
                ss << "                            ok = fb_gw ? (sm_quant_depth(m5_fd) > sm_quant_depth(fb_best_d)) : (sm_quant_depth(m5_fd) < sm_quant_depth(fb_best_d));\n";
                ss << "                        }\n";
                ss << "                        if (ok) { my_bk = cand; break; }\n";
                ss << "                    }\n";
                ss << "                    if (!subgroupAny(my_bk != 0xFFFFFFFFu)) break;\n";
                ss << "                    bool lane_active = (my_bk != 0xFFFFFFFFu);\n";
                ss << "                    if (lane_active) {\n";
                ss << "                        uint eff_tri = my_bk;\n";
                ss << "                        sm_gl_HelperInvocation = false;\n";
                ss << "                        sm_gl_SampleMask[0] = 1;\n";
                emit_shade_body("eff_tri", false, false, false, false, false, true);
                ss << "                        if (!sm_discarded) {\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint64_t ckey = m5_ro_depth ? uint64_t(~ctid) : ((uint64_t(sm_depth_key(pz, fb_gw)) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid));\n";
                ss << "                                if (ckey < fb_best_vis) { fb_best_vis = ckey; if (!m5_ro_depth) fb_best_d = pz; m5_best_changed = true; }\n";
                ss << "                            } else if (fb_gw ? (sm_quant_depth(pz) > sm_quant_depth(fb_best_d)) : (sm_quant_depth(pz) < sm_quant_depth(fb_best_d))) {\n";
                ss << "                                fb_best_d = pz; fb_d_hit = true; m5_best_changed = true;\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
                ss << "                }\n";
            }
            ss << "                if (!m5_ro_depth) {\n";
            ss << "                    if (fb_gw) fb_w_zmin = subgroupMin(fb_px_en ? sm_quant_depth(fb_best_d) : 1e30);\n";
            ss << "                    else       fb_w_zmax = subgroupMax(fb_px_en ? sm_quant_depth(fb_best_d) : -1e30);\n";
            ss << "                }\n";
            ss << "            }\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    if (m5_vis_mode) {\n";
        ss << "        if (fb_best_vis != 0xFFFFFFFFFFFFFFFFul) {\n";
        ss << "            uint _opidx = p.y * sm_fs.width + p.x;\n";
        ss << "            if (m5_mat_filt || sm_m5_sl_cnt > 1u) atomicMin(sm_vis_px[_opidx], fb_best_vis);\n";
        ss << "            else                                  sm_vis_px[_opidx] = fb_best_vis;\n";
        ss << "        }\n";
        ss << "    } else {\n";
        ss << "        if (fb_d_hit) {\n";
        ss << "            uint _opidx = p.y * sm_fs.width + p.x;\n";
        ss << "            uint sm_zu = floatBitsToUint(fb_best_d) & 0x7FFFFFFFu;\n";
        ss << "            if (fb_gw) atomicMax(sm_depth_px[_opidx], sm_zu);\n";
        ss << "            else       atomicMin(sm_depth_px[_opidx], sm_zu);\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "fs_m5", out_comp_spv, err);
}

bool FragLowerCtx::emit_quads(bool& out_done) {
    ss << "    uint quad_id = tid >> 2u;\n";
    ss << "    uint lx = ((quad_id & 7u) << 1u) | (sm_quad_lane & 1u);\n";
    ss << "    uint ly = ((quad_id >> 3u) << 1u) | ((sm_quad_lane >> 1u) & 1u);\n";

    // =========================================================================
    // SM_FS_MODE == 2u: Dedicated Ultra-Lean Fused-Quad FS (0 shared mem, 0 barriers,
    //                   0 VisBuf/WorkStealing/Peel/OccQuery/DepthWrite register bloat!)
    // =========================================================================
    if (is_mode2_only) {
    ss << "    if (SM_FS_MODE == 2u) {\n";
    ss << "        uvec2 p = gl_WorkGroupID.xy * 16u + uvec2(lx, ly);\n";
    ss << "        uvec2 qhdr = sm_tris[16u].idx.xy;\n";
    ss << "        uint ntri = qhdr.x;\n";
    ss << "        if (ntri == 0u) return;\n";
    ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
    ss << "        if (qhdr.y == 1u) {\n";
    ss << "            bool lane_active = (p.x < sm_fs.width && p.y < sm_fs.height) && !sm_m2_odd;\n";
    ss << "            uint pidx = (p.x < sm_fs.width && p.y < sm_fs.height) ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "            bool sm_passed_occ = false;\n";
    ss << "            sm_gl_HelperInvocation = !lane_active;\n";
    ss << "            sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("0u", true, true, false, false, true);
    ss << "            if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
    ss << "                uint occ_c = subgroupBallotBitCount(subgroupBallot(sm_passed_occ));\n";
    ss << "                if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
    ss << "            }\n";
    ss << "            return;\n";
    ss << "        }\n";
    ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height) && !sm_m2_odd;\n";
    ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "        uint my_tri = 0xFFFFFFFFu;\n";
    ss << "        if (in_bounds) {\n";
    ss << "            float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
    ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
    ss << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
    ss << "                    qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
    ss << "                } else {\n";
    ss << "                    qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            uint best_ord = 0u;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "            bool multi_dt = ((sm_fs.extra_cfg & 32u) != 0u) && (ntri > 1u);\n";
        ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
        ss << "            float fq_rz = multi_dt ? uintBitsToFloat(sm_depth_px[pidx]) : 0.0;\n";
    }
    ss << "            for (uint k = 0u; k < ntri; ++k) {\n";
    ss << "                SmTriSetup pe = sm_tris[17u + k];\n";
    ss << "                if (qfx < pe.area.y || qfx > pe.area.w + 1.0 || qfy < pe.area.z || qfy > float(pe.idx.y) + 1.0) continue;\n";
    ss << "                uint tlm = pe.idx.x;\n";
    ss << "                precise float e0 = sm_kahan_edge(pe.v0, qfx, qfy);\n";
    ss << "                if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                precise float e1 = sm_kahan_edge(pe.v1, qfx, qfy);\n";
    ss << "                if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                precise float e2 = sm_kahan_edge(pe.v2, qfx, qfy);\n";
    ss << "                if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                if (multi_dt) {\n";
        ss << "                    SmTriSetup qt = sm_tris[k];\n";
        ss << "                    precise float ql0 = e0 * pe.area.x, ql1 = e1 * pe.area.x, ql2 = (1.0 - ql0) - ql1;\n";
        ss << "                    precise float qdz1 = qt.v1.z - qt.v0.z, qdz2 = qt.v2.z - qt.v0.z;\n";
        ss << "                    precise float qz = clamp(fma(ql2, qdz2, fma(ql1, qdz1, qt.v0.z)), 0.0, 1.0);\n";
        ss << "                    if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                }\n";
    }
    ss << "                uint ord = ((pe.idx.z >> 24u) & 0x7Fu) + 1u;\n";
    ss << "                if (ord >= best_ord) { best_ord = ord; my_tri = k; }\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        bool active_px = (my_tri != 0xFFFFFFFFu);\n";
    ss << "        uint sm_qt0 = subgroupQuadBroadcast(my_tri, 0u);\n";
    ss << "        uint sm_qt1 = subgroupQuadBroadcast(my_tri, 1u);\n";
    ss << "        uint sm_qt2 = subgroupQuadBroadcast(my_tri, 2u);\n";
    ss << "        uint sm_qt3 = subgroupQuadBroadcast(my_tri, 3u);\n";
    ss << "        uint sm_sq0 = 0xFFFFFFFFu, sm_sq1 = 0xFFFFFFFFu, sm_sq2 = 0xFFFFFFFFu, sm_sq3 = 0xFFFFFFFFu;\n";
    ss << "        uint sm_qn = 0u;\n";
    ss << "        if (sm_qt0 != 0xFFFFFFFFu) { sm_sq0 = sm_qt0; sm_qn = 1u; }\n";
    ss << "        if (sm_qt1 != 0xFFFFFFFFu && sm_qt1 != sm_qt0) { if (sm_qn == 0u) sm_sq0 = sm_qt1; else sm_sq1 = sm_qt1; sm_qn++; }\n";
    ss << "        if (sm_qt2 != 0xFFFFFFFFu && sm_qt2 != sm_qt0 && sm_qt2 != sm_qt1) { if (sm_qn == 0u) sm_sq0 = sm_qt2; else if (sm_qn == 1u) sm_sq1 = sm_qt2; else sm_sq2 = sm_qt2; sm_qn++; }\n";
    ss << "        if (sm_qt3 != 0xFFFFFFFFu && sm_qt3 != sm_qt0 && sm_qt3 != sm_qt1 && sm_qt3 != sm_qt2) { if (sm_qn == 0u) sm_sq0 = sm_qt3; else if (sm_qn == 1u) sm_sq1 = sm_qt3; else if (sm_qn == 2u) sm_sq2 = sm_qt3; else sm_sq3 = sm_qt3; sm_qn++; }\n";
        ss << "        bool sm_passed_occ = false;\n";
        ss << "        for (uint sm_qi = 0u; sm_qi < sm_qn; ++sm_qi) {\n";
        ss << "            uint eff_tri = (sm_qi == 0u) ? sm_sq0 : ((sm_qi == 1u) ? sm_sq1 : ((sm_qi == 2u) ? sm_sq2 : sm_sq3));\n";
        ss << "            bool lane_active = active_px && (my_tri == eff_tri);\n";
        ss << "            sm_gl_HelperInvocation = !lane_active;\n";
        ss << "            sm_gl_SampleMask[0] = 1;\n";
        emit_shade_body("eff_tri", true, false, false, false, true);
        ss << "        }\n";
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupBallotBitCount(subgroupBallot(sm_passed_occ));\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
    ss << "    }\n";
    ss << "}\n";
    out_done = true;
    return compile_glsl_to_spv(ss.str(), "fs_m2", out_comp_spv, err);
    } // is_mode2_only

    // =========================================================================
    // v1.8 1-Dispatch Fused VS+FS Quad (`is_fused_vsfs`):
    //   Zero VS dispatch, Zero VS->FS barrier, Zero HBM3 sm_clip_verts/sm_tris traffic!
    // =========================================================================
    if (is_fused_vsfs) {
        ss << "    {\n";
        ss << "        uint q_vc = min(sm_fs.qv_vcount & 0xFFu, 6u);\n";
        ss << "        if (tid < q_vc) { sm_run_fused_quad_vert(tid); }\n";
        ss << "        if (gl_SubgroupSize >= 6u) { subgroupMemoryBarrierShared(); subgroupBarrier(); } else { barrier(); }\n";
    ss << "        uint q_tx = gl_WorkGroupID.x + (sm_fs.peel_in_base & 0xFFFFu);\n";
    ss << "        uint q_ty = gl_WorkGroupID.y + (sm_fs.peel_in_base >> 16u);\n";
    ss << "        uvec2 p = uvec2(q_tx, q_ty) * 16u + uvec2(lx, ly);\n";
    ss << "        if (tid == 0u) {\n";
    ss << "            uint qm = sm_fs.quad_meta;\n";
    ss << "            uint ntri_in = min(qm & 15u, 2u);\n";
    ss << "            uint qtopo = (qm >> 4u) & 7u;\n";
    ss << "            bool q_cull_b = (qm & 256u) != 0u;\n";
    ss << "            bool q_cull_f = (qm & 512u) != 0u;\n";
    ss << "            bool q_fcw    = (qm & 1024u) != 0u;\n";
    ss << "            bool q_dclamp = (qm & 2048u) != 0u;\n";
    ss << "            bool q_lpv    = (qm & 4096u) != 0u;\n";
    ss << "            bool q_pre    = (qm & 8192u) != 0u;\n";
    const std::string q_vbuf = is_fused_vsfs ? "sm_qv_smem" : "sm_clip_verts";
    ss << "            uint st = " << (is_fused_vsfs ? (std::to_string(fused_stride) + "u") : "sm_fs.vert_stride_vec4") << ";\n";
    ss << "            uint tx0 = q_tx * 16u, ty0 = q_ty * 16u;\n";
    ss << "            uint tx1 = min(tx0 + 15u, max(sm_fs.width, 1u) - 1u);\n";
    ss << "            uint ty1 = min(ty0 + 15u, max(sm_fs.height, 1u) - 1u);\n";
    ss << "            int scx0 = max(sm_fs.quad_sc.x, 0), scy0 = max(sm_fs.quad_sc.y, 0);\n";
    ss << "            int scx1 = min(sm_fs.quad_sc.z, int(sm_fs.width)), scy1 = min(sm_fs.quad_sc.w, int(sm_fs.height));\n";
    ss << "            uint out_n = 0u;\n";
    ss << "            if (int(tx0) < scx1 && int(tx1) >= scx0 && int(ty0) < scy1 && int(ty1) >= scy0) {\n";
    ss << "                for (uint tk = 0u; tk < ntri_in; ++tk) {\n";
    ss << "                    uint i0, i1, i2;\n";
    ss << "                    if (qtopo == 0u) {\n";
    ss << "                        if (!q_lpv) { i0 = tk * 3u;      i1 = tk * 3u + 1u; i2 = tk * 3u + 2u; }\n";
    ss << "                        else        { i0 = tk * 3u + 2u; i1 = tk * 3u;      i2 = tk * 3u + 1u; }\n";
    ss << "                    } else if (qtopo == 1u) {\n";
    ss << "                        uint par = tk & 1u;\n";
    ss << "                        if (q_pre && tk == 1u && floatBitsToUint(" << q_vbuf << "[0u].w) == 0x7FC0DEADu) par = 0u;\n";
    ss << "                        if (par == 0u) {\n";
    ss << "                            if (!q_lpv) { i0 = tk;      i1 = tk + 1u; i2 = tk + 2u; }\n";
    ss << "                            else        { i0 = tk + 2u; i1 = tk;      i2 = tk + 1u; }\n";
    ss << "                        } else {\n";
    ss << "                            if (!q_lpv) { i0 = tk;      i1 = tk + 2u; i2 = tk + 1u; }\n";
    ss << "                            else        { i0 = tk + 2u; i1 = tk + 1u; i2 = tk;      }\n";
    ss << "                        }\n";
    ss << "                    } else {\n";
    ss << "                        if (!q_lpv) { i0 = tk + 1u; i1 = tk + 2u; i2 = 0u; }\n";
    ss << "                        else        { i0 = tk + 2u; i1 = 0u;      i2 = tk + 1u; }\n";
    ss << "                    }\n";
    ss << "                    vec4 c0 = " << q_vbuf << "[i0 * st];\n";
    ss << "                    vec4 c1 = " << q_vbuf << "[i1 * st];\n";
    ss << "                    vec4 c2 = " << q_vbuf << "[i2 * st];\n";
    ss << "                    if (q_pre && (floatBitsToUint(c0.w) == 0x7FC0DEADu || floatBitsToUint(c1.w) == 0x7FC0DEADu || floatBitsToUint(c2.w) == 0x7FC0DEADu)) continue;\n";
    ss << "                    if (any(isnan(c0)) || any(isnan(c1)) || any(isnan(c2)) || any(isinf(c0)) || any(isinf(c1)) || any(isinf(c2))) continue;\n";
    ss << "                    if (c0.w <= 1e-6 && c1.w <= 1e-6 && c2.w <= 1e-6) continue;\n";
    if (is_fused_vsfs && fused_vs_clip_cnt > 0u) {
        ss << "                    bool q_cd_cull = false, q_need_cd = false;\n";
        for (uint32_t c = 0u; c < fused_vs_clip_cnt; ++c) {
            ss << "                    { float _cd0 = sm_qv_clip[i0][" << c << "u], _cd1 = sm_qv_clip[i1][" << c << "u], _cd2 = sm_qv_clip[i2][" << c << "u];\n"
               << "                      if (_cd0 < 0.0 && _cd1 < 0.0 && _cd2 < 0.0) q_cd_cull = true;\n"
               << "                      else if (_cd0 < 0.0 || _cd1 < 0.0 || _cd2 < 0.0 || isnan(_cd0) || isnan(_cd1) || isnan(_cd2)) q_need_cd = true; }\n";
        }
        ss << "                    if (q_cd_cull) continue;\n";
    }
    ss << "                    if (c0.w > 1e-6 && c1.w > 1e-6 && c2.w > 1e-6) {\n";
    ss << "                        if ((c0.x < -c0.w && c1.x < -c1.w && c2.x < -c2.w) || (c0.x > c0.w && c1.x > c1.w && c2.x > c2.w) ||\n";
    ss << "                            (c0.y < -c0.w && c1.y < -c1.w && c2.y < -c2.w) || (c0.y > c0.w && c1.y > c1.w && c2.y > c2.w) ||\n";
    ss << "                            (!q_dclamp && ((c0.z < 0.0 && c1.z < 0.0 && c2.z < 0.0) || (c0.z > c0.w && c1.z > c1.w && c2.z > c2.w)))) continue;\n";
    ss << "                        precise float iw0 = sm_rcp_rn(c0.w), iw1 = sm_rcp_rn(c1.w), iw2 = sm_rcp_rn(c2.w);\n";
    ss << "                        float q_snap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 128.0 : 256.0;\n";
    ss << "                        float q_isnap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 0.0078125 : 0.00390625;\n";
    ss << "                        precise vec2 s0 = roundEven(vec2(fma(fma(c0.x * iw0, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c0.y * iw0, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise vec2 s1 = roundEven(vec2(fma(fma(c1.x * iw1, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c1.y * iw1, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise vec2 s2 = roundEven(vec2(fma(fma(c2.x * iw2, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c2.y * iw2, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise float _adx1 = s1.x - s0.x, _ady2 = s2.y - s0.y, _ady1 = s1.y - s0.y, _adx2 = s2.x - s0.x;\n";
    ss << "                        precise float _acd = _ady1 * _adx2;\n";
    ss << "                        precise float area = fma(_adx1, _ady2, -_acd) + fma(-_ady1, _adx2, _acd);\n";
    ss << "                        if (!(abs(area) >= 1e-6)) continue;\n";
    ss << "                        bool is_f = q_fcw ? (area > 0.0) : (area < 0.0);\n";
    ss << "                        if ((q_cull_b && !is_f) || (q_cull_f && is_f)) continue;\n";
    ss << "                        precise float nz0 = c0.z * iw0, nz1 = c1.z * iw1, nz2 = c2.z * iw2;\n";
    ss << "                        if (area < 0.0) {\n";
    ss << "                            vec2 ts_p = s1; s1 = s2; s2 = ts_p;\n";
    ss << "                            float tnz = nz1; nz1 = nz2; nz2 = tnz;\n";
    ss << "                            float tiw = iw1; iw1 = iw2; iw2 = tiw;\n";
    ss << "                            uint tii = i1; i1 = i2; i2 = tii;\n";
    ss << "                            area = -area;\n";
    ss << "                        }\n";
    ss << "                        int mnx = max(scx0, int(floor(clamp(min(s0.x, min(s1.x, s2.x)), -1e6, 1e6))));\n";
    ss << "                        int mny = max(scy0, int(floor(clamp(min(s0.y, min(s1.y, s2.y)), -1e6, 1e6))));\n";
    ss << "                        int mxx = min(scx1 - 1, int(ceil(clamp(max(s0.x, max(s1.x, s2.x)), -1e6, 1e6))));\n";
    ss << "                        int mxy = min(scy1 - 1, int(ceil(clamp(max(s0.y, max(s1.y, s2.y)), -1e6, 1e6))));\n";
    ss << "                        if (mnx > mxx || mny > mxy || int(tx1) < mnx || int(tx0) > mxx || int(ty1) < mny || int(ty0) > mxy) continue;\n";
    ss << "                        precise float q_zs = sm_fs.quad_z.y - sm_fs.quad_z.x;\n";
    ss << "                        precise float z0 = fma(nz0, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float z1 = fma(nz1, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float z2 = fma(nz2, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float inv_a = sm_rcp_rn(area);\n";
    ss << "                        vec4 e0 = sm_make_edge(s1, s2), e1 = sm_make_edge(s2, s0), e2 = sm_make_edge(s0, s1);\n";
    ss << "                        uint tlm = (sm_is_top_left(s2 - s1) ? 1u : 0u) | (sm_is_top_left(s0 - s2) ? 2u : 0u) | (sm_is_top_left(s1 - s0) ? 4u : 0u);\n";
    ss << "                        bool need_zc = !q_dclamp && (min(nz0, min(nz1, nz2)) < 0.0 || max(nz0, max(nz1, nz2)) > 1.0);\n";
    ss << "                        sm_qt[out_n].v0 = vec4(s0, z0, iw0); sm_qt[out_n].v1 = vec4(s1, z1, iw1); sm_qt[out_n].v2 = vec4(s2, z2, iw2);\n";
    ss << "                        sm_qt[out_n].area = vec4(inv_a, float(mnx), float(mny), float(mxx));\n";
    ss << "                        sm_qt[out_n].idx = uvec4((i0 & 0x7FFFFFu) | ((tk & 0x1FFu) << 23u), i1 & 0x7FFFFFu, i2 & 0x7FFFFFu, (uint(mxy) & 0xFFFFu) | ((tk & 0x7Fu) << 24u) | (is_f ? 0x80000000u : 0u));\n";
    ss << "                        sm_qe[out_n].v0 = e0; sm_qe[out_n].v1 = e1; sm_qe[out_n].v2 = e2;\n";
    ss << "                        sm_qe[out_n].area = vec4(inv_a, float(mnx), float(mny), float(mxx));\n";
    ss << "                        sm_qe[out_n].idx = uvec4(tlm, uint(mxy), tk + 1u, (need_zc ? 2u : 0u)"
       << ((is_fused_vsfs && fused_vs_clip_cnt > 0u) ? " | (q_need_cd ? 4u : 0u)" : "") << ");\n";
    ss << "                        if (need_zc) sm_qhom_c0[out_n] = vec4(nz0, nz1, nz2, 0.0);\n";
    ss << "                        out_n++;\n";
    ss << "                    } else {\n";
    ss << "                        // Exact Olano-Greer homogeneous 3x3 adjoint rasterization when any vertex has w <= 1e-6!\n";
    ss << "                        float hcx = sm_fs.quad_vp.x + 0.5 * sm_fs.quad_vp.z, hrx = 0.5 * sm_fs.quad_vp.z;\n";
    ss << "                        float hcy = sm_fs.quad_vp.y + 0.5 * sm_fs.quad_vp.w, hry = 0.5 * sm_fs.quad_vp.w;\n";
    ss << "                        vec3 col0 = vec3(hcx * c0.w + hrx * c0.x, hcy * c0.w + hry * c0.y, c0.w);\n";
    ss << "                        vec3 col1 = vec3(hcx * c1.w + hrx * c1.x, hcy * c1.w + hry * c1.y, c1.w);\n";
    ss << "                        vec3 col2 = vec3(hcx * c2.w + hrx * c2.x, hcy * c2.w + hry * c2.y, c2.w);\n";
    ss << "                        float det = dot(cross(col1, col2), col0);\n";
    ss << "                        if (!(abs(det) >= 1e-9)) continue;\n";
    ss << "                        bool is_f = q_fcw ? (det > 0.0) : (det < 0.0);\n";
    ss << "                        if ((q_cull_b && !is_f) || (q_cull_f && is_f)) continue;\n";
    ss << "                        if (det < 0.0) {\n";
    ss << "                            vec3 tc = col1; col1 = col2; col2 = tc;\n";
    ss << "                            vec4 tv = c1; c1 = c2; c2 = tv;\n";
    ss << "                            uint tii = i1; i1 = i2; i2 = tii;\n";
    ss << "                        }\n";
    ss << "                        vec3 r0 = cross(col1, col2), r1 = cross(col2, col0), r2 = cross(col0, col1);\n";
    ss << "                        uint tlm = ((r0.x > 0.0 || (r0.x == 0.0 && r0.y > 0.0)) ? 1u : 0u) |\n";
    ss << "                                   ((r1.x > 0.0 || (r1.x == 0.0 && r1.y > 0.0)) ? 2u : 0u) |\n";
    ss << "                                   ((r2.x > 0.0 || (r2.x == 0.0 && r2.y > 0.0)) ? 4u : 0u);\n";
    ss << "                        sm_qt[out_n].v0 = vec4(0.0); sm_qt[out_n].v1 = vec4(0.0); sm_qt[out_n].v2 = vec4(0.0); sm_qt[out_n].area = vec4(0.0);\n";
    ss << "                        sm_qt[out_n].idx = uvec4((i0 & 0x7FFFFFu) | ((tk & 0x1FFu) << 23u), i1 & 0x7FFFFFu, i2 & 0x7FFFFFu, ((tk & 0x7Fu) << 24u) | (is_f ? 0x80000000u : 0u));\n";
    ss << "                        sm_qe[out_n].v0 = vec4(r0, 0.0); sm_qe[out_n].v1 = vec4(r1, 0.0); sm_qe[out_n].v2 = vec4(r2, 0.0);\n";
    ss << "                        sm_qe[out_n].area = vec4(0.0, float(scx0), float(scy0), float(scx1 - 1));\n";
    ss << "                        sm_qe[out_n].idx = uvec4(tlm, uint(scy1 - 1), tk + 1u, 1u | (q_dclamp ? 0u : 2u)"
       << ((is_fused_vsfs && fused_vs_clip_cnt > 0u) ? " | (q_need_cd ? 4u : 0u)" : "") << ");\n";
    ss << "                        sm_qhom_c0[out_n] = c0; sm_qhom_c1[out_n] = c1; sm_qhom_c2[out_n] = c2;\n";
    ss << "                        out_n++;\n";
    ss << "                    }\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            sm_q_ntri = out_n;\n";
    ss << "            uint qfull = 0u, qftri = 0u;\n";
    ss << "            bool tile_in_sc = (int(tx0) >= scx0 && int(ty0) >= scy0 && int(tx1) < scx1 && int(ty1) < scy1);\n";
    ss << "            if (out_n > 0u && tile_in_sc) {\n";
    ss << "                float fx0 = float(tx0) + 0.5, fx1 = float(tx1) + 0.5, fy0 = float(ty0) + 0.5, fy1 = float(ty1) + 0.5;\n";
    ss << "                bool cov[2] = bool[2](false, false);\n";
    ss << "                bool disj[2] = bool[2](false, false);\n";
    ss << "                for (uint k = 0u; k < out_n; ++k) {\n";
    ss << "                    if ((sm_qe[k].idx.w & 7u) != 0u) continue;\n";
    ss << "                    vec4 e0 = sm_qe[k].v0, e1 = sm_qe[k].v1, e2 = sm_qe[k].v2;\n";
    ss << "                    float mn0 = e0.z*((e0.z>0.0?fy0:fy1)-e0.y) - e0.w*((e0.w>0.0?fx1:fx0)-e0.x);\n";
    ss << "                    float mn1 = e1.z*((e1.z>0.0?fy0:fy1)-e1.y) - e1.w*((e1.w>0.0?fx1:fx0)-e1.x);\n";
    ss << "                    float mn2 = e2.z*((e2.z>0.0?fy0:fy1)-e2.y) - e2.w*((e2.w>0.0?fx1:fx0)-e2.x);\n";
    ss << "                    if (mn0 > 0.0 && mn1 > 0.0 && mn2 > 0.0) cov[k] = true;\n";
    ss << "                    float mx0 = e0.z*((e0.z>0.0?fy1:fy0)-e0.y) - e0.w*((e0.w<0.0?fx1:fx0)-e0.x);\n";
    ss << "                    float mx1 = e1.z*((e1.z>0.0?fy1:fy0)-e1.y) - e1.w*((e1.w<0.0?fx1:fx0)-e1.x);\n";
    ss << "                    float mx2 = e2.z*((e2.z>0.0?fy1:fy0)-e2.y) - e2.w*((e2.w<0.0?fx1:fx0)-e2.x);\n";
    ss << "                    if (mx0 < 0.0 || mx1 < 0.0 || mx2 < 0.0) disj[k] = true;\n";
    ss << "                }\n";
    ss << "                if (out_n == 1u) {\n";
    ss << "                    if (disj[0]) sm_q_ntri = 0u;\n";
    ss << "                    else if (cov[0]) { qfull = 1u; qftri = 0u; }\n";
    ss << "                } else {\n";
    ss << "                    bool mdt = ((sm_fs.extra_cfg & 32u) != 0u) || (sm_fs.depth_write != 0u);\n";
    ss << "                    if (disj[0] && disj[1]) sm_q_ntri = 0u;\n";
    ss << "                    else if (cov[1] && (!mdt || disj[0])) { qfull = 1u; qftri = 1u; }\n";
    ss << "                    else if (cov[0] && disj[1]) { qfull = 1u; qftri = 0u; }\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            sm_q_full = qfull; sm_q_ftri = qftri;\n";
    ss << "        }\n";
    ss << "        barrier();\n";
    if (vsfs_can_dclr) {
        ss << "        bool sm_dclr = (sm_fs.extra_cfg2 & 0x00020000u) != 0u;\n";
        ss << "        bool sm_wrote_rt0 = false;\n";
    }
    ss << "        uint ntri = sm_q_ntri;\n";
    ss << (vsfs_can_dclr ? "        if (ntri == 0u && !sm_dclr) return;\n" : "        if (ntri == 0u) return;\n");
    ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
    ss << "        uint pidx = 0u;\n";
    ss << "        uint my_tri = 0xFFFFFFFFu;\n";
    ss << "        bool active_px = false;\n";
    ss << "        uint sm_sq0 = 0xFFFFFFFFu, sm_sq1 = 0xFFFFFFFFu, sm_sq2 = 0xFFFFFFFFu, sm_sq3 = 0xFFFFFFFFu;\n";
    ss << "        uint sm_qn = 0u;\n";
    ss << "        uint sm_qcov = 0u;\n";
    ss << "        bool sm_q_seq = false;\n";
    if (vsfs_can_dclr) ss << "        if (ntri > 0u) {\n";
    ss << "        if (sm_q_full == 1u) {\n";
    ss << "            bool in_b = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
    ss << "            pidx = in_b ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "            active_px = in_b && !sm_m2_odd;\n";
    ss << "            sm_sq0 = sm_q_ftri;\n";
    ss << "            my_tri = sm_sq0;\n";
    ss << "            sm_qn = 1u;\n";
    ss << "        } else {\n";
    ss << "        sm_q_seq = (sm_fs.depth_write != 0u) && (ntri > 1u);\n";
    ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height && !sm_m2_odd &&\n";
    ss << "                          int(p.x) >= sm_fs.quad_sc.x && int(p.x) < sm_fs.quad_sc.z &&\n";
    ss << "                          int(p.y) >= sm_fs.quad_sc.y && int(p.y) < sm_fs.quad_sc.w);\n";
    ss << "        pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "        if (in_bounds) {\n";
    ss << "            float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
    ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
    ss << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
    ss << "                    qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
    ss << "                } else {\n";
    ss << "                    qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            uint best_ord = 0u;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "            bool multi_dt = !sm_q_seq && ((sm_fs.extra_cfg & 32u) != 0u) && (ntri > 1u);\n";
        ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
        ss << "            float fq_rz = multi_dt ? uintBitsToFloat(sm_depth_px[pidx]) : 0.0;\n";
    }
    ss << "            for (uint k = 0u; k < ntri; ++k) {\n";
    ss << "                SmTriSetup pe = sm_qe[k];\n";
    ss << "                uint tlm = pe.idx.x;\n";
    ss << "                if ((pe.idx.w & 1u) != 0u) {\n";
    ss << "                    vec3 qpt = vec3(qfx, qfy, 1.0);\n";
    ss << "                    float e0 = dot(pe.v0.xyz, qpt), e1 = dot(pe.v1.xyz, qpt), e2 = dot(pe.v2.xyz, qpt);\n";
    ss << "                    if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                    if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                    if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    ss << "                    float hs = e0 + e1 + e2;\n";
    ss << "                    if (!(hs > 1e-12)) continue;\n";
    ss << "                    float ihs = 1.0 / hs, hb0 = e0 * ihs, hb1 = e1 * ihs, hb2 = 1.0 - hb0 - hb1;\n";
    ss << "                    float hw = hb0 * sm_qhom_c0[k].w + hb1 * sm_qhom_c1[k].w + hb2 * sm_qhom_c2[k].w;\n";
    ss << "                    if (!(hw > 1e-7)) continue;\n";
    ss << "                    float hnz = (hb0 * sm_qhom_c0[k].z + hb1 * sm_qhom_c1[k].z + hb2 * sm_qhom_c2[k].z) / hw;\n";
    ss << "                    if ((pe.idx.w & 2u) != 0u && (hnz < 0.0 || hnz > 1.0)) continue;\n";
    if (is_fused_vsfs && fused_vs_clip_cnt > 0u) {
        ss << "                    if ((pe.idx.w & 4u) != 0u) {\n"
           << "                        uvec3 _ci = uvec3(sm_qt[k].idx.x & 0x7FFFFFu, sm_qt[k].idx.y, sm_qt[k].idx.z);\n"
           << "                        bool _clipped = false;\n";
        for (uint32_t c = 0u; c < fused_vs_clip_cnt; ++c) {
            ss << "                        { float _cd = hb0 * sm_qv_clip[_ci.x][" << c << "u] + hb1 * sm_qv_clip[_ci.y][" << c << "u] + hb2 * sm_qv_clip[_ci.z][" << c << "u]; if (!(_cd >= 0.0)) _clipped = true; }\n";
        }
        ss << "                        if (_clipped) continue;\n"
           << "                    }\n";
    }
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                    if (multi_dt) {\n";
        ss << "                        float qz = clamp(sm_fs.quad_z.x + hnz * (sm_fs.quad_z.y - sm_fs.quad_z.x), 0.0, 1.0);\n";
        ss << "                        if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                    }\n";
    }
    ss << "                } else {\n";
    ss << "                    if (qfx < pe.area.y || qfx > pe.area.w + 1.0 || qfy < pe.area.z || qfy > float(pe.idx.y) + 1.0) continue;\n";
    ss << "                    precise float e0 = sm_kahan_edge(pe.v0, qfx, qfy);\n";
    ss << "                    if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                    precise float e1 = sm_kahan_edge(pe.v1, qfx, qfy);\n";
    ss << "                    if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                    precise float e2 = sm_kahan_edge(pe.v2, qfx, qfy);\n";
    ss << "                    if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    ss << "                    if ((pe.idx.w & 2u) != 0u) {\n";
    ss << "                        precise float qnz = sm_interp_depth(e0, e1, e2, sm_qhom_c0[k].x, sm_qhom_c0[k].y, sm_qhom_c0[k].z);\n";
    ss << "                        if (qnz < 0.0 || qnz > 1.0) continue;\n";
    ss << "                    }\n";
    if (is_fused_vsfs && fused_vs_clip_cnt > 0u) {
        ss << "                    if ((pe.idx.w & 4u) != 0u) {\n"
           << "                        SmTriSetup _qtc = sm_qt[k];\n"
           << "                        uvec3 _ci = uvec3(_qtc.idx.x & 0x7FFFFFu, _qtc.idx.y, _qtc.idx.z);\n"
           << "                        float _cw0 = e0 * _qtc.v0.w, _cw1 = e1 * _qtc.v1.w, _cw2 = e2 * _qtc.v2.w;\n"
           << "                        bool _clipped = false;\n";
        for (uint32_t c = 0u; c < fused_vs_clip_cnt; ++c) {
            ss << "                        { float _cd = _cw0 * sm_qv_clip[_ci.x][" << c << "u] + _cw1 * sm_qv_clip[_ci.y][" << c << "u] + _cw2 * sm_qv_clip[_ci.z][" << c << "u]; if (!(_cd >= 0.0)) _clipped = true; }\n";
        }
        ss << "                        if (_clipped) continue;\n"
           << "                    }\n";
    }
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                    if (multi_dt) {\n";
        ss << "                        SmTriSetup qt = sm_qt[k];\n";
        ss << "                        precise float qz = clamp(sm_interp_depth(e0, e1, e2, qt.v0.z, qt.v1.z, qt.v2.z), 0.0, 1.0);\n";
        ss << "                        if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                    }\n";
    }
    ss << "                }\n";
    ss << "                sm_qcov |= (1u << k);\n";
    ss << "                uint ord = pe.idx.z;\n";
    ss << "                if (ord >= best_ord) { best_ord = ord; my_tri = k; }\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        active_px = (my_tri != 0xFFFFFFFFu);\n";
    ss << "        if (sm_q_seq) {\n";
    ss << "            uint sm_gm = subgroupQuadBroadcast(sm_qcov, 0u) | subgroupQuadBroadcast(sm_qcov, 1u) |\n";
    ss << "                         subgroupQuadBroadcast(sm_qcov, 2u) | subgroupQuadBroadcast(sm_qcov, 3u);\n";
    ss << "            if ((sm_gm & 1u) != 0u) { sm_sq0 = 0u; sm_qn = 1u; }\n";
    ss << "            if ((sm_gm & 2u) != 0u) { if (sm_qn == 0u) sm_sq0 = 1u; else sm_sq1 = 1u; sm_qn++; }\n";
    ss << "        } else {\n";
    ss << "            uint sm_qt0 = subgroupQuadBroadcast(my_tri, 0u);\n";
    ss << "            uint sm_qt1 = subgroupQuadBroadcast(my_tri, 1u);\n";
    ss << "            uint sm_qt2 = subgroupQuadBroadcast(my_tri, 2u);\n";
    ss << "            uint sm_qt3 = subgroupQuadBroadcast(my_tri, 3u);\n";
    ss << "            if (sm_qt0 != 0xFFFFFFFFu) { sm_sq0 = sm_qt0; sm_qn = 1u; }\n";
    ss << "            if (sm_qt1 != 0xFFFFFFFFu && sm_qt1 != sm_qt0) { if (sm_qn == 0u) sm_sq0 = sm_qt1; else sm_sq1 = sm_qt1; sm_qn++; }\n";
    ss << "            if (sm_qt2 != 0xFFFFFFFFu && sm_qt2 != sm_qt0 && sm_qt2 != sm_qt1) { if (sm_qn == 0u) sm_sq0 = sm_qt2; else if (sm_qn == 1u) sm_sq1 = sm_qt2; else sm_sq2 = sm_qt2; sm_qn++; }\n";
    ss << "            if (sm_qt3 != 0xFFFFFFFFu && sm_qt3 != sm_qt0 && sm_qt3 != sm_qt1 && sm_qt3 != sm_qt2) { if (sm_qn == 0u) sm_sq0 = sm_qt3; else if (sm_qn == 1u) sm_sq1 = sm_qt3; else if (sm_qn == 2u) sm_sq2 = sm_qt3; else sm_sq3 = sm_qt3; sm_qn++; }\n";
    ss << "        }\n";
    ss << "        }\n";
    if (vsfs_can_dclr) ss << "        }\n";
    ss << "        for (uint sm_qi = 0u; sm_qi < sm_qn; ++sm_qi) {\n";
    ss << "            uint eff_tri = (sm_qi == 0u) ? sm_sq0 : ((sm_qi == 1u) ? sm_sq1 : ((sm_qi == 2u) ? sm_sq2 : sm_sq3));\n";
    ss << "            bool lane_active = sm_q_seq ? ((sm_qcov & (1u << eff_tri)) != 0u) : (active_px && (my_tri == eff_tri));\n";
    ss << "            sm_gl_HelperInvocation = !lane_active;\n";
    ss << "            sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("eff_tri", true, false, true);
    ss << "        }\n";
    if (vsfs_can_dclr) {
        ss << "        if (sm_dclr && !sm_wrote_rt0 && p.x < sm_fs.width && p.y < sm_fs.height) {\n"
           << "            uint _drp = p.y * sm_fs.rt_stride[0u].x + p.x;\n"
           << "            uvec4 _cw = floatBitsToUint(sm_fs.blend_const);\n";
        int kfc0 = hints.rt_fmt[0];
        if (kfc0 == 8 || kfc0 == 29) {
            ss << "            sm_col0[_drp * 4u] = _cw.x; sm_col0[_drp * 4u + 1u] = _cw.y; sm_col0[_drp * 4u + 2u] = _cw.z; sm_col0[_drp * 4u + 3u] = _cw.w;\n";
        } else if (kfc0 == 4 || kfc0 == 10 || kfc0 == 15 || kfc0 == 16 || kfc0 == 27 || kfc0 == 28) {
            ss << "            sm_col0[_drp * 2u] = _cw.x; sm_col0[_drp * 2u + 1u] = _cw.y;\n";
        } else if (kfc0 >= 0) {
            ss << "            sm_col0[_drp] = _cw.x;\n";
        } else {
            ss << "            uint _dfc0 = sm_fs.rt_fmt[0u].x;\n"
               << "            if (_dfc0 == 8u || _dfc0 == 29u) { sm_col0[_drp * 4u] = _cw.x; sm_col0[_drp * 4u + 1u] = _cw.y; sm_col0[_drp * 4u + 2u] = _cw.z; sm_col0[_drp * 4u + 3u] = _cw.w; }\n"
               << "            else if (_dfc0 == 4u || _dfc0 == 10u || _dfc0 == 15u || _dfc0 == 16u || _dfc0 == 27u || _dfc0 == 28u) { sm_col0[_drp * 2u] = _cw.x; sm_col0[_drp * 2u + 1u] = _cw.y; }\n"
               << "            else { sm_col0[_drp] = _cw.x; }\n";
        }
        ss << "        }\n";
    }
    ss << "        return;\n";
    ss << "    }\n";
    } // is_fused_vsfs

    // =========================================================================
    // SM_FS_MODE == 0u (Non-Persistent Tile/VisBuf, 0 barrier/loop/smem)
    // SM_FS_MODE == 1u (Persistent Work-Stealing Tile/VisBuf)
    // =========================================================================
    if (is_fused_vsfs) {
        ss << "}\n";
        out_done = true;
        return compile_glsl_to_spv(ss.str(), "vsfs_q", out_comp_spv, err, !g_sm_diag_en);
    }
    out_done = false;
    return true;
}

} // namespace smrast::spirv
