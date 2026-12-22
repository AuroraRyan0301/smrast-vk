// frag_lower_mode4.cpp — Fragment lowering dedicated Tile-SRAM Mode-4 emitter
#include "frag_lower_internal.h"

namespace smrast::spirv {

bool FragLowerCtx::emit_mode4() {
        // Wave 3C-3: Lean-VGPR Mode 4 + Tile-Entry Read-Only Early Stencil Early-Out + Already-Sorted Fast Path + Quad-Batch SIMT!
        ss << "    {\n";
        ss << "        bool fb_yslice = (gl_NumWorkGroups.y > 1u);\n";
        ss << "        uint _m4_ab = (sm_fs.peel_in_base == 0xFFFFFFFFu) ? sm_disp_cmds[5120u + (sm_fs.mat_filter_id & 0x7Fu) * 4u + 3u] : sm_fs.peel_in_base;\n";
        ss << "        uint sm_tile_id = (fb_yslice || (sm_fs.extra_cfg2 & 65536u) != 0u) ? gl_WorkGroupID.x : sm_active_tiles[_m4_ab + gl_WorkGroupID.x];\n";
        ss << "        uint fb_sub = tid >> 5u;\n";
        ss << "        uint fb_wq  = (tid >> 2u) & 7u;\n";
        ss << "        uvec2 p;\n";
        ss << "        bool in_bounds;\n";
        ss << "        float qfx, qfy;\n";
        ss << "        if (SM_M4_MSAA == 2u) {\n";
        ss << "            uint _lq = (tid >> 2u) & 15u;\n";
        ss << "            uint _lx2 = ((_lq & 3u) << 1u) | (sm_quad_lane & 1u);\n";
        ss << "            uint _ly2 = ((_lq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u);\n";
        ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (_lx2 << 1u),\n";
        ss << "                      (sm_tile_id / sm_fs.tiles_x) * 16u + (_ly2 << 1u));\n";
        ss << "            in_bounds = (tid < 64u) && (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "            qfx = float(p.x) + 1.5; qfy = float(p.y) + 1.5;\n";
        ss << "        } else {\n";
        ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (((fb_sub & 1u) << 3u) | ((fb_wq & 3u) << 1u) | (sm_quad_lane & 1u)),\n";
        ss << "                      (sm_tile_id / sm_fs.tiles_x) * 16u + (((fb_sub >> 1u) << 2u) | ((fb_wq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)));\n";
        ss << "            in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "            qfx = float(p.x) + 0.5; qfy = float(p.y) + 0.5;\n";
        if (is_wave_a2_shader) {
            ss << "            if ((sm_fs.extra_cfg2 & 2048u) != 0u) {\n";
            ss << "                if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "                    uint _sl_id = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
            ss << "                    vec2 _sl = sm_fs.sample_locs[_sl_id];\n";
            ss << "                    qfx = float(p.x & ~1u) + _sl.x * 2.0;\n";
            ss << "                    qfy = float(p.y & ~1u) + _sl.y * 2.0;\n";
            ss << "                } else {\n";
            ss << "                    qfx = float(p.x) + sm_fs.sample_locs[0].x;\n";
            ss << "                    qfy = float(p.y) + sm_fs.sample_locs[0].y;\n";
            ss << "                }\n";
            ss << "            } else ";
        } else {
            ss << "            ";
        }
        ss << "if (SM_M4_MSAA == 1u || (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x01000000u)) {\n";
        ss << "                qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
        ss << "            } else if (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) {\n";
        ss << "                qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
        ss << "        bool m4_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "        uint m4_my_mat   = sm_fs.mat_filter_id & 0x7Fu;\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            SmFbU32RW _tc0 = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "            sm_q_ntri = min(_tc0.w[sm_tile_id], sm_fs.qv_vb0_stride);\n";
        ss << "            if (!fb_yslice && !m4_mat_filt) {\n";
        ss << "                _tc0.w[sm_tile_id] = 0u;\n";
        ss << "                _tc0.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        uint sm_fb_total = sm_q_ntri;\n";
        ss << "        if (sm_fb_total == 0u) return;\n";
        ss << "        bool fb_stn_en = SM_M4_STENCIL && ((sm_fs.stencil_enable & 3u) == 3u);\n";
        ss << "        bool fb_ro_stn = false;\n";
        ss << "        bool fb_depth_only_comm = " << ((uses_frag_depth && !early_any_blend && !fs_has_side_effects) ? "((sm_fs.rt_active_mask == 0u) && ((sm_fs.stencil_enable & 3u) != 3u))" : "false") << ";\n";
        ss << "        uint fb_dop   = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        const bool cons_fdepth_ok = (uses_frag_depth && !trivial_fdepth_io && (!fs_has_side_effects || fs_bi.uses_early_fragment_tests));
        const char* fb_dtest_expr = "(SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u))";
        if (trivial_fdepth_io) {
            fb_dtest_expr = "(fb_depth_only_comm && SM_M4_MSAA == 0u && SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u))";
        } else if (uses_frag_depth) {
            // Vulkan Spec §27.6 / SPIR-V ExecutionMode DepthLess (gl_FragDepth <= z) & DepthGreater (gl_FragDepth >= z):
            // Conservative early-Z & tile/warp Hi-Z culling is 100% exact when depth op only rejects values beyond interp_z.
            if (cons_fdepth_ok && fs_bi.uses_depth_less && !fs_bi.uses_depth_greater) {
                fb_dtest_expr = "(SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u) && (fb_dop == 4u || fb_dop == 6u))";
            } else if (cons_fdepth_ok && fs_bi.uses_depth_greater && !fs_bi.uses_depth_less) {
                fb_dtest_expr = "(SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u) && (fb_dop == 1u || fb_dop == 3u))";
            } else {
                fb_dtest_expr = "false";
            }
        }
        ss << "        bool fb_dtest = " << fb_dtest_expr << ";\n";
        ss << "        bool fb_db_en = SM_M4_DTEST && ((sm_fs.qv_vcount & 262144u) != 0u);\n";
        ss << "        bool sm_m2_odd = (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
        ss << "        float fb_ref_d  = (in_bounds && SM_M4_DTEST) ? uintBitsToFloat(sm_depth_px[pidx]) : 1.0;\n";
        ss << "        float fb_ref_d1 = (SM_M4_MSAA == 2u && in_bounds && SM_M4_DTEST) ? uintBitsToFloat(sm_depth_px[pidx + 1u]) : 1.0;\n";
        ss << "        bool fb_px_en  = in_bounds && !sm_m2_odd && ((!fb_db_en) || (fb_ref_d  >= sm_fs.depth_bounds.x && fb_ref_d  <= sm_fs.depth_bounds.y));\n";
        ss << "        bool fb_px_en1 = (SM_M4_MSAA == 2u) && in_bounds && ((!fb_db_en) || (fb_ref_d1 >= sm_fs.depth_bounds.x && fb_ref_d1 <= sm_fs.depth_bounds.y));\n";
        if (hints.stencil_en && !uses_frag_depth && !fs_has_side_effects) {
            ss << "        if (SM_M4_STENCIL && !fb_yslice && fb_stn_en) {\n";
            ss << "            uint _sf = sm_fs.stencil_front_cfg, _sb = sm_fs.stencil_back_cfg, _sr = sm_fs.stencil_refs;\n";
            ss << "            bool _no_wr = (((_sf >> 24u) == 0u) || (((_sf >> 3u) & 0x1FFu) == 0u)) &&\n";
            ss << "                          (((_sb >> 24u) == 0u) || (((_sb >> 3u) & 0x1FFu) == 0u));\n";
            ss << "            bool _sym = ((_sf & 0x00FF0007u) == (_sb & 0x00FF0007u)) && ((_sr & 0xFFu) == ((_sr >> 8u) & 0xFFu));\n";
            ss << "            if (_no_wr && _sym) {\n";
            ss << "                fb_ro_stn = true;\n";
            ss << "                uint _cm = (_sf >> 16u) & 0xFFu;\n";
            ss << "                if (fb_px_en) {\n";
            ss << "                    uint _os = sm_stencil_px[pidx] & 0xFFu;\n";
            ss << "                    if (!sm_stencil_cmp(_sf & 7u, (_sr & 0xFFu) & _cm, _os & _cm)) fb_px_en = false;\n";
            ss << "                }\n";
            ss << "                if (SM_M4_MSAA == 2u && fb_px_en1) {\n";
            ss << "                    uint _os1 = sm_stencil_px[pidx + 1u] & 0xFFu;\n";
            ss << "                    if (!sm_stencil_cmp(_sf & 7u, (_sr & 0xFFu) & _cm, _os1 & _cm)) fb_px_en1 = false;\n";
            ss << "                }\n";
            ss << "                uint _wa = subgroupAny(fb_px_en || fb_px_en1) ? 1u : 0u;\n";
            ss << "                if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wa;\n";
            ss << "                barrier();\n";
            ss << "                { uint _any_w = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_w |= sm_fb_sub[_w][0]; if (_any_w == 0u) return; }\n";
            ss << "                barrier();\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        bool fb_eff_stn_rw = fb_stn_en && !fb_ro_stn;\n";
        // Vulkan Spec: If both failOp and depthFailOp are KEEP (or writeMask == 0) for front & back faces,
        // a depth-failing fragment NEVER modifies stencil — so Tile/Warp Hi-Z and Pass-1/2 Early-Z are 100% exact
        // even when passOp writes stencil (e.g. ALWAYS + REPLACE stencil marking).
        if (fs_has_side_effects && !fs_bi.uses_early_fragment_tests) {
            ss << "        bool fb_stn_dfail_wr = fb_eff_stn_rw;\n";
        } else {
            ss << "        bool fb_stn_dfail_wr = false;\n";
            ss << "        if (fb_eff_stn_rw) {\n";
            ss << "            uint _sf2 = sm_fs.stencil_front_cfg, _sb2 = sm_fs.stencil_back_cfg;\n";
            ss << "            bool _f_df = ((_sf2 >> 24u) != 0u) && ((((_sf2 >> 3u) & 7u) != 0u) || (((_sf2 >> 9u) & 7u) != 0u));\n";
            ss << "            bool _b_df = ((_sb2 >> 24u) != 0u) && ((((_sb2 >> 3u) & 7u) != 0u) || (((_sb2 >> 9u) & 7u) != 0u));\n";
            ss << "            fb_stn_dfail_wr = (_f_df || _b_df);\n";
            ss << "        }\n";
        }
        ss << "        uint fb_eff_total = sm_fb_total;\n";
        ss << "        uint m4_presort_cap = m4_mat_filt ? ((sm_fs.mat_filter_id >> 8u) & 0xFFFFu) : 0u;\n";
        ss << "        bool m4_presorted = m4_mat_filt && (m4_presort_cap > 0u) && (sm_fb_total <= m4_presort_cap);\n";
        ss << "        uint fb_slice_base = 0u;\n";
        ss << "        bool fb_pre_loaded = false;\n";
        if (m4_comm_attachless) {
            ss << "        if (m4_presorted) {\n";
            ss << "            SmFbU32RO _tb_mf = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
            ss << "            uint _bb_mf = sm_tile_id * sm_fs.qv_vb0_stride;\n";
            ss << "            if (tid == 0u) {\n";
            ss << "                uint lo = 0u, hi = sm_fb_total;\n";
            ss << "                while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) < m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
            ss << "                uint slo = lo; hi = sm_fb_total;\n";
            ss << "                while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) <= m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
            ss << "                sm_fb_wmin = slo; sm_fb_wmax = lo;\n";
            ss << "            }\n";
            ss << "            barrier();\n";
            ss << "            uint slo4 = sm_fb_wmin, shi4 = sm_fb_wmax;\n";
            ss << "            barrier();\n";
            ss << "            fb_eff_total = (shi4 > slo4) ? (shi4 - slo4) : 0u;\n";
            ss << "            if (fb_eff_total == 0u) return;\n";
            ss << "            fb_slice_base = slo4;\n";
            ss << "        }\n";
            ss << "        const bool fb_use_sort = false;\n";
            ss << "        const bool fb_multi_win = false;\n";
        } else {
        ss << "        if (m4_mat_filt) {\n";
        ss << "            SmFbU32RO _tb_mf = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "            uint _bb_mf = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "            if (m4_presorted || sm_fb_total <= 4096u) {\n";
        ss << "                if (tid == 0u) {\n";
        ss << "                    uint lo = 0u, hi = sm_fb_total;\n";
        ss << "                    while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) < m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
        ss << "                    uint slo = lo; hi = sm_fb_total;\n";
        ss << "                    while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) <= m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
        ss << "                    sm_fb_wmin = slo; sm_fb_wmax = lo;\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                uint slo4 = sm_fb_wmin, shi4 = sm_fb_wmax;\n";
        ss << "                barrier();\n";
        ss << "                fb_eff_total = (shi4 > slo4) ? (shi4 - slo4) : 0u;\n";
        ss << "                if (fb_eff_total == 0u) return;\n";
        ss << "                if (m4_presorted) {\n";
        ss << "                    fb_slice_base = slo4;\n";
        ss << "                } else if (fb_eff_total <= SM_M4_WIN) {\n";
        ss << "                    for (uint wi = tid; wi < fb_eff_total; wi += gl_WorkGroupSize.x) sm_fb_tids[wi] = _tb_mf.w[_bb_mf + slo4 + wi] & 0x00FFFFFFu;\n";
        ss << "                    barrier();\n";
        ss << "                    fb_pre_loaded = true;\n";
        ss << "                }\n";
        ss << "            } else {\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_mf.w[_bb_mf + wi];\n";
        ss << "                    if ((raw >> 24u) == m4_my_mat) {\n";
        ss << "                        uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                        if (dst < SM_M4_WIN) sm_fb_tids[dst] = raw & 0x00FFFFFFu;\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                fb_eff_total = sm_fb_wcnt;\n";
        ss << "                barrier();\n";
        ss << "                if (fb_eff_total == 0u) return;\n";
        ss << "                fb_pre_loaded = (fb_eff_total <= SM_M4_WIN);\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        bool fb_use_sort = !m4_presorted && !fb_depth_only_comm && !fb_yslice && (fb_eff_total <= SM_M4_WIN);\n";
        ss << "        bool fb_multi_win = !m4_presorted && !fb_depth_only_comm && !fb_yslice && (fb_eff_total > SM_M4_WIN);\n";
        }
        ss << "        bool sm_sp_blend = " << (early_any_blend ? "true" : "false") << ";\n";
        ss << "        bool sm_nanite_blay = false;\n";
        ss << "        uint sm_occ_cnt = 0u;\n";
        ss << "        uint sm_pf_mask = 0u;\n";
        ss << "        bool sm_px_kept = false;\n";
        ss << "        bool fb_depth_dirty = false;\n";
        ss << "        bool fb_depth_dirty1 = false;\n";
        for (int rti : bacc_rts) {
            ss << "        vec4 sm_bacc_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc_v_" << rti << " = false;\n";
            ss << "        vec4 sm_bacc1_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc1_v_" << rti << " = false;\n";
        }
        // Wave 3B-1/3C-3/3E-2/3I: Monotonic dynamic Hi-Z dead-code eliminated when !SM_M4_DTEST!
        if (m4_comm_attachless) {
            ss << "        const bool fb_hiz_mono = false;\n";
            ss << "        const bool fb_hiz_en   = false;\n";
            ss << "        float fb_w_zmin = 0.0, fb_w_zmax = 1.0;\n";
            ss << "        uint fb_win_lo = 0u, fb_win_max = 0u;\n";
            ss << "        uint fb_base_start = fb_yslice ? (gl_WorkGroupID.y * SM_M4_CHUNK) : 0u;\n";
            ss << "        uint fb_base_step  = fb_yslice ? (gl_NumWorkGroups.y * SM_M4_CHUNK) : SM_M4_CHUNK;\n";
            ss << "        bool fb_win_done = false;\n";
            ss << "        while (!fb_win_done) {\n";
            ss << "            uint fb_win_n = fb_eff_total;\n";
            ss << "            uint fb_split_hi = fb_win_max;\n";
        } else {
        if (is_wave_a2_shader) {
            ss << "        bool fb_hiz_mono = false;\n";
            ss << "        bool fb_hiz_en   = false;\n";
        } else {
            ss << "        bool fb_hiz_mono = SM_M4_DTEST && fb_dtest && !fb_stn_dfail_wr && (fb_dop == 1u || fb_dop == 3u || fb_dop == 4u || fb_dop == 6u);\n";
            ss << "        bool fb_hiz_en = fb_hiz_mono || (SM_M4_DTEST && fb_dtest && !fb_stn_dfail_wr && (!SM_M4_DWRITE || sm_fs.depth_write == 0u) && fb_dop == 2u);\n";
        }
        ss << "        float fb_w_zmin = 0.0, fb_w_zmax = 1.0;\n";
        ss << "        if (fb_hiz_en) {\n";
        ss << "            float _qd0 = fb_px_en ? sm_quant_depth(fb_ref_d) : 0.0;\n";
        ss << "            float _d0mn = fb_px_en ? _qd0 : 1e30;\n";
        ss << "            float _d0mx = fb_px_en ? _qd0 : -1e30;\n";
        ss << "            if (SM_M4_MSAA == 2u && fb_px_en1) { float _qd1 = sm_quant_depth(fb_ref_d1); _d0mn = min(_d0mn, _qd1); _d0mx = max(_d0mx, _qd1); }\n";
        ss << "            fb_w_zmin = subgroupMin(_d0mn);\n";
        ss << "            fb_w_zmax = subgroupMax(_d0mx);\n";
        ss << "            if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u) {\n";
        ss << "                float mn = 1e30, mx = -1e30;\n";
        ss << "                for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "        }\n";
        ss << "        uint fb_win_lo = 0u, fb_win_max = 0u;\n";
        ss << "        if (fb_multi_win && !(fb_hiz_en && sm_fb_tzmin > sm_fb_tzmax)) {\n";
        ss << "            SmFbU32RO _tb_mw = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "            uint _bb_mw = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "            uint lmn = 0xFFFFFFFFu, lmx = 0u;\n";
        ss << "            for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                uint raw = _tb_mw.w[_bb_mw + wi];\n";
        ss << "                if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                lmn = min(lmn, wv); lmx = max(lmx, wv);\n";
        ss << "            }\n";
        // Use direct shared-memory atomics instead of uint subgroupMin/Max (OpGroupNonUniformUMin/UMax):
        // on Ampere sm_86 (driver 595.91.07), integer REDUX.SYNC.{MIN,MAX} miscompiles in fb_multi_win even
        // with explicit barrier() before it, causing non-deterministic window drops (Bug #2, Case 5 0/10 -> 20/20).
        ss << "            if (tid == 0u) { sm_fb_wmin = 0xFFFFFFFFu; sm_fb_wmax = 0u; }\n";
        ss << "            barrier();\n";
        ss << "            if (lmn <= lmx) { atomicMin(sm_fb_wmin, lmn); atomicMax(sm_fb_wmax, lmx); }\n";
        ss << "            barrier();\n";
        ss << "            fb_win_lo = sm_fb_wmin; fb_win_max = sm_fb_wmax;\n";
        ss << "            barrier();\n";
        ss << "        }\n";
        ss << "        uint fb_base_start = fb_yslice ? (gl_WorkGroupID.y * SM_M4_CHUNK) : 0u;\n";
        ss << "        uint fb_base_step  = fb_yslice ? (gl_NumWorkGroups.y * SM_M4_CHUNK) : SM_M4_CHUNK;\n";
        ss << "        bool fb_win_done = (fb_hiz_en && sm_fb_tzmin > sm_fb_tzmax) || (fb_multi_win && fb_win_lo > fb_win_max);\n";
        ss << "        while (!fb_win_done) {\n";
        ss << "            uint fb_win_n = fb_eff_total;\n";
        ss << "            uint fb_split_hi = fb_win_max;\n";
        ss << "            if (fb_multi_win) {\n";
        ss << "                SmFbU32RO _tb_w = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _bb_w = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                uint lc = 0u;\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                    if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                    uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                    if (wv >= fb_win_lo) lc++;\n";
        ss << "                }\n";
        ss << "                if (lc > 0u) atomicAdd(sm_fb_wcnt, lc);\n";
        ss << "                barrier();\n";
        ss << "                uint _wc_rem = sm_fb_wcnt;\n";
        ss << "                barrier();\n";
        ss << "                if (_wc_rem == 0u) { fb_win_done = true; break; }\n";
        ss << "                if (_wc_rem > SM_M4_WIN) {\n";
        ss << "                    uint rlo = fb_win_lo, rhi = fb_win_max, rem_cap = SM_M4_WIN, rbest = fb_win_lo;\n";
        ss << "                    for (int rpass = 0; rpass < 4; ++rpass) {\n";
        ss << "                        uint rspan = rhi - rlo;\n";
        ss << "                        uint rsh = (rspan >= 16777216u) ? 24u : ((rspan >= 65536u) ? 16u : ((rspan >= 256u) ? 8u : 0u));\n";
        ss << "                        for (uint _bi = tid; _bi < 256u; _bi += gl_WorkGroupSize.x) sm_fb_tids[_bi] = 0u;\n";
        ss << "                        barrier();\n";
        ss << "                        for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                            uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                            if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                            uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                            if (wv >= rlo && wv <= rhi) atomicAdd(sm_fb_tids[(wv - rlo) >> rsh], 1u);\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                        if (tid == 0u) {\n";
        ss << "                            uint acc = 0u, cb = 256u;\n";
        ss << "                            for (uint b = 0u; b < 256u; ++b) {\n";
        ss << "                                uint c = sm_fb_tids[b];\n";
        ss << "                                if (acc + c > rem_cap) { cb = b; break; }\n";
        ss << "                                acc += c;\n";
        ss << "                            }\n";
        ss << "                            if (cb == 256u) {\n";
        ss << "                                sm_fb_wmin = rhi; sm_fb_wmax = rhi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else if (rsh == 0u) {\n";
        ss << "                                uint sp_hi = (cb > 0u) ? (rlo + cb - 1u) : max(rbest, rlo);\n";
        ss << "                                sm_fb_wmin = sp_hi; sm_fb_wmax = sp_hi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else if (cb > 0u && acc == rem_cap) {\n";
        ss << "                                uint sp_hi = rlo + (cb << rsh) - 1u;\n";
        ss << "                                sm_fb_wmin = sp_hi; sm_fb_wmax = sp_hi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else {\n";
        ss << "                                uint nlo = rlo + (cb << rsh);\n";
        ss << "                                uint nhi = min(rhi, nlo + ((1u << rsh) - 1u));\n";
        ss << "                                if (cb > 0u) rbest = nlo - 1u;\n";
        ss << "                                sm_fb_wmin = nlo; sm_fb_wmax = nhi; sm_fb_wcnt = rem_cap - acc;\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                        rlo = sm_fb_wmin; rhi = sm_fb_wmax; rem_cap = sm_fb_wcnt;\n";
        ss << "                        barrier();\n";
        ss << "                        if (rem_cap == 0u) break;\n";
        ss << "                    }\n";
        ss << "                    fb_split_hi = rlo;\n";
        ss << "                }\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                    if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                    uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                    if (wv >= fb_win_lo && wv <= fb_split_hi) {\n";
        ss << "                        uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                        if (dst < SM_M4_WIN) sm_fb_tids[dst] = wv;\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                fb_win_n = min(sm_fb_wcnt, SM_M4_WIN);\n";
        ss << "            }\n";
        ss << "            if ((fb_use_sort || fb_multi_win) && fb_win_n > 0u) {\n";
        ss << "                uint n_pow2 = 1u;\n";
        ss << "                while (n_pow2 < fb_win_n) n_pow2 <<= 1u;\n";
        ss << "                if (fb_use_sort && !fb_pre_loaded) {\n";
        ss << "                    SmFbU32RO _tb_s = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                    uint _bb_s = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                    for (uint idx = tid; idx < n_pow2; idx += gl_WorkGroupSize.x) {\n";
        ss << "                        sm_fb_tids[idx] = (idx < fb_win_n) ? _tb_s.w[_bb_s + idx] : 0xFFFFFFFFu;\n";
        ss << "                    }\n";
        ss << "                } else {\n";
        ss << "                    for (uint idx = fb_win_n + tid; idx < n_pow2; idx += gl_WorkGroupSize.x) sm_fb_tids[idx] = 0xFFFFFFFFu;\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                if (fb_win_n > 1u) {\n";
        // Wave 3C-3: Skip all bitonic sort barriers if sm_fb_tids is already monotonically non-decreasing!
        ss << "                    bool _uns = false;\n";
        ss << "                    for (uint idx = tid; idx + 1u < fb_win_n; idx += gl_WorkGroupSize.x) {\n";
        ss << "                        if (sm_fb_tids[idx] > sm_fb_tids[idx + 1u]) { _uns = true; break; }\n";
        ss << "                    }\n";
        ss << "                    uint _wu = subgroupAny(_uns) ? 1u : 0u;\n";
        ss << "                    if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wu;\n";
        ss << "                    barrier();\n";
        ss << "                    uint _any_u = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_u |= sm_fb_sub[_w][0];\n";
        ss << "                    bool _need_sort = (_any_u != 0u);\n";
        ss << "                    barrier();\n";
        ss << "                    if (_need_sort) {\n";
        if (hints.subgroup_size == 32u) {
            // Wave 3G: Ultra-compact single-loop warp32 subgroupShuffleXor bitonic sort (eliminates 3-copy VGPR bloat!)
            ss << "                        uint _lane = gl_SubgroupInvocationID;\n";
            ss << "                        uint _sk_max = min(n_pow2, 32u);\n";
            ss << "                        for (uint _wb = gl_SubgroupID * 32u; _wb < n_pow2; _wb += gl_WorkGroupSize.x) {\n";
            ss << "                            uint _v = (_wb + _lane < n_pow2) ? sm_fb_tids[_wb + _lane] : 0xFFFFFFFFu;\n";
            ss << "                            for (uint sk = 2u; sk <= _sk_max; sk <<= 1u) {\n";
            ss << "                                bool asc = (((_wb + _lane) & sk) == 0u);\n";
            ss << "                                for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                    uint _pv = subgroupShuffleXor(_v, sj);\n";
            ss << "                                    bool _wm = (((_lane & sj) == 0u) == asc);\n";
            ss << "                                    _v = _wm ? min(_v, _pv) : max(_v, _pv);\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (_wb + _lane < n_pow2) sm_fb_tids[_wb + _lane] = _v;\n";
            ss << "                        }\n";
            ss << "                        barrier();\n";
            ss << "                        uint half_n = n_pow2 >> 1u;\n";
            ss << "                        for (uint sk = 64u; sk <= n_pow2; sk <<= 1u) {\n";
            ss << "                            for (uint sj = sk >> 1u; sj >= 32u; sj >>= 1u) {\n";
            ss << "                                for (uint sp = tid; sp < half_n; sp += gl_WorkGroupSize.x) {\n";
            ss << "                                    uint lo = sp & (sj - 1u);\n";
            ss << "                                    uint si = ((sp - lo) << 1u) | lo;\n";
            ss << "                                    uint sx = si | sj;\n";
            ss << "                                    uint va = sm_fb_tids[si];\n";
            ss << "                                    uint vb = sm_fb_tids[sx];\n";
            ss << "                                    bool asc = ((si & sk) == 0u);\n";
            ss << "                                    if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
            ss << "                                }\n";
            ss << "                                barrier();\n";
            ss << "                            }\n";
            ss << "                            for (uint _wb = gl_SubgroupID * 32u; _wb < n_pow2; _wb += gl_WorkGroupSize.x) {\n";
            ss << "                                uint _v = sm_fb_tids[_wb + _lane];\n";
            ss << "                                bool asc = (((_wb + _lane) & sk) == 0u);\n";
            ss << "                                for (uint sj = 16u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                    uint _pv = subgroupShuffleXor(_v, sj);\n";
            ss << "                                    bool _wm = (((_lane & sj) == 0u) == asc);\n";
            ss << "                                    _v = _wm ? min(_v, _pv) : max(_v, _pv);\n";
            ss << "                                }\n";
            ss << "                                sm_fb_tids[_wb + _lane] = _v;\n";
            ss << "                            }\n";
            ss << "                            barrier();\n";
            ss << "                        }\n";
        } else {
            ss << "                        uint half_n = n_pow2 >> 1u;\n";
            ss << "                        for (uint sk = 2u; sk <= n_pow2; sk <<= 1u) {\n";
            ss << "                            for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                for (uint sp = tid; sp < half_n; sp += gl_WorkGroupSize.x) {\n";
            ss << "                                    uint lo = sp & (sj - 1u);\n";
            ss << "                                    uint si = ((sp - lo) << 1u) | lo;\n";
            ss << "                                    uint sx = si | sj;\n";
            ss << "                                    uint va = sm_fb_tids[si];\n";
            ss << "                                    uint vb = sm_fb_tids[sx];\n";
            ss << "                                    bool asc = ((si & sk) == 0u);\n";
            ss << "                                    if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
            ss << "                                }\n";
            ss << "                                barrier();\n";
            ss << "                            }\n";
            ss << "                        }\n";
        }
        ss << "                    }\n";
        ss << "                }\n";
        ss << "            }\n";
        } // end !m4_comm_attachless
        ss << "            for (uint fb_base = fb_base_start; fb_base < fb_win_n; fb_base += fb_base_step) {\n";
        ss << "                uint fb_cnt = min(SM_M4_CHUNK, fb_win_n - fb_base);\n";
        if (!is_wave_a2_shader) {
            ss << "                if (SM_M4_CHUNK > 32u) { if (tid < (SM_M4_NWARPS << 1u)) sm_fb_sub[tid >> 1u][tid & 1u] = 0u; } else { if (tid < SM_M4_NWARPS) sm_fb_sub[tid][0] = 0u; }\n";
            ss << "                barrier();\n";
        }
        ss << "                if (tid < fb_cnt) {\n";
        ss << "                    uint _btid = 0u;\n";
        ss << "                    bool bok = true;\n";
        if (m4_comm_attachless) {
            ss << "                    SmFbU32RO _tb_c = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
            ss << "                    uint _raw_c = _tb_c.w[sm_tile_id * sm_fs.qv_vb0_stride + fb_slice_base + fb_base + tid];\n";
            ss << "                    if (m4_mat_filt && !m4_presorted && ((_raw_c >> 24u) != m4_my_mat)) bok = false;\n";
            ss << "                    _btid = m4_mat_filt ? (_raw_c & 0x00FFFFFFu) : _raw_c;\n";
        } else {
            ss << "                    if (fb_use_sort || fb_multi_win) {\n";
            ss << "                        _btid = sm_fb_tids[fb_base + tid];\n";
            ss << "                    } else {\n";
            ss << "                        SmFbU32RO _tb_c = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
            ss << "                        uint _raw_c = _tb_c.w[sm_tile_id * sm_fs.qv_vb0_stride + fb_slice_base + fb_base + tid];\n";
            ss << "                        _btid = m4_mat_filt ? (_raw_c & 0x00FFFFFFu) : _raw_c;\n";
            ss << "                    }\n";
        }
        if (m4_comm_attachless) {
            ss << "                    if (bok) {\n";
        }
                    ss << "                    SmTriSetup bt = sm_tris[_btid];\n";
                    if (!m4_comm_attachless) ss << "                    float tmn = 0.0, tmx = 1.0;\n";
                    if (trivial_fdepth_io) {
                        const char tfc = comps[tf_comp];
                        ss << "                    float _td0 = bt.v0.z, _td1 = bt.v1.z, _td2 = bt.v2.z;\n";
                        ss << "                    if (fb_depth_only_comm && SM_M4_MSAA == 0u) {\n";
                        ss << "                        _td0 = sm_clip_verts[(bt.idx.x & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        _td1 = sm_clip_verts[(bt.idx.y & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        _td2 = sm_clip_verts[(bt.idx.z & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        if (fb_hiz_en && bt.v0.w > 0.0 && bt.v1.w > 0.0 && bt.v2.w > 0.0) {\n";
                        ss << "                            float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
                        ss << "                            tmn = sm_quant_depth(clamp(min(_td0, min(_td1, _td2)), 0.0, 1.0));\n";
                        ss << "                            tmx = sm_quant_depth(clamp(max(_td0, max(_td1, _td2)), 0.0, 1.0));\n";
                        ss << "                            if (fb_dop == 1u) { if (tmn >= _tz1) bok = false; }\n";
                        ss << "                            else if (fb_dop == 3u) { if (tmn > _tz1) bok = false; }\n";
                        ss << "                            else if (fb_dop == 4u) { if (tmx <= _tz0) bok = false; }\n";
                        ss << "                            else if (fb_dop == 6u) { if (tmx < _tz0) bok = false; }\n";
                        ss << "                            else if (fb_dop == 2u) { if (tmx < _tz0 || tmn > _tz1) bok = false; }\n";
                        ss << "                        }\n";
                        ss << "                    }\n";
                    } else if (!m4_comm_attachless) {
                        ss << "                    if (fb_hiz_en) {\n";
                        ss << "                        float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
                        ss << "                        tmn = sm_quant_depth(clamp(min(bt.v0.z, min(bt.v1.z, bt.v2.z)), 0.0, 1.0));\n";
                        ss << "                        tmx = sm_quant_depth(clamp(max(bt.v0.z, max(bt.v1.z, bt.v2.z)), 0.0, 1.0));\n";
                        ss << "                        if (fb_dop == 1u) { if (tmn >= _tz1) bok = false; }\n";
                        ss << "                        else if (fb_dop == 3u) { if (tmn > _tz1) bok = false; }\n";
                        ss << "                        else if (fb_dop == 4u) { if (tmx <= _tz0) bok = false; }\n";
                        ss << "                        else if (fb_dop == 6u) { if (tmx < _tz0) bok = false; }\n";
                        ss << "                        else if (fb_dop == 2u) { if (tmx < _tz0 || tmn > _tz1) bok = false; }\n";
                        ss << "                    }\n";
                    }
                    ss << "                    int fb_tile_x0 = int((sm_tile_id % sm_fs.tiles_x) * 16u);\n";
                    ss << "                    int fb_tile_y0 = int((sm_tile_id / sm_fs.tiles_x) * 16u);\n";
                    ss << "                    float b_x0 = bt.area.y, b_y0 = bt.area.z, b_x1 = bt.area.w + 1.0, b_y1 = float(bt.idx.w & 0xFFFFu) + 1.0;\n";
                    if (is_wave_a2_shader) {
                        ss << "                    if (bok) {\n";
                    } else {
                        ss << "                    if (bok && !(b_x1 + 1.5 < float(fb_tile_x0) || b_x0 - 1.5 > float(fb_tile_x0 + 16) || b_y1 + 1.5 < float(fb_tile_y0) || b_y0 - 1.5 > float(fb_tile_y0 + 16))) {\n";
                    }
                    ss << "                        sm_fb_chunk_tids[tid] = _btid;\n";
                    ss << "                        sm_fb_idx[tid]  = bt.idx;\n";
                    ss << "                        sm_fb_invw[tid] = vec4(bt.v0.w, bt.v1.w, bt.v2.w, 0.0);\n";
                    ss << "                        vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
                    ss << "                        sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
                    ss << "                        sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
                    ss << "                        sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
                    if (trivial_fdepth_io) {
                        ss << "                        sm_fb_zinv[tid] = vec4(_td0, _td1, _td2, bt.area.x);\n";
                    } else {
                        ss << "                        sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z, bt.v2.z, bt.area.x);\n";
                    }
                    ss << "                        sm_fb_bb[tid]   = vec4(b_x0, b_y0, b_x1, b_y1);\n";
                    if (!m4_comm_attachless) ss << "                        sm_fb_zmm[tid]  = vec2(tmn, tmx);\n";
                    ss << "                        sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
                    if (!is_wave_a2_shader) {
                        ss << "                        uint widx = (SM_M4_CHUNK > 32u) ? (tid >> 5u) : 0u;\n";
                        ss << "                        uint wbit = 1u << (tid & 31u);\n";
                        ss << "                        if (SM_M4_MSAA == 2u) {\n";
                        ss << "                            int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 3;\n";
                        ss << "                            int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 3;\n";
                        ss << "                            for (int ry = ry0; ry <= ry1; ++ry) atomicOr(sm_fb_sub[ry][widx], wbit);\n";
                        ss << "                        } else {\n";
                        ss << "                            int rx0 = clamp(int(floor(b_x0 - 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
                        ss << "                            int rx1 = clamp(int(ceil(b_x1 + 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
                        ss << "                            int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
                        ss << "                            int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
                        ss << "                            for (int ry = ry0; ry <= ry1; ++ry)\n";
                        ss << "                                for (int rx = rx0; rx <= rx1; ++rx)\n";
                        ss << "                                    atomicOr(sm_fb_sub[(ry << 1) | rx][widx], wbit);\n";
                        ss << "                        }\n";
                    }
                    if (is_wave_a2_shader) {
                        ss << "                    } else {\n";
                        ss << "                        sm_fb_bb[tid] = vec4(1e30, 1e30, -1e30, -1e30);\n";
                        ss << "                        sm_fb_chunk_tids[tid] = 0xFFFFFFFFu;\n";
                        ss << "                    }\n";
                    } else {
                        ss << "                    }\n";
                    }
                    if (m4_comm_attachless) {
                        ss << "                    }\n";
                    }
                    ss << "                }\n";
                    ss << "                barrier();\n";
        ss << "                bool m4_d_changed = false;\n";
        if (is_wave_a2_shader) {
            // Unified Wave-A2 Mode 4 lockstep per-triangle loop (VRS / Conservative Raster / SampleMaskIn / Interlock)
            ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
            ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
            ss << "                for (uint bk = 0u; bk < fb_cnt; ++bk) {\n";
            ss << "                    vec4 bb = sm_fb_bb[bk];\n";
            ss << "                    if (bb.x > bb.z) continue;\n";
            if (!hints.has_vrs) {
                ss << "                    if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
            }
            ss << "                    bool cov_ok = false;\n";
            ss << "                    bool lane_active = false;\n";
            ss << "                    sm_gl_FullyCoveredEXT = false;\n";
            ss << "                    uint fb_cons = (sm_fs.extra_cfg2 >> 12u) & 3u;\n";
            ss << "                    if (fb_px_en) {\n";
            ss << "                        if (qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                            uint tlm = sm_fb_tl[bk];\n";
            ss << "                            vec4 se0 = sm_fb_e0[bk], se1 = sm_fb_e1[bk], se2 = sm_fb_e2[bk];\n";
            ss << "                            precise float e0 = sm_kahan_edge(se0, qfx, qfy);\n";
            ss << "                            precise float e1 = sm_kahan_edge(se1, qfx, qfy);\n";
            ss << "                            precise float e2 = sm_kahan_edge(se2, qfx, qfy);\n";
            ss << "                            if (fb_cons == 0u) {\n";
            ss << "                                cov_ok = ((((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) &&\n";
            ss << "                                          (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) &&\n";
            ss << "                                          (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)));\n";
            ss << "                            } else {\n";
            ss << "                                bool _cms = (sm_fs.extra_cfg & 0x01000000u) != 0u;\n";
            ss << "                                float _pcx = _cms ? (float(p.x & ~1u) + 1.0) : (float(p.x) + 0.5);\n";
            ss << "                                float _pcy = _cms ? (float(p.y & ~1u) + 1.0) : (float(p.y) + 0.5);\n";
            ss << "                                float _ph  = _cms ? 1.0 : 0.5;\n";
            ss << "                                precise float ce0 = sm_kahan_edge(se0, _pcx, _pcy);\n";
            ss << "                                precise float ce1 = sm_kahan_edge(se1, _pcx, _pcy);\n";
            ss << "                                precise float ce2 = sm_kahan_edge(se2, _pcx, _pcy);\n";
            ss << "                                float m0 = abs(se0.z) + abs(se0.w), m1 = abs(se1.z) + abs(se1.w), m2 = abs(se2.z) + abs(se2.w);\n";
            ss << "                                bool _fc = (ce0 - _ph * m0 >= 0.0) && (ce1 - _ph * m1 >= 0.0) && (ce2 - _ph * m2 >= 0.0);\n";
            ss << "                                sm_gl_FullyCoveredEXT = _fc;\n";
            ss << "                                if (fb_cons == 1u) {\n";
            ss << "                                    float _ch = (_cms ? 2.0 : 1.0) * (0.5 + sm_fs.cons_over_extra);\n";
            ss << "                                    SmTriSetup _ct = sm_tris[sm_fb_chunk_tids[bk]];\n";
            ss << "                                    vec2 _tmn = min(_ct.v0.xy, min(_ct.v1.xy, _ct.v2.xy));\n";
            ss << "                                    vec2 _tmx = max(_ct.v0.xy, max(_ct.v1.xy, _ct.v2.xy));\n";
            ss << "                                    bool _aabb = (_pcx + _ch >= _tmn.x) && (_pcx - _ch <= _tmx.x) && (_pcy + _ch >= _tmn.y) && (_pcy - _ch <= _tmx.y);\n";
            ss << "                                    cov_ok = _aabb && (ce0 + _ch * m0 >= 0.0) && (ce1 + _ch * m1 >= 0.0) && (ce2 + _ch * m2 >= 0.0);\n";
            ss << "                                } else {\n";
            ss << "                                    cov_ok = _fc;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (cov_ok) {\n";
            ss << "                                if (fb_dtest && !fb_stn_dfail_wr) {\n";
            ss << "                                    vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                    precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            ss << "                                    if (fb_cons == 1u) {\n";
            ss << "                                        fd = clamp(fd, clamp(min(zi.x, min(zi.y, zi.z)), 0.0, 1.0), clamp(max(zi.x, max(zi.y, zi.z)), 0.0, 1.0));\n";
            ss << "                                    }\n";
            ss << "                                    lane_active = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                } else {\n";
            ss << "                                    lane_active = true;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            if (hints.has_vrs) {
                ss << "                    uvec2 _vr = uvec2(1u << ((sm_fs.vrs_comb_ops >> 10u) & 3u), 1u << ((sm_fs.vrs_comb_ops >> 8u) & 3u));\n";
                ss << "                    if ((sm_fs.vrs_comb_ops & 4096u) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n";
                ss << "                        uint _pvi0 = (sm_fb_idx[bk].x & 0x7FFFFFu) * sm_fs.vert_stride_vec4;\n";
                ss << "                        uint _pvr = floatBitsToUint(sm_clip_verts[_pvi0 + 15u].y);\n";
                ss << "                        _vr = sm_vrs_comb(sm_fs.vrs_comb_ops & 7u, _vr, uvec2(1u << ((_pvr >> 2u) & 3u), 1u << (_pvr & 3u)));\n";
                ss << "                    }\n";
                ss << "                    if ((sm_fs.vrs_comb_ops & 8192u) != 0u && in_bounds) {\n";
                ss << "                        uvec2 _ap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? (p >> 1u) : p;\n";
                ss << "                        uint _atx = _ap.x / max(sm_fs.vrs_texel_w, 1u);\n";
                ss << "                        uint _aty = _ap.y / max(sm_fs.vrs_texel_h, 1u);\n";
                ss << "                        uint _ai = _aty * sm_fs.vrs_stride + _atx;\n";
                ss << "                        SmFbU32RO _vb = SmFbU32RO(packUint2x32(uvec2(sm_fs.vrs_img_bda_lo, sm_fs.vrs_img_bda_hi)));\n";
                ss << "                        uint _ar = (_vb.w[_ai >> 2u] >> ((_ai & 3u) << 3u)) & 0xFFu;\n";
                ss << "                        _vr = sm_vrs_comb((sm_fs.vrs_comb_ops >> 4u) & 7u, _vr, uvec2(1u << ((_ar >> 2u) & 3u), 1u << (_ar & 3u)));\n";
                ss << "                    }\n";
                ss << "                    uint sm_vrs_rw = clamp(_vr.x, 1u, 4u), sm_vrs_rh = clamp(_vr.y, 1u, 4u);\n";
                ss << "                    sm_gl_ShadingRateEXT = int((sm_vrs_log2(sm_vrs_rw) << 2u) | sm_vrs_log2(sm_vrs_rh));\n";
                ss << "                    uint _vms = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 2u : 1u;\n";
                ss << "                    uint _brw = sm_vrs_rw * _vms, _brh = sm_vrs_rh * _vms;\n";
                ss << "                    if (tid == 0u) sm_vrs_any = 0u;\n";
                ss << "                    sm_vrs_ldr[tid] = 0xFFFFFFFFu;\n";
                ss << "                    barrier();\n";
                ss << "                    uint _vlx = p.x & 15u, _vly = p.y & 15u;\n";
                ss << "                    uint sm_vrs_bid = (_vly & ~(_brh - 1u)) * 16u + (_vlx & ~(_brw - 1u));\n";
                ss << "                    if (lane_active) {\n";
                ss << "                        atomicOr(sm_vrs_any, (sm_vrs_rw > 1u || sm_vrs_rh > 1u) ? 2u : 1u);\n";
                ss << "                        atomicMin(sm_vrs_ldr[sm_vrs_bid], tid);\n";
                ss << "                    }\n";
                ss << "                    barrier();\n";
                ss << "                    if (sm_vrs_any == 0u) continue;\n";
                ss << "                    bool sm_vrs_coarse = ((sm_vrs_any & 2u) != 0u);\n";
                ss << "                    bool sm_vrs_is_ldr = (sm_vrs_ldr[sm_vrs_bid] == tid);\n";
                ss << "                    vec2 sm_vrs_cxy = vec2(float(p.x & ~(_brw - 1u)) + 0.5 * float(_brw), float(p.y & ~(_brh - 1u)) + 0.5 * float(_brh));\n";
            } else {
                ss << "                    if (!subgroupAny(lane_active)) continue;\n";
            }
            ss << "                    if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "                        uint _sb = ((sm_fs.extra_cfg2 & 1024u) != 0u) ? (lane_active ? (1u << sm_quad_lane) : 0u)\n";
            ss << "                                                                      : (cov_ok ? (1u << sm_quad_lane) : 0u);\n";
            ss << "                        uint _sm = _sb | subgroupQuadSwapHorizontal(_sb);\n";
            ss << "                        _sm |= subgroupQuadSwapVertical(_sm);\n";
            ss << "                        sm_gl_SampleMaskIn[0] = int(_sm);\n";
            ss << "                    } else {\n";
            ss << "                        sm_gl_SampleMaskIn[0] = lane_active ? 1 : 0;\n";
            ss << "                    }\n";
            ss << "                    sm_pf_mask = lane_active ? 1u : 0u;\n";
            ss << "                    sm_gl_HelperInvocation = !lane_active;\n";
            ss << "                    sm_gl_SampleMask[0] = 1;\n";
            ss << "                    sm_px_kept = false;\n";
            emit_shade_body("bk", false, false, false, true);
            ss << "                    if (SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                        fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                        m4_d_changed = true;\n";
            ss << "                        if (fb_db_en) fb_px_en = in_bounds && !sm_m2_odd && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                    }\n";
            ss << "                }\n";
        } else {
            // Wave 3D-1/3I: Quad-Synchronized Mode 4 + PF 2x MSAA (tid < 64) + 1-pass trivial gl_FragDepth!
            ss << "                if ((SM_M4_MSAA != 2u || tid < 64u) && ((SM_M4_CHUNK > 32u) ? (sm_fb_sub[fb_sub][0] | sm_fb_sub[fb_sub][1]) : sm_fb_sub[fb_sub][0]) != 0u) {\n";
        const bool kNoM4QBatch = false;
        const bool m4_quad_batch = (!fs_needs_quad_helpers || !kNoM4QBatch);
        static const bool kPipeStatsGen = (sm_config().pipe_stats);
        if (kPipeStatsGen) {
            fprintf(stderr, "[SmPipeStats] FS_M4_GEN body=%zu qh=%d qbatch=%d bl=%d dw=%d st=%d ca=%d\n",
                    body.size(), (int)fs_needs_quad_helpers, (int)m4_quad_batch,
                    (int)early_any_blend, (int)hints.depth_write_en, (int)hints.stencil_en, (int)m4_comm_attachless);
        }
        if (!m4_quad_batch) {
            ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx) - (SM_M4_MSAA == 2u ? 1.0 : 0.0), subgroupMin(qfy) - (SM_M4_MSAA == 2u ? 1.0 : 0.0));\n";
            ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
            ss << "                uint fb_ph = 0u;\n";
            ss << "                uint fb_msk = sm_fb_sub[fb_sub][0];\n";
            ss << "                while (true) {\n";
            ss << "                    if (SM_M4_CHUNK > 32u && fb_msk == 0u && fb_ph == 0u) { fb_ph = 1u; fb_msk = sm_fb_sub[fb_sub][1]; }\n";
            ss << "                    if (fb_msk == 0u) break;\n";
            ss << "                    uint bk = (fb_ph << 5u) + uint(findLSB(fb_msk));\n";
            ss << "                    fb_msk &= (fb_msk - 1u);\n";
            ss << "                    vec4 bb = sm_fb_bb[bk];\n";
            ss << "                    if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
            if (!m4_comm_attachless) {
            ss << "                    if (fb_hiz_en) {\n";
            ss << "                        vec2 zmm = sm_fb_zmm[bk];\n";
            ss << "                        if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
            ss << "                        else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
            ss << "                        else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
            ss << "                        else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
            ss << "                        else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
            ss << "                    }\n";
            }
            ss << "                    sm_pf_mask = 0u;\n";
            ss << "                    if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                        uint tlm = sm_fb_tl[bk];\n";
            ss << "                        precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
            ss << "                        if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                            precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
            ss << "                            if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
            ss << "                                if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                    bool _h0 = true;\n";
            ss << "                                    if (fb_dtest && !fb_stn_dfail_wr) {\n";
            ss << "                                        vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                        precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            ss << "                                        _h0 = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                    }\n";
            ss << "                                    if (_h0) sm_pf_mask |= 1u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    if (SM_M4_MSAA == 2u && fb_px_en1 && (qfx - 1.0) >= bb.x && (qfx - 1.0) <= bb.z && (qfy - 1.0) >= bb.y && (qfy - 1.0) <= bb.w) {\n";
            ss << "                        uint tlm = sm_fb_tl[bk];\n";
            ss << "                        precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                        if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                            precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                            if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                    bool _h1 = true;\n";
            ss << "                                    if (fb_dtest && !fb_stn_dfail_wr) {\n";
            ss << "                                        vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                        precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            ss << "                                        _h1 = sm_depth_cmp(fd, fb_ref_d1, fb_dop);\n";
            ss << "                                    }\n";
            ss << "                                    if (_h1) sm_pf_mask |= 2u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    bool lane_active = (sm_pf_mask != 0u);\n";
            ss << "                    if (!subgroupAny(lane_active)) continue;\n";
            ss << "                    uint _ql4 = lane_active ? 1u : 0u;\n";
            ss << "                    _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
            ss << "                    _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
            ss << "                    if (_ql4 != 0u) {\n";
            ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("bk", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        } else {
        if (trivial_fdepth_io) {
            // Wave 3I-6: Single-Pass Direct Depth + Live Warp Vertex-MinMax Hi-Z (zero m4_hmask, zero double edge eval!)
            ss << "                if (fb_depth_only_comm && SM_M4_MSAA == 0u) {\n";
            ss << "                    vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
            ss << "                    vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
            ss << "                    for (uint fb_ph = 0u; fb_ph < ((SM_M4_CHUNK > 32u) ? 2u : 1u); ++fb_ph) {\n";
            ss << "                        uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
            ss << "                        uint fb_kb = fb_ph << 5u;\n";
            ss << "                        while (fb_msk != 0u) {\n";
            ss << "                            uint bk = fb_kb + uint(findLSB(fb_msk));\n";
            ss << "                            fb_msk &= (fb_msk - 1u);\n";
            ss << "                            vec4 bb = sm_fb_bb[bk];\n";
            ss << "                            if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
            ss << "                            if (fb_hiz_en) {\n";
            ss << "                                vec2 zmm = sm_fb_zmm[bk];\n";
            ss << "                                if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
            ss << "                                else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
            ss << "                                else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
            ss << "                                else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
            ss << "                                else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
            ss << "                            }\n";
            ss << "                            bool _upd = false;\n";
            ss << "                            if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                                uint tlm = sm_fb_tl[bk];\n";
            ss << "                                precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
            ss << "                                if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
            ss << "                                    if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                        precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
            ss << "                                        if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
            if (tf_nopersp) {
                ss << "                                            float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            } else {
                ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
                ss << "                                            vec4 iw = sm_fb_invw[bk];\n";
                ss << "                                            float b0, b1, b2;\n";
                ss << "                                            if (iw.x == iw.y && iw.x == iw.z) { b0 = l0; b1 = l1; b2 = l2; }\n";
                ss << "                                            else {\n";
                ss << "                                                float w0 = l0 * iw.x, w1 = l1 * iw.y, w2 = l2 * iw.z;\n";
                ss << "                                                float ws = w0 + w1 + w2;\n";
                ss << "                                                if (ws > 1e-7) { float iws = 1.0 / ws; b1 = w1 * iws; b2 = w2 * iws; b0 = 1.0 - b1 - b2; }\n";
                ss << "                                                else           { b0 = l0; b1 = l1; b2 = l2; }\n";
                ss << "                                            }\n";
                ss << "                                            float fd = clamp(fma(b2, zi.z, fma(b1, zi.y, b0 * zi.x)), 0.0, 1.0);\n";
            }
            ss << "                                            bool dkeep = (!fb_dtest) || sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                            if (dkeep) {\n";
            ss << "                                                sm_occ_cnt += 1u;\n";
            ss << "                                                if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
            ss << "                                                    fb_ref_d = fd; fb_depth_dirty = true; m4_d_changed = true; _upd = true;\n";
            ss << "                                                    if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                                                }\n";
            ss << "                                            }\n";
            ss << "                                        }\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (fb_hiz_mono && subgroupAny(_upd)) {\n";
            ss << "                                float _qru = fb_px_en ? sm_quant_depth(fb_ref_d) : 0.0;\n";
            ss << "                                fb_w_zmin = subgroupMin(fb_px_en ? _qru : 1e30);\n";
            ss << "                                fb_w_zmax = subgroupMax(fb_px_en ? _qru : -1e30);\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                } else {\n";
        }
        ss << "                uvec2 m4_hmask  = uvec2(0u);\n";
        ss << "                uvec2 m4_hmask1 = uvec2(0u);\n";
        ss << "                bool m4_p1_dtest = SM_M4_DTEST && fb_dtest && !fb_stn_dfail_wr && (!SM_M4_DWRITE || sm_fs.depth_write == 0u || fb_dop == 1u || fb_dop == 3u || fb_dop == 4u || fb_dop == 6u);\n";
        ss << "                bool m4_p2_dtest = SM_M4_DTEST && SM_M4_DWRITE && fb_dtest && !fb_stn_dfail_wr && (sm_fs.depth_write != 0u);\n";
        ss << "                {\n";
        ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx) - (SM_M4_MSAA == 2u ? 1.0 : 0.0), subgroupMin(qfy) - (SM_M4_MSAA == 2u ? 1.0 : 0.0));\n";
        ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "                for (uint fb_ph = 0u; fb_ph < ((SM_M4_CHUNK > 32u) ? 2u : 1u); ++fb_ph) {\n";
        ss << "                    uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
        ss << "                    uint fb_kb = fb_ph << 5u;\n";
        ss << "                    while (fb_msk != 0u) {\n";
        ss << "                        uint bk = fb_kb + uint(findLSB(fb_msk));\n";
        ss << "                        fb_msk &= (fb_msk - 1u);\n";
        ss << "                        vec4 bb = sm_fb_bb[bk];\n";
        ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        if (!m4_comm_attachless) {
        ss << "                        if (fb_hiz_en) {\n";
        ss << "                            vec2 zmm = sm_fb_zmm[bk];\n";
        ss << "                            if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
        ss << "                            else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
        ss << "                            else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
        ss << "                            else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
        ss << "                            else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
        ss << "                        }\n";
        }
        ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        bool m4_ok = true;\n";
        ss << "                                        if (m4_p1_dtest) {\n";
        ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                            precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
        ss << "                                            m4_ok = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
        ss << "                                        }\n";
        ss << "                                        if (m4_ok) {\n";
        ss << "                                            if (SM_M4_CHUNK <= 32u || bk < 32u) m4_hmask.x |= (1u << bk);\n";
        ss << "                                            else          m4_hmask.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1 && (qfx - 1.0) >= bb.x && (qfx - 1.0) <= bb.z && (qfy - 1.0) >= bb.y && (qfy - 1.0) <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        bool m4_ok1 = true;\n";
        ss << "                                        if (m4_p1_dtest) {\n";
        ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                            precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
        ss << "                                            m4_ok1 = sm_depth_cmp(fd, fb_ref_d1, fb_dop);\n";
        ss << "                                        }\n";
        ss << "                                        if (m4_ok1) {\n";
        ss << "                                            if (SM_M4_CHUNK <= 32u || bk < 32u) m4_hmask1.x |= (1u << bk);\n";
        ss << "                                            else          m4_hmask1.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                }\n";
        if (fs_needs_quad_helpers) {
            // Wave 2B-3D / 3D-1 / 3I: Quad-Synchronized q_mask Lockstep Mode 4 + PF 2x MSAA!
            ss << "                uvec2 m4_qmask = (SM_M4_MSAA == 2u) ? (m4_hmask | m4_hmask1) : m4_hmask;\n";
            ss << "                m4_qmask.x |= subgroupQuadSwapHorizontal(m4_qmask.x);\n";
            ss << "                m4_qmask.x |= subgroupQuadSwapVertical(m4_qmask.x);\n";
            ss << "                if (SM_M4_CHUNK > 32u) { m4_qmask.y |= subgroupQuadSwapHorizontal(m4_qmask.y); m4_qmask.y |= subgroupQuadSwapVertical(m4_qmask.y); }\n";
            ss << "                while (subgroupAny((SM_M4_CHUNK > 32u ? (m4_qmask.x | m4_qmask.y) : m4_qmask.x) != 0u)) {\n";
            ss << "                    bool quad_has = ((SM_M4_CHUNK > 32u ? (m4_qmask.x | m4_qmask.y) : m4_qmask.x) != 0u);\n";
            ss << "                    uint eff_tri = 0u;\n";
            ss << "                    bool lane_active = false;\n";
            ss << "                    sm_pf_mask = 0u;\n";
            ss << "                    if (quad_has) {\n";
            ss << "                        eff_tri = (SM_M4_CHUNK <= 32u || m4_qmask.x != 0u) ? uint(findLSB(m4_qmask.x)) : (32u + uint(findLSB(m4_qmask.y)));\n";
            ss << "                        if (SM_M4_CHUNK <= 32u || eff_tri < 32u) {\n";
            ss << "                            uint _mb = 1u << eff_tri;\n";
            ss << "                            m4_qmask.x &= ~_mb;\n";
            ss << "                            if (((m4_hmask.x & _mb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                            if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _mb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                        } else {\n";
            ss << "                            uint _mb = 1u << (eff_tri - 32u);\n";
            ss << "                            m4_qmask.y &= ~_mb;\n";
            ss << "                            if (((m4_hmask.y & _mb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                            if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _mb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                        }\n";
            if (!m4_comm_attachless) {
            ss << "                        if (sm_pf_mask != 0u && m4_p2_dtest && (!m4_p1_dtest || m4_d_changed)) {\n";
            ss << "                            vec2 zmm = sm_fb_zmm[eff_tri];\n";
            ss << "                            if ((sm_pf_mask & 1u) != 0u) {\n";
            ss << "                                bool zpass = !fb_hiz_en ||\n";
            ss << "                                    !((fb_dop == 1u && zmm.x >= sm_quant_depth(fb_ref_d)) || (fb_dop == 3u && zmm.x > sm_quant_depth(fb_ref_d)) ||\n";
            ss << "                                      (fb_dop == 4u && zmm.y <= sm_quant_depth(fb_ref_d)) || (fb_dop == 6u && zmm.y < sm_quant_depth(fb_ref_d)));\n";
            ss << "                                if (zpass) {\n";
            ss << "                                    vec4 zi = sm_fb_zinv[eff_tri];\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], qfx, qfy);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], qfx, qfy);\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[eff_tri], qfx, qfy);\n";
            ss << "                                    precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d, fb_dop)) sm_pf_mask &= ~1u;\n";
            ss << "                                } else { sm_pf_mask &= ~1u; }\n";
            ss << "                            }\n";
            ss << "                            if (SM_M4_MSAA == 2u && (sm_pf_mask & 2u) != 0u) {\n";
            ss << "                                bool zpass1 = !fb_hiz_en ||\n";
            ss << "                                    !((fb_dop == 1u && zmm.x >= sm_quant_depth(fb_ref_d1)) || (fb_dop == 3u && zmm.x > sm_quant_depth(fb_ref_d1)) ||\n";
            ss << "                                      (fb_dop == 4u && zmm.y <= sm_quant_depth(fb_ref_d1)) || (fb_dop == 6u && zmm.y < sm_quant_depth(fb_ref_d1)));\n";
            ss << "                                if (zpass1) {\n";
            ss << "                                    vec4 zi = sm_fb_zinv[eff_tri];\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[eff_tri], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d1, fb_dop)) sm_pf_mask &= ~2u;\n";
            ss << "                                } else { sm_pf_mask &= ~2u; }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            }
            ss << "                        lane_active = (sm_pf_mask != 0u);\n";
            ss << "                        if (m4_p2_dtest || fb_db_en) {\n";
            ss << "                            uint _ql4 = lane_active ? 1u : 0u;\n";
            ss << "                            _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
            ss << "                            _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
            ss << "                            quad_has = (_ql4 != 0u);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    if (quad_has) {\n";
            ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("eff_tri", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        } else {
            ss << "                uvec2 m4_um = (SM_M4_MSAA == 2u) ? (m4_hmask | m4_hmask1) : m4_hmask;\n";
            ss << "                while (subgroupAny((SM_M4_CHUNK > 32u ? (m4_um.x | m4_um.y) : m4_um.x) != 0u)) {\n";
            ss << "                    uint my_bk = 0xFFFFFFFFu;\n";
            ss << "                    sm_pf_mask = 0u;\n";
            if (m4_comm_attachless) {
                ss << "                    if ((SM_M4_CHUNK > 32u ? (m4_um.x | m4_um.y) : m4_um.x) != 0u) {\n";
            } else {
            ss << "                    if (m4_p2_dtest && (!m4_p1_dtest || m4_d_changed)) {\n";
            ss << "                        while ((SM_M4_CHUNK > 32u ? (m4_um.x | m4_um.y) : m4_um.x) != 0u) {\n";
            ss << "                            uint cand = (SM_M4_CHUNK <= 32u || m4_um.x != 0u) ? uint(findLSB(m4_um.x)) : (32u + uint(findLSB(m4_um.y)));\n";
            ss << "                            uint _cb = (cand < 32u) ? (1u << cand) : (1u << (cand - 32u));\n";
            ss << "                            uint _sm = 0u;\n";
            ss << "                            if (SM_M4_CHUNK <= 32u || cand < 32u) {\n";
            ss << "                                m4_um.x &= ~_cb;\n";
            ss << "                                if (((m4_hmask.x & _cb) != 0u) && fb_px_en) _sm |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _cb) != 0u) && fb_px_en1) _sm |= 2u;\n";
            ss << "                            } else {\n";
            ss << "                                m4_um.y &= ~_cb;\n";
            ss << "                                if (((m4_hmask.y & _cb) != 0u) && fb_px_en) _sm |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _cb) != 0u) && fb_px_en1) _sm |= 2u;\n";
            ss << "                            }\n";
            ss << "                            if (_sm == 0u) continue;\n";
            ss << "                            vec2 zmm = sm_fb_zmm[cand];\n";
            ss << "                            vec4 zi = sm_fb_zinv[cand];\n";
            ss << "                            if ((_sm & 1u) != 0u) {\n";
            ss << "                                if (fb_hiz_en) { float _qrd = sm_quant_depth(fb_ref_d); if ((fb_dop == 1u && zmm.x >= _qrd) || (fb_dop == 3u && zmm.x > _qrd) ||\n";
            ss << "                                                  (fb_dop == 4u && zmm.y <= _qrd) || (fb_dop == 6u && zmm.y < _qrd)) _sm &= ~1u; }\n";
            ss << "                                if ((_sm & 1u) != 0u) {\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[cand], qfx, qfy);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[cand], qfx, qfy);\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[cand], qfx, qfy);\n";
            ss << "                                    precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d, fb_dop)) _sm &= ~1u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (SM_M4_MSAA == 2u && (_sm & 2u) != 0u) {\n";
            ss << "                                if (fb_hiz_en) { float _qrd1 = sm_quant_depth(fb_ref_d1); if ((fb_dop == 1u && zmm.x >= _qrd1) || (fb_dop == 3u && zmm.x > _qrd1) ||\n";
            ss << "                                                  (fb_dop == 4u && zmm.y <= _qrd1) || (fb_dop == 6u && zmm.y < _qrd1)) _sm &= ~2u; }\n";
            ss << "                                if ((_sm & 2u) != 0u) {\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[cand], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[cand], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[cand], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float fd = clamp(sm_interp_depth(e0, e1, e2, zi.x, zi.y, zi.z), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d1, fb_dop)) _sm &= ~2u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (_sm != 0u) { my_bk = cand; sm_pf_mask = _sm; break; }\n";
            ss << "                        }\n";
            ss << "                    } else if ((SM_M4_CHUNK > 32u ? (m4_um.x | m4_um.y) : m4_um.x) != 0u) {\n";
            }
            ss << "                        if (!fb_px_en && !fb_px_en1) { m4_um = uvec2(0u); } else {\n";
            ss << "                            my_bk = (SM_M4_CHUNK <= 32u || m4_um.x != 0u) ? uint(findLSB(m4_um.x)) : (32u + uint(findLSB(m4_um.y)));\n";
            ss << "                            if (SM_M4_CHUNK <= 32u || my_bk < 32u) {\n";
            ss << "                                uint _cb = 1u << my_bk; m4_um.x &= ~_cb;\n";
            ss << "                                if (((m4_hmask.x & _cb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _cb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                            } else {\n";
            ss << "                                uint _cb = 1u << (my_bk - 32u); m4_um.y &= ~_cb;\n";
            ss << "                                if (((m4_hmask.y & _cb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _cb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                            }\n";
            ss << "                            if (sm_pf_mask == 0u) my_bk = 0xFFFFFFFFu;\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    if (!subgroupAny(my_bk != 0xFFFFFFFFu)) break;\n";
            ss << "                    bool lane_active = (my_bk != 0xFFFFFFFFu);\n";
            ss << "                    if (lane_active) {\n";
            ss << "                        uint eff_tri = my_bk;\n";
            ss << "                        sm_gl_HelperInvocation = false;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("eff_tri", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        }
        if (trivial_fdepth_io) {
            ss << "                }\n";
        }
        }
        ss << "                }\n";
        } // end !is_wave_a2_shader
        if (m4_comm_attachless) {
            ss << "                if (fb_base + fb_base_step < fb_win_n) {\n";
            ss << "                    barrier();\n";
            ss << "                }\n";
        } else {
        ss << "                if (SM_M4_DWRITE && fb_hiz_mono && sm_fs.depth_write != 0u && ((fb_base + fb_base_step < fb_win_n) || (fb_multi_win && fb_split_hi < fb_win_max))) {\n";
        ss << "                    bool _wd_chg = subgroupAny(m4_d_changed);\n";
        ss << "                    if (_wd_chg) {\n";
        ss << "                        float _qd = fb_px_en ? sm_quant_depth(fb_ref_d) : 0.0;\n";
        ss << "                        float _dmn = fb_px_en ? _qd : 1e30;\n";
        ss << "                        float _dmx = fb_px_en ? _qd : -1e30;\n";
        ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1) { float _qd1 = sm_quant_depth(fb_ref_d1); _dmn = min(_dmn, _qd1); _dmx = max(_dmx, _qd1); }\n";
        ss << "                        fb_w_zmin = subgroupMin(_dmn);\n";
        ss << "                        fb_w_zmax = subgroupMax(_dmx);\n";
        ss << "                        if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "                    }\n";
        ss << "                    if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wd_chg ? 1u : 0u;\n";
        ss << "                    barrier();\n";
        ss << "                    uint _any_dc = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_dc |= sm_fb_sub[_w][0];\n";
        ss << "                    barrier();\n";
        ss << "                    if (_any_dc != 0u) {\n";
        ss << "                        if (tid == 0u) {\n";
        ss << "                            float mn = 1e30, mx = -1e30;\n";
        ss << "                            for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                            sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                    }\n";
        ss << "                } else if (fb_base + fb_base_step < fb_win_n) {\n";
        ss << "                    barrier();\n";
        ss << "                }\n";
        }
        ss << "            }\n";
        ss << "            if (fb_multi_win && fb_split_hi < fb_win_max) {\n";
        ss << "                fb_win_lo = fb_split_hi + 1u;\n";
        ss << "                barrier();\n";
        ss << "            } else {\n";
        ss << "                fb_win_done = true;\n";
        ss << "            }\n";
        ss << "        }\n";
        if (!fs_has_side_effects && hints.depth_write_en) {
            ss << "        if (SM_M4_DWRITE && (!SM_M4_STENCIL || fb_yslice) && fb_depth_dirty && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu = floatBitsToUint(fb_ref_d);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx], sm_zu);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx] = sm_zu;\n";
            ss << "            }\n";
            ss << "        }\n";
            ss << "        if (SM_M4_MSAA == 2u && SM_M4_DWRITE && (!SM_M4_STENCIL || fb_yslice) && fb_depth_dirty1 && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu1 = floatBitsToUint(fb_ref_d1);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx + 1u], sm_zu1);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx + 1u], sm_zu1);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx + 1u] = sm_zu1;\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        if (fb_yslice) {\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u && sm_tile_id < 32u) {\n";
        ss << "                if (atomicAdd(sm_disp_cmds[4864u + sm_tile_id], 1u) + 1u == gl_NumWorkGroups.y) {\n";
        ss << "                    SmFbU32RW _tc_y = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "                    _tc_y.w[sm_tile_id] = 0u;\n";
        ss << "                    _tc_y.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "                    sm_disp_cmds[4864u + sm_tile_id] = 0u;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        for (int rti : bacc_rts) {
            std::string buf = "sm_col" + std::to_string(rti);
            auto u4 = [&](const char* f) -> std::string {
                return std::string("sm_fs.") + f + "[" + std::to_string(rti >> 2) + "u]." + "xyzw"[rti & 3];
            };
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            ss << "        if (sm_bacc_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x;\n";
            ss << "            vec4 out_c = sm_bacc_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
            ss << "        if (SM_M4_MSAA == 2u && sm_bacc1_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x + 1u;\n";
            ss << "            vec4 out_c = sm_bacc1_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
        }
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupAdd(sm_occ_cnt);\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
        ss << "    }\n";
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "fs_m4", out_comp_spv, err);
}

} // namespace smrast::spirv
