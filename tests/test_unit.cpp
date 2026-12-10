#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#define SMRAST_CAPS_NO_VULKAN
#include "smrast_flags.h"
#include "smrast_config.h"
#include "smrast_batch_plan.h"
#include "smrast_dispatch.h"
#include "smrast_caps.h"
#include "smrast_spirv_defs.h"
#include "smrast_spirv_ir.h"
#include "smrast_trace_compiler.h"
#include "smrast_replay_tap.h"
#include "smrast_asset_index.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

// RAII environment variable guard for isolated SmConfig unit tests.
struct ScopedEnv {
    const char* key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* k, const char* val) : key(k) {
        if (const char* cur = std::getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (val) setenv(k, val, 1);
        else     unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) setenv(key, old_val.c_str(), 1);
        else         unsetenv(key);
    }
};

// Helper to craft minimal valid SPIR-V binaries for sm_analyze_fragment_spirv().
struct SpvBuilder {
    std::vector<uint32_t> words = {
        0x07230203u, // Magic
        0x00010500u, // SPIR-V 1.5
        0u,          // Generator
        64u,         // Bound
        0u           // Schema
    };
    void emit(uint16_t opcode, std::initializer_list<uint32_t> operands) {
        uint32_t wc = 1u + (uint32_t)operands.size();
        words.push_back((wc << 16u) | (uint32_t)opcode);
        for (uint32_t op : operands) words.push_back(op);
    }
};

} // namespace

// ============================================================================
// 1. Named Rasterizer Bitflags & Predicates (include/smrast_flags.h)
// ============================================================================
TEST_CASE("smrast_flags: depth compare predicates and bit packing") {
    for (uint32_t dop = 0; dop < 8u; ++dop) {
        uint32_t rf = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(dop);
        CHECK_EQ(sm_rflag_depth_op(rf), dop);
        CHECK(sm_rflag_has_depth_test(rf));
    }

    CHECK_FALSE(sm_dop_is_ordered(SM_CMP_NEVER));
    CHECK(sm_dop_is_ordered(SM_CMP_LESS));
    CHECK_FALSE(sm_dop_is_ordered(SM_CMP_EQUAL));
    CHECK(sm_dop_is_ordered(SM_CMP_LESS_OR_EQUAL));
    CHECK(sm_dop_is_ordered(SM_CMP_GREATER));
    CHECK_FALSE(sm_dop_is_ordered(SM_CMP_NOT_EQUAL));
    CHECK(sm_dop_is_ordered(SM_CMP_GREATER_OR_EQUAL));
    CHECK_FALSE(sm_dop_is_ordered(SM_CMP_ALWAYS));

    CHECK(sm_dop_is_strict(SM_CMP_LESS));
    CHECK(sm_dop_is_strict(SM_CMP_GREATER));
    CHECK_FALSE(sm_dop_is_strict(SM_CMP_LESS_OR_EQUAL));
    CHECK_FALSE(sm_dop_is_strict(SM_CMP_GREATER_OR_EQUAL));

    CHECK(sm_dop_is_equal(SM_CMP_EQUAL));
    CHECK(sm_dop_is_always(SM_CMP_ALWAYS));

    SUBCASE("painter_only detection") {
        // No depth test -> painter only
        CHECK(sm_fine_is_painter_only(sm_rflag_encode_depth_op(SM_CMP_LESS), 0u));
        // Late-Z -> painter only
        CHECK(sm_fine_is_painter_only(SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_LESS),
                                      SM_FINE_F2_LATE_Z));
        // ALWAYS -> painter only
        CHECK(sm_fine_is_painter_only(SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_ALWAYS), 0u));
        // Early-Z LESS -> NOT painter only
        CHECK_FALSE(sm_fine_is_painter_only(SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_LESS), 0u));
    }

    SUBCASE("work-stealing and depth-fuse helpers") {
        CHECK_EQ(sm_fine_ws_flags2(false, 50u, 40u), 0u);
        CHECK_EQ(sm_fine_ws_flags2(true, 50u, 40u), SM_FINE_F2_PERSISTENT_WS | (10u << SM_FINE_F2_WS_CURSOR_SHIFT));
        CHECK_EQ(sm_fine_fuse_depth_bits(false, true), 0u);
        CHECK_EQ(sm_fine_fuse_depth_bits(true, false), SM_FINE_F2_DIRECT_DEPTH_WRITE);
        CHECK_EQ(sm_fine_fuse_depth_bits(true, true), SM_FINE_F2_DIRECT_DEPTH_WRITE | SM_FINE_F2_DIRECT_HIZ_WRITE);
    }

    SUBCASE("MSAA bit helpers") {
        CHECK_FALSE(sm_rflag_has_msaa(0u));
        CHECK(sm_rflag_has_msaa(SM_RFLAG_MSAA_PACKED));
        CHECK_FALSE(sm_rflag_is_msaa_2x(SM_RFLAG_MSAA_PACKED));
        CHECK(sm_rflag_is_msaa_2x(SM_RFLAG_MSAA_2X_PACKED));
    }
}

// ============================================================================
// 2. Centralized Configuration Parsing (include/smrast_config.h)
// ============================================================================
TEST_CASE("smrast_config: defaults, overrides, and safe clamping") {
    ScopedEnv e1("SMRAST_GPU_INDEX", nullptr);
    ScopedEnv e2("SMRAST_VRAM_CAP_MB", nullptr);
    ScopedEnv e3("SMRAST_NO_PERSISTENT", nullptr);
    ScopedEnv e4("SMRAST_PERS_MASK", nullptr);
    ScopedEnv e5("SMRAST_BIN_CTAS_PER_SM", nullptr);
    ScopedEnv e6("SMRAST_DISCARD_PEELS", nullptr);
    ScopedEnv e7("SMRAST_NO_OPT_V33_SPK10", nullptr);
    ScopedEnv e8("SMRAST_NO_SP_OVF", nullptr);
    ScopedEnv e9("SMRAST_SP_OVF_ROUNDS", nullptr);
    ScopedEnv e10("SMRAST_MDI_COMPACT_MIN", nullptr);
    ScopedEnv e11("SMRAST_NO_OPT_V5", nullptr);
    ScopedEnv e12("SMRAST_NO_OPT_V9", nullptr);

    SUBCASE("defaults") {
        SmConfig c = sm_config_load_from_env();
        CHECK_EQ(c.gpu_index, -1);
        CHECK_EQ(c.vram_cap_bytes, 0ULL);
        CHECK_EQ(c.pers_mask, 0x0Bu);
        CHECK_EQ(c.bin_ctas_per_sm, 5u);
        CHECK_EQ(c.discard_peels, 10u);
        CHECK_EQ(c.blend_peels, 10u);
        CHECK_EQ(c.sp_ovf_rounds, 4u);
        CHECK_EQ(c.mdi_compact_min, 256u);
    }

    SUBCASE("public overrides and clamping") {
        ScopedEnv g("SMRAST_GPU_INDEX", "2");
        ScopedEnv v("SMRAST_VRAM_CAP_MB", "4096");
        ScopedEnv p("SMRAST_PERS_MASK", "0x0F");
        ScopedEnv b("SMRAST_BIN_CTAS_PER_SM", "999"); // clamped to 16
        SmConfig c = sm_config_load_from_env();
        CHECK_EQ(c.gpu_index, 2);
        CHECK_EQ(c.vram_cap_bytes, 4096ULL << 20);
        CHECK_EQ(c.pers_mask, 0x0Fu);
#if SMRAST_ENABLE_INTERNAL_KNOBS
        CHECK_EQ(c.bin_ctas_per_sm, 16u);
#else
        CHECK_EQ(c.bin_ctas_per_sm, 5u);
#endif
        std::string summary = sm_config_format_summary(c);
        CHECK(summary.find("gpu_index=2") != std::string::npos);
        CHECK(summary.find("pers_mask=15") != std::string::npos);
    }

    SUBCASE("NO_PERSISTENT forces pers_mask=0") {
        ScopedEnv np("SMRAST_NO_PERSISTENT", "1");
        ScopedEnv pm("SMRAST_PERS_MASK", "0x0F");
        SmConfig c = sm_config_load_from_env();
        CHECK(c.no_persistent);
        CHECK_EQ(c.pers_mask, 0u);
    }

    SUBCASE("peel and overflow interactions") {
        ScopedEnv spk("SMRAST_NO_OPT_V33_SPK10", "1");
        ScopedEnv v5("SMRAST_NO_OPT_V5", "1");
        SmConfig c = sm_config_load_from_env();
#if SMRAST_ENABLE_INTERNAL_KNOBS
        CHECK_EQ(c.discard_peels, 6u);
        CHECK_EQ(c.blend_peels, 6u);
        CHECK_EQ(c.mdi_compact_min, 8u);
#else
        CHECK_EQ(c.discard_peels, 10u);
        CHECK_EQ(c.blend_peels, 10u);
        CHECK_EQ(c.mdi_compact_min, 256u);
#endif
    }

    SUBCASE("NO_SP_OVF zeroes both overflow round budgets") {
        ScopedEnv novf("SMRAST_NO_SP_OVF", "1");
        SmConfig c = sm_config_load_from_env();
#if SMRAST_ENABLE_INTERNAL_KNOBS
        CHECK_EQ(c.sp_ovf_rounds, 0u);
        CHECK_EQ(c.sp_ovf_blend_rounds, 0u);
        CHECK_EQ(sm_compute_sp_ovf_rounds(10u, false, c), 0u);
        CHECK_EQ(sm_compute_sp_ovf_rounds(10u, true, c), 0u);
#else
        CHECK_EQ(c.sp_ovf_rounds, 4u);
        CHECK_EQ(c.sp_ovf_blend_rounds, 4u);
        CHECK_EQ(sm_compute_sp_ovf_rounds(10u, false, c), 2u);
        CHECK_EQ(sm_compute_sp_ovf_rounds(10u, true, c), 2u);
#endif
    }
}

// ============================================================================
// 3. Ring Buffer Allocators & Tile Grid Math (include/smrast_batch_plan.h)
// ============================================================================
TEST_CASE("smrast_batch_plan: tile grid and circular ring allocators") {
    SUBCASE("tile grid dimensions") {
        auto g0 = sm_compute_tile_grid(0, 1080);
        CHECK_EQ(g0.num_tiles, 0u);
        auto g1 = sm_compute_tile_grid(1920, 1080);
        CHECK_EQ(g1.tiles_x, 120u);
        CHECK_EQ(g1.tiles_y, 68u);
        CHECK_EQ(g1.num_tiles, 8160u);
        auto g2 = sm_compute_tile_grid(1, 1);
        CHECK_EQ(g2.tiles_x, 1u);
        CHECK_EQ(g2.tiles_y, 1u);
        CHECK_EQ(g2.num_tiles, 1u);
    }

    SUBCASE("slot ring allocator wraparound and bounds") {
        uint32_t cur = 0u;
        CHECK_EQ(sm_ring_alloc_slots(cur, 4u, 10u), 0u);
        CHECK_EQ(cur, 4u);
        CHECK_EQ(sm_ring_alloc_slots(cur, 5u, 10u), 4u);
        CHECK_EQ(cur, 9u);
        // 3 slots cannot fit in remaining 1 -> wraps cleanly to 0
        CHECK_EQ(sm_ring_alloc_slots(cur, 3u, 10u), 0u);
        CHECK_EQ(cur, 3u);
        // Oversized or zero requests rejected safely
        CHECK_EQ(sm_ring_alloc_slots(cur, 0u, 10u), UINT32_MAX);
        CHECK_EQ(sm_ring_alloc_slots(cur, 11u, 10u), UINT32_MAX);
    }

    SUBCASE("aligned byte ring allocator") {
        uint64_t cur = 0u;
        CHECK_EQ(sm_ring_alloc_bytes(cur, 100u, 256u, 1024u), 0ULL);
        CHECK_EQ(cur, 100ULL);
        CHECK_EQ(sm_ring_alloc_bytes(cur, 128u, 256u, 1024u), 256ULL);
        CHECK_EQ(cur, 384ULL);
        // Next aligned offset is 512; 600 bytes won't fit in [512..1024) -> wraps to 0
        CHECK_EQ(sm_ring_alloc_bytes(cur, 600u, 256u, 1024u), 0ULL);
        CHECK_EQ(cur, 600ULL);
        // Oversized request rejected safely
        CHECK_EQ(sm_ring_alloc_bytes(cur, 2048u, 256u, 1024u), UINT64_MAX);
    }
}

// ============================================================================
// 4. Pure Batch Planner Decisions (sm_plan_one_batch)
// ============================================================================
TEST_CASE("smrast_batch_plan: sm_plan_one_batch decision matrix") {
    SmConfig cfg{}; // clean default config

    SUBCASE("small single draw bypasses mega-pipe") {
        SmBatchPlanInput in{};
        in.draw_count = 1u;
        in.first_draw_tris = 12u;
        in.accum_tris = 12u;
        in.width = 1920u; in.height = 1080u;
        in.batch_has_fs = true;
        in.fine_rflags = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_LESS);
        auto d = sm_plan_one_batch(in, cfg);
        CHECK(d.is_single_small);
        CHECK_FALSE(d.use_mega_pipe);
        CHECK_FALSE(d.direct_depth_only);
        CHECK_FALSE(d.should_sort_vs);
    }

    SUBCASE("small shadow atlas depth-only batch selects direct_depth_only") {
        SmBatchPlanInput in{};
        in.draw_count = 8u;
        in.first_draw_tris = 32u;
        in.accum_tris = 256u;
        in.width = 128u; in.height = 128u; // 16384 px <= 16384
        in.batch_has_fs = false;
        in.eff_dwrite = true;
        in.has_depth_img = true;
        in.depth_img_stride_ok = true;
        in.fine_rflags = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_GREATER);
        auto d = sm_plan_one_batch(in, cfg);
        CHECK(d.direct_depth_only);
        CHECK(d.should_sort_vs);
        CHECK(d.m5_dop_ok);

        // Reference path must disable direct_depth_only
        in.is_reference_path = true;
        CHECK_FALSE(sm_plan_one_batch(in, cfg).direct_depth_only);

        // Exceeding 16384 px must disable direct_depth_only
        in.is_reference_path = false;
        in.width = 256u;
        CHECK_FALSE(sm_plan_one_batch(in, cfg).direct_depth_only);
    }

    SUBCASE("Reverse-Z EQUAL read-only discard uses 1-layer fast path with 0 overflow rounds") {
        SmBatchPlanInput in{};
        in.draw_count = 16u;
        in.accum_tris = 1024u;
        in.width = 1280u; in.height = 720u;
        in.vis_cap_px = 10ULL * 1280ULL * 720ULL;
        in.batch_has_fs = true;
        in.fs_has_discard = true;
        in.eff_dwrite = false;
        in.fine_rflags = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_EQUAL);
        auto d = sm_plan_one_batch(in, cfg);
        CHECK(d.equal_disc_1lay);
        CHECK(d.use_sp_peel);
        CHECK_EQ(d.kdp_layers, 1u);
        CHECK_EQ(d.ovf_rounds, 0u);
        CHECK_FALSE(d.m5_dop_ok);
        CHECK_FALSE(d.should_sort_vs); // EQUAL is not strict inequality
    }

    SUBCASE("Standard alpha-test discard uses 10-layer sp_peel + 2 overflow rounds (30 lossless layers)") {
        SmBatchPlanInput in{};
        in.draw_count = 16u;
        in.accum_tris = 4096u;
        in.width = 1280u; in.height = 720u;
        in.vis_cap_px = 10ULL * 1280ULL * 720ULL;
        in.batch_has_fs = true;
        in.fs_has_discard = true;
        in.eff_dwrite = true;
        in.fine_rflags = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_GREATER);
        auto d = sm_plan_one_batch(in, cfg);
        CHECK_FALSE(d.equal_disc_1lay);
        CHECK(d.use_sp_peel);
        CHECK_EQ(d.kdp_layers, 10u);
        CHECK_EQ(d.ovf_rounds, 2u);
        CHECK(d.m5_dop_ok);
        CHECK(d.should_sort_vs);
    }

    SUBCASE("fine state compatibility check masks non-Fine bits cleanly") {
        uint32_t fA = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_LESS) | SM_RFLAG_CULL_BACK;
        uint32_t fB = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_LESS) | SM_RFLAG_CULL_FRONT;
        // Cull bits differ, Fine key bits match -> compatible
        CHECK(sm_fine_state_compatible(fA, 0u, 0.0f, 1.0f, fB, 0u, 0.0f, 1.0f));
        // Depth op differs -> incompatible
        uint32_t fC = SM_RFLAG_DEPTH_TEST | sm_rflag_encode_depth_op(SM_CMP_GREATER);
        CHECK_FALSE(sm_fine_state_compatible(fA, 0u, 0.0f, 1.0f, fC, 0u, 0.0f, 1.0f));
        // Depth bounds differ -> incompatible
        CHECK_FALSE(sm_fine_state_compatible(fA, 0u, 0.0f, 1.0f, fB, 0u, 0.1f, 1.0f));
    }
}

// ============================================================================
// 5. SPIR-V Fragment Semantic Analyzer & Dual-Pipeline Dispatch (smrast_dispatch)
// ============================================================================
TEST_CASE("smrast_dispatch: SPIR-V fragment analyzer and safety fallback rules") {
    SUBCASE("empty or malformed SPIR-V fails safely without crashing") {
        std::vector<uint32_t> empty;
        auto s0 = sm_analyze_fragment_spirv(empty);
        CHECK_FALSE(s0.has_discard);
        CHECK_FALSE(s0.has_side_effects());

        std::vector<uint32_t> bad_magic = {0xDEADBEEFu, 0, 0, 0, 0};
        auto s1 = sm_analyze_fragment_spirv(bad_magic);
        CHECK_FALSE(s1.has_side_effects());

        // Truncated instruction word count = 0 must terminate cleanly
        std::vector<uint32_t> trunc = {0x07230203u, 0x00010500u, 0u, 10u, 0u, 0u};
        auto s2 = sm_analyze_fragment_spirv(trunc);
        CHECK_FALSE(s2.has_side_effects());
    }

    SUBCASE("detects OpKill, OpImageWrite, OpAtomicIAdd, and EarlyFragmentTests") {
        SpvBuilder b;
        // OpExecutionMode %main EarlyFragmentTests (9)
        b.emit(16, {1u, 9u});
        // OpKill (252)
        b.emit(252, {});
        // OpImageWrite (99)
        b.emit(99, {2u, 3u, 4u});
        // OpAtomicIAdd (234)
        b.emit(234, {5u, 6u, 7u, 8u, 9u, 10u});
        auto sem = sm_analyze_fragment_spirv(b.words);
        CHECK(sem.has_early_fragment_tests);
        CHECK(sem.has_discard);
        CHECK(sem.has_storage_image_write);
        CHECK(sem.has_atomic_ops);
        CHECK(sem.has_side_effects());
    }

    SUBCASE("dispatch forces Reference Path when side effects or interlock present") {
        SmDrawDispatchInput st{};
        st.has_fs = true;
        st.depth_ordered_op = true;
        st.total_tris = 128u;
        st.fs_sem.has_storage_image_write = true;

        auto dec = sm_evaluate_draw_dispatch(st, SmRasterPathMode::AUTO);
        CHECK(dec.use_reference_path);
        CHECK_FALSE(dec.allow_mega_batch);
        CHECK_EQ((uint32_t)dec.reason, (uint32_t)SmDispatchFallbackReason::FRAGMENT_SIDE_EFFECTS);

        // Interlock maps to FRAGMENT_INTERLOCK and disables Hi-Z
        st.fs_sem.has_fragment_interlock = true;
        auto dec_il = sm_evaluate_draw_dispatch(st, SmRasterPathMode::AUTO);
        CHECK(dec_il.use_reference_path);
        CHECK_FALSE(dec_il.allow_hiz_cull);
        CHECK_EQ((uint32_t)dec_il.reason, (uint32_t)SmDispatchFallbackReason::FRAGMENT_INTERLOCK);

        // Clean opaque draw with ordered depth uses Optimized Path
        st.fs_sem.has_storage_image_write = false;
        st.fs_sem.has_fragment_interlock = false;
        auto dec_ok = sm_evaluate_draw_dispatch(st, SmRasterPathMode::AUTO);
        CHECK_FALSE(dec_ok.use_reference_path);
        CHECK(dec_ok.allow_mega_batch);
        CHECK_EQ((uint32_t)dec_ok.reason, (uint32_t)SmDispatchFallbackReason::NONE);

        // Forced REFERENCE always forces reference path
        auto dec_ref = sm_evaluate_draw_dispatch(st, SmRasterPathMode::REFERENCE);
        CHECK(dec_ref.use_reference_path);
        CHECK_EQ((uint32_t)dec_ref.reason, (uint32_t)SmDispatchFallbackReason::FORCED_REFERENCE);
    }
}

// ============================================================================
// 6. Pure Draw Flag Builder (sm_build_draw_flags)
// ============================================================================
TEST_CASE("smrast_batch_plan: sm_build_draw_flags bit-exact matrix") {
    SUBCASE("basic opaque reverse-Z draw with D32 float depth bias and MSAA 4x") {
        SmDrawFlagInput in{};
        in.cull_back = true;
        in.front_cw = true;
        in.depth_test = true;
        in.has_depth_img = true;
        in.depth_op = SM_CMP_GREATER;
        in.bin_topo_code = 0u;
        in.depth_clip = false;
        in.depth_bias_active = true;
        in.dbias_repr = SmDepthBiasReprKind::LEAST_REP_FORMAT;
        in.depth_fmt = SmDepthFormatKind::FLOAT32;
        in.use_prebin_hiz = true;
        in.depth_bounds_en = true;
        in.pass_msaa = 4u;
        in.pass_msaa_2x = false;

        auto out = sm_build_draw_flags(in);
        CHECK((out.rflags & SM_RFLAG_CULL_BACK) != 0u);
        CHECK((out.rflags & SM_RFLAG_CULL_FRONT) == 0u);
        CHECK((out.rflags & SM_RFLAG_FRONT_CW) != 0u);
        CHECK(sm_rflag_has_depth_test(out.rflags));
        CHECK_EQ(sm_rflag_depth_op(out.rflags), SM_CMP_GREATER);
        CHECK((out.rflags & SM_RFLAG_NO_DEPTH_CLIP) != 0u);
        CHECK((out.rflags & SM_RFLAG_DEPTH_BIAS) != 0u);
        CHECK((out.rflags & SM_RFLAG_DBIAS_D32_FLOAT) != 0u);
        CHECK((out.rflags & SM_RFLAG_DBIAS_D16_UNORM) == 0u);
        CHECK((out.rflags & SM_RFLAG_USE_PREBIN_HIZ) != 0u);
        CHECK((out.rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u);
        CHECK(sm_rflag_has_msaa(out.rflags));
        CHECK_FALSE(sm_rflag_is_msaa_2x(out.rflags));
        CHECK((out.rflags2 & SM_BIN_F2_DEPTH_BOUNDS_EN) != 0u);
        CHECK_EQ(out.fine_rflags2, 0u);
    }

    SUBCASE("stencil dfail suppresses early depth test bit; FORCE_UNORM D16 vs FLOAT dbias") {
        SmDrawFlagInput in{};
        in.depth_test = true;
        in.needs_stencil_dfail = true;
        in.has_depth_img = true;
        in.depth_bias_active = true;
        in.dbias_repr = SmDepthBiasReprKind::FORCE_UNORM;
        in.depth_fmt = SmDepthFormatKind::UNORM16;
        in.pass_msaa = 2u;
        in.pass_msaa_2x = true;

        auto out = sm_build_draw_flags(in);
        CHECK_FALSE(sm_rflag_has_depth_test(out.rflags));
        CHECK_EQ(out.rflags & SM_RFLAG_DBIAS_REP_FLOAT, SM_RFLAG_DBIAS_D16_UNORM);
        CHECK(sm_rflag_is_msaa_2x(out.rflags));

        in.dbias_repr = SmDepthBiasReprKind::FLOAT;
        auto out_f = sm_build_draw_flags(in);
        CHECK_EQ(out_f.rflags & SM_RFLAG_DBIAS_REP_FLOAT, SM_RFLAG_DBIAS_REP_FLOAT);
    }

    SUBCASE("bin flags2 clip/cull distances, late-Z, topology bit3, lines, conservative raster") {
        SmDrawFlagInput in{};
        in.bin_topo_code = 10u; // bit3=1, low3=2
        in.last_provoking_vertex = true;
        in.indexed = true;
        in.prim_restart = true;
        in.vs_writes_clip_dist = true;
        in.vs_clip_count = 4u;
        in.vs_writes_cull_dist = true;
        in.vs_cull_count = 2u;
        in.use_late_z = true;
        in.blend_peel = true;
        in.poly_non_fill = true;
        in.poly_is_line = true;
        in.gs_or_mesh_prim_id = true;
        in.is_line_draw = true;
        in.line_mode = 2u;
        in.line_stipple_en = true;
        in.cons_pad = 3u;

        auto out = sm_build_draw_flags(in);
        CHECK_EQ((out.rflags & SM_RFLAG_TOPO_MASK) >> SM_RFLAG_TOPO_SHIFT, 2u);
        CHECK((out.rflags2 & SM_BIN_F2_TOPO_BIT3) != 0u);
        CHECK((out.rflags2 & SM_BIN_F2_LAST_PV) != 0u);
        CHECK((out.rflags2 & SM_BIN_F2_PRIM_RESTART) != 0u);
        CHECK((out.rflags2 & SM_BIN_F2_HAS_CLIP_DIST) != 0u);
        CHECK_EQ((out.rflags2 >> SM_BIN_F2_CLIP_CNT_SHIFT) & 7u, 3u); // count-1
        CHECK((out.rflags2 & SM_BIN_F2_HAS_CULL_DIST) != 0u);
        CHECK_EQ((out.rflags2 >> SM_BIN_F2_CULL_CNT_SHIFT) & 7u, 1u); // count-1
        CHECK((out.rflags2 & SM_BIN_F2_LATE_Z) != 0u);
        CHECK((out.rflags2 & SM_BIN_F2_NO_CURAST_BYPASS) != 0u);
        CHECK((out.rflags2 & SM_BIN_F2_POLY_LINE) != 0u);
        CHECK((out.rflags2 & SM_BIN_F2_GS_PRIM_ID) != 0u);
        CHECK_EQ((out.rflags2 >> SM_BIN_F2_LINE_MODE_SHIFT) & 3u, 2u);
        CHECK((out.rflags2 & SM_BIN_F2_LINE_STIPPLE_EN) != 0u);
        CHECK_EQ((out.rflags2 >> SM_BIN_F2_CONS_PAD_SHIFT) & 3u, 3u);
        CHECK_EQ(out.fine_rflags2, SM_FINE_F2_LATE_Z);
    }
}

// ============================================================================
// 7. Cross-Vendor Capability Probe & Profile Matrix (smrast_caps)
// ============================================================================
TEST_CASE("smrast_caps: vendor classification, queue selection, and profile matrix") {
    SUBCASE("vendor classification across NVIDIA, AMD, Intel, and Generic") {
        CHECK(sm_classify_vendor(0x10DEu, "NVIDIA H20") == SmVendorClass::NVIDIA_HOPPER);
        CHECK(sm_classify_vendor(0x10DEu, "NVIDIA H100 80GB HBM3") == SmVendorClass::NVIDIA_HOPPER);
        CHECK(sm_classify_vendor(0x10DEu, "NVIDIA H200") == SmVendorClass::NVIDIA_HOPPER);
        CHECK(sm_classify_vendor(0x10DEu, "NVIDIA GeForce RTX 5090") == SmVendorClass::NVIDIA_GENERIC);
        CHECK(sm_classify_vendor(0x1002u, "AMD Instinct MI300X") == SmVendorClass::AMD_CDNA);
        CHECK(sm_classify_vendor(0x1002u, "AMD Radeon RX 7900 XTX") == SmVendorClass::AMD_RDNA);
        CHECK(sm_classify_vendor(0x8086u, "Intel(R) Arc(tm) A770") == SmVendorClass::INTEL_ARC);
        CHECK(sm_classify_vendor(0x9999u, "Unknown Accelerator") == SmVendorClass::GENERIC);
        CHECK_EQ(std::string(sm_vendor_class_name(SmVendorClass::NVIDIA_HOPPER)), "nvidia-hopper");
        CHECK_EQ(std::string(sm_vendor_class_name(SmVendorClass::AMD_CDNA)), "amd-cdna");
    }

    SUBCASE("queue family selection prefers dedicated compute and honors valid forced override") {
        SmQueueFamilyDesc qfs[3] = {
            {0x01u | 0x02u | 0x08u, 16u}, // QF 0: Graphics+Compute+Sparse
            {0x04u, 2u},                  // QF 1: Transfer only
            {0x02u | 0x08u, 8u},          // QF 2: Dedicated Compute+Sparse
        };
        auto sel_auto = sm_select_compute_queue_family(qfs, 3u, -1);
        CHECK_EQ(sel_auto.compute_qf, 2u);
        CHECK_EQ(sel_auto.compute_qcount, 8u);
        CHECK(sel_auto.compute_qf_is_dedicated);
        CHECK(sel_auto.has_sparse_binding);

        // Forced QF 0 (valid compute) overrides dedicated preference
        auto sel_f0 = sm_select_compute_queue_family(qfs, 3u, 0);
        CHECK_EQ(sel_f0.compute_qf, 0u);
        CHECK_FALSE(sel_f0.compute_qf_is_dedicated);

        // Forced QF 1 (transfer-only, no compute bit) falls back safely to auto
        auto sel_f1 = sm_select_compute_queue_family(qfs, 3u, 1);
        CHECK_EQ(sel_f1.compute_qf, 2u);
        CHECK(sel_f1.compute_qf_is_dedicated);
    }

    SUBCASE("auto profile selection and capability gating across GPU classes") {
        SmConfig cfg{};
        SmDeviceCapabilities caps{};
        caps.has_buffer_device_address = true;
        caps.has_descriptor_indexing = true;
        caps.has_runtime_descriptor_array = true;
        caps.has_nonuniform_indexing = true;

        // H20 vs H100 vs H200
        caps.vendor_id = 0x10DEu;
        caps.raw_device_name = "NVIDIA H20";
        caps.vendor_class = sm_classify_vendor(caps.vendor_id, caps.raw_device_name);
        caps.subgroup_size = 32u;
        auto p_h20 = sm_build_backend_profile(caps, cfg);
        CHECK_EQ(p_h20.profile_name, "nvidia-h20");
        CHECK_EQ(p_h20.persistent_wgs, 312u);
        CHECK(p_h20.disable_bar1_hvv);
        CHECK(p_h20.enable_hopper_gcc_wa);
        CHECK(p_h20.enable_wave64_elect_sanitizer);
        CHECK(p_h20.enable_bda);
        CHECK(p_h20.enable_bindless);

        caps.raw_device_name = "NVIDIA H200";
        auto p_h200 = sm_build_backend_profile(caps, cfg);
        CHECK_EQ(p_h200.profile_name, "nvidia-h100");
        CHECK_EQ(p_h200.persistent_wgs, 528u);

        // AMD MI300X native Wave64 disables Warp32 ITS sanitizer
        caps.vendor_id = 0x1002u;
        caps.raw_device_name = "AMD Instinct MI300X";
        caps.vendor_class = sm_classify_vendor(caps.vendor_id, caps.raw_device_name);
        caps.subgroup_size = 64u;
        auto p_mi = sm_build_backend_profile(caps, cfg);
        CHECK_EQ(p_mi.profile_name, "amd-mi300x");
        CHECK_EQ(p_mi.persistent_wgs, 304u);
        CHECK_FALSE(p_mi.disable_bar1_hvv);
        CHECK_FALSE(p_mi.enable_hopper_gcc_wa);
        CHECK_FALSE(p_mi.enable_wave64_elect_sanitizer);

        // Missing BDA disables BOTH BDA and bindless
        caps.has_buffer_device_address = false;
        auto p_nobda = sm_build_backend_profile(caps, cfg);
        CHECK_FALSE(p_nobda.enable_bda);
        CHECK_FALSE(p_nobda.enable_bindless);

        // Missing nonuniform indexing disables bindless while keeping BDA
        caps.has_buffer_device_address = true;
        caps.has_nonuniform_indexing = false;
        auto p_nobl = sm_build_backend_profile(caps, cfg);
        CHECK(p_nobl.enable_bda);
        CHECK_FALSE(p_nobl.enable_bindless);

        // Explicit config overrides
        cfg.profile = "rtx";
        cfg.persistent_wgs = 192u;
        cfg.no_persistent = true;
        auto p_ov = sm_build_backend_profile(caps, cfg);
        CHECK_EQ(p_ov.profile_name, "nvidia-rtx");
        CHECK_EQ(p_ov.persistent_wgs, 192u);
        CHECK_FALSE(p_ov.enable_persistent_ws);
        CHECK_EQ(p_ov.default_pers_mask, 0u);
    }
}

// ============================================================================
// 8. Pure SPIR-V Binary IR Passes & Reflection (smrast_spirv_ir)
// ============================================================================
TEST_CASE("smrast_spirv_ir: binary IR transforms, BuiltIn reflection, and fail-closed gates") {
    SUBCASE("malformed and truncated streams fail closed safely") {
        std::vector<uint32_t> empty;
        CHECK_FALSE(sm_spirv_validate_stream(empty));
        CHECK_FALSE(sm_spirv_reflect_builtins(empty).valid);
        CHECK_FALSE(sm_spirv_vs_fused_quad_safe(empty));
        CHECK_EQ(sm_spirv_nop_color_output_stores(empty, true, 0u, 8u, true), 0u);

        std::vector<uint32_t> bad_wc = {SM_SPIRV_MAGIC, 0x00010500u, 0u, 16u, 0u, (10u << 16u) | 17u};
        CHECK_FALSE(sm_spirv_validate_stream(bad_wc));
        CHECK_FALSE(sm_spirv_reflect_builtins(bad_wc).valid);
        sm_strip_explicit_lod_bias(bad_wc); // must not crash
        sm_sink_op_sampled_image(bad_wc);   // must not crash
    }

    SUBCASE("sm_spirv_reflect_builtins ignores unused gl_PerVertex members and detects accessed Clip/Cull") {
        SpvBuilder b;
        // %1 = void, %2 = func(), %3 = float, %4 = vec4, %5 = uint, %6 = const 0, %7 = const 1, %8 = const 2, %9 = const 3, %10 = const 4
        b.emit(19, {1u});               // OpTypeVoid
        b.emit(33, {2u, 1u});           // OpTypeFunction
        b.emit(22, {3u, 32u});          // OpTypeFloat 32
        b.emit(23, {4u, 3u, 4u});       // OpTypeVector float 4
        b.emit(21, {5u, 32u, 0u});      // OpTypeInt 32 0
        b.emit(43, {5u, 6u, 0u});       // const 0
        b.emit(43, {5u, 7u, 1u});       // const 1
        b.emit(43, {5u, 8u, 2u});       // const 2
        b.emit(43, {5u, 9u, 3u});       // const 3
        b.emit(43, {5u, 10u, 4u});      // const 4
        b.emit(28, {11u, 3u, 10u});     // %11 = float[4]
        b.emit(28, {12u, 3u, 8u});      // %12 = float[2]
        b.emit(30, {13u, 4u, 3u, 11u, 12u}); // %13 = struct gl_PerVertex { vec4 Pos, float PointSize, float Clip[4], float Cull[2] }
        b.emit(72, {13u, 0u, 11u, 0u}); // MemberDecorate Position
        b.emit(72, {13u, 1u, 11u, 1u}); // MemberDecorate PointSize
        b.emit(72, {13u, 2u, 11u, 3u}); // MemberDecorate ClipDistance
        b.emit(72, {13u, 3u, 11u, 4u}); // MemberDecorate CullDistance
        b.emit(32, {14u, 3u, 13u});     // ptr Output gl_PerVertex
        b.emit(32, {15u, 3u, 4u});      // ptr Output vec4
        b.emit(32, {16u, 3u, 3u});      // ptr Output float
        b.emit(59, {14u, 17u, 3u});     // %17 = OpVariable Output gl_PerVertex

        // Function accessing ONLY member 0 (Position)
        b.emit(54, {1u, 20u, 0u, 2u});  // OpFunction
        b.emit(248, {21u});             // OpLabel
        b.emit(65, {15u, 22u, 17u, 6u});// OpAccessChain %17[0] (Position)
        b.emit(253, {});                // OpReturn
        b.emit(56, {});                 // OpFunctionEnd

        auto bi0 = sm_spirv_reflect_builtins(b.words);
        CHECK(bi0.valid);
        CHECK_FALSE(bi0.uses_point_size);
        CHECK_FALSE(bi0.uses_clip_distance);
        CHECK_FALSE(bi0.uses_cull_distance);
        CHECK_EQ(bi0.clip_distance_len, 0u);
        CHECK_EQ(bi0.cull_distance_len, 0u);
        CHECK_FALSE(bi0.uses_push_constant);

        // Now append a second function accessing ClipDistance (member 2) & CullDistance (member 3)
        b.emit(54, {1u, 30u, 0u, 2u});
        b.emit(248, {31u});
        b.emit(65, {16u, 32u, 17u, 8u, 6u}); // %17[2][0] -> ClipDistance[4]
        b.emit(65, {16u, 33u, 17u, 9u, 6u}); // %17[3][0] -> CullDistance[2]
        b.emit(253, {});
        b.emit(56, {});

        auto bi1 = sm_spirv_reflect_builtins(b.words);
        CHECK(bi1.valid);
        CHECK_FALSE(bi1.uses_point_size);
        CHECK(bi1.uses_clip_distance);
        CHECK(bi1.uses_cull_distance);
        CHECK_EQ(bi1.clip_distance_len, 4u);
        CHECK_EQ(bi1.cull_distance_len, 2u);
    }

    SUBCASE("sm_spirv_reflect_builtins distinguishes GS Input PrimitiveId vs Output PrimitiveId & detects Interlock/Push") {
        SpvBuilder b;
        b.emit(19, {1u});
        b.emit(33, {2u, 1u});
        b.emit(21, {3u, 32u, 1u});      // int
        b.emit(32, {4u, 1u, 3u});       // ptr Input int
        b.emit(32, {5u, 3u, 3u});       // ptr Output int
        b.emit(32, {6u, 9u, 3u});       // ptr PushConstant int
        b.emit(71, {10u, 11u, 7u});     // Decorate %10 BuiltIn PrimitiveId
        b.emit(71, {11u, 11u, 7u});     // Decorate %11 BuiltIn PrimitiveId
        b.emit(59, {4u, 10u, 1u});      // %10 = Input PrimitiveId (gl_PrimitiveIDIn)
        b.emit(59, {5u, 11u, 3u});      // %11 = Output PrimitiveId (gl_PrimitiveID)
        b.emit(59, {6u, 12u, 9u});      // %12 = PushConstant
        b.emit(54, {1u, 20u, 0u, 2u});
        b.emit(248, {21u});
        b.emit(61, {3u, 22u, 10u});     // OpLoad %10 (Input only!)
        b.emit(5364, {});               // OpBeginInvocationInterlockEXT
        b.emit(253, {});
        b.emit(56, {});

        auto bi_in = sm_spirv_reflect_builtins(b.words);
        CHECK(bi_in.uses_primitive_id);
        CHECK_FALSE(bi_in.writes_primitive_id);
        CHECK(bi_in.uses_push_constant);
        CHECK(bi_in.uses_invocation_interlock);

        // Now write Output %11 in another function
        b.emit(54, {1u, 30u, 0u, 2u});
        b.emit(248, {31u});
        b.emit(62, {11u, 22u});         // OpStore %11
        b.emit(253, {});
        b.emit(56, {});
        auto bi_out = sm_spirv_reflect_builtins(b.words);
        CHECK(bi_out.writes_primitive_id);
    }

    SUBCASE("sm_strip_explicit_lod_bias strips Bias bit from ExplicitLod only") {
        SpvBuilder b;
        // OpImageSampleExplicitLod (88): %res_ty %res %sampled %coord ImageOperands=0x3 (Bias|Lod) %bias %lod
        b.emit(88, {1u, 2u, 3u, 4u, 0x3u, 5u, 6u});
        // OpImageSampleImplicitLod (87): %res_ty %res %sampled %coord ImageOperands=0x1 (Bias) %bias
        b.emit(87, {1u, 7u, 3u, 4u, 0x1u, 5u});
        sm_strip_explicit_lod_bias(b.words);
        CHECK(sm_spirv_validate_stream(b.words));
        // First instruction should have wc=7 (dropped %bias), mask=0x2 (Lod), operand=%6
        CHECK_EQ(b.words[5] >> 16, 7u);
        CHECK_EQ(b.words[5] & 0xFFFFu, 88u);
        CHECK_EQ(b.words[10], 0x2u);
        CHECK_EQ(b.words[11], 6u);
        // Second instruction (ImplicitLod) must keep Bias=0x1 intact
        CHECK_EQ(b.words[12] & 0xFFFFu, 87u);
        CHECK_EQ(b.words[17], 0x1u);
    }

    SUBCASE("sm_parse_spv_local_size_raw resolves LocalSizeId with SpecConstant overrides") {
        SpvBuilder b;
        b.emit(71, {10u, 1u, 0u}); // SpecId 0 on %10
        b.emit(71, {11u, 1u, 1u}); // SpecId 1 on %11
        b.emit(50, {1u, 10u, 8u}); // OpSpecConstant %10 = default 8
        b.emit(50, {1u, 11u, 4u}); // OpSpecConstant %11 = default 4
        b.emit(43, {1u, 12u, 1u}); // OpConstant %12 = 1
        b.emit(331, {2u, 38u, 10u, 11u, 12u}); // OpExecutionModeId LocalSizeId %10 %11 %12

        uint32_t lx = 1u, ly = 1u, lz = 1u;
        sm_parse_spv_local_size_raw(b.words, nullptr, 0u, nullptr, 0u, lx, ly, lz);
        CHECK_EQ(lx, 8u); CHECK_EQ(ly, 4u); CHECK_EQ(lz, 1u);

        uint32_t spec_vals[2] = {32u, 2u};
        SmSpirvSpecMapEntry entries[2] = {{0u, 0u, 4u}, {1u, 4u, 4u}};
        sm_parse_spv_local_size_raw(b.words, entries, 2u, spec_vals, sizeof(spec_vals), lx, ly, lz);
        CHECK_EQ(lx, 32u); CHECK_EQ(ly, 2u); CHECK_EQ(lz, 1u);
    }

    SUBCASE("sm_spirv_nop_color_output_stores slices dead MRT and alpha-test while preserving BuiltIns") {
        SpvBuilder b;
        b.emit(22, {3u, 32u});      // float
        b.emit(23, {4u, 3u, 4u});   // vec4
        b.emit(32, {5u, 3u, 4u});   // ptr Output vec4
        b.emit(32, {6u, 3u, 3u});   // ptr Output float
        b.emit(71, {10u, 30u, 0u}); // %10 Location 0 (active)
        b.emit(71, {11u, 30u, 1u}); // %11 Location 1 (dead MRT)
        b.emit(71, {12u, 11u, 22u});// %12 BuiltIn FragDepth
        b.emit(59, {5u, 10u, 3u});  // %10 Output vec4
        b.emit(59, {5u, 11u, 3u});  // %11 Output vec4
        b.emit(59, {6u, 12u, 3u});  // %12 Output float (BuiltIn)
        b.emit(62, {10u, 20u});     // OpStore %10
        b.emit(62, {11u, 21u});     // OpStore %11
        b.emit(62, {12u, 22u});     // OpStore %12 (FragDepth)
        b.emit(252, {});            // OpKill

        // Dead-MRT slice with only Location 0 active (mask = 0x1): should NOP only store to %11
        std::vector<uint32_t> spv_mrt = b.words;
        CHECK_EQ(sm_spirv_nop_color_output_stores(spv_mrt, false, 0x1u, 8u, false), 1u);
        CHECK(sm_spirv_validate_stream(spv_mrt));

        // Alpha-test slice (all_color_outputs=true, require_kill=true): should NOP stores to %10 and %11, NOT %12
        std::vector<uint32_t> spv_m5 = b.words;
        CHECK_EQ(sm_spirv_nop_color_output_stores(spv_m5, true, 0u, 8u, true), 2u);
        CHECK(sm_spirv_validate_stream(spv_m5));

        // Fail-closed: if %11 is OpLoad-ed, neither pass may strip its store
        b.emit(61, {4u, 25u, 11u}); // OpLoad %11
        std::vector<uint32_t> spv_safe = b.words;
        CHECK_EQ(sm_spirv_nop_color_output_stores(spv_safe, false, 0x1u, 8u, false), 0u);
    }

    SUBCASE("sm_spirv_vs_fused_quad_safe rejects texture reads and side effects") {
        SpvBuilder pure_vs;
        pure_vs.emit(19, {1u});
        pure_vs.emit(253, {});
        CHECK(sm_spirv_vs_fused_quad_safe(pure_vs.words));

        SpvBuilder tex_vs = pure_vs;
        tex_vs.emit(88, {1u, 2u, 3u, 4u}); // OpImageSampleExplicitLod
        CHECK_FALSE(sm_spirv_vs_fused_quad_safe(tex_vs.words));

        SpvBuilder atomic_vs = pure_vs;
        atomic_vs.emit(234, {1u, 2u, 3u, 4u, 5u, 6u}); // OpAtomicIAdd
        CHECK_FALSE(sm_spirv_vs_fused_quad_safe(atomic_vs.words));
    }

    SUBCASE("sm_spirv_has_op_array_length detects OpArrayLength (68) and fails closed on invalid input") {
        std::vector<uint32_t> empty;
        CHECK(sm_spirv_has_op_array_length(empty)); // fail-closed

        SpvBuilder clean;
        clean.emit(sm_spv::OpTypeVoid, {1u});
        clean.emit(253, {});
        CHECK_FALSE(sm_spirv_has_op_array_length(clean.words));

        // Opcode 268 is OpGroupSMin, NOT OpArrayLength (68)
        SpvBuilder not_len = clean;
        not_len.emit(268, {2u, 3u, 4u, 0u});
        CHECK_FALSE(sm_spirv_has_op_array_length(not_len.words));

        SpvBuilder with_len = clean;
        with_len.emit(sm_spv::OpArrayLength, {2u, 3u, 4u, 0u});
        CHECK(sm_spirv_has_op_array_length(with_len.words));
    }

    SUBCASE("sm_reflect_xfb_spirv extracts Position + varying XFB layout and strides") {
        SpvBuilder b;
        b.emit(16, {1u, 11u});          // OpExecutionMode %1 Xfb (11)
        b.emit(22, {3u, 32u});          // float
        b.emit(23, {4u, 3u, 4u});       // vec4
        b.emit(23, {5u, 3u, 3u});       // vec3
        b.emit(30, {6u, 4u});           // struct gl_PerVertex { vec4 Position }
        b.emit(72, {6u, 0u, 11u, 0u});  // MemberDecorate Position
        b.emit(72, {6u, 0u, 35u, 0u});  // MemberDecorate Offset 0
        b.emit(72, {6u, 0u, 36u, 0u});  // MemberDecorate XfbBuffer 0
        b.emit(72, {6u, 0u, 37u, 32u}); // MemberDecorate XfbStride 32
        b.emit(32, {7u, 3u, 6u});       // ptr Output gl_PerVertex
        b.emit(32, {8u, 3u, 5u});       // ptr Output vec3
        b.emit(71, {11u, 30u, 2u});     // Location 2
        b.emit(71, {11u, 31u, 1u});     // Component 1
        b.emit(71, {11u, 35u, 16u});    // Offset 16
        b.emit(71, {11u, 36u, 0u});     // XfbBuffer 0
        b.emit(71, {11u, 37u, 32u});    // XfbStride 32
        b.emit(59, {7u, 10u, 3u});      // %10 gl_PerVertex
        b.emit(59, {8u, 11u, 3u});      // %11 varying loc=2

        std::vector<SmXfbAttr> attrs;
        uint32_t strides[4] = {0, 0, 0, 0};
        CHECK(sm_reflect_xfb_spirv(b.words, attrs, strides));
        CHECK_EQ(attrs.size(), 2u);
        CHECK_EQ(strides[0], 32u);
        CHECK_EQ(strides[1], 0u);
        bool saw_pos = false, saw_var = false;
        for (const auto& a : attrs) {
            if (a.src_vec4 == 0u) {
                saw_pos = true;
                CHECK_EQ(a.dst_buf, 0u);
                CHECK_EQ(a.n_comps, 4u);
                CHECK_EQ(a.dst_off, 0u);
            } else if (a.src_vec4 == 3u) { // 1 + loc(2)
                saw_var = true;
                CHECK_EQ(a.src_comp, 1u);
                CHECK_EQ(a.dst_buf, 0u);
                CHECK_EQ(a.n_comps, 3u);
                CHECK_EQ(a.dst_off, 16u);
            }
        }
        CHECK(saw_pos);
        CHECK(saw_var);

        // Without OpExecutionMode Xfb, must return false
        SpvBuilder no_xfb;
        no_xfb.emit(22, {3u, 32u});
        CHECK_FALSE(sm_reflect_xfb_spirv(no_xfb.words, attrs, strides));
    }

    SUBCASE("sm_sink_op_sampled_image sinks cross-block OpSampledImage into consumer block") {
        SpvBuilder b;
        b.emit(19, {1u});               // void
        b.emit(33, {2u, 1u});           // func()
        b.emit(54, {1u, 10u, 0u, 2u});  // OpFunction
        b.emit(248, {11u});             // OpLabel %11 (producer block)
        b.emit(86, {3u, 15u, 4u, 5u});  // OpSampledImage %15 in block %11
        b.emit(249, {12u});             // OpBranch %12
        b.emit(248, {12u});             // OpLabel %12 (consumer block)
        b.emit(88, {6u, 16u, 15u, 7u}); // OpImageSampleExplicitLod using %15 in block %12
        b.emit(253, {});                // OpReturn
        b.emit(56, {});                 // OpFunctionEnd

        sm_sink_op_sampled_image(b.words);
        CHECK(sm_spirv_validate_stream(b.words));
        // Verify OpSampledImage (86) now appears AFTER OpLabel %12 and BEFORE OpImageSampleExplicitLod (88)
        size_t pos_lbl12 = 0u, pos_si = 0u, pos_sample = 0u;
        for (size_t p = 5u; p < b.words.size(); ) {
            uint32_t wc = b.words[p] >> 16, op = b.words[p] & 0xFFFFu;
            if (op == 248u && b.words[p + 1] == 12u) pos_lbl12 = p;
            if (op == 86u) pos_si = p;
            if (op == 88u) pos_sample = p;
            p += wc;
        }
        CHECK(pos_lbl12 > 0u);
        CHECK(pos_si > pos_lbl12);
        CHECK(pos_si < pos_sample);
    }

    SUBCASE("sm_lower_wave_a4_spirv strips SPV_KHR_expect_assume cleanly") {
        SpvBuilder b;
        b.emit(17, {5629u}); // OpCapability ExpectAssumeKHR
        // OpExtension "SPV_KHR_expect_assume" (22 bytes + NUL = 6 uint32 words)
        const char ext_str[] = "SPV_KHR_expect_assume";
        uint32_t ext_words[6] = {};
        std::memcpy(ext_words, ext_str, sizeof(ext_str));
        b.emit(10, {ext_words[0], ext_words[1], ext_words[2], ext_words[3], ext_words[4], ext_words[5]});
        b.emit(19, {1u});
        b.emit(33, {2u, 1u});
        b.emit(54, {1u, 10u, 0u, 2u});
        b.emit(248, {11u});
        b.emit(5630, {12u}); // OpAssumeTrueKHR %12
        b.emit(253, {});
        b.emit(56, {});

        CHECK(sm_lower_wave_a4_spirv(b.words, SM_A4_LOWER_EXPECT_ASSUME));
        CHECK(sm_spirv_validate_stream(b.words));
        // Verify neither ExpectAssumeKHR capability nor OpAssumeTrueKHR remains
        for (size_t p = 5u; p < b.words.size(); ) {
            uint32_t wc = b.words[p] >> 16, op = b.words[p] & 0xFFFFu;
            CHECK(op != 5630u);
            if (op == 17u) CHECK(b.words[p + 1] != 5629u);
            p += wc;
        }
    }
}

// ============================================================================
// 9. Expanded SmConfig Coverage (Caps, SPIR-V, Hopper PTX)
// ============================================================================
TEST_CASE("smrast_config: caps, SPIR-V, and Hopper PTX centralized overrides") {
    ScopedEnv e1("SMRAST_PROFILE", "mi300x");
    ScopedEnv e2("SMRAST_FORCE_COMPUTE_QF", "3");
    ScopedEnv e3("SMRAST_DISABLE_BDA", "1");
    ScopedEnv e4("SMRAST_NO_BINDLESS", "1");
    ScopedEnv e5("SMRAST_HOPPER_PTX", "0");
    ScopedEnv e6("SMRAST_CURAST_MAX_PX", "500");         // clamped to 256
    ScopedEnv e7("SMRAST_HOPPER_FINE_CTA_MULT", "99");   // clamped to 8
    ScopedEnv e8("SMRAST_NO_DEAD_MRT_SLICE", "1");
    ScopedEnv e9("SMRAST_NO_RT", "1");

    SmConfig c = sm_config_load_from_env();
    CHECK_EQ(c.profile, "mi300x");
    CHECK_EQ(c.force_compute_qf, 3);
    CHECK(c.disable_bda);
    CHECK(c.disable_bindless);
    CHECK_EQ(c.hopper_ptx, "0");
    CHECK(c.no_rt);
#if SMRAST_ENABLE_INTERNAL_KNOBS
    CHECK_EQ(c.curast_max_px, 256u);
    CHECK_EQ(c.hopper_fine_cta_mult, 8);
    CHECK(c.no_dead_mrt_slice);
#else
    CHECK_EQ(c.curast_max_px, 32u);
    CHECK_EQ(c.hopper_fine_cta_mult, -1);
    CHECK_FALSE(c.no_dead_mrt_slice);
#endif
}

// ============================================================================
// 10. SPIR-V Unified1 Constant Parity & Additional Pure-IR Regression Tests
// ============================================================================
TEST_CASE("smrast_spirv_defs & IR passes: exact Khronos opcode parity and passes") {
    SUBCASE("sm_spv constants match Khronos SPIR-V Unified1 specification") {
        CHECK_EQ(sm_spv::kMagicNumber, 0x07230203u);
        CHECK_EQ(sm_spv::OpImageTexelPointer, 60u);
        CHECK_EQ(sm_spv::OpPtrAccessChain, 67u);
        CHECK_EQ(sm_spv::OpArrayLength, 68u);
        CHECK_EQ(sm_spv::OpImageQueryLod, 105u);
        CHECK_EQ(sm_spv::BuiltInFullyCoveredEXT, 5264u);
        CHECK_EQ(sm_spv::make_op(5u, sm_spv::OpSampledImage), ((5u << 16) | 86u));
        CHECK(sm_spv::is_type_op(sm_spv::OpTypeInt));
        CHECK_FALSE(sm_spv::is_type_op(sm_spv::OpFunction));
        CHECK(sm_spv::is_atomic_op(sm_spv::OpAtomicLoad));
        CHECK(sm_spv::is_atomic_op(sm_spv::OpAtomicFAddEXT));
        CHECK_FALSE(sm_spv::is_atomic_op(sm_spv::OpLoad));
        CHECK(sm_spv::is_block_or_terminator_op(sm_spv::OpBranch));
    }

    SUBCASE("sm_sink_op_sampled_image sinks OpSampledImage consumed by OpImageQueryLod (105)") {
        SpvBuilder b;
        b.emit(sm_spv::OpTypeVoid, {1u});
        b.emit(sm_spv::OpTypeFunction, {2u, 1u});
        b.emit(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.emit(sm_spv::OpLabel, {11u});
        b.emit(sm_spv::OpSampledImage, {3u, 15u, 4u, 5u});
        b.emit(sm_spv::OpBranch, {12u});
        b.emit(sm_spv::OpLabel, {12u});
        b.emit(sm_spv::OpImageQueryLod, {6u, 16u, 15u, 7u});
        b.emit(253, {}); // OpReturn
        b.emit(sm_spv::OpFunctionEnd, {});

        sm_sink_op_sampled_image(b.words);
        CHECK(sm_spirv_validate_stream(b.words));
        size_t pos_lbl12 = 0u, pos_si = 0u, pos_qlod = 0u;
        for (size_t p = 5u; p < b.words.size(); ) {
            uint32_t wc = b.words[p] >> 16, op = b.words[p] & 0xFFFFu;
            if (op == sm_spv::OpLabel && b.words[p + 1] == 12u) pos_lbl12 = p;
            if (op == sm_spv::OpSampledImage) pos_si = p;
            if (op == sm_spv::OpImageQueryLod) pos_qlod = p;
            p += wc;
        }
        CHECK(pos_lbl12 > 0u);
        CHECK(pos_si > pos_lbl12);
        CHECK(pos_si < pos_qlod);
    }

    SUBCASE("sm_spirv_reflect_builtins detects BuiltInFullyCoveredEXT (5264)") {
        SpvBuilder b;
        b.emit(sm_spv::OpTypeVoid, {1u});
        b.emit(sm_spv::OpTypeFunction, {2u, 1u});
        b.emit(sm_spv::OpTypeBool, {3u});
        b.emit(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassInput, 3u});
        b.emit(sm_spv::OpDecorate, {5u, sm_spv::DecorationBuiltIn, sm_spv::BuiltInFullyCoveredEXT});
        b.emit(sm_spv::OpVariable, {4u, 5u, sm_spv::StorageClassInput});
        b.emit(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.emit(sm_spv::OpLabel, {11u});
        b.emit(sm_spv::OpLoad, {3u, 12u, 5u});
        b.emit(253, {});
        b.emit(sm_spv::OpFunctionEnd, {});

        SmSpirvBuiltins bi = sm_spirv_reflect_builtins(b.words);
        CHECK(bi.valid);
        CHECK(bi.uses_fully_covered);
    }

    SUBCASE("sm_lower_msaa_image_to_1x_ex zeroes OpImageTexelPointer (60) sample on MSAA image") {
        SpvBuilder b;
        b.emit(sm_spv::OpTypeVoid, {1u});
        b.emit(sm_spv::OpTypeFunction, {2u, 1u});
        b.emit(sm_spv::OpTypeInt, {3u, 32u, 1u}); // i32
        b.emit(sm_spv::OpTypeVector, {4u, 3u, 2u}); // ivec2
        b.emit(sm_spv::OpTypeImage, {5u, 3u, sm_spv::Dim2D, 0u, 0u, 1u, 2u, 0u}); // MS=1 storage image
        b.emit(sm_spv::OpTypePointer, {6u, sm_spv::StorageClassUniform, 5u});
        b.emit(sm_spv::OpTypePointer, {7u, sm_spv::StorageClassUniform, 3u});
        b.emit(sm_spv::OpConstant, {3u, 8u, 2u}); // sample = 2
        b.emit(sm_spv::OpConstant, {3u, 9u, 0u}); // sample = 0
        b.emit(sm_spv::OpVariable, {6u, 10u, sm_spv::StorageClassUniform});
        b.emit(sm_spv::OpFunction, {1u, 11u, 0u, 2u});
        b.emit(sm_spv::OpLabel, {12u});
        b.emit(sm_spv::OpImageTexelPointer, {7u, 13u, 10u, 14u, 8u}); // sample=%8 (2)
        b.emit(253, {});
        b.emit(sm_spv::OpFunctionEnd, {});

        CHECK(sm_lower_msaa_image_to_1x_ex(b.words, false));
        CHECK(sm_spirv_validate_stream(b.words));
        bool saw_img_ms0 = false, saw_texel_ptr_zero = false;
        for (size_t p = 5u; p < b.words.size(); ) {
            uint32_t wc = b.words[p] >> 16, op = b.words[p] & 0xFFFFu;
            if (op == sm_spv::OpTypeImage && b.words[p + 6] == 0u) saw_img_ms0 = true;
            if (op == sm_spv::OpImageTexelPointer && b.words[p + 5] == 9u) saw_texel_ptr_zero = true;
            p += wc;
        }
        CHECK(saw_img_ms0);
        CHECK(saw_texel_ptr_zero);
    }

    SUBCASE("sm_promote_ubo_array_to_ssbo promotes Uniform Block array to StorageBuffer + NonWritable") {
        SpvBuilder b;
        b.emit(sm_spv::OpCapability, {1u}); // Shader
        b.emit(sm_spv::OpCapability, {sm_spv::CapUniformBufferArrayDynamicIndexing});
        b.emit(sm_spv::OpMemoryModel, {0u, 1u});
        b.emit(sm_spv::OpDecorate, {5u, sm_spv::DecorationBlock});
        b.emit(sm_spv::OpTypeVoid, {1u});
        b.emit(sm_spv::OpTypeFunction, {2u, 1u});
        b.emit(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.emit(sm_spv::OpConstant, {3u, 4u, 8u});
        b.emit(sm_spv::OpTypeStruct, {5u, 3u});
        b.emit(sm_spv::OpTypeArray, {6u, 5u, 4u});
        b.emit(sm_spv::OpTypePointer, {7u, sm_spv::StorageClassUniform, 6u});
        b.emit(sm_spv::OpTypePointer, {8u, sm_spv::StorageClassUniform, 3u});
        b.emit(sm_spv::OpVariable, {7u, 9u, sm_spv::StorageClassUniform});
        b.emit(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.emit(sm_spv::OpLabel, {11u});
        b.emit(sm_spv::OpAccessChain, {8u, 12u, 9u, 4u});
        b.emit(253, {});
        b.emit(sm_spv::OpFunctionEnd, {});

        CHECK(sm_promote_ubo_array_to_ssbo(b.words));
        CHECK(sm_spirv_validate_stream(b.words));
        bool saw_sb_cap = false, saw_nonwritable = false, saw_sb_var = false;
        for (size_t p = 5u; p < b.words.size(); ) {
            uint32_t wc = b.words[p] >> 16, op = b.words[p] & 0xFFFFu;
            if (op == sm_spv::OpCapability && b.words[p + 1] == sm_spv::CapStorageBufferArrayDynamicIndexing) saw_sb_cap = true;
            if (op == sm_spv::OpDecorate && b.words[p + 1] == 9u && b.words[p + 2] == sm_spv::DecorationNonWritable) saw_nonwritable = true;
            if (op == sm_spv::OpVariable && b.words[p + 2] == 9u && b.words[p + 3] == sm_spv::StorageClassStorageBuffer) saw_sb_var = true;
            p += wc;
        }
        CHECK(saw_sb_cap);
        CHECK(saw_nonwritable);
        CHECK(saw_sb_var);
    }
}

// ============================================================================
// 11. Offline Trace Compiler: Pass 1 (SmWriteCoalescer)
// ============================================================================
TEST_CASE("smrast_trace_opt: SmWriteCoalescer dead-write, XOR folding, and alignment") {
    SUBCASE("intra-epoch overwrites, XOR folding, and no-op elimination") {
        SmWriteCoalescer wc(0u); // strict exact zero-gap
        wc.on_alloc_mem(0x1000ull, 4096ull);

        const uint8_t d1[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        const uint8_t d2[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        const uint8_t xr[4] = {0xFF, 0x00, 0x0F, 0xF0};

        // Write d1, overwrite with d2, then XOR first 4 bytes in same epoch
        wc.record_write(0x1000ull, 16, d1, 8, false);
        wc.record_write(0x1000ull, 16, d2, 8, false);
        wc.record_write(0x1000ull, 16, xr, 4, true);

        SmUploadBatch batch;
        CHECK(wc.flush_epoch(0x5u, batch));
        CHECK_EQ(batch.war_lane_mask, 0x5u);
        CHECK((batch.flags & SMCL_UPLOAD_FLAG_DISJOINT_ALIGNED) != 0u);
        REQUIRE_EQ(batch.groups.size(), 1u);
        CHECK_EQ(batch.groups[0].mem_id, 0x1000ull);
        REQUIRE_EQ(batch.groups[0].spans.size(), 1u);
        CHECK_EQ(batch.groups[0].spans[0].dst_off, 16ull);
        CHECK_EQ(batch.groups[0].spans[0].len, 8u);
        REQUIRE_EQ(batch.payload.size(), 8u);
        CHECK_EQ(batch.payload[0], static_cast<uint8_t>(10 ^ 0xFF));
        CHECK_EQ(batch.payload[1], static_cast<uint8_t>(20 ^ 0x00));
        CHECK_EQ(batch.payload[2], static_cast<uint8_t>(30 ^ 0x0F));
        CHECK_EQ(batch.payload[3], static_cast<uint8_t>(40 ^ 0xF0));
        CHECK_EQ(batch.payload[4], 50u);
        CHECK_EQ(batch.payload[7], 80u);

        // Next epoch: writing identical bytes or XOR with 0 produces 0 output (100% no-op!)
        wc.record_write(0x1000ull, 16, batch.payload.data(), 8, false);
        const uint8_t z4[4] = {0, 0, 0, 0};
        wc.record_write(0x1000ull, 16, z4, 4, true);
        SmUploadBatch noop_batch;
        CHECK_FALSE(wc.flush_epoch(0x7u, noop_batch));
        CHECK_EQ(wc.stat_noop_epochs, 1ull);
    }

    SUBCASE("gap coalescing and binary SMCL_OP_UPLOAD_BATCH encoding") {
        SmWriteCoalescer wc(64u);
        wc.on_alloc_mem(0x2000ull, 4096ull);
        const uint8_t a[4] = {0xAA, 0xBB, 0xCC, 0xDD};
        const uint8_t b[4] = {0x11, 0x22, 0x33, 0x44};
        const uint8_t c[4] = {0x55, 0x66, 0x77, 0x88};
        wc.record_write(0x2000ull, 100, a, 4, false);
        wc.record_write(0x2000ull, 140, b, 4, false); // gap 36 <= 64 -> coalesced!
        wc.record_write(0x2000ull, 500, c, 4, false); // gap 356 > 64 -> separate span!

        SmUploadBatch batch;
        CHECK(wc.flush_epoch(0x1u, batch));
        REQUIRE_EQ(batch.groups.size(), 1u);
        REQUIRE_EQ(batch.groups[0].spans.size(), 2u);
        CHECK_EQ(batch.groups[0].spans[0].dst_off, 100ull);
        CHECK_EQ(batch.groups[0].spans[0].len, 44u);
        CHECK_EQ(batch.groups[0].spans[1].dst_off, 500ull);
        CHECK_EQ(batch.groups[0].spans[1].len, 4u);
        CHECK_EQ(batch.payload.size(), 48u);

        std::vector<uint8_t> bin;
        sm_encode_upload_batch(batch, bin);
        // Header(12) + 1 mem_group(8+4 + 2*12 = 36) + payload(48) = 96 bytes
        CHECK_EQ(bin.size(), 96u);
        CHECK_EQ(bin[0], SMCL_OP_UPLOAD_BATCH_CODE);
    }
}

// ============================================================================
// 12. Offline Trace Compiler: Pass 2 (SmDescStateTracker) & Pass 3 (Hazard)
// ============================================================================
TEST_CASE("smrast_trace_opt: SmDescStateTracker no-op, run-merge, RAW/WAR, ABA safety") {
    SUBCASE("cross-frame no-op elimination and contiguous run coalescing") {
        SmDescStateTracker ds;
        std::vector<std::vector<SmCopyDsEntry>> out;

        // Frame 1: 3 individual CopyDS calls forming a contiguous run (src 10..12 -> dst 100..102)
        ds.begin_frame();
        ds.record_copy({1, 0, 12, 2, 0, 102, 1}, out);
        ds.record_copy({1, 0, 10, 2, 0, 100, 1}, out);
        ds.record_copy({1, 0, 11, 2, 0, 101, 1}, out);
        ds.flush_copies(out);
        REQUIRE_EQ(out.size(), 1u);
        REQUIRE_EQ(out[0].size(), 1u);
        CHECK_EQ(out[0][0].src_elem, 10u);
        CHECK_EQ(out[0][0].dst_elem, 100u);
        CHECK_EQ(out[0][0].count, 3u);

        // Frame 2: identical copies -> 100% eliminated as no-op!
        out.clear();
        ds.begin_frame();
        ds.record_copy({1, 0, 10, 2, 0, 100, 3}, out);
        ds.flush_copies(out);
        CHECK(out.empty());
        CHECK_EQ(ds.stat_copy_slots_noop, 3ull);

        // Frame 3: mutate src slot 11 via UPDATE_DS -> ONLY slot 11->101 re-emits!
        out.clear();
        ds.begin_frame();
        const uint8_t p1[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(ds.record_write_slot(1, 0, 11, p1, sizeof(p1)));
        CHECK_FALSE(ds.record_write_slot(1, 0, 11, p1, sizeof(p1))); // duplicate write is no-op
        ds.record_copy({1, 0, 10, 2, 0, 100, 3}, out);
        ds.flush_copies(out);
        REQUIRE_EQ(out.size(), 1u);
        REQUIRE_EQ(out[0].size(), 1u);
        CHECK_EQ(out[0][0].src_elem, 11u);
        CHECK_EQ(out[0][0].dst_elem, 101u);
        CHECK_EQ(out[0][0].count, 1u);
    }

    SUBCASE("intra-epoch RAW and WAR hazards force ordered sub-batch flushes") {
        SmDescStateTracker ds;
        std::vector<std::vector<SmCopyDsEntry>> out;

        // RAW: (1,0,0) -> (2,0,0), then (2,0,0) -> (3,0,0)
        ds.record_copy({1, 0, 0, 2, 0, 0, 1}, out);
        ds.record_copy({2, 0, 0, 3, 0, 0, 1}, out);
        ds.flush_copies(out);
        REQUIRE_EQ(out.size(), 2u);
        CHECK_EQ(out[0][0].dst_set, 2ull);
        CHECK_EQ(out[1][0].dst_set, 3ull);

        // WAR: (4,0,0) -> (5,0,0), then (6,0,0) -> (4,0,0)
        out.clear();
        ds.record_copy({4, 0, 0, 5, 0, 0, 1}, out);
        ds.record_copy({6, 0, 0, 4, 0, 0, 1}, out);
        ds.flush_copies(out);
        REQUIRE_EQ(out.size(), 2u);
        CHECK_EQ(out[0][0].dst_set, 5ull);
        CHECK_EQ(out[1][0].dst_set, 4ull);
    }

    SUBCASE("handle generation prevents ABA false no-op after destroy+recreate") {
        SmDescStateTracker ds;
        CHECK_EQ(ds.handle_gen(1, 0xABCDull), 0ull);
        ds.on_handle_event(1, 0xABCDull);
        CHECK_EQ(ds.handle_gen(1, 0xABCDull), 1ull);
        ds.on_handle_event(1, 0xABCDull);
        CHECK_EQ(ds.handle_gen(1, 0xABCDull), 2ull);
    }

    SUBCASE("SmCrossFrameHazardTracker computes double-buffered depth=2 vs conflict depth=1") {
        SmCrossFrameHazardTracker ht(2u);
        std::unordered_set<uint64_t> halfA = {101, 102};
        std::unordered_set<uint64_t> halfB = {201, 202};

        auto h1 = ht.finish_frame(halfA, halfA, false);
        CHECK_EQ(h1.safe_depth, 2u);
        // Frame 2 touches disjoint halfB -> safe_depth=2 (can overlap with Frame 1!)
        auto h2 = ht.finish_frame(halfB, halfB, false);
        CHECK_EQ(h2.safe_depth, 2u);
        CHECK_EQ(static_cast<unsigned>(h2.flags & SMCL_PIPE_HINT_DS_HAZARD_PREV1), 0u);
        // Frame 3 wraps to halfA (disjoint from F2's halfB, overlaps F1's halfA -> safe_depth=2!)
        auto h3 = ht.finish_frame(halfA, halfA, false);
        CHECK_EQ(h3.safe_depth, 2u);
        // Frame 4 mutates halfA again (overlaps F3's halfA -> MUST wait for F3 -> safe_depth=1!)
        auto h4 = ht.finish_frame(halfA, halfA, false);
        CHECK_EQ(h4.safe_depth, 1u);
        CHECK((h4.flags & SMCL_PIPE_HINT_DS_HAZARD_PREV1) != 0u);
        // Frame 5 has lifecycle op -> MUST wait for F4 -> safe_depth=1!
        auto h5 = ht.finish_frame(halfB, halfB, true);
        CHECK_EQ(h5.safe_depth, 1u);
        CHECK((h5.flags & SMCL_PIPE_HINT_LIFECYCLE_OP) != 0u);

        std::vector<uint8_t> hbin;
        sm_encode_pipeline_hint(h4, hbin);
        CHECK_EQ(hbin.size(), 9u);
        CHECK_EQ(hbin[0], SMCL_OP_FRAME_PIPELINE_HINT_CODE);
    }
}

// ============================================================================
// 13. Offline Trace Compiler: Pass 4/5 (CB Scanner/Rewriter & DS Ping-Pong)
// ============================================================================
TEST_CASE("smrast_trace_opt: SmDescPingPongBank and SmSecCmd CB scanner/rewriter") {
    SUBCASE("2-bank ping-pong catchup copy generation, skip-set, and coalescing") {
        SmDescPingPongBank pp;
        const uint64_t ds0 = 0x1000ull;
        const uint64_t ds1 = 0x5000ull;
        pp.register_pingpong_set(ds0, ds1);
        CHECK(pp.is_pingpong_set(ds0));
        CHECK_EQ(pp.bank_ds_id(ds0, 0), ds0);
        CHECK_EQ(pp.bank_ds_id(ds0, 1), ds1);

        // Frame 1 (Bank 0): mutate slots 10, 11, 12, and 20 -> marks them stale in Bank 1
        pp.begin_frame(0u);
        pp.mark_mutated(ds0, 0u, 10u);
        pp.mark_mutated(ds0, 0u, 11u);
        pp.mark_mutated(ds0, 0u, 12u);
        pp.mark_mutated(ds0, 0u, 20u);

        // Frame 2 (Bank 1): about to overwrite slot 11 in Bank 1 -> skip_slots skips 11!
        pp.begin_frame(1u);
        std::unordered_map<uint64_t, std::unordered_set<uint64_t>> skip;
        skip[ds0].insert((0ull << 32) | 11ull);
        std::vector<SmCopyDsEntry> cu;
        pp.emit_catchup_copies(skip, cu);
        // Should emit 3 catchup entries from Bank 0 (ds0) -> Bank 1 (ds1): slot 10, slot 12, slot 20
        REQUIRE_EQ(cu.size(), 3u);
        CHECK_EQ(cu[0].src_set, ds0);
        CHECK_EQ(cu[0].dst_set, ds1);
        CHECK_EQ(cu[0].dst_elem, 10u);
        CHECK_EQ(cu[0].count, 1u);
        CHECK_EQ(cu[1].dst_elem, 12u);
        CHECK_EQ(cu[2].dst_elem, 20u);
        CHECK_EQ(pp.stat_catchup_slots, 3ull);

        // Mutate slots 50, 51, 52 in Bank 1 -> Frame 3 (Bank 0) coalesces into 1 contiguous run of count=3!
        pp.mark_mutated(ds0, 0u, 52u);
        pp.mark_mutated(ds0, 0u, 50u);
        pp.mark_mutated(ds0, 0u, 51u);

        pp.begin_frame(0u);
        cu.clear();
        std::unordered_map<uint64_t, std::unordered_set<uint64_t>> no_skip;
        pp.emit_catchup_copies(no_skip, cu);
        REQUIRE_EQ(cu.size(), 1u);
        CHECK_EQ(cu[0].src_set, ds1);
        CHECK_EQ(cu[0].dst_set, ds0);
        CHECK_EQ(cu[0].src_elem, 50u);
        CHECK_EQ(cu[0].dst_elem, 50u);
        CHECK_EQ(cu[0].count, 3u);

        // Re-allocating ds0 clears stale state cleanly
        pp.on_alloc_ds(ds0);
        pp.begin_frame(1u);
        cu.clear();
        pp.emit_catchup_copies(no_skip, cu);
        CHECK(cu.empty());
    }

    SUBCASE("sm_scan_and_rewrite_cb_blob extracts BIND_PIPE/BIND_DS and rewrites DS IDs") {
        // Real SmSecCmd binary blob format: u32 count + N * [type(1) + u[8](32) + i[4](16) + f[4](16) + h[4](32) + off[2](16) + blen(4) + blob + dcnt(4) + dyn]
        std::vector<uint8_t> cb;
        auto push_u8 = [&](uint8_t v) { cb.push_back(v); };
        auto push_u32 = [&](uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); cb.insert(cb.end(), p, p + 4); };
        auto push_u64 = [&](uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); cb.insert(cb.end(), p, p + 8); };
        auto emit_cmd = [&](uint8_t type, const uint32_t u[8], const uint64_t h[4],
                            const std::vector<uint8_t>& blob, const std::vector<uint32_t>& dyn) {
            push_u8(type);
            for (int k = 0; k < 8; ++k) push_u32(u[k]);
            for (int k = 0; k < 4; ++k) push_u32(0u); // i[4]
            for (int k = 0; k < 4; ++k) push_u32(0u); // f[4]
            for (int k = 0; k < 4; ++k) push_u64(h[k]);
            push_u64(0ull); push_u64(0ull); // off[2]
            push_u32(static_cast<uint32_t>(blob.size()));
            cb.insert(cb.end(), blob.begin(), blob.end());
            push_u32(static_cast<uint32_t>(dyn.size()));
            for (uint32_t d : dyn) push_u32(d);
        };

        push_u32(3u); // 3 SmSecCmd records
        // 1) BIND_PIPE (type=0): h[0] = pipeline_id
        uint32_t u0[8]{}; uint64_t h0[4]{0xCAFEBABE1234ull, 0, 0, 0};
        emit_cmd(0u, u0, h0, {}, {});
        // 2) BIND_DS (type=1): u[2] = set count (2), blob = [ds0, ds1], dyn = [64]
        uint32_t u1[8]{0u, 0u, 2u, 0u, 0u, 0u, 0u, 0u}; uint64_t h1[4]{0x9999ull, 0, 0, 0};
        std::vector<uint8_t> ds_blob(16);
        uint64_t d0 = 0x1000ull, d1 = 0x2000ull;
        std::memcpy(ds_blob.data(), &d0, 8);
        std::memcpy(ds_blob.data() + 8, &d1, 8);
        emit_cmd(1u, u1, h1, ds_blob, {64u});
        // 3) DRAW (type=6)
        uint32_t u2[8]{3u, 1u, 0u, 0u, 0u, 0u, 0u, 0u}; uint64_t h2[4]{};
        emit_cmd(6u, u2, h2, {}, {});

        std::unordered_set<uint64_t> pipes, dss;
        std::unordered_map<uint64_t, uint64_t> remap = {{0x1000ull, 0x5000ull}};
        std::vector<uint8_t> rewritten;
        CHECK(sm_scan_and_rewrite_cb_blob(cb.data(), cb.size(), &pipes, &dss, &remap, &rewritten));
        CHECK_EQ(pipes.size(), 1u);
        CHECK(pipes.count(0xCAFEBABE1234ull) == 1u);
        CHECK_EQ(dss.size(), 2u);
        CHECK(dss.count(0x1000ull) == 1u);
        CHECK(dss.count(0x2000ull) == 1u);
        REQUIRE_EQ(rewritten.size(), cb.size());

        // Re-scan rewritten blob -> ds 0x1000 must now be 0x5000, ds 0x2000 unchanged!
        std::unordered_set<uint64_t> pipes2, dss2;
        CHECK_FALSE(sm_scan_and_rewrite_cb_blob(rewritten.data(), rewritten.size(), &pipes2, &dss2, &remap, nullptr));
        CHECK(pipes2.count(0xCAFEBABE1234ull) == 1u);
        CHECK(dss2.count(0x5000ull) == 1u);
        CHECK(dss2.count(0x2000ull) == 1u);
        CHECK(dss2.count(0x1000ull) == 0u);
    }
}

// ============================================================================
// 14. Unified Replay Data Export (smrast_replay_tap) — GPU-Free Unit Tests
// ============================================================================
TEST_CASE("smrast_replay_tap: ID-Pass SPIR-V, BlendConstants roundtrip, Auto-ROI & writers") {
    SUBCASE("embedded ID-Pass fragment shader is valid Vulkan 1.0 SPIR-V") {
        size_t wc = 0;
        const uint32_t* words = sm_replay_tap_id_fs_spirv(wc);
        REQUIRE(words != nullptr);
        REQUIRE(wc >= 20u);
        std::vector<uint32_t> spv(words, words + wc);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(sm_replay_tap_hash_spv(words, wc) != 0ull);
    }

    SUBCASE("24-bit BlendConstants encode/unpack roundtrip is exact across full range") {
        const uint32_t ids[] = {0u, 1u, 42u, 255u, 256u, 65535u, 1234567u, 0x00FFFFFEu};
        std::vector<uint8_t> rgba(9u * 4u, 0u);
        for (size_t i = 0; i < 8u; ++i) {
            float bc[4]{};
            sm_replay_tap_encode_draw_id_rgba(ids[i], bc);
            CHECK(std::fabs(bc[3] - 1.0f) < 1e-6f);
            rgba[i * 4 + 0] = static_cast<uint8_t>(std::lround(bc[0] * 255.0f));
            rgba[i * 4 + 1] = static_cast<uint8_t>(std::lround(bc[1] * 255.0f));
            rgba[i * 4 + 2] = static_cast<uint8_t>(std::lround(bc[2] * 255.0f));
            rgba[i * 4 + 3] = static_cast<uint8_t>(std::lround(bc[3] * 255.0f));
        }
        // Pixel 8 has alpha=0 -> background (SM_REPLAY_TAP_NO_DRAW)
        rgba[8 * 4 + 0] = 0xAA; rgba[8 * 4 + 3] = 0;
        std::vector<uint32_t> out(9u, 0u);
        sm_replay_tap_unpack_id_rgba8(rgba.data(), 9u, out.data());
        for (size_t i = 0; i < 8u; ++i) CHECK_EQ(out[i], ids[i]);
        CHECK_EQ(out[8], SM_REPLAY_TAP_NO_DRAW);
    }

    SUBCASE("Auto-ROI isolates foreground draws in Reverse-Z and Standard-Z and generates binary mask") {
        // 16x16 image:
        // - Draw 10: 6x6 player block inside ROI (4..10, 4..10) at Reverse-Z depth 0.25 (36 px, 100% inside)
        // - Draw 20: background wall covering whole frame at Reverse-Z depth 0.01 (below min_z=0.04)
        // - Draw 30: foreground floor spanning outside ROI (0..16, 10..16) + 2 rows inside ROI (8..10, 4..10) -> <60% in ROI
        const uint32_t W = 16, H = 16;
        std::vector<uint32_t> did(W * H, 20u);
        std::vector<float> z(W * H, 0.01f);
        for (uint32_t y = 10; y < 16; ++y) {
            for (uint32_t x = 0; x < 16; ++x) { did[y * W + x] = 30u; z[y * W + x] = 0.20f; }
        }
        for (uint32_t y = 8; y < 10; ++y) {
            for (uint32_t x = 4; x < 10; ++x) { did[y * W + x] = 30u; z[y * W + x] = 0.20f; }
        }
        for (uint32_t y = 4; y < 8; ++y) {
            for (uint32_t x = 4; x < 10; ++x) { did[y * W + x] = 10u; z[y * W + x] = 0.25f; }
        }

        std::unordered_set<uint32_t> sel;
        std::vector<uint8_t> mask;
        SmReplayTapAutoRoiResult r = sm_replay_tap_auto_roi_select(
            did.data(), z.data(), W, H, 4, 4, 10, 10, 0.04f, 16u, 60u, sel, &mask);
        CHECK_EQ(r.selected_draws, 1u);
        CHECK(sel.count(10u) == 1u);
        CHECK(sel.count(20u) == 0u);
        CHECK(sel.count(30u) == 0u);
        CHECK_EQ(r.selected_pixels, 24u);
        REQUIRE_EQ(mask.size(), W * H);
        CHECK_EQ(mask[5 * W + 5], 255u);
        CHECK_EQ(mask[0 * W + 0], 0u);

        // Standard-Z check (min_z < 0 means z <= -min_z is foreground)
        std::vector<float> z_std(W * H, 0.99f);
        for (uint32_t y = 4; y < 8; ++y)
            for (uint32_t x = 4; x < 10; ++x) z_std[y * W + x] = 0.50f;
        std::unordered_set<uint32_t> sel_std;
        SmReplayTapAutoRoiResult r2 = sm_replay_tap_auto_roi_select(
            did.data(), z_std.data(), W, H, 4, 4, 10, 10, -0.80f, 16u, 60u, sel_std, nullptr);
        CHECK_EQ(r2.selected_draws, 1u);
        CHECK(sel_std.count(10u) == 1u);
    }

    SUBCASE("RP classification, draw filtering, ROI parser, and format BPP") {
        uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        float mz = 0.0f;
        CHECK(sm_replay_tap_parse_roi("640,360,1280,1000,0.05", x0, y0, x1, y1, mz));
        CHECK_EQ(x0, 640u); CHECK_EQ(y0, 360u); CHECK_EQ(x1, 1280u); CHECK_EQ(y1, 1000u);
        CHECK(std::fabs(mz - 0.05f) < 1e-5f);

        CHECK_EQ(sm_replay_tap_format_bpp(37u, false), 4u);  // R8G8B8A8_UNORM
        CHECK_EQ(sm_replay_tap_format_bpp(97u, false), 8u);  // R16G16B16A16_SFLOAT
        CHECK_EQ(sm_replay_tap_format_bpp(109u, false), 16u); // R32G32B32A32_SFLOAT
        CHECK_EQ(sm_replay_tap_format_bpp(130u, true), 4u);  // D32_SFLOAT_S8_UINT (depth aspect)
        CHECK(sm_replay_tap_is_depth_format(130u));
        CHECK_FALSE(sm_replay_tap_is_depth_format(37u));

        SmReplayTapConfig cfg{};
        cfg.gbuf_enabled = true; cfg.gbuf_rp = -1;
        cfg.skip_fs.insert(0xDEADBEEFull);
        SmReplayTapRpLog rp{};
        rp.rp_idx = 12; rp.width = 1920; rp.height = 1080; rp.color_count = 4; rp.depth_fmt = 130;
        CHECK_FALSE(sm_replay_tap_is_gbuf_candidate(rp, cfg)); // 0 draws -> not a GBuffer pass
        rp.draw_count = 100;
        CHECK(sm_replay_tap_is_gbuf_candidate(rp, cfg));

        SmReplayTapDrawMeta dm{};
        dm.draw_id = 77; dm.fs_hash = 0xDEADBEEFull; dm.vb0_key = 0x1234ull;
        CHECK(sm_replay_tap_should_skip_draw(dm, cfg, nullptr, nullptr, nullptr, nullptr));
        dm.fs_hash = 0x1111ull;
        CHECK_FALSE(sm_replay_tap_should_skip_draw(dm, cfg, nullptr, nullptr, nullptr, nullptr));
        std::unordered_set<uint64_t> extra_vb = {0x1234ull};
        CHECK(sm_replay_tap_should_skip_draw(dm, cfg, nullptr, &extra_vb, nullptr, nullptr));
    }

    SUBCASE("SMTAP01 binary, pass_map JSON, draws JSONL, and preview PPM writers succeed") {
        const std::string pfx = "/tmp/smrast_unit_tap_test";
        std::vector<uint32_t> px(16u, 0xFF804020u);
        SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, 42u, 3u, 0u, 4u, 4u, 37u, 4u};
        CHECK(sm_replay_tap_write_bin(pfx + ".bin", hdr, px.data(), px.size() * 4u));
        CHECK(sm_replay_tap_write_preview_ppm(pfx + ".ppm", 4u, 4u, 37u, 0u, px.data(), px.size() * 4u));
        std::vector<SmReplayTapRpLog> rps(1);
        rps[0].rp_idx = 3u; rps[0].width = 4u; rps[0].height = 4u; rps[0].color_count = 1u; rps[0].color_fmts[0] = 37u;
        CHECK(sm_replay_tap_write_pass_map_json(pfx + ".json", 42u, rps, 1u, 64u));
        std::vector<SmReplayTapDrawMeta> draws(1);
        draws[0].draw_id = 7u; draws[0].rp_idx = 3u; draws[0].cnt = 36u;
        CHECK(sm_replay_tap_write_draws_jsonl(pfx + ".jsonl", draws));
        std::remove((pfx + ".bin").c_str());
        std::remove((pfx + ".ppm").c_str());
        std::remove((pfx + ".json").c_str());
        std::remove((pfx + ".jsonl").c_str());
    }

    SUBCASE("Temporally stable instance keys, locked player mask, and sky depth=0 GBuffer masking") {
        // Same indirect mesh appearing at different draw_id indices across frames MUST produce identical stable key
        SmReplayTapDrawMeta d_f1{};
        d_f1.draw_id = 197u; d_f1.ind_key = 0xb4b10be46afb2918ull;
        d_f1.vs_hash = 0x70583ed4a169301aull; d_f1.fs_hash = 0x69fba95d72f98b49ull;
        SmReplayTapDrawMeta d_f2 = d_f1;
        d_f2.draw_id = 203u; // shifted due to frustum culling of an earlier draw!
        CHECK_EQ(sm_replay_tap_stable_instance_key(d_f1), sm_replay_tap_stable_instance_key(d_f2));

        // Even when indirect buffer slot offset (ind_key) shifts across frames, GPU-readback ind_geo_key stays invariant!
        SmReplayTapDrawMeta d_shift1 = d_f1;
        d_shift1.ind_key = 0x2114897f28c0cce8ull;
        d_shift1.ind_geo_key = 0xdeadbeef12345678ull;
        SmReplayTapDrawMeta d_shift2 = d_shift1;
        d_shift2.ind_key = 0x7d6a0bfd17361a0cull; // shifted indirect buffer slot!
        CHECK_EQ(sm_replay_tap_stable_instance_key(d_shift1), sm_replay_tap_stable_instance_key(d_shift2));

        // Different indirect mesh MUST produce different stable key
        SmReplayTapDrawMeta d_other = d_f1;
        d_other.draw_id = 215u; d_other.ind_key = 0xce6be92f78dc571cull;
        CHECK(sm_replay_tap_stable_instance_key(d_f1) != sm_replay_tap_stable_instance_key(d_other));

        // Locked mask selects ONLY matching ind_key draws
        SmReplayTapConfig cfg{};
        cfg.skip_ind.insert(d_f1.ind_key);
        std::vector<SmReplayTapDrawMeta> draws = {d_f1, d_other};
        uint32_t dids[4] = {197u, 215u, SM_REPLAY_TAP_NO_DRAW, 197u};
        std::vector<uint8_t> mask;
        size_t sel_d = 0u, sel_p = 0u;
        sm_replay_tap_build_locked_mask(dids, 4u, draws, cfg, mask, sel_d, sel_p);
        CHECK_EQ(sel_d, 1u);
        CHECK_EQ(sel_p, 2u);
        CHECK_EQ(mask[0], 255u);
        CHECK_EQ(mask[1], 0u);
        CHECK_EQ(mask[2], 0u);
        CHECK_EQ(mask[3], 255u);

        // Sky depth == 0.0f zeroes out LOAD_OP_DONT_CARE garbage in GBuffer color preview PPM
        const std::string spfx = "/tmp/smrast_unit_tap_sky";
        uint32_t rgba[4] = {0xFF102030u, 0xFF405060u, 0xFF708090u, 0xFFA0B0C0u};
        float dep[4] = {0.0f, 0.05f, 0.0f, 0.08f};
        CHECK(sm_replay_tap_write_preview_ppm(spfx + ".ppm", 2u, 2u, 37u, 2u, rgba, sizeof(rgba), dep));
        CHECK(sm_replay_tap_write_stable_id_ppm(spfx + "_id.ppm", 2u, 2u, dids, draws));
        FILE* f = fopen((spfx + ".ppm").c_str(), "rb");
        REQUIRE(f != nullptr);
        char hdr[32] = {};
        size_t nread = fread(hdr, 1, 11, f); // "P6\n2 2\n255\n"
        CHECK_EQ(nread, 11u);
        uint8_t px[12] = {};
        CHECK_EQ(fread(px, 1, 12, f), 12u);
        fclose(f);
        // Pixel 0 (depth=0.0) must be zeroed; Pixel 1 (depth=0.05) must retain (0x60, 0x50, 0x40)
        CHECK_EQ(px[0], 0u); CHECK_EQ(px[1], 0u); CHECK_EQ(px[2], 0u);
        CHECK_EQ(px[3], 0x60u); CHECK_EQ(px[4], 0x50u); CHECK_EQ(px[5], 0x40u);
        CHECK_EQ(px[6], 0u); CHECK_EQ(px[7], 0u); CHECK_EQ(px[8], 0u);
        std::remove((spfx + ".ppm").c_str());
        std::remove((spfx + "_id.ppm").c_str());
    }
}

// ============================================================================
// 15. Storage Shrinkage: Adaptive XOR UPLOAD_BATCH & GOP Pack (SMGP01) Codec
// ============================================================================
TEST_CASE("Trace Shrinkage: adaptive XOR UPLOAD_BATCH and GOP pack roundtrip") {
    SUBCASE("Adaptive XOR selects XOR for sparse UBO deltas and RAW for dense ring-buffer wraps") {
        SmWriteCoalescer wc;
        wc.set_adaptive_xor(true);

        // Epoch 1: initialize 4096-byte UBO with non-zero pattern
        std::vector<uint8_t> init_buf(4096u);
        for (size_t i = 0; i < init_buf.size(); ++i) {
            init_buf[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        }
        wc.record_write(0x100ull, 0u, init_buf.data(), init_buf.size(), false);
        SmUploadBatch b1;
        CHECK(wc.flush_epoch(0x1u, b1));
        // First write from zero shadow has identical sparsity in raw vs xor -> must stay RAW
        CHECK_EQ(static_cast<uint32_t>(b1.flags & SMCL_UPLOAD_FLAG_XOR), 0u);
        CHECK(b1.payload == init_buf);

        // Epoch 2: mutate 4 bytes in every 64-byte struct across the 4096-byte UBO
        // (gap < 256B so SmWriteCoalescer emits one contiguous 4096B span, with 93.75% unchanged bytes!)
        std::vector<uint8_t> ubo_f2 = init_buf;
        for (size_t off = 0; off < 4096u; off += 64u) {
            ubo_f2[off + 0] ^= 0xA5u;
            ubo_f2[off + 1] ^= 0x5Au;
            ubo_f2[off + 2] ^= 0x3Cu;
            ubo_f2[off + 3] ^= 0xC3u;
        }
        wc.record_write(0x100ull, 0u, ubo_f2.data(), ubo_f2.size(), false);
        SmUploadBatch b2;
        CHECK(wc.flush_epoch(0x1u, b2));
        // Adaptive XOR must fire because XOR payload is 93.75% zero while RAW is dense!
        CHECK((b2.flags & SMCL_UPLOAD_FLAG_XOR) != 0u);
        CHECK_EQ(wc.stat_output_xor_batches, 1u);
        // Reconstruct bit-exact via shadow ^= payload
        std::vector<uint8_t> recon = init_buf;
        for (size_t m = 0, poff = 0; m < b2.groups.size(); ++m) {
            for (const auto& sp : b2.groups[m].spans) {
                for (uint32_t k = 0; k < sp.len; ++k) {
                    recon[static_cast<size_t>(sp.dst_off) + k] ^= b2.payload[poff + k];
                }
                poff += sp.len;
            }
        }
        CHECK(recon == ubo_f2);

        // Epoch 3: ring-buffer wrap collision — overwrite same address with unrelated sparse-zero data
        // (new data has many zeros, old data is dense -> XOR would DESTROY zeros and inflate zstd!)
        std::vector<uint8_t> ring_wrap(4096u, 0u);
        for (size_t i = 0; i < 4096u; i += 16u) ring_wrap[i] = static_cast<uint8_t>((i >> 4) ^ 0x5Au);
        wc.record_write(0x100ull, 0u, ring_wrap.data(), ring_wrap.size(), false);
        SmUploadBatch b3;
        CHECK(wc.flush_epoch(0x1u, b3));
        // Adaptive XOR must REJECT XOR here (no ring-buffer inflation!) and emit bit-exact RAW
        CHECK_EQ(static_cast<uint32_t>(b3.flags & SMCL_UPLOAD_FLAG_XOR), 0u);
        CHECK(b3.payload == ring_wrap);

        // Epoch 4: disabling adaptive_xor forces RAW even for tiny sparse mutation
        wc.set_adaptive_xor(false);
        std::vector<uint8_t> ubo_f4 = ring_wrap;
        ubo_f4[100] ^= 0xFFu;
        wc.record_write(0x100ull, 0u, ubo_f4.data(), ubo_f4.size(), false);
        SmUploadBatch b4;
        CHECK(wc.flush_epoch(0x1u, b4));
        CHECK_EQ(static_cast<uint32_t>(b4.flags & SMCL_UPLOAD_FLAG_XOR), 0u);
    }

    SUBCASE("SMGP01 GOP pack encode/decode roundtrip and malformed input rejection") {
        std::vector<uint64_t> fids = {1515u, 1516u, 1517u, 1520u, 1525u};
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> frames(fids.size());
        for (size_t i = 0; i < fids.size(); ++i) {
            frames[i].first = fids[i];
            frames[i].second.resize(32u + i * 73u);
            for (size_t k = 0; k < frames[i].second.size(); ++k) {
                frames[i].second[k] = static_cast<uint8_t>((i * 19u + k * 7u) & 0xFFu);
            }
        }
        std::vector<uint8_t> packed;
        sm_encode_gop_pack(frames, packed);
        CHECK(packed.size() > 16u + fids.size() * sizeof(SmGopFrameEntry));

        std::vector<SmGopFrameEntry> decoded;
        CHECK(sm_decode_gop_pack_index(packed.data(), packed.size(), decoded));
        CHECK_EQ(decoded.size(), fids.size());
        for (size_t i = 0; i < fids.size(); ++i) {
            CHECK_EQ(decoded[i].frame_id, fids[i]);
            CHECK_EQ(decoded[i].raw_len, static_cast<uint32_t>(frames[i].second.size()));
            CHECK(static_cast<size_t>(decoded[i].raw_off) + decoded[i].raw_len <= packed.size());
            CHECK_EQ(std::memcmp(packed.data() + decoded[i].raw_off, frames[i].second.data(), frames[i].second.size()), 0);
        }

        // Malformed inputs must fail closed
        std::vector<SmGopFrameEntry> bad_out;
        CHECK_FALSE(sm_decode_gop_pack_index(nullptr, 0u, bad_out));
        CHECK_FALSE(sm_decode_gop_pack_index(packed.data(), 12u, bad_out)); // truncated header
        {
            std::vector<uint8_t> bad_magic = packed;
            bad_magic[0] ^= 0xFFu;
            CHECK_FALSE(sm_decode_gop_pack_index(bad_magic.data(), bad_magic.size(), bad_out));
        }
        {
            std::vector<uint8_t> bad_ver = packed;
            uint32_t v = 99u;
            std::memcpy(bad_ver.data() + 8, &v, 4);
            CHECK_FALSE(sm_decode_gop_pack_index(bad_ver.data(), bad_ver.size(), bad_out));
        }
        {
            std::vector<uint8_t> trunc = packed;
            trunc.pop_back(); // last frame payload now OOB
            CHECK_FALSE(sm_decode_gop_pack_index(trunc.data(), trunc.size(), bad_out));
        }
        {
            std::vector<uint8_t> bad_cnt = packed;
            uint32_t huge = 0x10000000u;
            std::memcpy(bad_cnt.data() + 12, &huge, 4);
            CHECK_FALSE(sm_decode_gop_pack_index(bad_cnt.data(), bad_cnt.size(), bad_out));
        }
    }
}

// ============================================================================
// 16. Track A (Universal SPIR-V Instance-ID) & Track B (O(1) Asset Index SMAS01)
// ============================================================================
TEST_CASE("Track A + Track B: SPIR-V Instance-ID patching & O(1) SMAS01 Asset Index") {
    SUBCASE("sm_spirv_patch_vs_emit_instance_id & sm_spirv_patch_fs_append_id_mrt produce valid SPIR-V") {
        // Minimal Vertex Shader with InstanceIndex input + OpReturn
        SpvBuilder vs;
        vs.emit(sm_spv::OpCapability, {1u});
        vs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        vs.emit(sm_spv::OpEntryPoint, {0u, 10u, 0x6e69616du, 0u, 7u}); // Vertex %10 "main" %7
        vs.emit(sm_spv::OpDecorate, {7u, sm_spv::DecorationBuiltIn, 43u}); // BuiltIn InstanceIndex
        vs.emit(sm_spv::OpTypeVoid, {1u});
        vs.emit(sm_spv::OpTypeFunction, {2u, 1u});
        vs.emit(sm_spv::OpTypeInt, {3u, 32u, 0u});
        vs.emit(sm_spv::OpTypePointer, {6u, sm_spv::StorageClassInput, 3u});
        vs.emit(sm_spv::OpVariable, {6u, 7u, sm_spv::StorageClassInput});
        vs.emit(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        vs.emit(sm_spv::OpLabel, {11u});
        vs.emit(sm_spv::OpLoad, {3u, 12u, 7u});
        vs.emit(253u, {}); // OpReturn
        vs.emit(sm_spv::OpFunctionEnd, {});

        auto vres = sm_spirv_patch_vs_emit_instance_id(vs.words, 15u, 0u, 7u);
        CHECK(vres.patched);
        CHECK(vres.has_raw_inst_id);
        CHECK(sm_spirv_validate_stream(vs.words));
        uint32_t max_out = 0u;
        CHECK(sm_spirv_max_io_location(vs.words, true, max_out));
        CHECK_EQ(max_out, 15u);

        // Minimal Fragment Shader (existing MRT 0) -> append MRT 5 (inst) + MRT 6 (draw)
        SpvBuilder fs;
        fs.emit(sm_spv::OpCapability, {1u});
        fs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        fs.emit(sm_spv::OpEntryPoint, {4u, 20u, 0x6e69616du, 0u, 15u}); // Fragment %20 "main" %15
        fs.emit(sm_spv::OpDecorate, {15u, sm_spv::DecorationLocation, 0u});
        fs.emit(sm_spv::OpTypeVoid, {1u});
        fs.emit(sm_spv::OpTypeFunction, {2u, 1u});
        fs.emit(sm_spv::OpTypeFloat, {3u, 32u});
        fs.emit(sm_spv::OpTypeVector, {4u, 3u, 4u});
        fs.emit(sm_spv::OpTypePointer, {5u, sm_spv::StorageClassOutput, 4u});
        fs.emit(sm_spv::OpVariable, {5u, 15u, sm_spv::StorageClassOutput});
        fs.emit(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        fs.emit(sm_spv::OpLabel, {21u});
        fs.emit(253u, {});
        fs.emit(sm_spv::OpFunctionEnd, {});

        CHECK(sm_spirv_patch_fs_append_id_mrt(fs.words, 15u, 5u, 6u, true, true, 7u, true));
        CHECK(sm_spirv_validate_stream(fs.words));
        uint32_t max_fs_out = 0u;
        CHECK(sm_spirv_max_io_location(fs.words, true, max_fs_out));
        CHECK_EQ(max_fs_out, 6u);
    }

    SUBCASE("SmAssetIndex DX12 256B row-pitch invariance, u16==u32 IB hash, LOD grouping, SMAS01 roundtrip") {
        // 1. DX12 256-byte row-pitch padding must produce IDENTICAL mip hash to tightly-packed DDS!
        //    64x64 BC7: 16x16 blocks * 16B/block = 256B tight row; 32x32 BC7: 8x8 blocks * 16B = 128B tight row -> padded to 256B!
        const uint32_t w = 32u, h = 32u, bw = 4u, bh = 4u, bb = 16u;
        const uint32_t tight_row = (w / bw) * bb; // 128 bytes
        const uint32_t padded_row = 256u;         // DX12 D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
        std::vector<uint8_t> tight(8u * tight_row);
        std::vector<uint8_t> padded(8u * padded_row, 0xEEu); // garbage padding bytes!
        for (uint32_t r = 0; r < 8u; ++r) {
            for (uint32_t c = 0; c < tight_row; ++c) {
                uint8_t v = static_cast<uint8_t>((r * 37u + c * 13u + 5u) & 0xFFu);
                tight[r * tight_row + c] = v;
                padded[r * padded_row + c] = v;
            }
        }
        uint64_t h_tight = sm_asset_hash_tex_mip(tight.data(), tight.size(), w, h, bw, bh, bb, 0u);
        uint64_t h_pad   = sm_asset_hash_tex_mip(padded.data(), padded.size(), w, h, bw, bh, bb, padded_row);
        CHECK(h_tight != 0ull);
        CHECK_EQ(h_tight, h_pad);

        // 2. Normalized IB topology hash: u16 == u32 AND invariant to vertexOffset shift!
        const uint16_t ib16[6] = {10, 11, 12, 12, 11, 13};
        const uint32_t ib32[6] = {10010, 10011, 10012, 10012, 10011, 10013}; // shifted +10000 and widened to u32!
        uint64_t h_ib16 = sm_asset_hash_ib_slice_u16(ib16, 6u);
        uint64_t h_ib32 = sm_asset_hash_ib_slice_u32(ib32, 6u);
        CHECK(h_ib16 != 0ull);
        CHECK_EQ(h_ib16, h_ib32);

        // 3. Canonical LOD grouping strips _LOD0/_LOD2 and extensions
        CHECK_EQ(sm_asset_canonical_group("Characters/Yasuke/Armor_LOD0.mesh"),
                 sm_asset_canonical_group("Characters/Yasuke/Armor_LOD2.dds"));
        CHECK_EQ(sm_asset_canonical_group("Env/Trees/SM_Pine_01_lod1.uasset"),
                 sm_asset_canonical_group("Env/Trees/SM_Pine_01.uexp"));

        // 4. SMAS01 binary save/load roundtrip + O(1) lookup + case-insensitive match_substr + tap skip
        SmAssetIndex idx;
        uint32_t a_yasuke = idx.add_asset("Characters/Yasuke/Armor_LOD0.dds");
        uint32_t a_pine   = idx.add_asset("Env/Trees/SM_Pine_01_LOD0.dds");
        idx.add_tex_hash(h_tight, a_yasuke, (32u << 16u) | 32u);
        idx.add_ib_hash(h_ib16, a_pine, 6u);

        const std::string smas_path = "/tmp/smrast_unit_test.smas";
        REQUIRE(idx.save(smas_path));

        SmAssetIndex loaded;
        REQUIRE(loaded.load(smas_path));
        CHECK_EQ(loaded.asset_count(), 2u);
        CHECK_EQ(loaded.lookup_tex(h_pad), a_yasuke);
        CHECK_EQ(loaded.lookup_ib(h_ib32), a_pine);
        CHECK_EQ(loaded.lookup_tex(0x123456789ull), 0u);
        REQUIRE(loaded.get(a_yasuke) != nullptr);
        CHECK_EQ(loaded.get(a_yasuke)->path, "Characters/Yasuke/Armor_LOD0.dds");

        auto matched = loaded.match_substr("yasuke");
        CHECK_EQ(matched.size(), 1u);
        CHECK(matched.count(a_yasuke) == 1u);

        SmReplayTapConfig tcfg{};
        tcfg.skip_asset_ids = matched;
        SmReplayTapDrawMeta dm{};
        dm.asset_id = a_yasuke;
        CHECK(sm_replay_tap_should_skip_draw(dm, tcfg, nullptr, nullptr, nullptr, nullptr));
        dm.asset_id = a_pine;
        CHECK_FALSE(sm_replay_tap_should_skip_draw(dm, tcfg, nullptr, nullptr, nullptr, nullptr));

        std::remove(smas_path.c_str());
    }
}

// ============================================================================
// 17. Universal Pure-Transform-Provenance Entity Tree, O(1) Temporal Chain & Normal MRT
// ============================================================================
TEST_CASE("Pure-Transform-Provenance Entity Tree, O(1) H_prev->H_cur Chain & SPIR-V Normal MRT") {
    SUBCASE("sm_spirv_detect_fs_normal_mrt identifies N*0.5+0.5 world normal and rejects 12+12-bit packed velocity") {
        // Minimal GBuffer FS with 2 outputs:
        //   loc 0: clamp(N * 0.5 + 0.5, 0, 1)  -> world normal!
        //   loc 1: pow(|mv|*5, 0.25) * 4095 nibble-split (OpBitwiseAnd 0xFF, OpShiftRightLogical 8) -> packed velocity!
        SpvBuilder fs;
        fs.emit(sm_spv::OpCapability, {1u});
        fs.emit(sm_spv::OpExtInstImport, {1u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u}); // "GLSL.std.450"
        fs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        fs.emit(sm_spv::OpEntryPoint, {4u, 20u, 0x6e69616du, 0u, 15u, 16u, 17u});
        fs.emit(sm_spv::OpDecorate, {15u, sm_spv::DecorationLocation, 0u}); // out normal
        fs.emit(sm_spv::OpDecorate, {16u, sm_spv::DecorationLocation, 1u}); // out packed velocity
        fs.emit(sm_spv::OpDecorate, {17u, sm_spv::DecorationLocation, 0u}); // in N/mv
        fs.emit(sm_spv::OpTypeVoid, {2u});
        fs.emit(sm_spv::OpTypeFunction, {3u, 2u});
        fs.emit(sm_spv::OpTypeFloat, {4u, 32u});
        fs.emit(sm_spv::OpTypeInt, {5u, 32u, 0u});
        fs.emit(sm_spv::OpTypeVector, {6u, 4u, 4u}); // vec4
        fs.emit(sm_spv::OpTypeVector, {7u, 4u, 3u}); // vec3
        fs.emit(sm_spv::OpTypePointer, {8u, sm_spv::StorageClassOutput, 6u});
        fs.emit(sm_spv::OpTypePointer, {9u, sm_spv::StorageClassInput, 6u});
        fs.emit(sm_spv::OpVariable, {8u, 15u, sm_spv::StorageClassOutput});
        fs.emit(sm_spv::OpVariable, {8u, 16u, sm_spv::StorageClassOutput});
        fs.emit(sm_spv::OpVariable, {9u, 17u, sm_spv::StorageClassInput});
        fs.emit(sm_spv::OpConstant, {4u, 30u, 0x3f000000u}); // 0.5f
        fs.emit(sm_spv::OpConstant, {4u, 31u, 0x3e800000u}); // 0.25f
        fs.emit(sm_spv::OpConstant, {4u, 32u, 0x457ff000u}); // 4095.0f
        fs.emit(sm_spv::OpConstant, {5u, 33u, 255u});        // 0xFF
        fs.emit(sm_spv::OpConstant, {5u, 34u, 8u});          // 8
        fs.emit(sm_spv::OpConstant, {4u, 35u, 0x3f800000u}); // 1.0f
        fs.emit(sm_spv::OpFunction, {2u, 20u, 0u, 3u});
        fs.emit(sm_spv::OpLabel, {21u});
        fs.emit(sm_spv::OpLoad, {6u, 40u, 17u});             // load in vec4
        fs.emit(sm_spv::OpCompositeExtract, {4u, 41u, 40u, 0u});
        // Normal chain -> loc 0: Normalize(vec3) -> * 0.5 + 0.5 -> Store %15
        fs.emit(sm_spv::OpCompositeConstruct, {7u, 42u, 41u, 41u, 41u});
        fs.emit(sm_spv::OpExtInst, {7u, 43u, 1u, 69u, 42u}); // Normalize (GLSL.std.450 #69)
        fs.emit(sm_spv::OpCompositeExtract, {4u, 44u, 43u, 0u});
        fs.emit(133u, {4u, 45u, 44u, 30u});                  // OpFMul * 0.5
        fs.emit(129u, {4u, 46u, 45u, 30u});                  // OpFAdd + 0.5
        fs.emit(sm_spv::OpCompositeConstruct, {6u, 47u, 46u, 46u, 46u, 35u});
        fs.emit(sm_spv::OpStore, {15u, 47u});
        // Velocity chain -> loc 1: Pow(x, 0.25) -> * 4095 -> ConvertFToU -> & 0xFF / >> 8 -> ConvertUToF -> Store %16
        fs.emit(sm_spv::OpExtInst, {4u, 50u, 1u, 26u, 41u, 31u}); // Pow(#26) with 0.25f
        fs.emit(133u, {4u, 51u, 50u, 32u});                  // * 4095.0f
        fs.emit(109u, {5u, 52u, 51u});                       // OpConvertFToU
        fs.emit(199u, {5u, 53u, 52u, 33u});                  // OpBitwiseAnd & 0xFF
        fs.emit(194u, {5u, 54u, 52u, 34u});                  // OpShiftRightLogical >> 8
        fs.emit(112u, {4u, 55u, 53u});                       // OpConvertUToF
        fs.emit(112u, {4u, 56u, 54u});                       // OpConvertUToF
        fs.emit(sm_spv::OpCompositeConstruct, {6u, 57u, 55u, 56u, 35u, 35u});
        fs.emit(sm_spv::OpStore, {16u, 57u});
        fs.emit(253u, {}); // OpReturn
        fs.emit(sm_spv::OpFunctionEnd, {});

        REQUIRE(sm_spirv_validate_stream(fs.words));
        SmSpirvFsNormalInfo ni = sm_spirv_detect_fs_normal_mrt(fs.words);
        CHECK_EQ(ni.normal_loc, 0);
        CHECK_FALSE(ni.is_packed_velocity[0]);
        CHECK(ni.is_packed_velocity[1]);
    }

    SUBCASE("SmReplayTapTemporalTracker: O(1) H_prev->H_cur swapped multi-instance chain + 2-level 3D Entity Tree") {
        // 32x16 synthetic scene over 2 frames:
        //   - Yasuke (moving player): kimono (did=10) + head (did=11) + eyeballs (did=12, shared with Guard R!)
        //     share bit-identical M_cur! Hairpin (did=13) is a rigid bone socket 6 cm away!
        //   - Guard L (did=20 + did=21[slot 0 in f0, SWAPPED to slot 1 in f1!]): 131 cm away from Yasuke!
        //   - Guard R (did=21[slot 1 in f0, SWAPPED to slot 0 in f1!] + did=12 eyeballs + did=22 hat): 137 cm away!
        //   - Static Tree (did=30, STATIC_L2 persistent ID): zero flicker across frames!
        const uint32_t W = 32u, H = 16u;
        const size_t N = W * H;

        auto pack_inst = [](uint32_t h_cur, uint32_t h_prev, int16_t px, int16_t py, int16_t pz, uint32_t flags, uint32_t tag) {
            std::array<uint32_t, 4> u{};
            u[0] = h_cur;
            u[1] = h_prev;
            u[2] = static_cast<uint32_t>(static_cast<uint16_t>(px)) |
                   (static_cast<uint32_t>(static_cast<uint16_t>(py)) << 16u);
            u[3] = (static_cast<uint32_t>(static_cast<uint16_t>(pz)) << 16u) |
                   ((flags & 0xFu) << 12u) | (tag & 0xFFFu);
            return u;
        };

        std::vector<SmReplayTapDrawMeta> draws;
        auto add_draw = [&](uint32_t id, uint64_t ind_k, uint64_t vs_h) {
            SmReplayTapDrawMeta d{};
            d.draw_id = id; d.ind_key = ind_k; d.vs_hash = vs_h; d.fs_hash = 0x1000ull + id;
            draws.push_back(d);
        };
        add_draw(10u, 0xAAAA0010ull, 0x179a9e60ull); // Yasuke kimono (exclusive)
        add_draw(11u, 0xAAAA0011ull, 0xbc11c8aaull); // Yasuke head (exclusive)
        add_draw(12u, 0xAAAA0012ull, 0xbc11c8aaull); // Shared eyeballs (Yasuke + Guard R!)
        add_draw(13u, 0xAAAA0013ull, 0xb07c6d2full); // Yasuke hairpin (rigid socket 6 cm from root!)
        add_draw(20u, 0xBBBB0020ull, 0x179a9e60ull); // Guard L body
        add_draw(21u, 0xBBBB0021ull, 0x179a9e60ull); // Shared multi-instance coat (Guard L + Guard R, SWAPS slots!)
        add_draw(22u, 0xBBBB0022ull, 0xb07c6d2full); // Guard R hat (137 cm from Yasuke, 5 cm from Guard R!)
        add_draw(30u, 0xCCCC0030ull, 0xc2a1aec0ull); // Tree (STATIC_L2)

        const uint32_t F_DUAL = SM_INST_FLAG_DUAL_MAT | SM_INST_FLAG_WORLD_POS;
        const uint32_t F_STAT = SM_INST_FLAG_STATIC;

        auto fill_rect = [&](std::vector<uint32_t>& inst, std::vector<uint32_t>& dids, std::vector<float>& dep,
                             uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                             uint32_t did, std::array<uint32_t, 4> u, float z) {
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    size_t idx = static_cast<size_t>(y) * W + x;
                    dids[idx] = did;
                    dep[idx] = z;
                    for (int k = 0; k < 4; ++k) inst[idx * 4 + k] = u[k];
                }
            }
        };

        // Frame 0 transforms
        const uint32_t H_YAS_0 = 0x11110001u, H_YAS_1 = 0x11110002u;
        const uint32_t H_PIN_0 = 0x22220001u, H_PIN_1 = 0x22220002u;
        const uint32_t H_GL_0  = 0x33330001u, H_GL_1  = 0x33330002u;
        const uint32_t H_GR_0  = 0x44440001u, H_GR_1  = 0x44440002u;
        const uint32_t H_HAT_0 = 0x55550001u, H_HAT_1 = 0x55550002u;

        std::vector<uint32_t> inst0(N * 4u, 0u), did0(N, SM_REPLAY_TAP_NO_DRAW);
        std::vector<float> dep0(N, 0.0f);
        // Yasuke at (1000, 500, 16) cm -> kimono (8x8=64px), head (4x4=16px), eyeballs (2x2=4px), hairpin at (1006, 500, 16) cm (2x2=4px)
        fill_rect(inst0, did0, dep0,  8, 4, 16, 12, 10u, pack_inst(H_YAS_0, 0x11110000u, 1000, 500, 16, F_DUAL, 1u), 0.20f);
        fill_rect(inst0, did0, dep0, 10, 2, 14,  4, 11u, pack_inst(H_YAS_0, 0x11110000u, 1000, 500, 16, F_DUAL, 1u), 0.20f);
        fill_rect(inst0, did0, dep0, 11, 2, 13,  3, 12u, pack_inst(H_YAS_0, 0x11110000u, 1000, 500, 16, F_DUAL, 1u), 0.21f);
        fill_rect(inst0, did0, dep0, 14, 2, 16,  4, 13u, pack_inst(H_PIN_0, 0x22220000u, 1006, 500, 16, F_DUAL, 1u), 0.21f);
        // Guard L at (869, 500, 16) cm (131 cm away from Yasuke!)
        fill_rect(inst0, did0, dep0,  0, 4,  4, 12, 20u, pack_inst(H_GL_0, 0x33330000u, 869, 500, 16, F_DUAL, 1u), 0.12f);
        fill_rect(inst0, did0, dep0,  4, 4,  6, 12, 21u, pack_inst(H_GL_0, 0x33330000u, 869, 500, 16, F_DUAL, 1u), 0.12f);
        // Guard R at (1137, 500, 16) cm (137 cm away from Yasuke!) + shared eyeballs + rigid hat 5 cm from Guard R!
        fill_rect(inst0, did0, dep0, 20, 4, 26, 12, 21u, pack_inst(H_GR_0, 0x44440000u, 1137, 500, 16, F_DUAL, 1u), 0.10f);
        fill_rect(inst0, did0, dep0, 22, 4, 24,  5, 12u, pack_inst(H_GR_0, 0x44440000u, 1137, 500, 16, F_DUAL, 1u), 0.10f);
        fill_rect(inst0, did0, dep0, 21, 2, 25,  4, 22u, pack_inst(H_HAT_0, 0x55550000u, 1142, 500, 16, F_DUAL, 1u), 0.10f);
        // Static Tree
        fill_rect(inst0, did0, dep0, 28, 0, 32, 16, 30u, pack_inst(0x99990001u, 0x99990001u, 0, 0, 0, F_STAT, 1u), 0.02f);

        SmReplayTapConfig rcfg{};
        rcfg.auto_roi_enabled = true;
        rcfg.roi_x0 = 8; rcfg.roi_y0 = 2; rcfg.roi_x1 = 16; rcfg.roi_y1 = 12;
        rcfg.roi_min_z = 0.04f; rcfg.roi_min_px = 16u; rcfg.roi_min_pct = 60u;

        SmReplayTapTemporalTracker tracker;
        std::vector<uint64_t> uid0, uid1;
        std::vector<uint8_t> mask0, mask1;
        std::unordered_set<uint32_t> td0, td1;
        std::unordered_set<uint64_t> tind0, tind1;

        auto r0 = tracker.resolve_frame(W, H, inst0.data(), did0.data(), draws, uid0, dep0.data(), &rcfg, &mask0, &td0, &tind0);
        // All 4 parts of Yasuke (kimono, head, eyeballs, AND 6 cm hairpin!) must share ONE entity UID!
        const uint64_t u_yas0 = uid0[6 * W + 10];
        CHECK(u_yas0 != 0ull);
        CHECK_EQ(uid0[3 * W + 11], u_yas0); // head
        CHECK_EQ(uid0[2 * W + 12], u_yas0); // eyeballs (shared draw 12!)
        CHECK_EQ(uid0[3 * W + 15], u_yas0); // hairpin (Level-2 bone-socket attached!)
        // Guards must be DISTINCT entities from Yasuke and from each other!
        const uint64_t u_gl0 = uid0[6 * W + 2];
        const uint64_t u_gr0 = uid0[6 * W + 22];
        CHECK(u_gl0 != 0ull);
        CHECK(u_gr0 != 0ull);
        CHECK(u_gl0 != u_yas0);
        CHECK(u_gr0 != u_yas0);
        CHECK(u_gl0 != u_gr0);
        CHECK_EQ(uid0[6 * W + 5], u_gl0);   // Guard L coat (did=21) merges with Guard L body (did=20)!
        CHECK_EQ(uid0[4 * W + 23], u_gr0);  // Guard R eyeballs (shared draw 12) stays Guard R!
        CHECK_EQ(uid0[3 * W + 22], u_gr0);  // Guard R hat (5 cm from Guard R) attaches to Guard R, NOT Yasuke!
        // Auto-ROI locked onto Yasuke, mask includes hairpin (15,3) and excludes Guard R hat (22,3) & Guard R eyeballs (23,4)!
        CHECK_EQ(r0.target_entity_uid, u_yas0);
        CHECK_EQ(mask0[6 * W + 10], 255u);
        CHECK_EQ(mask0[3 * W + 15], 255u);  // hairpin included!
        CHECK_EQ(mask0[2 * W + 12], 255u);  // Yasuke eyeballs included!
        CHECK_EQ(mask0[4 * W + 23], 0u);    // Guard R eyeballs excluded!
        CHECK_EQ(mask0[3 * W + 22], 0u);    // Guard R hat excluded!
        // Exclusive hide keys include kimono(10), head(11), hairpin(13), and EXCLUDE shared eyeballs(12)!
        CHECK(tind0.count(0xAAAA0010ull) == 1u);
        CHECK(tind0.count(0xAAAA0011ull) == 1u);
        CHECK(tind0.count(0xAAAA0013ull) == 1u);
        CHECK(tind0.count(0xAAAA0012ull) == 0u);
        CHECK_EQ(r0.target_shared_draws, 1u);

        // Frame 1: everyone walks +50 cm (completely new H_cur, H_prev(f1) === H_cur(f0)!),
        // and Guard L / Guard R swap positions inside multi-instance draw 21!
        std::vector<uint32_t> inst1(N * 4u, 0u), did1(N, SM_REPLAY_TAP_NO_DRAW);
        std::vector<float> dep1(N, 0.0f);
        fill_rect(inst1, did1, dep1,  9, 4, 17, 12, 10u, pack_inst(H_YAS_1, H_YAS_0, 1050, 500, 16, F_DUAL, 1u), 0.20f);
        fill_rect(inst1, did1, dep1, 11, 2, 15,  4, 11u, pack_inst(H_YAS_1, H_YAS_0, 1050, 500, 16, F_DUAL, 1u), 0.20f);
        fill_rect(inst1, did1, dep1, 12, 2, 14,  3, 12u, pack_inst(H_YAS_1, H_YAS_0, 1050, 500, 16, F_DUAL, 1u), 0.21f);
        fill_rect(inst1, did1, dep1, 15, 2, 17,  4, 13u, pack_inst(H_PIN_1, H_PIN_0, 1059, 500, 16, F_DUAL, 1u), 0.21f);
        fill_rect(inst1, did1, dep1,  1, 4,  5, 12, 20u, pack_inst(H_GL_1,  H_GL_0,   919, 500, 16, F_DUAL, 1u), 0.12f);
        fill_rect(inst1, did1, dep1,  5, 4,  7, 12, 21u, pack_inst(H_GL_1,  H_GL_0,   919, 500, 16, F_DUAL, 1u), 0.12f);
        fill_rect(inst1, did1, dep1, 21, 4, 27, 12, 21u, pack_inst(H_GR_1,  H_GR_0,  1187, 500, 16, F_DUAL, 1u), 0.10f);
        fill_rect(inst1, did1, dep1, 23, 4, 25,  5, 12u, pack_inst(H_GR_1,  H_GR_0,  1187, 500, 16, F_DUAL, 1u), 0.10f);
        fill_rect(inst1, did1, dep1, 22, 2, 26,  4, 22u, pack_inst(H_HAT_1, H_HAT_0, 1192, 500, 16, F_DUAL, 1u), 0.10f);
        fill_rect(inst1, did1, dep1, 28, 0, 32, 16, 30u, pack_inst(0x99990001u, 0x99990001u, 0, 0, 0, F_STAT, 1u), 0.02f);

        auto r1 = tracker.resolve_frame(W, H, inst1.data(), did1.data(), draws, uid1, dep1.data(), &rcfg, &mask1, &td1, &tind1);
        CHECK(r1.chained_dual_mat >= 5u);
        // 100% BIT-EXACT temporal stability across moving frame 0 -> frame 1!
        CHECK_EQ(uid1[6 * W + 11], u_yas0); // Yasuke kimono
        CHECK_EQ(uid1[3 * W + 16], u_yas0); // Yasuke hairpin
        CHECK_EQ(uid1[6 * W + 6],  u_gl0);  // Guard L coat (did=21) -> ZERO FLICKER!
        CHECK_EQ(uid1[6 * W + 23], u_gr0);  // Guard R coat (did=21) -> ZERO FLICKER!
        CHECK_EQ(uid1[3 * W + 23], u_gr0);  // Guard R hat -> ZERO FLICKER!
        CHECK_EQ(uid1[8 * W + 30], uid0[8 * W + 30]); // Static tree -> ZERO FLICKER!
        CHECK_EQ(mask1[3 * W + 16], 255u);  // Hairpin stays masked in f1!
        CHECK_EQ(mask1[3 * W + 23], 0u);    // Guard R hat stays unmasked in f1!

        // Occluded inner-mesh depth-peel closure: newly exposed inner teeth draw (did=14) shares H_YAS_1!
        SmReplayTapDrawMeta d_teeth{};
        d_teeth.draw_id = 14u; d_teeth.ind_key = 0xAAAA0014ull; d_teeth.vs_hash = 0xde7980d3ull;
        draws.push_back(d_teeth);
        std::vector<uint32_t> inst_peel(N * 4u, 0u), did_peel(N, SM_REPLAY_TAP_NO_DRAW);
        std::vector<float> dep_peel(N, 0.0f);
        fill_rect(inst_peel, did_peel, dep_peel, 11, 3, 13, 5, 14u, pack_inst(H_YAS_1, H_YAS_0, 1050, 500, 16, F_DUAL, 1u), 0.19f);
        fill_rect(inst_peel, did_peel, dep_peel, 21, 4, 27, 12, 21u, pack_inst(H_GR_1, H_GR_0, 1187, 500, 16, F_DUAL, 1u), 0.10f);
        SmReplayTapEntityRef ref1{1836ull, r1.target_root_hcur, r1.target_root_px_cm, r1.target_root_py_cm, r1.target_root_pz_cm, r1.target_root_has_pos};
        CHECK_EQ(ref1.h_cur, H_YAS_1);
        std::unordered_set<uint64_t> peel_ind = tind1, peel_vb0, peel_ib;
        size_t exposed_px = 0u;
        size_t added_peel = sm_replay_tap_peel_exposed_draws(W, H, inst_peel.data(), did_peel.data(), draws, ref1, peel_ind, peel_vb0, peel_ib, &exposed_px);
        CHECK_EQ(added_peel, 1u);
        CHECK_EQ(exposed_px, 4u);
        CHECK(peel_ind.count(0xAAAA0014ull) == 1u);
        CHECK(peel_ind.count(0xBBBB0021ull) == 0u);
    }

    SUBCASE("sm_spirv_patch_fs_visbuf_id_mrt traces FragCoord -> OpImageFetch -> L1 -> L2 object ID -> L3 float transform loads") {
        // Minimal VisBuf Material Resolve FS (matches Nanite / Micropolygon deferred resolve):
        //   FragCoord -> OpImageFetch(u32 VisBuf) -> L1 SSBO[0] -> L2 SSBO[1] (obj_id=%52) -> L3 SSBO[2] (6 float transform loads)
        SpvBuilder fs;
        fs.emit(sm_spv::OpCapability, {1u}); // Shader
        fs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        fs.emit(sm_spv::OpEntryPoint, {4u, 20u, 0x6e69616du, 0u, 15u, 16u, 17u, 18u, 19u, 25u});
        fs.emit(sm_spv::OpDecorate, {15u, sm_spv::DecorationBuiltIn, 15u}); // BuiltIn FragCoord
        fs.emit(sm_spv::OpDecorate, {25u, sm_spv::DecorationLocation, 0u}); // out GBuffer col0
        fs.emit(sm_spv::OpTypeVoid, {1u});
        fs.emit(sm_spv::OpTypeFunction, {2u, 1u});
        fs.emit(sm_spv::OpTypeFloat, {3u, 32u});
        fs.emit(sm_spv::OpTypeInt, {4u, 32u, 0u});
        fs.emit(sm_spv::OpTypeVector, {5u, 3u, 4u}); // v4float
        fs.emit(sm_spv::OpTypeVector, {6u, 4u, 4u}); // v4uint
        fs.emit(sm_spv::OpTypeVector, {7u, 4u, 2u}); // v2uint
        fs.emit(sm_spv::OpTypeImage, {8u, 4u, 1u, 0u, 0u, 0u, 1u, 0u}); // Image2D uint
        fs.emit(sm_spv::OpTypeRuntimeArray, {9u, 4u});  // uint[]
        fs.emit(sm_spv::OpTypeStruct, {10u, 9u});       // SSBO { uint[] }
        fs.emit(sm_spv::OpTypePointer, {11u, sm_spv::StorageClassInput, 5u});
        fs.emit(sm_spv::OpTypePointer, {12u, 0u, 8u}); // StorageClassUniformConstant (0)
        fs.emit(sm_spv::OpTypePointer, {13u, sm_spv::StorageClassStorageBuffer, 10u});
        fs.emit(sm_spv::OpTypePointer, {14u, sm_spv::StorageClassStorageBuffer, 4u});
        fs.emit(sm_spv::OpTypePointer, {24u, sm_spv::StorageClassOutput, 5u});
        fs.emit(sm_spv::OpVariable, {11u, 15u, sm_spv::StorageClassInput});           // FragCoord
        fs.emit(sm_spv::OpVariable, {12u, 16u, 0u});                                  // VisBuf image (UniformConstant)
        fs.emit(sm_spv::OpVariable, {13u, 17u, sm_spv::StorageClassStorageBuffer});   // L1 VisibleCluster SSBO
        fs.emit(sm_spv::OpVariable, {13u, 18u, sm_spv::StorageClassStorageBuffer});   // L2 Instance SSBO
        fs.emit(sm_spv::OpVariable, {13u, 19u, sm_spv::StorageClassStorageBuffer});   // L3 Transform SSBO
        fs.emit(sm_spv::OpVariable, {24u, 25u, sm_spv::StorageClassOutput});          // GBuffer col0
        fs.emit(sm_spv::OpConstant, {4u, 30u, 0u});
        fs.emit(sm_spv::OpConstant, {4u, 31u, 7u});
        fs.emit(sm_spv::OpConstant, {4u, 32u, 1u});
        fs.emit(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        fs.emit(sm_spv::OpLabel, {21u});
        // FragCoord -> OpImageFetch(VisBuf) -> vis_id
        fs.emit(sm_spv::OpLoad, {5u, 40u, 15u});
        fs.emit(sm_spv::OpCompositeExtract, {3u, 41u, 40u, 0u});
        fs.emit(sm_spv::OpCompositeExtract, {3u, 42u, 40u, 1u});
        fs.emit(109u, {4u, 43u, 41u}); // OpConvertFToU
        fs.emit(109u, {4u, 44u, 42u});
        fs.emit(sm_spv::OpCompositeConstruct, {7u, 45u, 43u, 44u});
        fs.emit(sm_spv::OpLoad, {8u, 46u, 16u});
        fs.emit(95u, {6u, 47u, 46u, 45u, 2u, 30u}); // OpImageFetch Lod 0
        fs.emit(sm_spv::OpCompositeExtract, {4u, 48u, 47u, 0u}); // vis_id
        fs.emit(194u, {4u, 49u, 48u, 31u}); // cluster_idx = vis_id >> 7
        // L1: %17[cluster_idx] -> inst_slot (%50)
        fs.emit(sm_spv::OpAccessChain, {14u, 50u, 17u, 30u, 49u});
        fs.emit(sm_spv::OpLoad, {4u, 51u, 50u});
        // L2: %18[inst_slot] -> persistent obj_id (%53)
        fs.emit(sm_spv::OpAccessChain, {14u, 52u, 18u, 30u, 51u});
        fs.emit(sm_spv::OpLoad, {4u, 53u, 52u});
        // L3: %19[obj_id + 0..5] -> 6 float transform loads (via OpBitcast %float)
        uint32_t next_ssa = 60u;
        for (uint32_t k = 0; k < 6u; ++k) {
            uint32_t idx = (k == 0u) ? 53u : next_ssa++;
            if (k > 0u) fs.emit(128u, {4u, idx, 53u, 32u}); // OpIAdd
            uint32_t ptr = next_ssa++;
            uint32_t ld  = next_ssa++;
            uint32_t flt = next_ssa++;
            fs.emit(sm_spv::OpAccessChain, {14u, ptr, 19u, 30u, idx});
            fs.emit(sm_spv::OpLoad, {4u, ld, ptr});
            fs.emit(124u, {3u, flt, ld}); // OpBitcast %float
        }
        fs.emit(253u, {}); // OpReturn
        fs.emit(sm_spv::OpFunctionEnd, {});

        REQUIRE(sm_spirv_validate_stream(fs.words));
        auto vr = sm_spirv_patch_fs_visbuf_id_mrt(fs.words, 5u, 6u, true, 1u);
        CHECK(vr.patched);
        CHECK(vr.has_raw_inst_id);
        CHECK(vr.has_l2_pivot);
        CHECK(sm_spirv_validate_stream(fs.words));
        uint32_t max_out = 0u;
        CHECK(sm_spirv_max_io_location(fs.words, true, max_out));
        CHECK_EQ(max_out, 6u);
    }

    SUBCASE("Track B: sm_spirv_patch_fs_append_asset_mrt captures Bindless + classic 2D texture samples") {
        // Bindless FS: set=1, binding=2 OpTypeRuntimeArray(OpTypeImage 2D float) sampled with dynamic idx -> col2
        SpvBuilder fs;
        fs.emit(sm_spv::OpCapability, {1u});
        fs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        fs.emit(sm_spv::OpEntryPoint, {4u, 20u, 0x6e69616du, 0u, 15u, 16u}); // Fragment %20 "main" %15 (in) %16 (out)
        fs.emit(sm_spv::OpDecorate, {15u, sm_spv::DecorationLocation, 0u});
        fs.emit(sm_spv::OpDecorate, {16u, sm_spv::DecorationLocation, 2u});
        fs.emit(sm_spv::OpDecorate, {17u, 34u, 1u}); // DescriptorSet 1
        fs.emit(sm_spv::OpDecorate, {17u, 33u, 2u}); // Binding 2
        fs.emit(sm_spv::OpDecorate, {18u, 34u, 1u}); // DescriptorSet 1
        fs.emit(sm_spv::OpDecorate, {18u, 33u, 0u}); // Binding 0
        fs.emit(sm_spv::OpTypeVoid, {1u});
        fs.emit(sm_spv::OpTypeFunction, {2u, 1u});
        fs.emit(sm_spv::OpTypeFloat, {3u, 32u});
        fs.emit(sm_spv::OpTypeInt, {4u, 32u, 0u});
        fs.emit(sm_spv::OpTypeVector, {5u, 3u, 4u}); // v4float
        fs.emit(sm_spv::OpTypeVector, {6u, 3u, 2u}); // v2float
        fs.emit(sm_spv::OpTypeImage, {7u, 3u, 1u, 0u, 0u, 0u, 1u, 0u}); // Image2D float sampled=1
        fs.emit(26u, {8u});      // OpTypeSampler
        fs.emit(27u, {9u, 7u});  // OpTypeSampledImage
        fs.emit(sm_spv::OpTypeRuntimeArray, {10u, 7u});
        fs.emit(sm_spv::OpTypePointer, {11u, sm_spv::StorageClassInput, 4u});
        fs.emit(sm_spv::OpTypePointer, {12u, sm_spv::StorageClassOutput, 5u});
        fs.emit(sm_spv::OpTypePointer, {13u, 0u, 10u}); // UniformConstant ptr to RuntimeArray<Image2D>
        fs.emit(sm_spv::OpTypePointer, {14u, 0u, 7u});  // UniformConstant ptr to Image2D
        fs.emit(sm_spv::OpTypePointer, {19u, 0u, 8u});  // UniformConstant ptr to Sampler
        fs.emit(sm_spv::OpVariable, {11u, 15u, sm_spv::StorageClassInput});
        fs.emit(sm_spv::OpVariable, {12u, 16u, sm_spv::StorageClassOutput});
        fs.emit(sm_spv::OpVariable, {13u, 17u, 0u});
        fs.emit(sm_spv::OpVariable, {19u, 18u, 0u});
        fs.emit(sm_spv::OpConstant, {3u, 25u, 0x3f000000u}); // 0.5f
        fs.emit(sm_spv::OpConstantComposite, {6u, 26u, 25u, 25u}); // vec2(0.5)
        fs.emit(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        fs.emit(sm_spv::OpLabel, {21u});
        fs.emit(sm_spv::OpLoad, {4u, 30u, 15u}); // dynamic tex_idx
        fs.emit(sm_spv::OpAccessChain, {14u, 31u, 17u, 30u});
        fs.emit(sm_spv::OpLoad, {7u, 32u, 31u});
        fs.emit(sm_spv::OpLoad, {8u, 33u, 18u});
        fs.emit(86u, {9u, 34u, 32u, 33u}); // OpSampledImage
        fs.emit(87u, {5u, 35u, 34u, 26u}); // OpImageSampleImplicitLod
        fs.emit(sm_spv::OpStore, {16u, 35u});
        fs.emit(253u, {});
        fs.emit(sm_spv::OpFunctionEnd, {});

        REQUIRE(sm_spirv_validate_stream(fs.words));
        auto ar = sm_spirv_patch_fs_append_asset_mrt(fs.words, 7u);
        CHECK(ar.patched);
        CHECK(ar.has_tex_sample);
        CHECK_EQ(ar.num_captured, 1u);
        CHECK(sm_spirv_validate_stream(fs.words));
        uint32_t max_out = 0u;
        CHECK(sm_spirv_max_io_location(fs.words, true, max_out));
        CHECK_EQ(max_out, 7u);
    }

    SUBCASE("Track B: sm_replay_tap_resolve_pixel_assets + TemporalTracker asset fallback") {
        SmDsImgViewMap ds_views;
        ds_views[0xD100ull][2u].assign(5u, 0ull);
        ds_views[0xD100ull][2u][2u] = 0x1002ull;
        ds_views[0xD100ull][2u][3u] = 0x1003ull;

        std::unordered_map<uint64_t, uint64_t> view_to_img = {
            {0x1002ull, 0xA002ull},
            {0x1003ull, 0xA003ull},
        };
        std::unordered_map<uint64_t, uint64_t> img_hash = {
            {0xA002ull, 0xCAFEBABE11112222ull},
            {0xA003ull, 0xDEADBEEF33334444ull},
        };
        SmAssetIndex idx;
        const uint32_t a1 = idx.add_asset("Env/Kyoto/Ground_Stone_D");
        idx.add_tex_hash(0xDEADBEEF33334444ull, a1);
        const SmAssetEntry* e1 = idx.get(a1);
        REQUIRE(e1 != nullptr);
        std::unordered_map<uint64_t, uint32_t> img_aid = {
            {0xA003ull, a1},
        };

        std::vector<SmReplayTapDrawMeta> draws(2);
        draws[0].draw_id = 0u;
        draws[0].bound_ds[1] = 0xD100ull;
        draws[1].draw_id = 1u;
        draws[1].bound_ds[1] = 0xD100ull;

        // 2x1 pixels: px0 samples bindless (set=1, bind=2, idx=2 -> content hash only),
        //             px1 samples bindless (set=1, bind=2, idx=3 -> SMAS01 group_hash!)
        const uint32_t sb = (1u << 31u) | (1u << 16u) | 2u;
        const uint32_t asset_rgba[8] = {
            2u, sb, 0u, 0u,
            3u, sb, 0u, 0u,
        };
        const uint32_t dids[2] = {0u, 1u};
        std::vector<uint64_t> out_h;
        std::vector<uint32_t> out_aid;
        auto stats = sm_replay_tap_resolve_pixel_assets(
            2u, 1u, asset_rgba, dids, draws, ds_views, view_to_img, img_hash, img_aid, &idx, out_h, &out_aid);
        CHECK_EQ(stats.covered_px, 2u);
        CHECK_EQ(stats.tex_resolved_px, 2u);
        CHECK_EQ(stats.content_hashed_px, 2u);
        CHECK_EQ(stats.smas_hit_px, 1u);
        CHECK_EQ(stats.unique_assets, 2u);
        CHECK(out_h[0] != 0ull);
        CHECK_EQ(out_h[1], e1->group_hash);
        CHECK_EQ(out_aid[0], 0u);
        CHECK_EQ(out_aid[1], a1);

        // Verify TemporalTracker uses Track B asset hash for kind==4 fallback pixels across different draw_ids
        SmReplayTapTemporalTracker tracker;
        const uint32_t fallback_inst[8] = {
            0u, 0u, 0u, 1u, // w2=0 (kind=4 fallback)
            0u, 0u, 0u, 1u,
        };
        std::vector<uint64_t> uids_f0, uids_f1;
        tracker.resolve_frame(2u, 1u, fallback_inst, dids, draws, uids_f0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out_h.data());
        const uint32_t dids_swapped[2] = {1u, 0u}; // draw_id changed on next frame, asset hash stayed identical!
        tracker.resolve_frame(2u, 1u, fallback_inst, dids_swapped, draws, uids_f1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, out_h.data());
        CHECK(uids_f0[0] != 0ull);
        CHECK_EQ(uids_f0[0], uids_f1[0]);
        CHECK_EQ(uids_f0[1], uids_f1[1]);
        CHECK(uids_f0[0] != uids_f0[1]);
    }
}
