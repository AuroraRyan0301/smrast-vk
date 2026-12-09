#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "smrast_flags.h"
#include "smrast_config.h"
#include "smrast_batch_plan.h"
#include "smrast_dispatch.h"

#include <cstdlib>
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
        CHECK_EQ(c.bin_ctas_per_sm, 16u);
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
        CHECK_EQ(c.discard_peels, 6u);
        CHECK_EQ(c.blend_peels, 6u);
        CHECK_EQ(c.mdi_compact_min, 8u);
    }

    SUBCASE("NO_SP_OVF zeroes both overflow round budgets") {
        ScopedEnv novf("SMRAST_NO_SP_OVF", "1");
        SmConfig c = sm_config_load_from_env();
        CHECK_EQ(c.sp_ovf_rounds, 0u);
        CHECK_EQ(c.sp_ovf_blend_rounds, 0u);
        CHECK_EQ(sm_compute_sp_ovf_rounds(10u, false, c), 0u);
        CHECK_EQ(sm_compute_sp_ovf_rounds(10u, true, c), 0u);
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
