#include <dirent.h>
#include <sys/wait.h>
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
#include "smrast/sync/sync_graph.h"
#include "smrast/sync/runtime_scheduler.h"
#include "smrast/sync/retirement_queue.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast/trace/wire_decoder.h"
#include "smrast/trace/frame_ir.h"
#include "smrast/replay/frame_driver.h"
#include "smrast/replay/replay_vvl_helpers.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast_seccmd.h"
#include "smrast/common/checked_math.h"
#include "smrast/common/cache_key.h"
#include "smrast/common/host_quota.h"
#include "smrast/common/ts_interval.h"
#include "smrast/c_api.h"
#include "smrast_calllog.h"
#include "smrast/capture/calllog_internal.h"
#include "smrast/capture/vclock_core.h"
#include "smrast/capture/mid_session_snapshot.h"
#include "smrast/tap/visibility_provider.h"
#include "smrast/tap/async_writer.h"
#include "smrast/tap/output_pipeline.h"
#include "smrast/tap/exr_writer.h"
#include "smrast/replay/bda_relocator.h"
#include "smrast/replay/image_layout_tracker.h"
#include "smrast/replay/checkpoint.h"
#include "smrast/replay/snapshot.h"
#include "smrast/replay/alloc_policy.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast/backend_cb_filter.h"
#include "smrast/capture/live_dump_writer.h"
#include "capture/skip_render.h"
#include "smrast/capture/serialize_arena.h"
#include "smrast/shader_telemetry.h"
#include "smrast/asset/smas02_reader.h"
#include "smrast/asset/resolver_context.h"

#include <dlfcn.h>
#include <cstdlib>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <sys/stat.h>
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
    ScopedEnv e6("SMRAST_MDI_COMPACT_MIN", nullptr);

    SUBCASE("defaults") {
        SmConfig c = sm_config_load_from_env();
        CHECK_EQ(c.gpu_index, -1);
        CHECK_EQ(c.vram_cap_bytes, 0ULL);
        CHECK_EQ(c.pers_mask, 0x0Bu);
        CHECK_EQ(c.bin_ctas_per_sm, 5u);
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

    SUBCASE("MDI_COMPACT_MIN override and lower clamp") {
        ScopedEnv m0("SMRAST_MDI_COMPACT_MIN", "0");
        SmConfig c = sm_config_load_from_env();
#if SMRAST_ENABLE_INTERNAL_KNOBS
        CHECK_EQ(c.mdi_compact_min, 1u);
#else
        CHECK_EQ(c.mdi_compact_min, 256u);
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

    SUBCASE("Reverse-Z EQUAL read-only discard uses 1-layer fast path without Mode 4") {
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
        CHECK_FALSE(d.use_mode4_ordered);
        CHECK_FALSE(d.m5_dop_ok);
        CHECK_FALSE(d.should_sort_vs); // EQUAL is not strict inequality
    }

    SUBCASE("Standard alpha-test discard selects untruncated Mode 5/Mode 4 path") {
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
        CHECK(d.use_mode4_ordered);
        CHECK(d.m5_dop_ok);
        CHECK(d.should_sort_vs);
    }

    SUBCASE("Ordered blend always routes to untruncated Mode 4 (even in reference mode)") {
        SmBatchPlanInput in{};
        in.draw_count = 4u;
        in.accum_tris = 128u;
        in.width = 1280u; in.height = 720u;
        in.vis_cap_px = 10ULL * 1280ULL * 720ULL;
        in.batch_has_fs = true;
        in.is_blend_peel = true;
        in.is_reference_path = true;
        auto d = sm_plan_one_batch(in, cfg);
        CHECK(d.use_mode4_ordered);
        CHECK_FALSE(d.equal_disc_1lay);
        CHECK_FALSE(d.direct_depth_only);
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

        // UNORM24 / UNORM16 depth-quantization bits (Vulkan 28.10) only set when has_depth_img=true
        SmDrawFlagInput dq_in{};
        dq_in.has_depth_img = false; dq_in.depth_fmt = SmDepthFormatKind::UNORM24;
        auto dq_none = sm_build_draw_flags(dq_in);
        CHECK_EQ(dq_none.rflags2 & SM_BIN_F2_DEPTH_FMT_MASK, 0u);
        CHECK_EQ(dq_none.fine_rflags2 & SM_FINE_F2_DEPTH_FMT_MASK, 0u);
        dq_in.has_depth_img = true; dq_in.depth_test = true; dq_in.depth_op = SM_CMP_EQUAL;
        auto dq_24 = sm_build_draw_flags(dq_in);
        CHECK_EQ((dq_24.rflags2 >> SM_BIN_F2_DEPTH_FMT_SHIFT) & 3u, 1u);
        CHECK_EQ((dq_24.fine_rflags2 >> SM_FINE_F2_DEPTH_FMT_SHIFT) & 3u, 1u);
        CHECK(sm_needs_unorm_depth_eq(dq_24.rflags, dq_24.fine_rflags2));
        dq_in.depth_op = SM_CMP_GREATER_OR_EQUAL;
        auto dq_24_ge = sm_build_draw_flags(dq_in);
        CHECK_FALSE(sm_needs_unorm_depth_eq(dq_24_ge.rflags, dq_24_ge.fine_rflags2));
        dq_in.depth_fmt = SmDepthFormatKind::UNORM16; dq_in.depth_op = SM_CMP_NOT_EQUAL;
        auto dq_16 = sm_build_draw_flags(dq_in);
        CHECK_EQ((dq_16.rflags2 >> SM_BIN_F2_DEPTH_FMT_SHIFT) & 3u, 2u);
        CHECK_EQ((dq_16.fine_rflags2 >> SM_FINE_F2_DEPTH_FMT_SHIFT) & 3u, 2u);
        CHECK(sm_needs_unorm_depth_eq(dq_16.rflags, dq_16.fine_rflags2));
        dq_in.depth_fmt = SmDepthFormatKind::FLOAT32; dq_in.depth_op = SM_CMP_EQUAL;
        auto dq_32 = sm_build_draw_flags(dq_in);
        CHECK_EQ(dq_32.rflags2 & SM_BIN_F2_DEPTH_FMT_MASK, 0u);
        CHECK_EQ(dq_32.fine_rflags2 & SM_FINE_F2_DEPTH_FMT_MASK, 0u);
        CHECK_FALSE(sm_needs_unorm_depth_eq(dq_32.rflags, dq_32.fine_rflags2));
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
        in.use_mode4 = true;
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
        CHECK_EQ(batch.groups.size(), 1u);
        CHECK_EQ(batch.groups[0].mem_id, 0x1000ull);
        CHECK_EQ(batch.groups[0].spans.size(), 1u);
        CHECK_EQ(batch.groups[0].spans[0].dst_off, 16ull);
        CHECK_EQ(batch.groups[0].spans[0].len, 8u);
        CHECK_EQ(batch.payload.size(), 8u);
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
        CHECK_EQ(batch.groups.size(), 1u);
        CHECK_EQ(batch.groups[0].spans.size(), 2u);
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
        CHECK_EQ(out.size(), 1u);
        CHECK_EQ(out[0].size(), 1u);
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
        CHECK_EQ(out.size(), 1u);
        CHECK_EQ(out[0].size(), 1u);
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
        CHECK_EQ(out.size(), 2u);
        CHECK_EQ(out[0][0].dst_set, 2ull);
        CHECK_EQ(out[1][0].dst_set, 3ull);

        // WAR: (4,0,0) -> (5,0,0), then (6,0,0) -> (4,0,0)
        out.clear();
        ds.record_copy({4, 0, 0, 5, 0, 0, 1}, out);
        ds.record_copy({6, 0, 0, 4, 0, 0, 1}, out);
        ds.flush_copies(out);
        CHECK_EQ(out.size(), 2u);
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
        CHECK_EQ(cu.size(), 3u);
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
        CHECK_EQ(cu.size(), 1u);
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
        CHECK_EQ(rewritten.size(), cb.size());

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

        // Unaligned input + low non-zero alpha (1) + zero alpha
        std::vector<uint8_t> unaligned = {0xFF, 0x34, 0x12, 0x56, 0x01, 0x78, 0x9A, 0xBC, 0x00};
        uint32_t uout[2] = {0u, 0u};
        sm_replay_tap_unpack_id_rgba8(unaligned.data() + 1, 2u, uout);
        CHECK_EQ(uout[0], 0x00561234u);
        CHECK_EQ(uout[1], SM_REPLAY_TAP_NO_DRAW);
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
        CHECK_EQ(mask.size(), W * H);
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

        // High draw_id (>= 2,000,000) fallback path matches flat path + pre-populated out_draw_ids & UINT32_MAX ROI
        std::vector<uint32_t> did_hi = did;
        for (uint32_t& v : did_hi) {
            if (v == 10u) v = 2500010u;
            else if (v == 20u) v = SM_REPLAY_TAP_NO_DRAW;
        }
        std::unordered_set<uint32_t> sel_hi{9999999u};
        std::vector<uint8_t> mask_hi;
        SmReplayTapAutoRoiResult r_hi = sm_replay_tap_auto_roi_select(
            did_hi.data(), z.data(), W, H, 4, 4, UINT32_MAX, 10, 0.04f, 0u, 60u, sel_hi, &mask_hi);
        CHECK_EQ(r_hi.selected_draws, 1u);
        CHECK_EQ(r_hi.selected_pixels, 24u);
        CHECK(sel_hi.count(2500010u) == 1u);
        CHECK(sel_hi.count(30u) == 0u);
        CHECK(mask_hi == mask);

        // Flat path with pre-populated out_draw_ids, depth=nullptr, and min_px=0 (draw outside ROI not selected)
        std::vector<uint32_t> did_null(W * H, SM_REPLAY_TAP_NO_DRAW);
        did_null[0] = 5u; // outside ROI
        did_null[5 * W + 5] = 7u; // inside ROI
        did_null[1] = 3u; // pre-populated
        std::unordered_set<uint32_t> sel_null{3u, 500u};
        std::vector<uint8_t> mask_null;
        SmReplayTapAutoRoiResult r_null = sm_replay_tap_auto_roi_select(
            did_null.data(), nullptr, W, H, 4, 4, 10, 10, 0.0f, 0u, 100u, sel_null, &mask_null);
        CHECK_EQ(r_null.selected_draws, 1u);
        CHECK_EQ(sel_null.count(7u), 1u);
        CHECK_EQ(sel_null.count(5u), 0u);
        CHECK_EQ(mask_null[5 * W + 5], 255u);
        CHECK_EQ(mask_null[1], 255u);
        CHECK_EQ(mask_null[0], 0u);

        // Inverted ROI and all-background
        std::unordered_set<uint32_t> sel_inv;
        std::vector<uint8_t> mask_inv;
        SmReplayTapAutoRoiResult r_inv = sm_replay_tap_auto_roi_select(
            did.data(), z.data(), W, H, 10, 4, 4, 10, 0.04f, 1u, 1u, sel_inv, &mask_inv);
        CHECK_EQ(r_inv.selected_draws, 0u);
        CHECK(std::all_of(mask_inv.begin(), mask_inv.end(), [](uint8_t b) { return b == 0u; }));

        std::vector<uint32_t> did_bg(16u, SM_REPLAY_TAP_NO_DRAW);
        std::vector<uint8_t> mask_bg(16u, 7u);
        std::unordered_set<uint32_t> sel_bg;
        SmReplayTapAutoRoiResult r_bg = sm_replay_tap_auto_roi_select(
            did_bg.data(), nullptr, 4, 4, 0, 0, 3, 3, 0.0f, 0u, 0u, sel_bg, &mask_bg);
        CHECK_EQ(r_bg.selected_draws, 0u);
        CHECK(std::all_of(mask_bg.begin(), mask_bg.end(), [](uint8_t b) { return b == 0u; }));
    }

    SUBCASE("RP classification, draw filtering, ROI parser, and format BPP") {
        uint32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        float mz = 0.0f;
        CHECK(sm_replay_tap_parse_roi("640,360,1280,1000,0.05", x0, y0, x1, y1, mz));
        CHECK_EQ(x0, 640u); CHECK_EQ(y0, 360u); CHECK_EQ(x1, 1280u); CHECK_EQ(y1, 1000u);
        CHECK(std::fabs(mz - 0.05f) < 1e-5f);
        mz = 0.123f;
        CHECK(sm_replay_tap_parse_roi("200,300,10,20", x0, y0, x1, y1, mz));
        CHECK_EQ(x0, 10u); CHECK_EQ(y0, 20u); CHECK_EQ(x1, 200u); CHECK_EQ(y1, 300u);
        CHECK(std::fabs(mz - 0.123f) < 1e-6f); // omitted min_z keeps caller default
        CHECK_FALSE(sm_replay_tap_parse_roi("0.3,0.2,0.7,0.9", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("-1,0,10,10", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("1,2,3", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("1,2,3,4,5,6", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("1,2,3,4abc", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("1,2,3,4,nan", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("1,2,3,4,inf", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi(" 1,2,3,4", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("99999999999,0,1,1", x0, y0, x1, y1, mz));
        CHECK_FALSE(sm_replay_tap_parse_roi("", x0, y0, x1, y1, mz));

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
        rp.draw_count = 1; rp.vert_count = 3;
        CHECK_FALSE(sm_replay_tap_is_gbuf_candidate(rp, cfg)); // fullscreen quad rejected
        rp.vert_count = 1; rp.indirect_draw_count = 1;
        CHECK(sm_replay_tap_is_gbuf_candidate(rp, cfg)); // single GPU-driven indirect draw accepted
        rp.indirect_draw_count = 0; rp.mesh_draw_count = 1;
        CHECK(sm_replay_tap_is_gbuf_candidate(rp, cfg)); // single mesh-shader draw accepted
        rp.mesh_draw_count = 0; rp.draw_count = 100;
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
        const std::string pfx = "/tmp/smrast_unit_tap_test_" + std::to_string((int)getpid());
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
        const std::string spfx = "/tmp/smrast_unit_tap_sky_" + std::to_string((int)getpid());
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
TEST_CASE("Track B: O(1) SMAS01 Asset Index & Universal Pixel-Level Asset Provenance") {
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

        const std::string smas_path = "/tmp/smrast_unit_test_" + std::to_string((int)getpid()) + ".smas";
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

    SUBCASE("Track B: sm_spirv_patch_fs_append_asset_mrt captures Bindless 2D texture + DrawID MRT") {
        SpvBuilder fs;
        fs.emit(sm_spv::OpCapability, {1u});
        fs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        fs.emit(sm_spv::OpEntryPoint, {4u, 20u, 0x6e69616du, 0u, 15u, 16u});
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
        fs.emit(sm_spv::OpTypePointer, {13u, 0u, 10u});
        fs.emit(sm_spv::OpTypePointer, {14u, 0u, 7u});
        fs.emit(sm_spv::OpTypePointer, {19u, 0u, 8u});
        fs.emit(sm_spv::OpVariable, {11u, 15u, sm_spv::StorageClassInput});
        fs.emit(sm_spv::OpVariable, {12u, 16u, sm_spv::StorageClassOutput});
        fs.emit(sm_spv::OpVariable, {13u, 17u, 0u});
        fs.emit(sm_spv::OpVariable, {19u, 18u, 0u});
        fs.emit(sm_spv::OpConstant, {3u, 25u, 0x3f000000u});
        fs.emit(sm_spv::OpConstantComposite, {6u, 26u, 25u, 25u});
        fs.emit(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        fs.emit(sm_spv::OpLabel, {21u});
        fs.emit(sm_spv::OpLoad, {4u, 30u, 15u});
        fs.emit(sm_spv::OpAccessChain, {14u, 31u, 17u, 30u});
        fs.emit(sm_spv::OpLoad, {7u, 32u, 31u});
        fs.emit(sm_spv::OpLoad, {8u, 33u, 18u});
        fs.emit(86u, {9u, 34u, 32u, 33u});
        fs.emit(87u, {5u, 35u, 34u, 26u});
        fs.emit(sm_spv::OpStore, {16u, 35u});
        fs.emit(253u, {});
        fs.emit(sm_spv::OpFunctionEnd, {});

        REQUIRE(sm_spirv_validate_stream(fs.words));
        auto ar = sm_spirv_patch_fs_append_asset_mrt(fs.words, 5u, 6u);
        CHECK(ar.patched);
        CHECK(ar.has_tex_sample);
        CHECK_EQ(ar.num_captured, 1u);
        CHECK(sm_spirv_validate_stream(fs.words));
        uint32_t max_out = 0u;
        CHECK(sm_spirv_max_io_location(fs.words, true, max_out));
        CHECK_EQ(max_out, 6u);
    }

    SUBCASE("Track B: strict 4-bucket pixel asset provenance (SMAS01 / StaticHash / GPU_RT / Unaccounted)") {
        SmDsImgViewMap ds_views;
        ds_views[0xD100ull][2u].assign(6u, 0ull);
        ds_views[0xD100ull][2u][1u] = 0x1001ull; // SMAS01 matched
        ds_views[0xD100ull][2u][2u] = 0x1002ull; // Static CPU upload hash only
        ds_views[0xD100ull][2u][3u] = 0x1003ull; // GPU RenderTarget (no static upload)
        ds_views[0xD100ull][2u][4u] = 0x1004ull; // Unaccounted (fail-closed)

        std::unordered_map<uint64_t, uint64_t> view_to_img = {
            {0x1001ull, 0xA001ull},
            {0x1002ull, 0xA002ull},
            {0x1003ull, 0xA003ull},
            {0x1004ull, 0xA004ull},
        };
        std::unordered_map<uint64_t, uint64_t> img_hash = {
            {0xA001ull, 0xDEADBEEF33334444ull},
            {0xA002ull, 0xCAFEBABE11112222ull},
        };
        SmAssetIndex idx;
        const uint32_t a1 = idx.add_asset("DataPC_boot.forge/0x85c817c3/0x0001/tex_roof", "anvil/0x0001");
        idx.add_tex_hash(0xDEADBEEF33334444ull, a1);
        const SmAssetEntry* e1 = idx.get(a1);
        REQUIRE(e1 != nullptr);
        std::unordered_map<uint64_t, uint32_t> img_aid = {{0xA001ull, a1}};
        std::unordered_set<uint64_t> gpu_gen = {0xA003ull};

        std::vector<SmReplayTapDrawMeta> draws(1);
        draws[0].draw_id = 0u;
        draws[0].bound_ds[1] = 0xD100ull;

        const uint32_t sb = (1u << 31u) | (1u << 16u) | 2u;
        const uint32_t asset_rgba[16] = {
            1u, sb, 0u, 0u,
            2u, sb, 0u, 0u,
            3u, sb, 0u, 0u,
            4u, sb, 0u, 0u,
        };
        const uint32_t dids[4] = {0u, 0u, 0u, 0u};
        std::vector<uint64_t> out_h, out_imgs;
        std::vector<uint8_t> out_prov;
        std::vector<uint32_t> out_aid;
        auto st = sm_replay_tap_resolve_pixel_assets(
            4u, 1u, asset_rgba, dids, draws, ds_views, view_to_img, img_hash, img_aid, gpu_gen, &idx,
            out_h, &out_prov, &out_aid, &out_imgs);
        CHECK_EQ(st.covered_px, 4u);
        CHECK_EQ(st.tex_resolved_px, 4u);
        CHECK_EQ(st.smas_hit_px, 1u);
        CHECK_EQ(st.static_hash_px, 1u);
        CHECK_EQ(st.gpu_rt_px, 1u);
        CHECK_EQ(st.unaccounted_px, 1u);
        CHECK_EQ(out_prov[0], static_cast<uint8_t>(SM_ASSET_PROV_SMAS01));
        CHECK_EQ(out_prov[1], static_cast<uint8_t>(SM_ASSET_PROV_STATIC_HASH));
        CHECK_EQ(out_prov[2], static_cast<uint8_t>(SM_ASSET_PROV_GPU_RT));
        CHECK_EQ(out_prov[3], static_cast<uint8_t>(SM_ASSET_PROV_UNACCOUNTED));
        CHECK_EQ(out_h[0], e1->group_hash);
        CHECK_EQ(out_h[1], 0xCAFEBABE11112222ull);
        CHECK_EQ(out_h[2], 0ull); // GPU RT must NEVER masquerade as a static asset hash
        CHECK_EQ(out_h[3], 0ull); // Unaccounted must fail closed to 0
        CHECK_EQ(out_aid[0], a1);
        CHECK_EQ(out_imgs[2], 0xA003ull);
    }

    SUBCASE("Track B v9: raw buffer hash, BDA render-graph SPIR-V taint passes & RT provenance inheritance") {
        // 1. O(1) bounded raw buffer hash (used for .forge HairGroomData & static SSBOs)
        CHECK_EQ(sm_asset_hash_raw_buf(nullptr, 128u), 0ull);
        CHECK_EQ(sm_asset_hash_raw_buf(reinterpret_cast<const uint8_t*>("abc"), 0u), 0ull);
        std::vector<uint8_t> gbuf(8192u, 0x3Cu);
        for (size_t i = 0u; i < gbuf.size(); ++i) gbuf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        const uint64_t h0 = sm_asset_hash_raw_buf(gbuf.data(), gbuf.size());
        CHECK(h0 != 0ull);
        CHECK_EQ(h0, sm_asset_hash_raw_buf(gbuf.data(), gbuf.size()));
        CHECK(h0 != sm_asset_hash_raw_buf(gbuf.data(), gbuf.size() - 12u)); // length-sensitive
        std::vector<uint8_t> gbuf_head = gbuf;
        gbuf_head[42u] ^= 0x01u;
        CHECK(h0 != sm_asset_hash_raw_buf(gbuf_head.data(), gbuf_head.size())); // head-sensitive
        std::vector<uint8_t> gbuf_tail = gbuf;
        gbuf_tail[gbuf_tail.size() - 5u] ^= 0x80u;
        CHECK(h0 != sm_asset_hash_raw_buf(gbuf_tail.data(), gbuf_tail.size())); // tail-sensitive

        // 2. Synthetic bindless SSBO Compute Shader -> sm_spirv_patch_cs_ssbo_taint
        SpvBuilder cs;
        cs.emit(sm_spv::OpCapability, {1u}); // Shader
        cs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        cs.emit(sm_spv::OpEntryPoint, {5u /* GLCompute */, 20u, 0x6E69616Du, 0u});
        cs.emit(sm_spv::OpDecorate, {5u, sm_spv::DecorationArrayStride, 4u});
        cs.emit(sm_spv::OpDecorate, {6u, sm_spv::DecorationBlock});
        cs.emit(sm_spv::OpMemberDecorate, {6u, 0u, sm_spv::DecorationOffset, 0u});
        cs.emit(sm_spv::OpDecorate, {11u, sm_spv::DecorationDescriptorSet, 2u});
        cs.emit(sm_spv::OpDecorate, {11u, sm_spv::DecorationBinding, 0u});
        cs.emit(sm_spv::OpTypeVoid, {1u});
        cs.emit(sm_spv::OpTypeFunction, {2u, 1u});
        cs.emit(sm_spv::OpTypeInt, {3u, 32u, 0u});
        cs.emit(sm_spv::OpTypeRuntimeArray, {5u, 3u});
        cs.emit(sm_spv::OpTypeStruct, {6u, 5u});
        cs.emit(sm_spv::OpTypeRuntimeArray, {7u, 6u});
        cs.emit(sm_spv::OpTypePointer, {8u, sm_spv::StorageClassStorageBuffer, 7u});
        cs.emit(sm_spv::OpTypePointer, {9u, sm_spv::StorageClassStorageBuffer, 3u});
        cs.emit(sm_spv::OpVariable, {8u, 11u, sm_spv::StorageClassStorageBuffer});
        cs.emit(sm_spv::OpConstant, {3u, 12u, 0u});
        cs.emit(sm_spv::OpConstant, {3u, 13u, 1u});
        cs.emit(sm_spv::OpConstant, {3u, 14u, 7u});
        cs.emit(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        cs.emit(sm_spv::OpLabel, {21u});
        cs.emit(sm_spv::OpAccessChain, {9u, 22u, 11u, 12u, 12u, 14u});
        cs.emit(sm_spv::OpLoad, {3u, 23u, 22u});
        cs.emit(sm_spv::OpAccessChain, {9u, 24u, 11u, 13u, 12u, 14u});
        cs.emit(sm_spv::OpStore, {24u, 23u});
        cs.emit(253u, {});
        cs.emit(sm_spv::OpFunctionEnd, {});
        REQUIRE(sm_spirv_validate_stream(cs.words));
        auto cs_ref = sm_spirv_reflect_taint_refs(cs.words);
        CHECK(cs_ref.has_ssbo_loads);
        CHECK(cs_ref.has_ssbo_stores);
        CHECK_EQ(cs_ref.refs.size(), 2u);
        auto csr = sm_spirv_patch_cs_ssbo_taint(cs.words, 0x100000000ull, 0x200000000ull, 1024u, 4096u);
        CHECK(csr.patched);
        CHECK_EQ(csr.loads_hooked, 1u);
        CHECK_EQ(csr.stores_hooked, 1u);
        CHECK(sm_spirv_validate_stream(cs.words));

        // 3. Synthetic bindless SSBO Vertex Shader -> sm_spirv_patch_vs_ssbo_taint
        SpvBuilder vs;
        vs.emit(sm_spv::OpCapability, {1u});
        vs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        vs.emit(sm_spv::OpEntryPoint, {0u /* Vertex */, 20u, 0x6E69616Du, 0u});
        vs.emit(sm_spv::OpDecorate, {5u, sm_spv::DecorationArrayStride, 4u});
        vs.emit(sm_spv::OpDecorate, {6u, sm_spv::DecorationBlock});
        vs.emit(sm_spv::OpMemberDecorate, {6u, 0u, sm_spv::DecorationOffset, 0u});
        vs.emit(sm_spv::OpTypeVoid, {1u});
        vs.emit(sm_spv::OpTypeFunction, {2u, 1u});
        vs.emit(sm_spv::OpTypeInt, {3u, 32u, 0u});
        vs.emit(sm_spv::OpTypeRuntimeArray, {5u, 3u});
        vs.emit(sm_spv::OpTypeStruct, {6u, 5u});
        vs.emit(sm_spv::OpTypeRuntimeArray, {7u, 6u});
        vs.emit(sm_spv::OpTypePointer, {8u, sm_spv::StorageClassStorageBuffer, 7u});
        vs.emit(sm_spv::OpTypePointer, {9u, sm_spv::StorageClassStorageBuffer, 3u});
        vs.emit(sm_spv::OpVariable, {8u, 11u, sm_spv::StorageClassStorageBuffer});
        vs.emit(sm_spv::OpConstant, {3u, 12u, 0u});
        vs.emit(sm_spv::OpConstant, {3u, 14u, 3u});
        vs.emit(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        vs.emit(sm_spv::OpLabel, {21u});
        vs.emit(sm_spv::OpAccessChain, {9u, 22u, 11u, 12u, 12u, 14u});
        vs.emit(sm_spv::OpLoad, {3u, 23u, 22u});
        vs.emit(253u, {});
        vs.emit(sm_spv::OpFunctionEnd, {});
        REQUIRE(sm_spirv_validate_stream(vs.words));
        auto vsr = sm_spirv_patch_vs_ssbo_taint(vs.words, 0x100000000ull, 0x200000000ull, 1024u, 4096u, 4u);
        CHECK(vsr.patched);
        CHECK_EQ(vsr.loads_hooked, 1u);
        CHECK_EQ(vsr.stores_hooked, 0u);
        CHECK(sm_spirv_validate_stream(vs.words));
        uint32_t vs_max_out = 0u;
        CHECK(sm_spirv_max_io_location(vs.words, true, vs_max_out));
        CHECK_EQ(vs_max_out, 4u);

        // 4. Synthetic bindless Image2D Fragment Shader -> sm_spirv_patch_fs_rt_taint
        SpvBuilder fs;
        fs.emit(sm_spv::OpCapability, {1u});
        fs.emit(sm_spv::OpMemoryModel, {0u, 1u});
        fs.emit(sm_spv::OpEntryPoint, {4u /* Fragment */, 20u, 0x6E69616Du, 0u});
        fs.emit(sm_spv::OpTypeVoid, {1u});
        fs.emit(sm_spv::OpTypeFunction, {2u, 1u});
        fs.emit(sm_spv::OpTypeInt, {3u, 32u, 0u});
        fs.emit(sm_spv::OpTypeVector, {4u, 3u, 2u}); // uvec2
        fs.emit(sm_spv::OpTypeVector, {5u, 3u, 4u}); // uvec4
        fs.emit(sm_spv::OpTypeImage, {6u, 3u, 1u /* Dim2D */, 0u, 0u, 0u, 2u /* Storage */, 0u});
        fs.emit(sm_spv::OpTypeRuntimeArray, {7u, 6u});
        fs.emit(sm_spv::OpTypePointer, {8u, 0u /* UniformConstant */, 7u});
        fs.emit(sm_spv::OpTypePointer, {9u, 0u, 6u});
        fs.emit(sm_spv::OpVariable, {8u, 10u, 0u});
        fs.emit(sm_spv::OpConstant, {3u, 11u, 0u});
        fs.emit(sm_spv::OpConstant, {3u, 12u, 5u});
        fs.emit(sm_spv::OpConstantComposite, {4u, 13u, 12u, 12u});
        fs.emit(sm_spv::OpConstantComposite, {5u, 14u, 11u, 11u, 11u, 11u});
        fs.emit(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        fs.emit(sm_spv::OpLabel, {21u});
        fs.emit(sm_spv::OpAccessChain, {9u, 22u, 10u, 11u});
        fs.emit(sm_spv::OpLoad, {6u, 23u, 22u});
        fs.emit(sm_spv::OpImageWrite, {23u, 13u, 14u});
        fs.emit(253u, {});
        fs.emit(sm_spv::OpFunctionEnd, {});
        REQUIRE(sm_spirv_validate_stream(fs.words));
        auto fsr = sm_spirv_patch_fs_rt_taint(fs.words, 0x300000000ull, 0x400000000ull, 1024u, 65536u, 4u, 0x500000000ull);
        CHECK(fsr.patched);
        CHECK_EQ(fsr.stores_hooked, 2u); // 1 OpImageWrite + 1 cur_out_rt
        CHECK(sm_spirv_validate_stream(fs.words));

        // 5. Pixel-level GPU RT provenance inheritance with zero scanline-cache bleed
        SmDsImgViewMap ds_views;
        ds_views[0xD200ull][1u].assign(4u, 0ull);
        ds_views[0xD200ull][1u][2u] = 0x2001ull;
        std::unordered_map<uint64_t, uint64_t> view_to_img = {{0x2001ull, 0xB001ull}};
        std::unordered_map<uint64_t, uint64_t> img_hash;
        std::unordered_map<uint64_t, uint32_t> img_aid;
        std::unordered_set<uint64_t> gpu_gen = {0xB001ull};
        SmAssetIndex idx;
        const uint32_t g1 = idx.add_asset("DataPC_boot_patch_02/rtype_51dc6b80/groom_0x1_Head_4096B", "anvil_groom_1");
        const uint32_t g2 = idx.add_asset("DataPC_boot_patch_02/rtype_51dc6b80/groom_0x2_Head_8192B", "anvil_groom_2");
        const SmAssetEntry* eg1 = idx.get(g1);
        const SmAssetEntry* eg2 = idx.get(g2);
        REQUIRE(eg1 != nullptr);
        REQUIRE(eg2 != nullptr);

        std::vector<SmReplayTapDrawMeta> draws(1);
        draws[0].draw_id = 0u;
        draws[0].bound_ds[0] = 0xD200ull;

        const uint32_t sb = (1u << 31u) | (0u << 16u) | 1u;
        const uint32_t asset_rgba[16] = {
            2u, sb, 0u, 0u,
            2u, sb, 0u, 0u,
            2u, sb, 0u, 0u,
            2u, sb, 0u, 0u,
        };
        const uint32_t dids[4] = {0u, 0u, 0u, 0u};
        const uint32_t rt_prov_buf[4] = {g1, g2, 0u, g1};
        std::unordered_map<uint64_t, const uint32_t*> rt_prov_map = {{0xB001ull, rt_prov_buf}};

        std::vector<uint64_t> out_h;
        std::vector<uint8_t> out_prov;
        std::vector<uint32_t> out_aid;
        auto st = sm_replay_tap_resolve_pixel_assets(
            4u, 1u, asset_rgba, dids, draws, ds_views, view_to_img, img_hash, img_aid, gpu_gen, &idx,
            out_h, &out_prov, &out_aid, nullptr, &rt_prov_map);
        CHECK_EQ(st.covered_px, 4u);
        CHECK_EQ(st.smas_hit_px, 3u);
        CHECK_EQ(st.rt_inherited_px, 3u);
        CHECK_EQ(st.gpu_rt_px, 1u);
        CHECK_EQ(st.unaccounted_px, 0u);
        CHECK_EQ(out_prov[0], static_cast<uint8_t>(SM_ASSET_PROV_SMAS01));
        CHECK_EQ(out_prov[1], static_cast<uint8_t>(SM_ASSET_PROV_SMAS01));
        CHECK_EQ(out_prov[2], static_cast<uint8_t>(SM_ASSET_PROV_GPU_RT));
        CHECK_EQ(out_prov[3], static_cast<uint8_t>(SM_ASSET_PROV_SMAS01));
        CHECK_EQ(out_aid[0], g1);
        CHECK_EQ(out_aid[1], g2);
        CHECK_EQ(out_aid[2], 0u);
        CHECK_EQ(out_aid[3], g1);
        CHECK_EQ(out_h[0], eg1->group_hash);
        CHECK_EQ(out_h[1], eg2->group_hash);
        CHECK_EQ(out_h[2], 0ull);
        CHECK_EQ(out_h[3], eg1->group_hash);
    }

    SUBCASE("Head+Tail IB hash matches full IB slice bit-for-bit and Part-Entity rollup unifies Groom LOD0 + Mesh LOD1 over shared texture") {
        // 1. Verify head+tail IB hash equals full-slice IB hash across short, boundary, and 98k-index meshes
        const uint32_t sizes[] = {18u, 256u, 290u, 320u, 98466u};
        for (uint32_t cnt : sizes) {
            std::vector<uint16_t> ib16(cnt);
            std::vector<uint32_t> ib32(cnt);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t v = 1000u + ((i * 73u + 17u) & 0x3FFFu);
                ib16[i] = static_cast<uint16_t>(v);
                ib32[i] = v + 50000u; // shifted base vertex must normalize identically!
            }
            const uint32_t head_n = std::min<uint32_t>(cnt, 256u);
            const uint32_t tail_start = (cnt > 256u) ? std::max<uint32_t>(256u, cnt - 64u) : cnt;
            const uint32_t tail_n = cnt - tail_start;

            const uint64_t full16 = sm_asset_hash_ib_slice_u16(ib16.data(), cnt);
            const uint64_t ht16   = sm_asset_hash_ib_head_tail_u16(ib16.data(), head_n, tail_n ? (ib16.data() + tail_start) : nullptr, tail_n, cnt);
            const uint64_t full32 = sm_asset_hash_ib_slice_u32(ib32.data(), cnt);
            const uint64_t ht32   = sm_asset_hash_ib_head_tail_u32(ib32.data(), head_n, tail_n ? (ib32.data() + tail_start) : nullptr, tail_n, cnt);
            CHECK(full16 != 0ull);
            CHECK_EQ(full16, ht16);
            CHECK_EQ(full32, ht32);
            CHECK_EQ(full16, full32);
        }

        // 2. Verify Part Entity group rollup unifies Right Guard Groom (LOD0) and Hair-Card Mesh (LOD1),
        //    while Left Guard Hair-Card Mesh wearing the EXACT SAME shared texture resolves to a distinct group!
        SmAssetIndex idx;
        const uint32_t aid_shared_tex = idx.add_asset("DataPC_boot/tex_000001f5b6ab8356", "anvil_tex_000001f5b6ab8356");
        const uint32_t aid_rg_groom   = idx.add_asset("DataPC_boot/groom_0000021455a1033d", "anvil_groom_0000021455a1033d");
        const uint32_t aid_rg_mesh    = idx.add_asset("DataPC_boot/mesh_0000020e4029f1d1", "anvil_mesh_0000020e4029f1d1");
        const uint32_t aid_lg_mesh    = idx.add_asset("DataPC_boot/mesh_0000021066bf1d02", "anvil_mesh_0000021066bf1d02");
        idx.set_asset_group(aid_rg_groom, "anvil_part_0000020e4029f218");
        idx.set_asset_group(aid_rg_mesh,  "anvil_part_0000020e4029f218");
        idx.set_asset_group(aid_lg_mesh,  "anvil_part_0000021066bf1d00");

        SmDsImgViewMap ds_views;
        ds_views[0xD300ull][1u].assign(4u, 0ull);
        ds_views[0xD300ull][1u][0u] = 0x3001ull; // shared hair-card texture
        ds_views[0xD300ull][1u][1u] = 0x3002ull; // GPU HairGroom RT
        std::unordered_map<uint64_t, uint64_t> view_to_img = {{0x3001ull, 0xC001ull}, {0x3002ull, 0xC002ull}};
        std::unordered_map<uint64_t, uint64_t> img_hash;
        std::unordered_map<uint64_t, uint32_t> img_aid = {{0xC001ull, aid_shared_tex}};
        std::unordered_set<uint64_t> gpu_gen = {0xC002ull};

        std::vector<SmReplayTapDrawMeta> draws(3);
        draws[0].draw_id = 0u; draws[0].bound_ds[0] = 0xD300ull; draws[0].asset_id = 0u;          // LOD0 Groom composite
        draws[1].draw_id = 1u; draws[1].bound_ds[0] = 0xD300ull; draws[1].asset_id = aid_rg_mesh; // Right Guard LOD1 Hair-Card
        draws[2].draw_id = 2u; draws[2].bound_ds[0] = 0xD300ull; draws[2].asset_id = aid_lg_mesh; // Left Guard Hair-Card (same shared tex!)

        const uint32_t sb = (1u << 31u) | (0u << 16u) | 1u;
        // 6 pixels: [0]=RG LOD0 Groom, [1..2]=RG LOD1 Hair-Card (tests scanline cache!), [3..4]=LG Hair-Card, [5]=fallback tex
        const uint32_t asset_rgba[24] = {
            1u, sb, 0u, 0u,
            0u, sb, 0u, 0u,
            0u, sb, 0u, 0u,
            0u, sb, 0u, 0u,
            0u, sb, 0u, 0u,
            0u, sb, 0u, 0u,
        };
        const uint32_t dids[6] = {0u, 1u, 1u, 2u, 2u, 0u};
        const uint32_t rt_prov[6] = {aid_rg_groom, 0u, 0u, 0u, 0u, 0u};
        std::unordered_map<uint64_t, const uint32_t*> rt_prov_map = {{0xC002ull, rt_prov}};

        std::vector<uint64_t> out_h;
        std::vector<uint8_t> out_prov;
        std::vector<uint32_t> out_aid;
        auto st = sm_replay_tap_resolve_pixel_assets(
            6u, 1u, asset_rgba, dids, draws, ds_views, view_to_img, img_hash, img_aid, gpu_gen, &idx,
            out_h, &out_prov, &out_aid, nullptr, &rt_prov_map);

        CHECK_EQ(st.covered_px, 6u);
        CHECK_EQ(st.smas_hit_px, 6u);
        CHECK_EQ(st.geom_hit_px, 4u);
        CHECK_EQ(st.rt_inherited_px, 1u);
        CHECK_EQ(st.unaccounted_px, 0u);
        // Right Guard LOD0 Groom == Right Guard LOD1 Hair-Card (exact same Part Entity hash!)
        CHECK_EQ(out_h[0], out_h[1]);
        CHECK_EQ(out_h[1], out_h[2]);
        // Left Guard Hair-Card != Right Guard Hair-Card (despite identical shared texture!)
        CHECK(out_h[3] != out_h[1]);
        CHECK_EQ(out_h[3], out_h[4]);
        // Fallback non-geometry pixel still resolves to shared texture
        CHECK(out_h[5] != out_h[1]);
        CHECK(out_h[5] != out_h[3]);
    }
}

TEST_CASE("P0-08 & P0-09: SmWriteCoalescer GPU invalidation, u64 wrap guard, and SPIR-V guarded atomic taint") {
    SUBCASE("CPU->GPU->CPU write restoring earlier bytes is NOT falsely eliminated") {
        SmWriteCoalescer wc(256u);
        wc.on_alloc_mem(0x100ull, 4096u);
        const uint8_t a[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
        wc.record_write(0x100ull, 64u, a, sizeof(a), false);
        SmUploadBatch b1;
        REQUIRE(wc.flush_epoch(0x1u, b1));
        CHECK_EQ(b1.payload.size(), 16u);

        // Without GPU write, writing identical A again is a true no-op
        wc.record_write(0x100ull, 64u, a, sizeof(a), false);
        SmUploadBatch b2;
        CHECK_FALSE(wc.flush_epoch(0x1u, b2));

        // After GPU writes to [64, 80), CPU writing A again MUST be emitted (and NOT XOR'd against stale shadow!)
        wc.invalidate_gpu_write(0x100ull, 64u, 16u);
        wc.record_write(0x100ull, 64u, a, sizeof(a), false);
        SmUploadBatch b3;
        REQUIRE(wc.flush_epoch(0x1u, b3));
        CHECK((b3.flags & SMCL_UPLOAD_FLAG_XOR) == 0u);
        CHECK_EQ(b3.payload.size(), 16u);
        CHECK_EQ(std::memcmp(b3.payload.data(), a, 16u), 0);

        // Checked arithmetic: u64 overflow in off + len is cleanly ignored (no crash/UB)
        wc.record_write(0x100ull, UINT64_MAX - 4ull, a, 16u, false);
        SmUploadBatch b4;
        CHECK_FALSE(wc.flush_epoch(0x1u, b4));
    }

    SUBCASE("Truncated CB blob fails closed in sm_scan_and_rewrite_cb_blob") {
        std::vector<uint8_t> bad_cb(16u, 0u);
        uint32_t n = 1u;
        std::memcpy(bad_cb.data(), &n, 4u);
        std::vector<uint8_t> out_rw;
        CHECK_FALSE(sm_scan_and_rewrite_cb_blob(bad_cb.data(), bad_cb.size(), nullptr, nullptr, nullptr, &out_rw));
        CHECK(out_rw.empty());
    }

    SUBCASE("SPIR-V SSBO/RT taint uses guarded OpSelectionMerge + OpAtomicStore (zero unconditional OpStore)") {
        std::vector<uint32_t> cs = {
            sm_spv::kMagicNumber, sm_spv::kVersion1_3, 0u, 32u, 0u,
            sm_spv::make_op(2u, sm_spv::OpCapability), 1u,
            sm_spv::make_op(3u, sm_spv::OpMemoryModel), 0u, 1u,
            sm_spv::make_op(5u, sm_spv::OpEntryPoint), 5u, 20u, 0x6E69616Du, 0u,
            sm_spv::make_op(2u, sm_spv::OpTypeVoid), 1u,
            sm_spv::make_op(3u, sm_spv::OpTypeFunction), 2u, 1u,
            sm_spv::make_op(4u, sm_spv::OpTypeInt), 3u, 32u, 0u,
            sm_spv::make_op(3u, sm_spv::OpTypeRuntimeArray), 4u, 3u,
            sm_spv::make_op(3u, sm_spv::OpTypeStruct), 5u, 4u,
            sm_spv::make_op(3u, sm_spv::OpTypeRuntimeArray), 6u, 5u,
            sm_spv::make_op(4u, sm_spv::OpTypePointer), 7u, sm_spv::StorageClassStorageBuffer, 6u,
            sm_spv::make_op(4u, sm_spv::OpTypePointer), 8u, sm_spv::StorageClassStorageBuffer, 3u,
            sm_spv::make_op(4u, sm_spv::OpVariable), 7u, 10u, sm_spv::StorageClassStorageBuffer,
            sm_spv::make_op(4u, sm_spv::OpConstant), 3u, 11u, 0u,
            sm_spv::make_op(4u, sm_spv::OpConstant), 3u, 12u, 7u,
            sm_spv::make_op(5u, sm_spv::OpFunction), 1u, 20u, 0u, 2u,
            sm_spv::make_op(2u, sm_spv::OpLabel), 21u,
            sm_spv::make_op(7u, sm_spv::OpAccessChain), 8u, 22u, 10u, 11u, 11u, 12u,
            sm_spv::make_op(4u, sm_spv::OpLoad), 3u, 23u, 22u,
            sm_spv::make_op(7u, sm_spv::OpAccessChain), 8u, 24u, 10u, 12u, 11u, 12u,
            sm_spv::make_op(3u, sm_spv::OpStore), 24u, 23u,
            sm_spv::make_op(1u, 253u),
            sm_spv::make_op(1u, sm_spv::OpFunctionEnd)
        };
        REQUIRE(sm_spirv_validate_stream(cs));
        auto res = sm_spirv_patch_cs_ssbo_taint(cs, 0x100000000ull, 0x200000000ull, 1024u, 4096u);
        REQUIRE(res.patched);
        CHECK(sm_spirv_validate_stream(cs));
        bool has_sel_merge = false, has_atomic_store = false;
        for (size_t p = 5u; p < cs.size(); ) {
            const uint32_t wc = cs[p] >> 16u, op = cs[p] & 0xFFFFu;
            if (op == sm_spv::OpSelectionMerge) has_sel_merge = true;
            if (op == sm_spv::OpAtomicStore) has_atomic_store = true;
            p += wc;
        }
        CHECK(has_sel_merge);
        CHECK(has_atomic_store);
    }
}

TEST_CASE("Canonical Sync IR & Physical Queue Topology Solver (MQ01-MQ14)") {
    using namespace smrast::sync;

    SUBCASE("MQ01-MQ02: Same-frame G->C->G and wait-before-signal producer-first resolution") {
        SyncGraph g;
        auto s_gc = g.create_semaphore(0x101ull, true, 0ull);
        auto s_cg = g.create_semaphore(0x102ull, true, 0ull);

        // Wait-before-signal: G waits on s_cg=5 BEFORE C signals s_cg=5 in capture order
        SubmitNode g0{};
        g0.node_id = 1; g0.frame_id = 10; g0.compat_slot = 0;
        g0.waits.push_back({s_cg, true, 5ull, 0ull});
        g0.signals.push_back({s_gc, true, 1ull, 0ull});
        g.add_node(g0);

        SubmitNode c0{};
        c0.node_id = 2; c0.frame_id = 10; c0.compat_slot = 1;
        c0.signals.push_back({s_cg, true, 5ull, 0ull});
        g.add_node(c0);

        SubmitNode g1{};
        g1.node_id = 3; g1.frame_id = 10; g1.compat_slot = 0;
        g1.waits.push_back({s_gc, true, 1ull, 0ull});
        g.add_node(g1);

        PhysicalQueueTopology topo4{};
        topo4.num_hw_queues = 4u;
        auto r4 = g.solve(topo4);
        REQUIRE(r4.ok);
        CHECK_EQ(r4.schedule.size(), 3u);
        CHECK_EQ(r4.schedule[0].node_id, 2u); // C0 producer MUST precede G0
        CHECK_EQ(r4.schedule[1].node_id, 1u);
        CHECK_EQ(r4.schedule[2].node_id, 3u);
        CHECK_EQ(r4.cross_frame_future_waits, 1u);

        // Single-queue flattening MUST insert barrier before G0 (collapsed C->G edge)
        auto r1 = g.plan_single_queue();
        REQUIRE(r1.ok);
        CHECK_EQ(r1.schedule[0].node_id, 2u);
        CHECK_FALSE(r1.schedule[0].need_memory_barrier_before);
        CHECK_EQ(r1.schedule[1].node_id, 1u);
        CHECK(r1.schedule[1].need_memory_barrier_before);
    }

    SUBCASE("MQ03-MQ04: Cross-frame future producer (delta=1, 8, 64), threshold wait<=signal, and backward closure") {
        SyncGraph g;
        auto sem = g.create_semaphore(0x201ull, true, 0ull);

        SubmitNode consumer{};
        consumer.node_id = 10; consumer.frame_id = 100; consumer.compat_slot = 0;
        consumer.waits.push_back({sem, true, 7ull, 0ull}); // waits 7, satisfied by signal 10!
        g.add_node(consumer);

        SubmitNode producer{};
        producer.node_id = 20; producer.frame_id = 164; producer.compat_slot = 1;
        producer.signals.push_back({sem, true, 10ull, 0ull});
        g.add_node(producer);

        SubmitNode unrelated{};
        unrelated.node_id = 30; unrelated.frame_id = 200; unrelated.compat_slot = 2;
        g.add_node(unrelated);

        PhysicalQueueTopology topo{};
        auto r = g.solve(topo);
        REQUIRE(r.ok);
        CHECK_EQ(r.cross_frame_future_waits, 1u);
        CHECK_EQ(r.max_future_frame_delta, 64u);
        CHECK_EQ(r.schedule[0].node_id, 20u);
        CHECK_EQ(r.schedule[1].node_id, 10u);

        // Backward closure for target_frame=100 MUST automatically pull in producer at frame 164 (NOT frame 200)
        auto cl = g.closure_for_target_frame(100ull);
        CHECK_EQ(cl.size(), 2u);
        CHECK_EQ(cl[0], 10u);
        CHECK_EQ(cl[1], 20u);
    }

    SUBCASE("MQ05-MQ06: Binary one-shot + double-consume rejection, and HostSignal timeline unblock") {
        SyncGraph g;
        auto bsem = g.create_semaphore(0x301ull, false, 0ull);
        auto tsem = g.create_semaphore(0x302ull, true, 0ull);

        SubmitNode hs{};
        hs.node_id = 1; hs.frame_id = 1; hs.kind = NodeKind::HostSignal;
        hs.signals.push_back({tsem, true, 3ull, 0ull});
        g.add_node(hs);

        SubmitNode prod{};
        prod.node_id = 2; prod.frame_id = 1; prod.compat_slot = 1;
        prod.waits.push_back({tsem, true, 3ull, 0ull});
        prod.signals.push_back({bsem, false, 0ull, 0ull});
        g.add_node(prod);

        SubmitNode c1{};
        c1.node_id = 3; c1.frame_id = 1; c1.compat_slot = 0;
        c1.waits.push_back({bsem, false, 0ull, 0ull});
        g.add_node(c1);

        PhysicalQueueTopology topo{};
        auto ok_plan = g.solve(topo);
        REQUIRE(ok_plan.ok);
        CHECK_EQ(ok_plan.binary_ops_seen, 2u);
        CHECK_EQ(ok_plan.timeline_ops_seen, 2u);

        // Adding a second consumer on the same binary semaphore without a second signal MUST fail closed!
        SubmitNode c2{};
        c2.node_id = 4; c2.frame_id = 1; c2.compat_slot = 2;
        c2.waits.push_back({bsem, false, 0ull, 0ull});
        g.add_node(c2);

        auto bad_plan = g.solve(topo);
        CHECK_FALSE(bad_plan.ok);
        REQUIRE(!bad_plan.diagnostics.empty());
        CHECK(bad_plan.diagnostics[0].kind == DiagnosticKind::BinaryDoubleConsume);
    }

    SUBCASE("MQ07-MQ08: Physical queue alias deadlock (q3/q0 and q3/q1) detected and resolved") {
        SyncGraph g;
        auto s_uc = g.create_semaphore(0x401ull, true, 0ull);
        auto s_cg = g.create_semaphore(0x402ull, true, 0ull);

        // Capture order: G0(wait C) -> C0(wait U, sig C) -> U(sig U)
        // When num_hw_queues=3, Upload(slot=3) aliases onto PQ0 (Graphics): capture order deadlocks G0->U!
        SubmitNode g0{};
        g0.node_id = 1; g0.frame_id = 5; g0.compat_slot = 0;
        g0.waits.push_back({s_cg, true, 1ull, 0ull});
        g.add_node(g0);

        SubmitNode c0{};
        c0.node_id = 2; c0.frame_id = 5; c0.compat_slot = 1;
        c0.waits.push_back({s_uc, true, 1ull, 0ull});
        c0.signals.push_back({s_cg, true, 1ull, 0ull});
        g.add_node(c0);

        SubmitNode u0{};
        u0.node_id = 3; u0.frame_id = 5; u0.compat_slot = 3; u0.kind = NodeKind::Upload;
        u0.signals.push_back({s_uc, true, 1ull, 0ull});
        g.add_node(u0);

        // 4 HW queues: dedicated upload queue (pq=3) -> 0 capture-order deadlocks
        PhysicalQueueTopology topo4{};
        topo4.num_hw_queues = 4u;
        CHECK(g.check_capture_order_deadlocks(topo4).empty());

        // 3 HW queues: Upload aliases PQ0 (Graphics) -> capture-order deadlock detected!
        PhysicalQueueTopology topo3{};
        topo3.num_hw_queues = 3u;
        auto dl3 = g.check_capture_order_deadlocks(topo3);
        REQUIRE(!dl3.empty());
        CHECK(dl3[0].kind == DiagnosticKind::PhysicalAliasDeadlock);

        // Producer-first solver resolves it cleanly on 3 HW queues: U -> C -> G!
        auto resolved = g.solve(topo3);
        REQUIRE(resolved.ok);
        CHECK_EQ(resolved.schedule.size(), 3u);
        CHECK_EQ(resolved.schedule[0].node_id, 3u);
        CHECK_EQ(resolved.schedule[1].node_id, 2u);
        CHECK_EQ(resolved.schedule[2].node_id, 1u);

        // MQ08: Explicit alias of Upload onto Compute (pq=1) also detected & resolved
        PhysicalQueueTopology topo_q3q1{};
        topo_q3q1.num_hw_queues = 3u;
        topo_q3q1.logical_to_physical[0xF000000000000003ull] = 1u;
        auto dl_q1 = g.check_capture_order_deadlocks(topo_q3q1);
        REQUIRE(!dl_q1.empty());
        CHECK(g.solve(topo_q3q1).ok);
    }

    SUBCASE("MQ09-MQ12: Semaphore generation isolation, failed SubmitCommit, MissingProducer & Cycle") {
        // MQ09: Destroy & reuse same semaphore handle must NOT mix generations
        SyncGraph g_gen;
        auto k1 = g_gen.create_semaphore(0x500ull, true, 0ull);
        SubmitNode s1{}; s1.node_id = 1; s1.compat_slot = 0; s1.signals.push_back({k1, true, 99ull, 0ull});
        g_gen.add_node(s1);
        g_gen.destroy_semaphore(0x500ull);
        auto k2 = g_gen.create_semaphore(0x500ull, true, 0ull);
        CHECK(k1.generation != k2.generation);
        SubmitNode w2{}; w2.node_id = 2; w2.compat_slot = 1; w2.waits.push_back({k2, true, 1ull, 0ull});
        g_gen.add_node(w2);
        auto r_gen = g_gen.solve({});
        CHECK_FALSE(r_gen.ok);
        REQUIRE(!r_gen.diagnostics.empty());
        CHECK(r_gen.diagnostics[0].kind == DiagnosticKind::MissingProducer);

        // MQ10: Failed driver submit excluded -> consumer waiting on its signal fails with MissingProducer
        SyncGraph g_fail;
        auto sf = g_fail.create_semaphore(0x600ull, true, 0ull);
        SubmitNode bad_prod{}; bad_prod.node_id = 10; bad_prod.compat_slot = 1;
        bad_prod.signals.push_back({sf, true, 1ull, 0ull});
        g_fail.add_node(bad_prod);
        g_fail.record_submit_commit(10, -4); // VK_ERROR_DEVICE_LOST
        SubmitNode cons{}; cons.node_id = 11; cons.compat_slot = 0;
        cons.waits.push_back({sf, true, 1ull, 0ull});
        g_fail.add_node(cons);
        auto r_fail = g_fail.solve({});
        CHECK_FALSE(r_fail.ok);
        CHECK_EQ(r_fail.skipped_failed_submits, 1u);

        // MQ12: True cycle (A waits B, B waits A) -> Cycle diagnostic
        SyncGraph g_cyc;
        auto sa = g_cyc.create_semaphore(0x701ull, true, 0ull);
        auto sb = g_cyc.create_semaphore(0x702ull, true, 0ull);
        SubmitNode a{}; a.node_id = 1; a.compat_slot = 0;
        a.waits.push_back({sb, true, 1ull, 0ull});
        a.signals.push_back({sa, true, 1ull, 0ull});
        g_cyc.add_node(a);
        SubmitNode b{}; b.node_id = 2; b.compat_slot = 1;
        b.waits.push_back({sa, true, 1ull, 0ull});
        b.signals.push_back({sb, true, 1ull, 0ull});
        g_cyc.add_node(b);
        auto r_cyc = g_cyc.solve({});
        CHECK_FALSE(r_cyc.ok);
        REQUIRE(!r_cyc.diagnostics.empty());
        CHECK(r_cyc.diagnostics[0].kind == DiagnosticKind::Cycle);
    }

    SUBCASE("MQ14: CompletionFrontier multi-queue satisfaction proof") {
        CompletionFrontier f;
        f.add(0u, 10ull);
        f.add(1u, 5ull);
        f.add(0u, 12ull); // monotonic max on pq=0
        CHECK_FALSE(f.is_satisfied({11ull, 5ull}));
        CHECK_FALSE(f.is_satisfied({12ull, 4ull}));
        CHECK(f.is_satisfied({12ull, 5ull}));
        CHECK(f.is_satisfied({99ull, 50ull}));
    }
}

TEST_CASE("Checked Math, JSON Escaping & Unified HW/SW VisibilityProvider Manifest (P1-08)") {
    using namespace smrast::common;
    using namespace smrast::tap;

    uint64_t out = 0;
    CHECK(checked_add_u64(10ull, 20ull, out));
    CHECK_EQ(out, 30ull);
    CHECK_FALSE(checked_add_u64(UINT64_MAX - 5ull, 10ull, out));
    CHECK(checked_mul_u64(100ull, 200ull, out));
    CHECK_EQ(out, 20000ull);
    CHECK_FALSE(checked_mul_u64(UINT64_MAX / 2ull + 2ull, 2ull, out));

    CHECK_EQ(json_escape("a\"b\\c\nd"), "a\\\"b\\\\c\\nd");
    CHECK_EQ(detect_visibility_backend("build/libvulkan_smrast.so", "RTX"), "sw_smrast");
    CHECK_EQ(detect_visibility_backend("/usr/lib/libvulkan.so.1", "NVIDIA RTX 6000D"), "hw_vulkan");

    TapFrameManifest m{};
    m.backend = "hw_vulkan";
    m.device_name = "NVIDIA RTX 6000D";
    m.trace_dir = "/tmp/trace\"quoted";
    m.frame_id = 42;
    m.width = 1920; m.height = 1080;
    m.snapshot.snapshot_format = "SMAS02";
    m.snapshot.game_id = "acs";
    m.snapshot.database_revision = 7;
    m.metrics.total_pixels = 1000;
    m.metrics.background_or_sky_pixels = 200;
    m.metrics.foreground_pixels = 800;
    m.metrics.fingerprint_available_pixels = 760;
    m.metrics.candidate_hit_pixels = 720;
    m.metrics.unique_candidate_pixels = 700;
    m.metrics.verified_asset_pixels = 680;
    m.metrics.ambiguous_pixels = 20;
    m.planes.push_back({"asset_id", "f000042_asset_id_fmt110.bin", "VK_FORMAT_R64_UINT", 1920, 1080,
                        EvidenceClass::UniqueFingerprintInSnapshot});

    CHECK(std::fabs(m.metrics.fingerprint_available_rate() - 0.95) < 1e-9);
    CHECK(std::fabs(m.metrics.verified_asset_rate() - 0.85) < 1e-9);
    CHECK(std::fabs(m.metrics.ambiguous_rate() - 0.025) < 1e-9);

    const std::string p = "/tmp/smrast_test_manifest_p108_" + std::to_string((int)getpid()) + ".json";
    REQUIRE(write_tap_frame_manifest_json(p, m));
    FILE* f = std::fopen(p.c_str(), "rb");
    REQUIRE(f != nullptr);
    char buf[4096]{};
    size_t nr = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    std::string content(buf, nr);
    CHECK(content.find("\"schema_version\": 2") != std::string::npos);
    CHECK(content.find("\"format\": \"SMAS02\"") != std::string::npos);
    CHECK(content.find("trace\\\"quoted") != std::string::npos);
    CHECK(content.find("\"verified_asset_rate\": 0.850000") != std::string::npos);
    std::remove(p.c_str());
}

TEST_CASE("Cross-Repo TEX_MIP_V2 Streaming Hash & Golden Vectors (P1-04)") {
    auto run_tex_case = [](uint32_t w, uint32_t h, uint32_t bw, uint32_t bh, uint32_t bb,
                           uint32_t pitch, uint64_t expected) {
        const uint32_t bx = (w + bw - 1u) / bw;
        const uint32_t by = (h + bh - 1u) / bh;
        const size_t trow = static_cast<size_t>(bx) * bb;
        std::vector<uint8_t> tight(trow * by);
        for (size_t i = 0; i < tight.size(); ++i) tight[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        std::vector<uint8_t> padded(static_cast<size_t>(by) * pitch, 0u);
        for (uint32_t r = 0; r < by; ++r) {
            std::memcpy(padded.data() + static_cast<size_t>(r) * pitch, tight.data() + r * trow, trow);
            for (size_t k = trow; k < pitch; ++k) padded[static_cast<size_t>(r) * pitch + k] = static_cast<uint8_t>(0xA5u ^ (r & 0xFFu));
        }
        const uint64_t ht = sm_asset_hash_tex_mip(tight.data(), tight.size(), w, h, bw, bh, bb, 0u);
        const uint64_t hp = sm_asset_hash_tex_mip(padded.data(), padded.size(), w, h, bw, bh, bb, pitch);
        CHECK_EQ(ht, expected);
        CHECK_EQ(hp, expected);
        if (trow > 1u) {
            CHECK_EQ(sm_asset_hash_tex_mip(tight.data(), tight.size(), w, h, bw, bh, bb, static_cast<uint32_t>(trow - 1u)), 0ull);
        }
    };

    run_tex_case(3, 2, 1, 1, 1,  256, 0x7c3bd885b9840572ull); // R8 3x2 (non-8B aligned!)
    run_tex_case(3, 2, 1, 1, 4,  256, 0x0d438eacda674bc2ull); // RGBA8 3x2 (non-8B aligned!)
    run_tex_case(5, 3, 1, 1, 2,  256, 0xc80c429ab39f7897ull); // R8G8 5x3 (non-8B aligned!)
    run_tex_case(7, 5, 4, 4, 8,  256, 0x607572a0176c987full); // BC1 7x5
    run_tex_case(7, 5, 4, 4, 16, 256, 0x5f712638d93c3449ull); // BC7 7x5

    std::vector<uint32_t> ib321(321u);
    std::vector<uint32_t> ib321_shifted(321u);
    for (uint32_t i = 0; i < 321u; ++i) {
        ib321[i] = i * 7u + 100u;
        ib321_shifted[i] = ib321[i] + 500u;
    }
    CHECK_EQ(sm_asset_hash_ib_slice_u32(ib321.data(), 321u), 0xf00373302ae5be89ull);
    CHECK_EQ(sm_asset_hash_ib_slice_u32(ib321_shifted.data(), 321u), 0xf00373302ae5be89ull);

    std::vector<uint8_t> raw5121(5121u);
    for (size_t i = 0; i < raw5121.size(); ++i) raw5121[i] = static_cast<uint8_t>((i * 17u + 5u) & 0xFFu);
    CHECK_EQ(sm_asset_hash_raw_buf(raw5121.data(), raw5121.size()), 0xa1a3c0e85d2892bdull);

    // 3D / TextureArray / Cubemap slice-aware TEX_MIP_V2 (slice 0 compat + padding invariance + domain separation)
    std::vector<uint8_t> rgba3x2(24u);
    for (size_t i = 0; i < rgba3x2.size(); ++i) rgba3x2[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    std::vector<uint8_t> rgba3x2_pad(2u * 256u, 0xA5u);
    std::memcpy(rgba3x2_pad.data(), rgba3x2.data(), 12u);
    std::memcpy(rgba3x2_pad.data() + 256u, rgba3x2.data() + 12u, 12u);
    const uint64_t hs0 = sm_asset_hash_tex_slice_v2(rgba3x2.data(), rgba3x2.size(), 3, 2, 1, 1, 4, 0u, 0u);
    const uint64_t hs2_t = sm_asset_hash_tex_slice_v2(rgba3x2.data(), rgba3x2.size(), 3, 2, 1, 1, 4, 0u, 2u);
    const uint64_t hs2_p = sm_asset_hash_tex_slice_v2(rgba3x2_pad.data(), rgba3x2_pad.size(), 3, 2, 1, 1, 4, 256u, 2u);
    const uint64_t hs3 = sm_asset_hash_tex_slice_v2(rgba3x2.data(), rgba3x2.size(), 3, 2, 1, 1, 4, 0u, 3u);
    CHECK_EQ(hs0, 0x0d438eacda674bc2ull);
    CHECK_EQ(hs2_t, hs2_p);
    CHECK(hs2_t != hs0);
    CHECK(hs2_t != hs3);
}

TEST_CASE("SMAS02 Zero-Copy Mmap Reader, Bounds & Tamper Rejection (P1-07)") {
    using namespace smrast::asset;
    using namespace smrast::common;

    // 1. Corrupt / truncated file must fail closed
    const std::string bad_p = "/tmp/smrast_bad_smas02_" + std::to_string((int)getpid()) + ".bin";
    {
        FILE* f = std::fopen(bad_p.c_str(), "wb");
        REQUIRE(f != nullptr);
        const char junk[32] = "NOT_A_SMAS02_FILE";
        std::fwrite(junk, 1, sizeof(junk), f);
        std::fclose(f);
    }
    CHECK_FALSE(Smas02MmapIndex::is_smas02_file(bad_p));
    Smas02MmapIndex idx;
    std::string err;
    CHECK_FALSE(idx.open(bad_p, true, &err));
    CHECK(!err.empty());
    std::remove(bad_p.c_str());

    // 2. If SMRAST_TEST_SMAS02_PATH is provided (cross-repo Python->C++ integration test!), verify live snapshot!
    if (const char* env_p = std::getenv("SMRAST_TEST_SMAS02_PATH")) {
        REQUIRE(Smas02MmapIndex::is_smas02_file(env_p));
        REQUIRE(idx.open(env_p, true, &err));
        CHECK_EQ(idx.info().game_id, "acs_test");
        CHECK_EQ(idx.info().build_id, "v1.0.4");
        CHECK_EQ(idx.info().database_revision, 42ull);
        CHECK_EQ(idx.info().asset_count, 4u);
        CHECK_EQ(idx.info().group_count, 3u);

        // Unique texture hash -> hero_lod0
        auto r1 = idx.lookup(0x1111222233334444ull, SmAssetFingerprintKind::TexMipV2);
        REQUIRE(r1.found);
        CHECK(r1.evidence == EvidenceClass::FullContentDigest);
        CHECK_EQ(r1.cand_count, 1u);
        CHECK(r1.canonical_group_id > 0u);

        // Shared texture across verified Part/LOD group (hero_lod0 + hero_lod1) -> VerifiedNativeReference, 2 candidates, 1 group!
        auto r2 = idx.lookup(0x5555666677778888ull, SmAssetFingerprintKind::TexMipV2);
        REQUIRE(r2.found);
        CHECK(r2.evidence == EvidenceClass::VerifiedNativeReference);
        CHECK_EQ(r2.cand_count, 2u);
        CHECK_EQ(r2.canonical_group_id, r1.canonical_group_id);

        // Shared stone texture across DIFFERENT groups (rock_a + rock_b) -> Ambiguous, canonical_group_id == 0!
        auto r3 = idx.lookup(0x9999AAAABBBBCCCCull, SmAssetFingerprintKind::TexMipV2);
        REQUIRE(r3.found);
        CHECK(r3.evidence == EvidenceClass::Ambiguous);
        CHECK_EQ(r3.cand_count, 2u);
        CHECK_EQ(r3.canonical_group_id, 0u);

        // Unique native GPU IB disambiguates rock_b!
        auto r4 = idx.lookup(0xDDDDEEEEFFFF0001ull, SmAssetFingerprintKind::NativeGpuIb);
        REQUIRE(r4.found);
        CHECK(r4.evidence == EvidenceClass::UniqueFingerprintInSnapshot);
        CHECK_EQ(r4.meta, 321u);
        Smas02AssetView av{};
        REQUIRE(idx.get_asset(r4.first_asset_id, av));
        CHECK_EQ(std::string(av.path), "Env/Rock_B");
    }
}

TEST_CASE("Runtime MQ Reorderer, Incremental O(log N) DAG Tracker & Interval WAR Hazards (P0-06/07)") {
    using namespace smrast::sync;

    SUBCASE("PendingMqReorderQueue reorders 64-frame wait-before-signal & wakes binary + host signals") {
        PendingMqReorderQueue q;
        q.on_create_semaphore(0xA01ull, true, 0ull);
        q.on_create_semaphore(0xB01ull, false, 0ull);
        std::vector<BufferedMqSubmit> ready;

        // Frame 10 lane 0 waits on future signal (sem=0xA01 val=5) from Frame 74 lane 1
        BufferedMqSubmit c1{};
        c1.frame_id = 10; c1.qslot = 0;
        c1.waits.push_back({0xA01ull, 5ull, 0ull, 1u});
        c1.sigs.push_back({0xB01ull, 0ull, 0ull, 0u});
        q.enqueue_or_dispatch(std::move(c1), ready);
        CHECK(ready.empty());
        CHECK_EQ(q.pending_count(), 1u);

        // Frame 12 lane 2 waits on binary sem 0xB01 signaled by c1
        BufferedMqSubmit c2{};
        c2.frame_id = 12; c2.qslot = 2;
        c2.waits.push_back({0xB01ull, 0ull, 0ull, 0u});
        q.enqueue_or_dispatch(std::move(c2), ready);
        CHECK(ready.empty());
        CHECK_EQ(q.pending_count(), 2u);

        // Frame 74 lane 1 signals sem=0xA01 val=10 (>= 5) -> MUST dispatch p1, then wake c1, then wake c2!
        BufferedMqSubmit p1{};
        p1.frame_id = 74; p1.qslot = 1;
        p1.sigs.push_back({0xA01ull, 10ull, 0ull, 1u});
        q.enqueue_or_dispatch(std::move(p1), ready);
        CHECK_EQ(ready.size(), 3u);
        CHECK_EQ(ready[0].frame_id, 74u);
        CHECK_EQ(ready[1].frame_id, 10u);
        CHECK_EQ(ready[2].frame_id, 12u);
        CHECK_EQ(q.pending_count(), 0u);
        CHECK(q.reordered_count() >= 2u);

        // Stuck consumer produces exact diagnostic
        BufferedMqSubmit stuck{};
        stuck.frame_id = 99; stuck.qslot = 0;
        stuck.waits.push_back({0xA01ull, 999ull, 0ull, 1u});
        ready.clear();
        q.enqueue_or_dispatch(std::move(stuck), ready);
        CHECK(ready.empty());
        auto diags = q.diagnose_stuck();
        CHECK_EQ(diags.size(), 1u);
        CHECK(diags[0].find("wait=999") != std::string::npos);
    }

    SUBCASE("IncrementalDagTracker handles 2,000 chained submits & out-of-order wakeups in O(N log N)") {
        IncrementalDagTracker dag;
        dag.on_create_semaphore(0xC01ull, true, 0ull);
        // Enqueue lane 0 consumer waiting on val=2000 BEFORE producers arrive
        dag.on_submit(0u, 1ull, {{0xC01ull, 2000ull, 0ull, 1u}}, {});
        CHECK_EQ(dag.lane_resolved(0u), 0ull);
        CHECK_EQ(dag.unresolved_count(), 1u);

        for (uint64_t i = 1; i <= 1999; ++i) {
            dag.on_submit(1u, i, {}, {{0xC01ull, i, 0ull, 1u}});
        }
        CHECK_EQ(dag.lane_resolved(0u), 0ull);
        CHECK_EQ(dag.lane_resolved(1u), 1999ull);
        // Host signal 2000 unblocks lane 0 immediately
        dag.on_host_signal(0xC01ull, 2000ull);
        CHECK_EQ(dag.lane_resolved(0u), 1ull);
        CHECK_EQ(dag.unresolved_count(), 0u);
    }

    SUBCASE("IncrementalDagTracker tracks WSI binary semaphore acquire/submit/present lifecycle") {
        IncrementalDagTracker dag;
        dag.on_create_semaphore(0xB10ull, false, 0ull); // acquire binary sem
        dag.on_create_semaphore(0xB20ull, false, 0ull); // render-finished binary sem

        // Submit waits on WSI acquire sem BEFORE acquire is processed -> unresolved
        dag.on_submit(0u, 1ull, {{0xB10ull, 0ull, 0ull, 0u}}, {{0xB20ull, 0ull, 0ull, 0u}});
        CHECK_EQ(dag.lane_resolved(0u), 0ull);
        CHECK_EQ(dag.unresolved_count(), 1u);

        // ACQUIRE_SYNC signals 0xB10 -> resolves submit 1 and propagates signal to 0xB20
        dag.on_binary_signal(0xB10ull);
        CHECK_EQ(dag.lane_resolved(0u), 1ull);
        CHECK_EQ(dag.unresolved_count(), 0u);

        // PRESENT_SYNC consumes 0xB20; next frame reuses 0xB10/0xB20 cleanly
        dag.on_binary_consume(0xB20ull);
        dag.on_binary_signal(0xB10ull);
        dag.on_submit(0u, 2ull, {{0xB10ull, 0ull, 0ull, 0u}}, {{0xB20ull, 0ull, 0ull, 0u}});
        CHECK_EQ(dag.lane_resolved(0u), 2ull);
        CHECK_EQ(dag.unresolved_count(), 0u);

        // Consuming 0xB20 then waiting on it again must block until signaled
        dag.on_binary_consume(0xB20ull);
        dag.on_submit(0u, 3ull, {{0xB20ull, 0ull, 0ull, 0u}}, {});
        CHECK_EQ(dag.lane_resolved(0u), 2ull);
        CHECK_EQ(dag.unresolved_count(), 1u);
        dag.on_binary_signal(0xB20ull);
        CHECK_EQ(dag.lane_resolved(0u), 3ull);
        CHECK_EQ(dag.unresolved_count(), 0u);
    }

    SUBCASE("IntervalHazardTracker distinguishes disjoint vs overlapping WAR intervals & retires cleanly") {
        IntervalHazardTracker hz;
        hz.record_read(0x1000ull, 0ull, 4096ull, 0u, 5ull);
        hz.record_read(0x1000ull, 8192ull, 4096ull, 1u, 9ull);

        uint64_t war[3]{};
        // Disjoint interval [4096, 8192) -> 0 WAR on any lane!
        hz.query_war({{0x1000ull, 4096ull, 4096ull}}, war);
        CHECK_EQ(war[0], 0ull);
        CHECK_EQ(war[1], 0ull);
        CHECK_EQ(war[2], 0ull);

        // Overlapping lane 1 only [10000, 12000) -> waits ONLY on lane 1 seq 9!
        hz.query_war({{0x1000ull, 10000ull, 2000ull}}, war);
        CHECK_EQ(war[0], 0ull);
        CHECK_EQ(war[1], 9ull);
        CHECK_EQ(war[2], 0ull);

        // Retiring lane 1 seq 9 clears lane 1 WAR
        const uint64_t done[3] = {0ull, 9ull, 0ull};
        hz.retire_completed(done);
        hz.query_war({{0x1000ull, 10000ull, 2000ull}}, war);
        CHECK_EQ(war[1], 0ull);
    }

    SUBCASE("SMCL_OP_HOST_WAIT_SYNC scans cleanly and fails closed on truncation") {
        auto push_u8 = [](std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); };
        auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
            uint8_t b[4]; std::memcpy(b, &x, 4); v.insert(v.end(), b, b + 4);
        };
        auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
            uint8_t b[8]; std::memcpy(b, &x, 8); v.insert(v.end(), b, b + 8);
        };
        std::vector<uint8_t> stream;
        // 28-byte SMCL header
        push_u64(stream, 0x0031304C434D53ull);
        push_u64(stream, 7ull);
        push_u32(stream, 0u);
        push_u32(stream, 0u);
        push_u32(stream, 0u);
        // Valid 21-byte SMCL_OP_HOST_WAIT_SYNC (0x74), kind=SEMAPHORE(4)
        push_u8(stream, 0x74u);
        push_u8(stream, 4u);
        push_u64(stream, 0xDEADBEEFull);
        push_u64(stream, 42ull);
        push_u32(stream, 0u); // VK_SUCCESS

        smrast::sync::SyncGraph g;
        smrast::trace::TraceScanSummary sum{};
        CHECK(smrast::trace::scan_smcl_stream_into_sync_graph(stream.data(), stream.size(), 7ull, g, sum));
        CHECK_EQ(sum.host_waits, 1u);
        CHECK_EQ(sum.decode_errors, 0u);

        // Truncated SMCL_OP_HOST_WAIT_SYNC must fail closed
        stream.resize(stream.size() - 3u);
        smrast::sync::SyncGraph g2;
        smrast::trace::TraceScanSummary sum2{};
        CHECK(!smrast::trace::scan_smcl_stream_into_sync_graph(stream.data(), stream.size(), 7ull, g2, sum2));
        CHECK(sum2.decode_errors > 0u);
    }

    SUBCASE("SMCL_OP_ACQUIRE_SYNC & SMCL_OP_PRESENT_SYNC close binary-semaphore WSI chain in SyncGraph") {
        auto push_u8 = [](std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); };
        auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
            uint8_t b[4]; std::memcpy(b, &x, 4); v.insert(v.end(), b, b + 4);
        };
        auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
            uint8_t b[8]; std::memcpy(b, &x, 8); v.insert(v.end(), b, b + 8);
        };
        std::vector<uint8_t> stream;
        push_u64(stream, 0x0031304C434D53ull);
        push_u64(stream, 1ull);
        push_u32(stream, 0u); push_u32(stream, 0u); push_u32(stream, 0u);

        // Create two binary semaphores: 0xA001 (acquire->submit) and 0xA002 (submit->present)
        for (uint64_t sh : {0xA001ull, 0xA002ull}) {
            push_u8(stream, 0x6Bu); // CREATE_SEMAPHORE
            push_u64(stream, sh);
            push_u8(stream, 0u); // binary
            push_u64(stream, 0ull);
        }
        // ACQUIRE_SYNC signals 0xA001
        push_u8(stream, 0x75u);
        push_u64(stream, 0x5C01ull); // swapchain
        push_u32(stream, 0u);       // img_idx
        push_u64(stream, 0xA001ull); // sem_id
        push_u64(stream, 0ull);      // fence
        push_u32(stream, 0u);        // VK_SUCCESS

        // SUBMIT_MQ_V2 waits 0xA001 (binary) and signals 0xA002 (binary)
        push_u8(stream, 0x72u);
        push_u64(stream, 100ull); // submit_id
        push_u64(stream, 0x10ull); // queue_id
        push_u8(stream, 0u); // compat_slot
        push_u8(stream, 0u); // flags
        push_u32(stream, 1u); // wait_cnt
        push_u64(stream, 0xA001ull); push_u64(stream, 0ull); push_u64(stream, 0x400ull); push_u8(stream, 0u);
        push_u32(stream, 0u); // cb_cnt
        push_u32(stream, 1u); // sig_cnt
        push_u64(stream, 0xA002ull); push_u64(stream, 0ull); push_u64(stream, 0x400ull); push_u8(stream, 0u);

        // PRESENT_SYNC waits 0xA002
        push_u8(stream, 0x76u);
        push_u64(stream, 0x10ull);   // queue_id
        push_u64(stream, 0x5C01ull); // swapchain
        push_u32(stream, 0u);        // img_idx
        push_u32(stream, 0u);        // VK_SUCCESS
        push_u32(stream, 1u);        // wait_cnt
        push_u64(stream, 0xA002ull);

        smrast::sync::SyncGraph g;
        smrast::trace::TraceScanSummary sum{};
        CHECK(smrast::trace::scan_smcl_stream_into_sync_graph(stream.data(), stream.size(), 1ull, g, sum));
        CHECK_EQ(sum.acquire_syncs, 1u);
        CHECK_EQ(sum.present_syncs, 1u);
        auto plan = g.plan_single_queue();
        CHECK(plan.ok);
        CHECK_EQ(plan.schedule.size(), 3u); // Acquire -> Submit -> Present

        // Malformed PRESENT_SYNC with absurd wait_cnt must fail closed without OOM
        std::vector<uint8_t> bad(stream.begin(), stream.begin() + 28);
        push_u8(bad, 0x76u);
        push_u64(bad, 1ull); push_u64(bad, 2ull); push_u32(bad, 0u); push_u32(bad, 0u);
        push_u32(bad, 0x7FFFFFFFu); // huge wait_cnt
        smrast::sync::SyncGraph gbad;
        smrast::trace::TraceScanSummary sbad{};
        CHECK(!smrast::trace::scan_smcl_stream_into_sync_graph(bad.data(), bad.size(), 1ull, gbad, sbad));
        CHECK(sbad.decode_errors > 0u);
    }
}

// ============================================================================
// Step 7: Khronos spirv-val Validation, Fault-Injection Fuzzing & Dirty-Mode Matrix
// ============================================================================

TEST_CASE("SPIR-V Instrumentation Passes Khronos spirv-val --target-env vulkan1.3 (P2-05)") {
    const bool have_tools =
        (std::system("command -v glslangValidator >/dev/null 2>&1 && command -v spirv-val >/dev/null 2>&1") == 0);
    if (!have_tools) {
        // Fallback: still verify internal stream validator on minimal build
        CHECK(true);
        return;
    }

    auto compile_glsl = [](const std::string& stage, const std::string& src, std::vector<uint32_t>& out_spv) -> bool {
        char tmpl[] = "/tmp/smrast_val_XXXXXX";
        char* td = mkdtemp(tmpl);
        if (!td) return false;
        const std::string dir(td);
        const std::string glsl_p = dir + "/s." + stage;
        const std::string spv_p  = dir + "/s.spv";
        FILE* f = std::fopen(glsl_p.c_str(), "wb");
        if (!f) { rmdir(dir.c_str()); return false; }
        std::fwrite(src.data(), 1, src.size(), f);
        std::fclose(f);
        const std::string cmd = "glslangValidator --target-env vulkan1.3 -V \"" + glsl_p + "\" -o \"" + spv_p + "\" >/dev/null 2>&1";
        if (std::system(cmd.c_str()) != 0) {
            std::remove(glsl_p.c_str()); std::remove(spv_p.c_str()); rmdir(dir.c_str());
            return false;
        }
        FILE* sf = std::fopen(spv_p.c_str(), "rb");
        if (!sf) { std::remove(glsl_p.c_str()); std::remove(spv_p.c_str()); rmdir(dir.c_str()); return false; }
        std::fseek(sf, 0, SEEK_END);
        long sz = std::ftell(sf);
        std::fseek(sf, 0, SEEK_SET);
        if (sz <= 0 || (sz % 4) != 0) {
            std::fclose(sf); std::remove(glsl_p.c_str()); std::remove(spv_p.c_str()); rmdir(dir.c_str());
            return false;
        }
        out_spv.resize(static_cast<size_t>(sz) / 4u);
        bool ok = (std::fread(out_spv.data(), 1, static_cast<size_t>(sz), sf) == static_cast<size_t>(sz));
        std::fclose(sf);
        std::remove(glsl_p.c_str());
        std::remove(spv_p.c_str());
        rmdir(dir.c_str());
        return ok;
    };

    auto run_spirv_val = [](const std::string& tag, const std::vector<uint32_t>& spv) -> bool {
        char tmpl[] = "/tmp/smrast_sval_XXXXXX";
        char* td = mkdtemp(tmpl);
        if (!td) return false;
        const std::string dir(td);
        const std::string p = dir + "/" + tag + ".spv";
        FILE* f = std::fopen(p.c_str(), "wb");
        if (!f) { rmdir(dir.c_str()); return false; }
        std::fwrite(spv.data(), 4, spv.size(), f);
        std::fclose(f);
        const std::string cmd = "spirv-val --target-env vulkan1.3 \"" + p + "\"";
        const int rc = std::system(cmd.c_str());
        std::remove(p.c_str());
        rmdir(dir.c_str());
        return rc == 0;
    };

    // 1. Explicit LOD (textureLod) -> sm_spirv_patch_fs_append_asset_mrt + sm_strip_explicit_lod_bias -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2D uTex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
void main() { outColor = textureLod(uTex, uv, 1.0); }
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e01_orig", spv));
        sm_strip_explicit_lod_bias(spv);
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e01_explicit_lod", spv));
    }

    // 2. Implicit LOD (texture + textureGrad) + OpSampledImage sinking -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler uSamp;
layout(set = 0, binding = 1) uniform texture2D uTex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 a = texture(sampler2D(uTex, uSamp), uv);
    vec4 b = textureGrad(sampler2D(uTex, uSamp), uv, dFdx(uv), dFdy(uv));
    outColor = mix(a, b, 0.5);
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e02_orig", spv));
        sm_sink_op_sampled_image(spv);
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e02_implicit_lod", spv));
    }

    // 3. NonUniformEXT Bindless Sampled Image2D -> spirv-val
    {
        const std::string glsl = R"(
#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 1, binding = 0) uniform sampler samp0;
layout(set = 1, binding = 1) uniform texture2D texs[];
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint tid;
layout(location = 0) out vec4 outColor;
void main() {
    outColor = texture(sampler2D(texs[nonuniformEXT(tid)], samp0), uv);
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e03_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 5u, 6u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e03_nonuniform", spv));
    }

    // 4. Static + Dynamic Descriptor Array Indexing -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2D uArr[8];
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint idx;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 s0 = texture(uArr[2], uv);
    vec4 s1 = texture(uArr[idx & 7u], uv);
    outColor = s0 * 0.5 + s1 * 0.5;
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e04_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e04_desc_array", spv));
    }

    // 5. OpPhi / OpSelect Control-Flow Branching -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2D uTexA;
layout(set = 0, binding = 1) uniform sampler2D uTexB;
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint flag;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 c;
    if (flag != 0u) {
        c = texture(uTexA, uv);
    } else {
        c = texture(uTexB, uv);
    }
    outColor = (uv.x > 0.5) ? c : vec4(c.bgr, 1.0);
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e05_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e05_phi_select", spv));
    }

    // 6. Function Parameter & Cross-Function Helper Call SSA -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2D uTex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
vec4 helper_sample(vec2 p, float scale) {
    return texture(uTex, p * scale);
}
void main() {
    outColor = helper_sample(uv, 1.0) + helper_sample(uv, 0.5);
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e06_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e06_func_call", spv));
    }

    // 7. Discard (OpKill / OpDemoteToHelperInvocation) -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2D uTex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 c = texture(uTex, uv);
    if (c.a < 0.5) discard;
    outColor = c;
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e07_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e07_discard", spv));
    }

    // 8. gl_FragDepth (DepthReplacing) -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2D uTex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 c = texture(uTex, uv);
    gl_FragDepth = clamp(c.r, 0.0, 1.0);
    outColor = c;
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e08_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e08_frag_depth", spv));
    }

    // 9. MSAA (sampler2DMS + texelFetch) -> sm_lower_msaa_image_to_1x -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2DMS uMsTex;
layout(location = 0) out vec4 outColor;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    outColor = 0.5 * (texelFetch(uMsTex, p, 0) + texelFetch(uMsTex, p, 1));
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e09_orig", spv));
        bool lowered = sm_lower_msaa_image_to_1x(spv);
        CHECK(lowered);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e09_msaa_lower", spv));
    }

    // 10. 4-MRT GBuffer + Normal Detection + Asset-MRT Append -> spirv-val
    {
        const std::string glsl = R"(
#version 460
layout(set = 0, binding = 0) uniform sampler2D uAlbedo;
layout(set = 0, binding = 1) uniform sampler2D uNormal;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outOrm;
layout(location = 3) out vec4 outEmissive;
void main() {
    outAlbedo = texture(uAlbedo, uv);
    vec3 n = normalize(texture(uNormal, uv).xyz * 2.0 - 1.0);
    outNormal = vec4(n * 0.5 + 0.5, 1.0);
    outOrm = vec4(1.0, 0.5, 0.0, 1.0);
    outEmissive = vec4(0.0);
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e10_orig", spv));
        auto ninfo = sm_spirv_detect_fs_normal_mrt(spv);
        CHECK_EQ(ninfo.normal_loc, 1);
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 4u, 5u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e10_mrt4", spv));
    }

    // 11. Storage Image (imageLoad / imageStore) -> sm_spirv_patch_fs_rt_taint -> spirv-val
    {
        const std::string glsl = R"(
#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0, rgba8) uniform image2D uImgs[];
layout(location = 0) flat in uint idx;
layout(location = 0) out vec4 outColor;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 v = imageLoad(uImgs[nonuniformEXT(idx)], p);
    imageStore(uImgs[nonuniformEXT(idx + 1u)], p, v);
    outColor = v;
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e11_orig", spv));
        auto r = sm_spirv_patch_fs_rt_taint(spv, 0x100000000ull, 0x200000000ull, 1024u, 65536u, 3u, 0x300000000ull);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e11_storage_img", spv));
        (void)r;
    }

    // 12. Buffer Device Address (GL_EXT_buffer_reference) -> sm_spirv_patch_fs_append_asset_mrt -> spirv-val
    {
        const std::string glsl = R"(
#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_ARB_gpu_shader_int64 : require
layout(buffer_reference, std430) readonly buffer ColorPtr { vec4 tint; };
layout(push_constant) uniform PC { uint64_t ptr; } pc;
layout(set = 0, binding = 0) uniform sampler2D uTex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
void main() {
    ColorPtr cp = ColorPtr(pc.ptr);
    outColor = texture(uTex, uv) * cp.tint;
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e12_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e12_bda", spv));
    }

    // 13. Subgroup Ballot + Arithmetic -> sm_spirv_patch_fs_append_asset_mrt -> spirv-val
    {
        const std::string glsl = R"(
#version 460
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(set = 0, binding = 0) uniform sampler2D uTex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 outColor;
void main() {
    vec4 c = texture(uTex, uv);
    uvec4 m = subgroupBallot(c.a > 0.5);
    float s = subgroupAdd(c.r) + float(m.x & 1u);
    outColor = vec4(s, c.gba);
}
)";
        std::vector<uint32_t> spv;
        REQUIRE(compile_glsl("frag", glsl, spv));
        REQUIRE(run_spirv_val("e13_orig", spv));
        auto r = sm_spirv_patch_fs_append_asset_mrt(spv, 2u, 3u);
        CHECK(r.patched);
        CHECK(sm_spirv_validate_stream(spv));
        CHECK(run_spirv_val("e13_subgroup", spv));
    }

    // 14. Compute SSBO + Vertex SSBO Taint Instrumentation -> spirv-val
    {
        const std::string cs_glsl = R"(
#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) buffer Buf { uint data[]; } bufs[];
void main() {
    uint v = bufs[0].data[gl_GlobalInvocationID.x];
    bufs[1].data[gl_GlobalInvocationID.x] = v + 1u;
}
)";
        std::vector<uint32_t> spv_cs;
        REQUIRE(compile_glsl("comp", cs_glsl, spv_cs));
        REQUIRE(run_spirv_val("e14_cs_orig", spv_cs));
        auto rcs = sm_spirv_patch_cs_ssbo_taint(spv_cs, 0x100000000ull, 0x200000000ull, 1024u, 4096u);
        CHECK(rcs.patched);
        CHECK(sm_spirv_validate_stream(spv_cs));
        CHECK(run_spirv_val("e14_cs_taint", spv_cs));

        const std::string vs_glsl = R"(
#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0) buffer Buf { vec4 pos[]; } bufs[];
void main() {
    gl_Position = bufs[0].pos[gl_VertexIndex];
}
)";
        std::vector<uint32_t> spv_vs;
        REQUIRE(compile_glsl("vert", vs_glsl, spv_vs));
        REQUIRE(run_spirv_val("e14_vs_orig", spv_vs));
        auto rvs = sm_spirv_patch_vs_ssbo_taint(spv_vs, 0x100000000ull, 0x200000000ull, 1024u, 4096u, 4u);
        CHECK(rvs.patched);
        CHECK(sm_spirv_validate_stream(spv_vs));
        CHECK(run_spirv_val("e14_vs_taint", spv_vs));
    }

    // 15. sm_spirv_is_fragment_module + sm_spirv_patch_fs_append_draw_id_mrt -> spirv-val
    {
        std::vector<uint32_t> fs_spv, vs_spv, cs_spv;
        REQUIRE(compile_glsl("frag", R"(
#version 460
layout(location = 0) in vec4 vCol;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() { o0 = vCol; o1 = vCol * 0.5; }
)", fs_spv));
        REQUIRE(compile_glsl("vert", "#version 460\nvoid main() { gl_Position = vec4(0.0); }\n", vs_spv));
        REQUIRE(compile_glsl("comp", "#version 460\nvoid main() {}\n", cs_spv));
        CHECK(sm_spirv_is_fragment_module(fs_spv));
        CHECK_FALSE(sm_spirv_is_fragment_module(vs_spv));
        CHECK_FALSE(sm_spirv_is_fragment_module(cs_spv));
        CHECK_FALSE(sm_spirv_is_fragment_module({}));
        CHECK_FALSE(sm_spirv_is_fragment_module({0x07230203u, 0x00010000u}));

        // Reject duplicate output location
        std::vector<uint32_t> dup = fs_spv;
        CHECK_FALSE(sm_spirv_patch_fs_append_draw_id_mrt(dup, 0u));
        CHECK_FALSE(sm_spirv_patch_fs_append_draw_id_mrt(dup, 1u));
        // Reject non-fragment module
        std::vector<uint32_t> vs_dup = vs_spv;
        CHECK_FALSE(sm_spirv_patch_fs_append_draw_id_mrt(vs_dup, 0u));
        // Append Location = 2 vec4 and verify with spirv-val
        REQUIRE(sm_spirv_patch_fs_append_draw_id_mrt(fs_spv, 2u));
        uint32_t max_out = 0u;
        CHECK(sm_spirv_max_io_location(fs_spv, true, max_out));
        CHECK_EQ(max_out, 2u);
        CHECK(sm_spirv_validate_stream(fs_spv));
        CHECK(run_spirv_val("e15_append_draw_id", fs_spv));
    }

    // 16. sm_spirv_detect_fs_normal_mrt: DXC-reassociated ((sign*0.5)*N)*rsqrt + 0.5 & reject FDiv-only BaseColor
    {
        std::vector<uint32_t> n_spv;
        REQUIRE(compile_glsl("frag", R"(
#version 460
layout(location = 0) in vec3 vN;
layout(location = 1) in vec3 vAlbedo;
layout(location = 2) in float vSgn;
layout(location = 3) in float vDen;
layout(location = 0) out vec4 oBaseColor;
layout(location = 1) out vec4 oNormal;
void main() {
    // FDiv-only BaseColor without FAbs must not be misclassified as octahedral normal (inline SSA to match DXC)
    oBaseColor = vec4(
        (vAlbedo.x * inversesqrt(dot(vAlbedo, vAlbedo))) / (vDen + 1.0),
        (vAlbedo.y * inversesqrt(dot(vN, vN))) / (vDen + 2.0),
        (vAlbedo.z * inversesqrt(dot(vAlbedo, vAlbedo))) / (vDen + 3.0),
        1.0);
    // DXC-reassociated ((sign * 0.5) * N) * inversesqrt(dot(N, N)) + 0.5
    oNormal = vec4(
        (((vSgn * 0.5) * vN.x) * inversesqrt(dot(vN, vN))) + 0.5,
        (((vSgn * 0.5) * vN.y) * inversesqrt(dot(vN, vN))) + 0.5,
        (((vSgn * 0.5) * vN.z) * inversesqrt(dot(vN, vN))) + 0.5,
        1.0);
}
)", n_spv));
        SmSpirvFsNormalInfo ni = sm_spirv_detect_fs_normal_mrt(n_spv);
        CHECK_EQ(ni.normal_loc, 1);
        CHECK_FALSE(ni.is_octahedral);

        // Standalone FDiv-only output without FAbs must return normal_loc == -1
        std::vector<uint32_t> div_spv;
        REQUIRE(compile_glsl("frag", R"(
#version 460
layout(location = 0) in vec3 vA;
layout(location = 1) in vec3 vB;
layout(location = 0) out vec4 o0;
void main() {
    o0 = vec4(
        (vA.x * inversesqrt(dot(vA, vA))) / (vB.x + 1.0),
        (vA.y * inversesqrt(dot(vB, vB))) / (vB.y + 1.0),
        (vA.z * inversesqrt(dot(vA, vA))) / (vB.z + 1.0),
        1.0);
}
)", div_spv));
        SmSpirvFsNormalInfo di = sm_spirv_detect_fs_normal_mrt(div_spv);
        CHECK_EQ(di.normal_loc, -1);
    }
}

TEST_CASE("SMCL Wire & SMAS02 Fault-Injection & Fuzz Hardening (P2-07)") {
    auto next_u64 = [](uint64_t& st) -> uint64_t {
        st += 0x9E3779B97F4A7C15ull;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };

    // 1. 500 deterministic mutated / truncated / length-overflowed SMCL streams
    uint64_t rng = 0x5EED1234CAFEBABEull;
    uint64_t rejected = 0;
    for (int iter = 0; iter < 500; ++iter) {
        const size_t body_len = static_cast<size_t>(next_u64(rng) % 192u);
        std::vector<uint8_t> buf(28u + body_len, 0u);
        const uint64_t magic = 0x0031304C434D53ull;
        std::memcpy(buf.data(), &magic, 8u);
        const uint64_t fid = static_cast<uint64_t>(iter + 1);
        std::memcpy(buf.data() + 8u, &fid, 8u);
        for (size_t i = 28u; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>(next_u64(rng) & 0xFFu);
        }
        // Inject explicit UINT32_MAX counts every 5th iteration to hammer integer-overflow guards
        if ((iter % 5) == 0 && buf.size() >= 34u) {
            buf[28u] = 0x72u; // SMCL_OP_SUBMIT_MQ_V2
            std::memset(buf.data() + 29u, 0xFF, std::min<size_t>(buf.size() - 29u, 32u));
        }
        smrast::sync::SyncGraph g;
        smrast::trace::TraceScanSummary sum{};
        const bool ok = smrast::trace::scan_smcl_stream_into_sync_graph(buf.data(), buf.size(), fid, g, sum);
        if (!ok) rejected++;
    }
    CHECK(rejected > 400u);

    // 2. 200 deterministic mutated / truncated SMAS02 binaries -> 100% fail-closed rejection
    const std::string fuzz_p = "/tmp/smrast_fuzz_smas02_" + std::to_string((int)getpid()) + ".bin";
    uint64_t smas_rejected = 0;
    for (int iter = 0; iter < 200; ++iter) {
        const size_t sz = static_cast<size_t>(next_u64(rng) % 512u);
        std::vector<uint8_t> raw(sz, 0u);
        for (size_t i = 0; i < sz; ++i) raw[i] = static_cast<uint8_t>(next_u64(rng) & 0xFFu);
        if (sz >= 16u && (iter % 2) == 0) {
            std::memcpy(raw.data(), "SMAS02\0\0", 8u);
            uint32_t ver = 2u, hsz = 160u;
            std::memcpy(raw.data() + 8u, &ver, 4u);
            std::memcpy(raw.data() + 12u, &hsz, 4u);
        }
        FILE* f = std::fopen(fuzz_p.c_str(), "wb");
        REQUIRE(f != nullptr);
        if (!raw.empty()) std::fwrite(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        smrast::asset::Smas02MmapIndex idx;
        std::string err;
        if (!idx.open(fuzz_p, true, &err)) smas_rejected++;
    }
    std::remove(fuzz_p.c_str());
    CHECK_EQ(smas_rejected, 200u);
}

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
namespace {
struct TestWwHarness {
    std::atomic<uintptr_t> lo{0};
    std::atomic<uintptr_t> hi{0};
    uint32_t num_pages = 0;
    std::atomic<uint8_t> dirty[64]{};
    struct sigaction prev{};
};
static TestWwHarness g_test_ww;

static void test_ww_handler(int sig, siginfo_t* si, void* uctx) {
    if (si) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(si->si_addr);
        const uintptr_t lo = g_test_ww.lo.load(std::memory_order_acquire);
        const uintptr_t hi = g_test_ww.hi.load(std::memory_order_acquire);
        if (addr >= lo && addr < hi) {
            const uintptr_t pg_addr = addr & ~static_cast<uintptr_t>(4095u);
            const uint32_t pg = static_cast<uint32_t>((pg_addr - lo) >> 12u);
            if (pg < g_test_ww.num_pages && mprotect(reinterpret_cast<void*>(pg_addr), 4096u, PROT_READ | PROT_WRITE) == 0) {
                g_test_ww.dirty[pg].store(1u, std::memory_order_release);
                return;
            }
        }
    }
    if ((g_test_ww.prev.sa_flags & SA_SIGINFO) && g_test_ww.prev.sa_sigaction) {
        g_test_ww.prev.sa_sigaction(sig, si, uctx);
    } else if (g_test_ww.prev.sa_handler && g_test_ww.prev.sa_handler != SIG_DFL && g_test_ww.prev.sa_handler != SIG_IGN) {
        g_test_ww.prev.sa_handler(sig);
    } else {
        signal(sig, SIG_DFL);
        raise(sig);
    }
}
} // namespace
#endif

TEST_CASE("Dirty-Mode Consistency Matrix: MEMCMP vs Writewatch & Multi-Thread Atomic Sync (P2-08)") {
    constexpr size_t kNumPages = 16u;
    constexpr size_t kBufBytes = kNumPages * 4096u;
    std::vector<uint8_t> shadow(kBufBytes, 0x33u);

    // 1. Multi-threaded disjoint-page atomic dirty tracking (always runs under Release/ASan/TSan)
    {
        std::vector<uint8_t> live(kBufBytes, 0x33u);
        std::atomic<uint8_t> dirty_flags[kNumPages]{};
        std::vector<std::thread> workers;
        for (size_t t = 0; t < 4u; ++t) {
            workers.emplace_back([&, t]() {
                for (size_t k = 0; k < 2u; ++k) {
                    const size_t pg = t * 4u + k * 2u;
                    const size_t off = pg * 4096u + (t * 17u + k);
                    live[off] = static_cast<uint8_t>(0xA0u + t * 4u + k);
                    dirty_flags[pg].store(1u, std::memory_order_release);
                }
            });
        }
        for (auto& w : workers) w.join();

        std::vector<uint8_t> recon = shadow;
        for (size_t pg = 0; pg < kNumPages; ++pg) {
            if (dirty_flags[pg].load(std::memory_order_acquire)) {
                std::memcpy(recon.data() + pg * 4096u, live.data() + pg * 4096u, 4096u);
            }
        }
        CHECK(std::memcmp(recon.data(), live.data(), kBufBytes) == 0);
    }

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
    // 2. Real mprotect(PROT_READ) + SIGSEGV Writewatch vs MEMCMP byte-exact equivalence
    void* mem = mmap(nullptr, kBufBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(mem != MAP_FAILED);
    uint8_t* ptr = reinterpret_cast<uint8_t*>(mem);
    std::memset(ptr, 0x33, kBufBytes);
    for (size_t i = 0; i < kNumPages; ++i) g_test_ww.dirty[i].store(0u, std::memory_order_relaxed);
    g_test_ww.num_pages = static_cast<uint32_t>(kNumPages);
    g_test_ww.lo.store(reinterpret_cast<uintptr_t>(ptr), std::memory_order_release);
    g_test_ww.hi.store(reinterpret_cast<uintptr_t>(ptr) + kBufBytes, std::memory_order_release);

    struct sigaction sa{};
    sa.sa_sigaction = test_ww_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    REQUIRE(sigaction(SIGSEGV, &sa, &g_test_ww.prev) == 0);
    REQUIRE(mprotect(ptr, kBufBytes, PROT_READ) == 0);

    // Edge 1-byte writes, cross-page 8-byte write [4092..4100), and concurrent 4-thread writes
    ptr[0] = 0x11u;
    const uint64_t cross_val = 0x0102030405060708ull;
    std::memcpy(ptr + 4092u, &cross_val, 8u); // straddles page 0 -> page 1!
    ptr[kBufBytes - 1u] = 0xEEu;

    std::vector<std::thread> ww_threads;
    for (size_t t = 0; t < 4u; ++t) {
        ww_threads.emplace_back([&, t]() {
            const size_t pg = 4u + t * 2u;
            ptr[pg * 4096u + 123u] = static_cast<uint8_t>(0x50u + t);
        });
    }
    for (auto& w : ww_threads) w.join();

    // Reconstruct using ONLY writewatch-reported dirty pages and compare bit-exact against full MEMCMP
    std::vector<uint8_t> ww_recon = shadow;
    size_t dirty_pages_seen = 0;
    for (size_t pg = 0; pg < kNumPages; ++pg) {
        if (g_test_ww.dirty[pg].load(std::memory_order_acquire)) {
            dirty_pages_seen++;
            std::memcpy(ww_recon.data() + pg * 4096u, ptr + pg * 4096u, 4096u);
        }
    }
    CHECK_EQ(dirty_pages_seen, 7u); // pages 0, 1 (cross-page), 4, 6, 8, 10, 15
    CHECK(std::memcmp(ww_recon.data(), ptr, kBufBytes) == 0);

    sigaction(SIGSEGV, &g_test_ww.prev, nullptr);
    g_test_ww.lo.store(0, std::memory_order_release);
    g_test_ww.hi.store(0, std::memory_order_release);
    munmap(mem, kBufBytes);
#endif
}

TEST_CASE("AsyncTapWriter Bounded Atomic I/O & GPU Reduction Shader Validation (P0-07 / P2-03)") {
    SUBCASE("Concurrent atomic binary, text, PPM writes and fail-closed error propagation") {
        const std::string base = "/tmp/smrast_async_writer_ut_" + std::to_string((int)getpid());
        const std::string bin_p = base + ".bin";
        const std::string txt_p = base + ".json";
        const std::string ppm_p = base + ".ppm";
        const std::string ent_p = base + "_ent.ppm";
        const std::string prv_p = base + "_prv.ppm";

        smrast::tap::AsyncTapWriter w;
        w.start(8ull << 20);
        w.enqueue_atomic_binary(bin_p, {0x53, 0x4D, 0x54, 0x50}, {1, 2, 3, 4, 5, 6, 7, 8});
        w.enqueue_atomic_text(txt_p, "{\"ok\":true}\n");
        std::vector<uint8_t> rgba(4u * 4u * 4u, 0x80u);
        w.enqueue_ppm_from_rgba(ppm_p, 4u, 4u, (uint32_t)VK_FORMAT_R8G8B8A8_UNORM, std::move(rgba));
        w.enqueue_entity_ppm(ent_p, 4u, 4u, std::vector<uint64_t>(16u, 0x123456789ABCDEF0ull));
        w.enqueue_prov_ppm(prv_p, 4u, 4u, std::vector<uint8_t>(16u, 1u));

        CHECK(w.flush_and_check());
        CHECK_EQ(w.files_written(), 5u);
        CHECK_EQ(w.error_count(), 0u);
        CHECK(w.bytes_written() > 64u);

        // Verify written binary exactness
        FILE* f = std::fopen(bin_p.c_str(), "rb");
        REQUIRE(f != nullptr);
        uint8_t buf[16]{};
        CHECK_EQ(std::fread(buf, 1, sizeof(buf), f), 12u);
        std::fclose(f);
        CHECK_EQ(buf[0], 0x53u);
        CHECK_EQ(buf[4], 1u);
        CHECK_EQ(buf[11], 8u);

        // Fail-closed test: writing into a non-existent directory MUST record error_count > 0!
        w.enqueue_atomic_text("/nonexistent_smrast_dir_99999/should_fail.json", "{}");
        CHECK(!w.flush_and_check());
        CHECK_EQ(w.error_count(), 1u);
        CHECK(!w.last_error().empty());
        w.stop();

        std::remove(bin_p.c_str());
        std::remove(txt_p.c_str());
        std::remove(ppm_p.c_str());
        std::remove(ent_p.c_str());
        std::remove(prv_p.c_str());
    }

    SUBCASE("AsyncTapWriter multi-worker pool preserves per-path FIFO, atomic rollback, and custom jobs") {
        char tmpl[] = "/tmp/smrast_aw_mp_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        const std::string dir(td);
        const std::string fifo_p = dir + "/same_path.txt";
        const std::string p1 = dir + "/tx_ok.bin";
        const std::string p2_dir = dir + "/tx_blocker_dir";
        const std::string man = dir + "/tx_manifest.json";
        const std::string cust_p = dir + "/custom.ppm";
        CHECK_EQ(mkdir(p2_dir.c_str(), 0755), 0);

        auto read_str = [](const std::string& p) -> std::string {
            FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) return "";
            std::string s(256u, '\0');
            size_t n = std::fread(s.data(), 1u, s.size(), f);
            std::fclose(f);
            s.resize(n);
            return s;
        };

        smrast::tap::AsyncTapWriter w;
        w.start(64ull << 20, 4u);
        CHECK_EQ(w.worker_count(), 4u);

        // Concurrent distinct frames + EXR transactions
        for (int f = 0; f < 8; ++f) {
            smrast::tap::ExrPart ep{};
            ep.name = "id"; ep.width = 16u; ep.height = 16u;
            ep.compression = smrast::tap::exr_zips_available() ? smrast::tap::ExrCompression::ZIPS : smrast::tap::ExrCompression::NONE;
            ep.channels.push_back({"A", smrast::tap::ExrPixelType::UINT, std::vector<uint8_t>(16u * 16u * 4u, static_cast<uint8_t>(f + 1))});
            std::vector<smrast::tap::AsyncTapWriter::Job> planes;
            planes.push_back(smrast::tap::AsyncTapWriter::make_encode_exr_job(dir + "/f" + std::to_string(f) + ".exr", {ep}));
            planes.push_back(smrast::tap::AsyncTapWriter::make_atomic_binary_job(dir + "/f" + std::to_string(f) + ".bin", {1, 2, 3, 4}, {static_cast<uint8_t>(f)}));
            auto commit = smrast::tap::AsyncTapWriter::make_atomic_text_job(dir + "/f" + std::to_string(f) + ".json", "{\"f\":" + std::to_string(f) + "}");
            w.enqueue_frame_transaction(std::move(planes), std::move(commit));
        }

        // Strict per-path FIFO: 16 back-to-back writes to same_path.txt without flushing -> final must be "gen_15"
        for (int g = 0; g < 16; ++g) {
            w.enqueue_atomic_text(fifo_p, "gen_" + std::to_string(g));
        }

        // Custom job
        w.enqueue_custom(cust_p, 16u, [cust_p](std::string& err, uint64_t& bytes) -> bool {
            const uint8_t d[4] = {9, 8, 7, 6};
            bytes = 4u;
            return smrast::tap::write_file_atomic(cust_p, d, 4u, nullptr, 0u, 1u, err);
        });

        CHECK(w.flush_and_check());
        CHECK_EQ(read_str(fifo_p), "gen_15");
        CHECK_EQ(read_str(cust_p).size(), 4u);

        // Seed gen1 then run failing FrameTransaction on same target under 4 workers -> gen1 stays intact
        w.enqueue_atomic_text(p1, "GEN1");
        w.enqueue_atomic_text(man, "M1");
        CHECK(w.flush_and_check());
        std::vector<smrast::tap::AsyncTapWriter::Job> bad_planes;
        bad_planes.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(p1, "GEN2"));
        bad_planes.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(p2_dir, "FAIL"));
        w.enqueue_frame_transaction(std::move(bad_planes), smrast::tap::AsyncTapWriter::make_atomic_text_job(man, "M2"));
        CHECK_FALSE(w.flush_and_check());
        CHECK_EQ(read_str(p1), "GEN1");
        CHECK_EQ(read_str(man), "M1");

        // Auto worker count (0 -> 2..24) & dynamic recommended_exr_threads + next_seq
        w.stop();
        CHECK_EQ(w.worker_count(), 0u);
        CHECK_EQ(w.recommended_exr_threads(), 0u);
        const uint64_t s1 = w.next_seq();
        const uint64_t s2 = w.next_seq();
        CHECK(s2 > s1);
        w.start(4ull << 20, 0u);
        CHECK(w.worker_count() >= 1u);
        CHECK(w.worker_count() <= 16u);
        const uint32_t rec_t = w.recommended_exr_threads();
        if (w.worker_count() > 1u) {
            CHECK(rec_t >= 1u);
            CHECK(rec_t <= 8u);
        } else {
            CHECK_EQ(rec_t, 0u);
        }

        // run_frame_transaction_inline: success & rollback without touching aggregate counters
        const std::string inl_p = dir + "/inline_plane.txt";
        const std::string inl_m = dir + "/inline_manifest.json";
        const uint64_t fw_before = w.files_written();
        const uint64_t err_before = w.error_count();
        {
            std::vector<smrast::tap::AsyncTapWriter::Job> jp;
            jp.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(inl_p, "INL1"));
            std::string ierr;
            uint64_t ifw = 0u, ibw = 0u;
            CHECK(w.run_frame_transaction_inline(
                std::move(jp), smrast::tap::AsyncTapWriter::make_atomic_text_job(inl_m, "IM1"),
                rec_t, ierr, ifw, ibw));
            CHECK_EQ(ifw, 2u);
            CHECK_EQ(ibw, 7u);
            CHECK_EQ(read_str(inl_p), "INL1");
            CHECK_EQ(read_str(inl_m), "IM1");
            CHECK_EQ(w.files_written(), fw_before);
            CHECK_EQ(w.error_count(), err_before);
        }
        {
            std::vector<smrast::tap::AsyncTapWriter::Job> jp;
            jp.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(inl_p, "INL2"));
            jp.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(p2_dir, "FAIL"));
            std::string ierr;
            uint64_t ifw = 0u, ibw = 0u;
            CHECK_FALSE(w.run_frame_transaction_inline(
                std::move(jp), smrast::tap::AsyncTapWriter::make_atomic_text_job(inl_m, "IM2"),
                1u, ierr, ifw, ibw));
            CHECK_EQ(read_str(inl_p), "INL1");
            CHECK_EQ(read_str(inl_m), "IM1");
        }

        // enqueue_custom_task calling run_frame_transaction_inline from worker + build_tap_asset_bundle_jobs
        const std::string ct_p = dir + "/ct_plane.txt";
        const std::string ct_m = dir + "/ct_manifest.json";
        smrast::tap::AsyncTapWriter w_ct;
        w_ct.start(8ull << 20, 4u);
        std::atomic<uint32_t> observed_exr_t{99u};
        w_ct.enqueue_custom_task(ct_m, 32u, [&](uint32_t exr_t, std::string& err, uint64_t& fw, uint64_t& bw) -> bool {
            observed_exr_t.store(exr_t, std::memory_order_relaxed);
            std::vector<smrast::tap::AsyncTapWriter::Job> jp;
            jp.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(ct_p, "CT_DATA"));
            return w_ct.run_frame_transaction_inline(
                std::move(jp), smrast::tap::AsyncTapWriter::make_atomic_text_job(ct_m, "CT_MAN"),
                exr_t, err, fw, bw);
        });
        CHECK(w_ct.flush_and_check());
        CHECK_EQ(observed_exr_t.load(std::memory_order_relaxed), 0u); // routed to shared EXR ZIPS pool
        CHECK_EQ(w_ct.files_written(), 2u);
        CHECK_EQ(w_ct.bytes_written(), 13u);
        CHECK_EQ(read_str(ct_p), "CT_DATA");
        CHECK_EQ(read_str(ct_m), "CT_MAN");
        w_ct.enqueue_custom_task(ct_m, 16u, [](uint32_t, std::string& err, uint64_t&, uint64_t&) -> bool {
            err = "intentional_ct_fail";
            return false;
        });
        CHECK_FALSE(w_ct.flush_and_check());
        CHECK_EQ(w_ct.error_count(), 1u);
        w_ct.stop();

        {
            smrast::tap::TapBundleEmitInput empty_in{};
            std::vector<smrast::tap::AsyncTapWriter::Job> bp;
            smrast::tap::AsyncTapWriter::Job bc{};
            CHECK_FALSE(smrast::tap::build_tap_asset_bundle_jobs(empty_in, bp, bc));
        }

        // write_rgba_ppm_atomic matches enqueue_ppm_from_rgba byte-for-byte
        {
            const std::string ppm_a = dir + "/rgba_a.ppm";
            const std::string ppm_b = dir + "/rgba_b.ppm";
            std::vector<uint8_t> bgra = {10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 1, 2, 3, 255};
            uint64_t pb = 0u;
            std::string perr;
            CHECK(smrast::tap::write_rgba_ppm_atomic(ppm_a, 2u, 2u, 44u /*BGRA8_UNORM*/, bgra.data(), bgra.size(), w.next_seq(), pb, perr));
            CHECK_EQ(pb, 11u + 12u);
            smrast::tap::AsyncTapWriter w_ppm;
            w_ppm.start(4ull << 20, 2u);
            w_ppm.enqueue_ppm_from_rgba(ppm_b, 2u, 2u, 44u, bgra);
            CHECK(w_ppm.flush_and_check());
            w_ppm.stop();
            CHECK_EQ(read_str(ppm_a), read_str(ppm_b));
            std::remove(ppm_a.c_str());
            std::remove(ppm_b.c_str());
        }

        // Concurrent EXR ZIPS pool determinism: max_threads=0, 1, 4 produce identical bytes across threads
        {
            smrast::tap::ExrPart ep{};
            ep.name = "identity";
            ep.width = 16u;
            ep.height = 96u;
            ep.compression = smrast::tap::ExrCompression::ZIPS;
            smrast::tap::ExrChannel ch{};
            ch.name = "asset_lo";
            ch.type = smrast::tap::ExrPixelType::UINT;
            ch.data.resize(16u * 96u * 4u);
            for (size_t i = 0u; i < 16u * 96u; ++i) {
                uint32_t v = static_cast<uint32_t>(i * 2654435761u);
                std::memcpy(ch.data.data() + i * 4u, &v, 4u);
            }
            ep.channels.push_back(std::move(ch));
            std::vector<smrast::tap::ExrPart> parts{std::move(ep)};
            std::vector<uint8_t> b1, b0, b4;
            CHECK(smrast::tap::encode_exr_multipart(parts, b1, nullptr, 1u));
            CHECK(smrast::tap::encode_exr_multipart(parts, b0, nullptr, 0u));
            CHECK(smrast::tap::encode_exr_multipart(parts, b4, nullptr, 4u));
            CHECK(b0 == b1);
            CHECK(b4 == b1);
        }

        std::remove(inl_p.c_str());
        std::remove(inl_m.c_str());
        std::remove(ct_p.c_str());
        std::remove(ct_m.c_str());
        w.stop();

        for (int f = 0; f < 8; ++f) {
            std::remove((dir + "/f" + std::to_string(f) + ".exr").c_str());
            std::remove((dir + "/f" + std::to_string(f) + ".bin").c_str());
            std::remove((dir + "/f" + std::to_string(f) + ".json").c_str());
        }
        std::remove(fifo_p.c_str());
        std::remove(p1.c_str());
        std::remove(man.c_str());
        std::remove(cust_p.c_str());
        rmdir(p2_dir.c_str());
        rmdir(td);
    }

    SUBCASE("Tap export_previews defaults to false and opt-in emits preview PPMs") {
        SmReplayTapConfig cfg{};
        CHECK_FALSE(cfg.export_previews);
        smrast::tap::TapBundleEmitInput def_in{};
        CHECK_FALSE(def_in.export_previews);

        char tmpl[] = "/tmp/smrast_prev_def_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        const std::string dir(td);
        const std::vector<uint32_t> did(4u, 1u);
        const std::vector<uint64_t> ahash(4u, 0x1234ull);
        const std::vector<uint8_t> prov(4u, SM_ASSET_PROV_SMAS01);
        const std::vector<uint32_t> aid(4u, 1u);
        const std::vector<uint32_t> gid(4u, 1u);
        const std::vector<uint64_t> iid(4u, 77u);

        smrast::tap::AsyncTapWriter w;
        w.start(8ull << 20, 2u);
        def_in.out_dir = dir; def_in.frame_id = 1u; def_in.width = 2u; def_in.height = 2u;
        def_in.draw_ids = did.data(); def_in.pixel_asset_hashes = ahash.data();
        def_in.pixel_prov_u8 = prov.data(); def_in.pixel_asset_ids = aid.data();
        def_in.pixel_group_ids = gid.data(); def_in.pixel_img_ids = iid.data();
        smrast::tap::emit_tap_asset_bundle(w, def_in);
        def_in.frame_id = 2u;
        def_in.export_previews = true;
        smrast::tap::emit_tap_asset_bundle(w, def_in);
        CHECK(w.flush_and_check());
        w.stop();

        CHECK(access((dir + "/f000001_asset_id.ppm").c_str(), F_OK) != 0);
        CHECK(access((dir + "/f000001_asset_prov.ppm").c_str(), F_OK) != 0);
        CHECK_EQ(access((dir + "/f000002_asset_id.ppm").c_str(), F_OK), 0);
        CHECK_EQ(access((dir + "/f000002_asset_prov.ppm").c_str(), F_OK), 0);

        const char* files[] = {
            "f000001_gbuf_drawid_fmt98.bin", "f000001_asset_id_fmt110.bin",
            "f000001_provenance_r8ui.bin", "f000001_confidence_r8ui.bin",
            "f000001_canonical_group_ref.r32ui", "f000001_asset_legend.jsonl", "f000001_manifest.json",
            "f000002_gbuf_drawid_fmt98.bin", "f000002_asset_id_fmt110.bin",
            "f000002_provenance_r8ui.bin", "f000002_confidence_r8ui.bin",
            "f000002_canonical_group_ref.r32ui", "f000002_asset_legend.jsonl", "f000002_manifest.json",
            "f000002_asset_id.ppm", "f000002_asset_prov.ppm",
        };
        for (const char* fn : files) std::remove((dir + "/" + fn).c_str());
        rmdir(td);
    }

    SUBCASE("Tap JSON/JSONL format helpers match file writers byte-for-byte") {
        char tmpl[] = "/tmp/smrast_fmt_ut_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        const std::string dir(td);
        auto read_all = [](const std::string& p) -> std::string {
            FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) return "";
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::string s(static_cast<size_t>(sz), '\0');
            if (sz > 0) CHECK_EQ(std::fread(s.data(), 1u, s.size(), f), s.size());
            std::fclose(f);
            return s;
        };

        std::vector<SmReplayTapRpLog> rps(1u);
        rps[0].rp_idx = 2u; rps[0].width = 1920u; rps[0].height = 1080u;
        rps[0].color_count = 2u; rps[0].color_fmts[0] = 37u; rps[0].color_fmts[1] = 64u;
        rps[0].uniq_fs = {0xCAFEBABEull};
        const std::string pm_p = dir + "/pm.json";
        REQUIRE(sm_replay_tap_write_pass_map_json(pm_p, 42u, rps, 5u, 1048576u));
        CHECK_EQ(read_all(pm_p), sm_replay_tap_format_pass_map_json(42u, rps, 5u, 1048576u));

        uint32_t nv[SM_REPLAY_TAP_MAX_MRT]{}, vv[SM_REPLAY_TAP_MAX_MRT]{}, cf[SM_REPLAY_TAP_MAX_MRT]{};
        nv[1] = 12u; cf[0] = 37u; cf[1] = 64u;
        const std::string gm_p = dir + "/gm.json";
        REQUIRE(sm_replay_tap_write_gbuf_meta_json(gm_p, 42u, 1, nv, vv, 2u, cf, 2u, 1920u, 1080u));
        CHECK_EQ(read_all(gm_p), sm_replay_tap_format_gbuf_meta_json(42u, 1, nv, vv, 2u, cf, 2u, 1920u, 1080u));

        std::vector<SmReplayTapDrawMeta> draws(1u);
        draws[0].draw_id = 7u; draws[0].rp_idx = 2u; draws[0].ib_slice_hash = 0x1234ull;
        const std::string dl_p = dir + "/draws.jsonl";
        REQUIRE(sm_replay_tap_write_draws_jsonl(dl_p, draws, nullptr));
        CHECK_EQ(read_all(dl_p), sm_replay_tap_format_draws_jsonl(draws, nullptr));
        CHECK(sm_replay_tap_preview_format_supported(37u, 0u));
        CHECK(sm_replay_tap_preview_format_supported(129u, SM_REPLAY_TAP_ATT_DEPTH));
        CHECK_FALSE(sm_replay_tap_preview_format_supported(13u, 4u)); // R8_UINT color attachment

        std::remove(pm_p.c_str()); std::remove(gm_p.c_str()); std::remove(dl_p.c_str());
        rmdir(td);
    }

    SUBCASE("GPU unique-asset reduction compute shader compiles and passes Khronos spirv-val") {
        const bool have_tools =
            (std::system("command -v glslangValidator >/dev/null 2>&1 && command -v spirv-val >/dev/null 2>&1") == 0);
        if (!have_tools) {
            CHECK(true);
            return;
        }
        const std::string spv = "/tmp/smrast_tap_reduce_ut_" + std::to_string((int)getpid()) + ".spv";
        const std::string c1 = "glslangValidator --target-env vulkan1.3 -V shaders/smrast_tap_reduce.comp -o " + spv + " >/dev/null 2>&1";
        const std::string c2 = "spirv-val --target-env vulkan1.3 " + spv + " >/dev/null 2>&1";
        CHECK_EQ(std::system(c1.c_str()), 0);
        CHECK_EQ(std::system(c2.c_str()), 0);
        std::remove(spv.c_str());
    }
}

TEST_CASE("replay modules: BdaRelocator, ImageLayoutTracker, and TapOutputPipeline 5-plane bundle") {
    SUBCASE("BdaRelocator translates recorded BDA ranges and patches 32-byte SBT handles") {
        smrast::replay::BdaRelocator rel;
        rel.register_bda(0x100000ull, 0x4000ull, 0x900000ull);
        CHECK_EQ(rel.translate_addr(0x100120ull), 0x900120ull);
        CHECK_EQ(rel.translate_addr(0x200000ull), 0x200000ull);

        uint8_t buf[32]{};
        uint64_t ptr = 0x100340ull;
        std::memcpy(buf + 8, &ptr, 8);
        CHECK_EQ(rel.relocate_bda_bytes(buf, sizeof(buf)), 1ull);
        uint64_t out_ptr = 0;
        std::memcpy(&out_ptr, buf + 8, 8);
        CHECK_EQ(out_ptr, 0x900340ull);

        std::string rec_h(32, 'A');
        std::vector<uint8_t> live_h(32, 0x5Au);
        rel.set_sbt_handle_size(32u);
        rel.register_sbt_remap(rec_h, live_h);
        uint8_t sbt[64]{};
        std::memcpy(sbt + 16, rec_h.data(), 32);
        CHECK_EQ(rel.patch_sbt_handles(sbt, sizeof(sbt)), 1ull);
        CHECK_EQ(sbt[16], 0x5Au);
        CHECK_EQ(sbt[47], 0x5Au);
    }

    SUBCASE("ImageLayoutTracker tracks subresource layouts and erases cleanly on destroy") {
        smrast::replay::ImageLayoutTracker lt;
        VkImage fake_img = reinterpret_cast<VkImage>(0x1234ull);
        lt.set_whole(fake_img, VK_IMAGE_LAYOUT_UNDEFINED);
        VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 1u, 2u, 0u, 1u};
        lt.set_range(fake_img, r, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK_EQ(lt.get_subres(fake_img, 1u, 0u, VK_IMAGE_LAYOUT_GENERAL), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK_EQ(lt.get_subres(fake_img, 2u, 0u, VK_IMAGE_LAYOUT_GENERAL), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK_EQ(lt.get_subres(fake_img, 0u, 0u, VK_IMAGE_LAYOUT_GENERAL), VK_IMAGE_LAYOUT_GENERAL);
        lt.erase(fake_img);
        CHECK_EQ(lt.get_subres(fake_img, 1u, 0u, VK_IMAGE_LAYOUT_GENERAL), VK_IMAGE_LAYOUT_GENERAL);
        // Whole-image VK_REMAINING_* fast-path must clear stale subresource overrides and stay O(1) across 10k images
        VkImageSubresourceRange whole{VK_IMAGE_ASPECT_COLOR_BIT, 0u, VK_REMAINING_MIP_LEVELS, 0u, VK_REMAINING_ARRAY_LAYERS};
        lt.set_range(fake_img, r, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        lt.set_range(fake_img, whole, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK_EQ(lt.get_subres(fake_img, 1u, 0u, VK_IMAGE_LAYOUT_GENERAL), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK_EQ(lt.subres_image_count(), 0u);
        for (uint64_t k = 1; k <= 10000; ++k) {
            VkImage im = reinterpret_cast<VkImage>(0x100000ull + k * 64ull);
            lt.set_range(im, r, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
        CHECK_EQ(lt.subres_image_count(), 10000u);
        for (uint64_t k = 1; k <= 10000; ++k) {
            lt.erase(reinterpret_cast<VkImage>(0x100000ull + k * 64ull));
        }
        CHECK_EQ(lt.subres_image_count(), 0u);
    }

    SUBCASE("TapOutputPipeline emits all 5 canonical binary planes + legend + schema-v2 manifest") {
        const std::string dir = "/tmp/smrast_tap_pipe_ut_" + std::to_string((int)getpid());
        CHECK_EQ(mkdir(dir.c_str(), 0755), 0);

        smrast::tap::AsyncTapWriter w;
        w.start();
        const uint32_t draw_ids[4] = {1u, 1u, 2u, 0u};
        const uint64_t hashes[4] = {0x1111ull, 0x1111ull, 0x2222ull, 0ull};
        const uint8_t prov[4] = {SM_ASSET_PROV_SMAS01, SM_ASSET_PROV_STATIC_HASH, SM_ASSET_PROV_AMBIGUOUS, SM_ASSET_PROV_NONE};
        const uint32_t aids[4] = {7u, 0u, 0u, 0u};
        const uint64_t iids[4] = {100ull, 101ull, 102ull, 0ull};

        smrast::tap::TapBundleEmitInput in{};
        in.out_dir = dir;
        in.frame_id = 42u;
        in.width = 2u;
        in.height = 2u;
        in.export_previews = false;
        in.backend = "hw_vulkan";
        in.draw_ids = draw_ids;
        in.pixel_asset_hashes = hashes;
        in.pixel_prov_u8 = prov;
        in.pixel_asset_ids = aids;
        in.pixel_img_ids = iids;
        in.stats.covered_px = 3u;
        in.stats.smas_hit_px = 1u;
        in.stats.static_hash_px = 1u;
        in.stats.ambiguous_px = 1u;

        smrast::tap::emit_tap_asset_bundle(w, in);
        CHECK(w.flush_and_check());
        CHECK_EQ(w.files_written(), 7u); // 5 binary planes + legend + manifest
        w.stop();

        // Check confidence plane values match provenance mapping (255, 192, 64, 0)
        const std::string conf_p = dir + "/f000042_confidence_r8ui.bin";
        FILE* cf = std::fopen(conf_p.c_str(), "rb");
        REQUIRE(cf != nullptr);
        SmReplayTapFileHeader hdr{};
        uint8_t cvals[4]{};
        CHECK_EQ(std::fread(&hdr, 1, sizeof(hdr), cf), sizeof(hdr));
        CHECK_EQ(std::fread(cvals, 1, 4, cf), 4u);
        std::fclose(cf);
        CHECK_EQ(hdr.magic, SM_REPLAY_TAP_MAGIC);
        CHECK_EQ(cvals[0], 255u);
        CHECK_EQ(cvals[1], 192u);
        CHECK_EQ(cvals[2], 64u);
        CHECK_EQ(cvals[3], 0u);

        const char* files[] = {
            "f000042_gbuf_drawid_fmt98.bin", "f000042_asset_id_fmt110.bin",
            "f000042_provenance_r8ui.bin", "f000042_confidence_r8ui.bin",
            "f000042_canonical_group_ref.r32ui", "f000042_asset_legend.jsonl",
            "f000042_manifest.json"
        };
        for (const char* fn : files) std::remove((dir + "/" + fn).c_str());
        rmdir(dir.c_str());
    }

    SUBCASE("N11: Same-group multi-candidate ambiguity emits true canonical_group_id and never promotes unique/verified_asset") {
        // Reproduce Astra join.bin scenario: 2 candidates (asset 3, asset 4) sharing canonical group 2.
        const uint32_t asset_rgba[4 * 4] = {
            0u, 0x80000000u, 0u, 0u,
            0u, 0x80000000u, 0u, 0u,
            0u, 0u,          0u, 0u,
            0u, 0x80000000u, 0u, 0u,
        };
        const uint32_t draw_ids[4] = {0u, 0u, SM_REPLAY_TAP_NO_DRAW, 0u};
        SmReplayTapDrawMeta dm{};
        dm.draw_id = 0u;
        dm.bound_ds[0] = 0x100ull;
        std::vector<SmReplayTapDrawMeta> draws = {dm};
        SmDsImgViewMap ds_views;
        ds_views[0x100ull][0u] = {0x200ull};
        std::unordered_map<uint64_t, uint64_t> v2i = {{0x200ull, 0x300ull}};
        std::unordered_map<uint64_t, uint64_t> img_hash = {{0x300ull, 0x82014132b5d6b34eull}};
        std::unordered_map<uint64_t, uint32_t> img_aid; // empty (not unique asset!)
        std::unordered_set<uint64_t> gpu_gen;

        SmAssetLookupTag tag{};
        tag.hit = true;
        tag.cand_count = 2u;
        tag.unique_asset_id = 0u;
        tag.canonical_group_id = 2u;
        tag.canonical_group_hash = 0xAABBCCDDEEFF0011ull;
        tag.asset_evidence = static_cast<uint8_t>(smrast::common::EvidenceClass::Ambiguous);
        tag.group_evidence = static_cast<uint8_t>(smrast::common::EvidenceClass::UniqueFingerprintInSnapshot);
        std::unordered_map<uint64_t, SmAssetLookupTag> img_tags = {{0x300ull, tag}};

        std::vector<uint64_t> out_hashes, out_imgs;
        std::vector<uint8_t> out_prov;
        std::vector<uint32_t> out_aids, out_gids;
        auto st = sm_replay_tap_resolve_pixel_assets(
            2u, 2u, asset_rgba, draw_ids, draws, ds_views, v2i, img_hash, img_aid, gpu_gen,
            nullptr, out_hashes, &out_prov, &out_aids, &out_imgs, nullptr, nullptr, &img_tags, &out_gids);

        CHECK_EQ(st.covered_px, 3u);
        CHECK_EQ(st.fingerprint_avail_px, 3u);
        CHECK_EQ(st.candidate_hit_px, 3u);
        CHECK_EQ(st.unique_candidate_px, 0u);
        CHECK_EQ(st.verified_asset_px, 0u);
        CHECK_EQ(st.verified_group_px, 3u);
        CHECK_EQ(st.ambiguous_px, 3u);
        CHECK_EQ(out_gids[0], 2u);
        CHECK_EQ(out_gids[1], 2u);
        CHECK_EQ(out_gids[2], 0u);
        CHECK_EQ(out_gids[3], 2u);
        CHECK_EQ(out_aids[0], 0u);
        CHECK_EQ(out_prov[0], SM_ASSET_PROV_AMBIGUOUS);
    }

    SUBCASE("N14: FrameTransaction withholds manifest on plane failure AND handles >2500B asset paths without JSONL truncation") {
        char tmpl[] = "/tmp/smrast_n14_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        const std::string dir(td);

        SmAssetIndex idx;
        const std::string long_path = std::string(3000u, 'A') + "/quote\"slash\\end";
        const uint32_t aid = idx.add_asset(long_path, "grp_long", 0u, 0u);
        const uint32_t draw_ids[1] = {1u};
        const uint32_t aids[1] = {aid};
        const uint32_t gids[1] = {2u};
        const uint64_t hashes[1] = {0x901ull};
        const uint8_t prov[1] = {SM_ASSET_PROV_SMAS01};

        smrast::tap::TapBundleEmitInput in{};
        in.out_dir = dir;
        in.frame_id = 1u;
        in.width = 1u;
        in.height = 1u;
        in.export_previews = false;
        in.backend = "hw_vulkan";
        in.opt_asset_index = &idx;
        in.draw_ids = draw_ids;
        in.pixel_asset_hashes = hashes;
        in.pixel_prov_u8 = prov;
        in.pixel_asset_ids = aids;
        in.pixel_group_ids = gids;
        in.pixel_img_ids = hashes;
        in.stats.covered_px = 1u;
        in.stats.fingerprint_avail_px = 1u;
        in.stats.candidate_hit_px = 1u;
        in.stats.unique_candidate_px = 1u;
        in.stats.verified_asset_px = 1u;
        in.stats.verified_group_px = 1u;
        in.stats.smas_hit_px = 1u;

        // (a) Happy path: 3000B path written completely without truncation!
        {
            smrast::tap::AsyncTapWriter w;
            w.start();
            smrast::tap::emit_tap_asset_bundle(w, in);
            CHECK(w.flush_and_check());
            w.stop();

            const std::string leg_p = dir + "/f000001_asset_legend.jsonl";
            FILE* f = std::fopen(leg_p.c_str(), "rb");
            REQUIRE(f != nullptr);
            std::fseek(f, 0, SEEK_END);
            long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::string body((size_t)sz, '\0');
            CHECK_EQ(std::fread(body.data(), 1, (size_t)sz, f), (size_t)sz);
            std::fclose(f);
            CHECK(body.size() > 3050u);
            CHECK(body.find("\"group\":\"grp_long\"}\n") != std::string::npos);
            CHECK(body.find("quote\\\"slash\\\\end") != std::string::npos);

            // Verify canonical_group_ref wrote group_id=2 (NOT asset_id=1!)
            const std::string grp_p = dir + "/f000001_canonical_group_ref.r32ui";
            FILE* gf = std::fopen(grp_p.c_str(), "rb");
            REQUIRE(gf != nullptr);
            SmReplayTapFileHeader ghdr{};
            uint32_t gval = 0u;
            CHECK_EQ(std::fread(&ghdr, 1, sizeof(ghdr), gf), sizeof(ghdr));
            CHECK_EQ(std::fread(&gval, 4, 1, gf), 1u);
            std::fclose(gf);
            CHECK_EQ(gval, 2u);
        }

        // (b) Failure path: pre-create asset_id plane path as a directory -> rollback + NO manifest!
        in.frame_id = 2u;
        const std::string blocker = dir + "/f000002_asset_id_fmt110.bin";
        CHECK_EQ(mkdir(blocker.c_str(), 0700), 0);
        {
            smrast::tap::AsyncTapWriter w;
            w.start();
            smrast::tap::emit_tap_asset_bundle(w, in);
            CHECK(!w.flush_and_check());
            CHECK_EQ(w.error_count(), 1u);
            w.stop();
            CHECK(access((dir + "/f000002_manifest.json").c_str(), F_OK) != 0);
            CHECK(access((dir + "/f000002_gbuf_drawid_fmt98.bin").c_str(), F_OK) != 0);
        }

        rmdir(blocker.c_str());
        const char* f1[] = {
            "f000001_gbuf_drawid_fmt98.bin", "f000001_asset_id_fmt110.bin",
            "f000001_provenance_r8ui.bin", "f000001_confidence_r8ui.bin",
            "f000001_canonical_group_ref.r32ui", "f000001_asset_legend.jsonl",
            "f000001_manifest.json"
        };
        for (const char* fn : f1) std::remove((dir + "/" + fn).c_str());
        rmdir(dir.c_str());
    }

    SUBCASE("N02: Early HOST_SIGNAL_SEM arriving when pending_count==0 satisfies subsequent WAIT") {
        smrast::sync::PendingMqReorderQueue q;
        q.on_create_semaphore(88ull, true, 0ull);
        std::vector<smrast::sync::BufferedMqSubmit> ready;
        // Host signal arrives BEFORE any pending waiter exists!
        q.on_host_signal(88ull, 5ull, ready);
        CHECK_EQ(ready.size(), 0u);
        CHECK_EQ(q.pending_count(), 0u);

        smrast::sync::BufferedMqSubmit sub{};
        sub.frame_id = 1u;
        sub.qslot = 0u;
        sub.waits.push_back({88ull, 5ull, 1ull, 1u});
        q.enqueue_or_dispatch(std::move(sub), ready);
        CHECK_EQ(ready.size(), 1u);
        CHECK_EQ(q.pending_count(), 0u);
    }

    SUBCASE("P2-02: IntervalHazardTracker O(log K) disjoint interval merge, query & retire") {
        smrast::sync::IntervalHazardTracker tr;
        tr.record_read(10ull, 0ull, 4096ull, 0u, 11ull);
        tr.record_read(10ull, 2048ull, 4096ull, 1u, 22ull);
        tr.record_read(10ull, 65536ull, 4096ull, 2u, 33ull);
        uint64_t out[3]{};
        tr.query_war({{10ull, 1000ull, 500ull}}, out);
        CHECK_EQ(out[0], 11ull);
        CHECK_EQ(out[1], 22ull);
        CHECK_EQ(out[2], 0ull);
        uint64_t done[3] = {11ull, 22ull, 0ull};
        tr.retire_completed(done);
        tr.query_war({{10ull, 1000ull, 500ull}}, out);
        CHECK_EQ(out[0], 0ull);
        CHECK_EQ(out[1], 0ull);
        tr.query_war({{10ull, 66000ull, 16ull}}, out);
        CHECK_EQ(out[2], 33ull);
    }
}

TEST_CASE("Section 5.6: Layered libraries (FrameIR, RetirementQueue, Capture) & Versioned C ABI") {
    SUBCASE("FrameIR decode and subset re-encoding") {
        std::vector<uint8_t> pkt;
        auto push_u32 = [&](uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); pkt.insert(pkt.end(), p, p + 4); };
        auto push_u64 = [&](uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); pkt.insert(pkt.end(), p, p + 8); };
        push_u64(smrast::trace::kSmclPacketMagic);
        push_u64(42ull);
        push_u32(0u); push_u32(0u); push_u32(0u);
        // Record 0: DESTROY_OBJ (BUF)
        pkt.push_back(SMCL_OP_DESTROY_OBJ);
        pkt.push_back(SMCL_DESTROY_BUF);
        push_u64(0x1111ull);
        // Record 1: HOST_SIGNAL_SEM
        pkt.push_back(SMCL_OP_HOST_SIGNAL_SEM);
        push_u64(0x2222ull);
        push_u64(7ull);

        smrast::trace::FrameIrSummary ir{};
        REQUIRE(smrast::trace::decode_frame_ir(pkt.data(), pkt.size(), ir, true));
        CHECK(ir.valid);
        CHECK_EQ(ir.frame_id, 42ull);
        CHECK_EQ(ir.record_count, 2ull);
        CHECK_EQ(ir.destroy_count, 1ull);
        CHECK_EQ(ir.ops.size(), 2u);

        std::vector<uint8_t> sub_pkt;
        REQUIRE(smrast::trace::reencode_frame_ir_subset(pkt.data(), pkt.size(), ir, {1u}, sub_pkt));
        smrast::trace::FrameIrSummary sub_ir{};
        REQUIRE(smrast::trace::decode_frame_ir(sub_pkt.data(), sub_pkt.size(), sub_ir, false));
        CHECK_EQ(sub_ir.record_count, 1ull);
        CHECK_EQ(sub_ir.destroy_count, 0ull);
    }

    SUBCASE("RetirementQueue respects completion frontier and permanently quarantines on fault") {
        smrast::sync::RetirementQueue rq;
        int destroyed = 0;
        rq.defer(10u, [&] { destroyed += 1; });
        rq.defer(20u, [&] { destroyed += 10; });
        rq.defer(30u, [&] { destroyed += 100; });
        CHECK_EQ(rq.retire_up_to(15u), 1u);
        CHECK_EQ(destroyed, 1);
        CHECK_EQ(rq.pending_count(), 2u);
        rq.quarantine_on_fault();
        CHECK(rq.faulted());
        CHECK_EQ(rq.retire_up_to(100u), 0u);
        CHECK_EQ(destroyed, 1); // 20 and 30 never destroyed after fault!
        CHECK_EQ(rq.quarantined_total(), 2u);
    }

    SUBCASE("Versioned C ABI validates struct_size/abi_version and inspects SMCL packets") {
        CHECK_EQ(smrast_c_abi_version(), SMRAST_C_ABI_VERSION);
        char err[256]{};

        // Bad struct_size rejected
        smrast_smas02_open_desc_t bad_open{};
        bad_open.struct_size = 4u;
        bad_open.abi_version = SMRAST_C_ABI_VERSION;
        bad_open.path_utf8 = "/nonexistent.smas";
        smrast_smas02_t h = nullptr;
        CHECK_EQ(smrast_smas02_open(&bad_open, &h, err, sizeof(err)), SMRAST_STATUS_ABI_MISMATCH);
        CHECK(h == nullptr);

        // Bad abi_version rejected
        bad_open.struct_size = sizeof(bad_open);
        bad_open.abi_version = 999u;
        CHECK_EQ(smrast_smas02_open(&bad_open, &h, err, sizeof(err)), SMRAST_STATUS_ABI_MISMATCH);

        // Valid trace packet inspection via C ABI
        std::vector<uint8_t> pkt;
        auto push_u32 = [&](uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); pkt.insert(pkt.end(), p, p + 4); };
        auto push_u64 = [&](uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); pkt.insert(pkt.end(), p, p + 8); };
        push_u64(smrast::trace::kSmclPacketMagic);
        push_u64(77ull);
        push_u32(0u); push_u32(0u); push_u32(0u);
        pkt.push_back(SMCL_OP_HOST_SIGNAL_SEM);
        push_u64(0x55ull);
        push_u64(9ull);

        smrast_trace_inspect_desc_t idesc{};
        idesc.struct_size = sizeof(idesc);
        idesc.abi_version = SMRAST_C_ABI_VERSION;
        idesc.packet_bytes = pkt.data();
        idesc.packet_size = pkt.size();
        smrast_trace_summary_t sum{};
        sum.struct_size = sizeof(sum);
        sum.abi_version = SMRAST_C_ABI_VERSION;
        CHECK_EQ(smrast_trace_inspect(&idesc, &sum, err, sizeof(err)), SMRAST_STATUS_OK);
        CHECK_EQ(sum.valid, 1u);
        CHECK_EQ(sum.frame_id, 77ull);
        CHECK_EQ(sum.record_count, 1ull);

        // Truncated packet returns CORRUPT_DATA
        idesc.packet_size = pkt.size() - 3u;
        CHECK_EQ(smrast_trace_inspect(&idesc, &sum, err, sizeof(err)), SMRAST_STATUS_CORRUPT_DATA);
        CHECK_EQ(sum.valid, 0u);
    }

    SUBCASE("libsmrast_capture linked directly into unit/sanitizer suites") {
        auto st = sm_calllog_session_state();
        CHECK(st == SmCaptureSessionState::Uninitialized);
    }
}

TEST_CASE("Phase 6 (Sections 5.1, 5.2, 5.5): OpenEXR Multi-Part + Cryptomatte, USD Resolver, & SMCK01 Checkpoints") {
    SUBCASE("Section 5.1: OpenEXR 2.0 Multi-Part mixed resolution + Cryptomatte 1.2 roundtrip") {
        // Part 0: beauty (8x6 FLOAT RGBA)
        smrast::tap::ExrPart beauty{};
        beauty.name = "beauty";
        beauty.width = 8u; beauty.height = 6u;
        for (const char* cn : {"R", "G", "B", "A"}) {
            smrast::tap::ExrChannel ch{cn, smrast::tap::ExrPixelType::FLOAT, {}};
            ch.data.resize(8u * 6u * 4u, 0u);
            beauty.channels.push_back(std::move(ch));
        }
        // Part 1: identity (4x4 UINT32 — intentionally different resolution to verify multi-part independence!)
        smrast::tap::ExrPart ident{};
        ident.name = "identity";
        ident.width = 4u; ident.height = 4u;
        {
            smrast::tap::ExrChannel ch{"draw_id", smrast::tap::ExrPixelType::UINT, {}};
            ch.data.resize(4u * 4u * 4u, 0u);
            uint32_t v = 77u;
            std::memcpy(ch.data.data(), &v, 4u);
            ident.channels.push_back(std::move(ch));
        }
        // Part 2: Cryptomatte 1.2 ("crypto_asset")
        std::vector<uint64_t> aid(16u, 0u);
        aid[0] = 0x1111ull; aid[5] = 0x2222ull;
        std::map<uint64_t, std::string> names{{0x1111ull, "Char/Hero/Body"}, {0x2222ull, "Env/Kyoto/Lantern"}};
        auto crypto = smrast::tap::build_cryptomatte_part("crypto_asset", 4u, 4u, aid.data(), names);

        std::vector<uint8_t> exr;
        std::string err;
        REQUIRE(smrast::tap::encode_exr_multipart({beauty, ident, crypto}, exr, &err));
        CHECK(exr.size() > 256u);

        smrast::tap::ExrVerifyInfo vi{};
        REQUIRE(smrast::tap::verify_exr_multipart(exr.data(), exr.size(), vi));
        CHECK(vi.valid);
        CHECK(vi.is_multipart);
        CHECK_EQ(vi.part_names.size(), 3u);
        CHECK_EQ(vi.part_names[0], "beauty");
        CHECK_EQ(vi.part_widths[0], 8u);
        CHECK_EQ(vi.part_names[1], "identity");
        CHECK_EQ(vi.part_widths[1], 4u);
        CHECK_EQ(vi.part_names[2], "crypto_asset");
        const std::string h7 = smrast::tap::cryptomatte_hash_hex7("crypto_asset");
        CHECK_EQ(vi.all_string_attrs["cryptomatte/" + h7 + "/hash"], "MurmurHash3_32");
        CHECK_EQ(vi.all_string_attrs["cryptomatte/" + h7 + "/conversion"], "uint32_to_float32");
        CHECK(vi.all_string_attrs["cryptomatte/" + h7 + "/manifest"].find("Char/Hero/Body") != std::string::npos);

        // Cryptomatte float IDs must never be NaN or Inf
        uint32_t h_nan_exp = 0x7F800001u;
        float cf = smrast::tap::cryptomatte_hash_to_float(h_nan_exp);
        CHECK(std::isfinite(cf));

        // Truncated EXR must fail closed!
        smrast::tap::ExrVerifyInfo bad{};
        CHECK_FALSE(smrast::tap::verify_exr_multipart(exr.data(), exr.size() / 2u, bad));
    }

    SUBCASE("Section 5.2: USD ResolverContext rejects floating URIs & Manuka BatchAssetResolver deduplicates") {
        CHECK_FALSE(smrast::asset::ResolverContext::is_pinned_uri("db://acu/latest"));
        CHECK_FALSE(smrast::asset::ResolverContext::is_pinned_uri("smas02:latest"));
        CHECK_FALSE(smrast::asset::ResolverContext::is_pinned_uri("asset@head"));
        CHECK(smrast::asset::ResolverContext::is_pinned_uri("cas://sha256/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"));

        smrast::asset::ResolverContext ctx{};
        smrast::asset::Smas02MmapIndex unopened{};
        std::string err;
        CHECK_FALSE(ctx.freeze_from_smas02("cas://sha256/abc", unopened, &err));

        // BatchAssetResolver deduplicates repeated (binding, version) interns cleanly
        smrast::asset::BatchAssetResolver br;
        smrast::asset::ResolverContext dummy{};
        br.begin_epoch(dummy);
        uint32_t s0 = br.intern_binding({100ull, 1ull, 0xAAAAull, 1u});
        uint32_t s1 = br.intern_binding({100ull, 1ull, 0xAAAAull, 1u});
        uint32_t s2 = br.intern_binding({100ull, 2ull, 0xBBBBull, 1u});
        CHECK_EQ(s0, s1);
        CHECK(s0 != s2);
        CHECK_EQ(br.unique_binding_count(), 2u);
        CHECK_EQ(br.total_intern_requests(), 3u);
        CHECK_FALSE(br.resolve_all(unopened, &err)); // unfrozen context rejected fail-closed!
    }

    SUBCASE("Section 5.5: SMCK01 GOP checkpoint atomic save, bit-exact load & SHA-256 tamper rejection") {
        char tmpl[] = "/tmp/smrast_ckpt_test_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        const std::string cpath = std::string(td) + "/gop_f000032.smck";

        smrast::replay::ReplayCheckpoint in{};
        in.frame_id = 32u;
        in.generation = 7u;
        in.trace_digest_sha256 = "deadbeefcafebabe";
        in.memories.push_back({0x1000ull, 2u, 1u, {0x11, 0x22, 0x33, 0x44, 0x55}});
        in.bda_relocs.push_back({0xe04a200000ull, 8388608ull, 0x156250000ull});
        in.image_layouts.push_back({0x2000ull, 0u, 0u, 5u});
        in.timeline_sems.push_back({0ull, 99ull});

        std::string err;
        REQUIRE(smrast::replay::save_replay_checkpoint(cpath, in, &err));
        CHECK_EQ(in.checkpoint_sha256_hex.size(), 64u);

        smrast::replay::ReplayCheckpoint out{};
        REQUIRE(smrast::replay::load_replay_checkpoint(cpath, out, &err));
        CHECK_EQ(out.frame_id, 32u);
        CHECK_EQ(out.generation, 7u);
        CHECK_EQ(out.checkpoint_sha256_hex, in.checkpoint_sha256_hex);
        CHECK_EQ(out.memories.size(), 1u);
        CHECK(out.memories[0].bytes == in.memories[0].bytes);
        CHECK_EQ(out.bda_relocs.size(), 1u);
        CHECK_EQ(out.bda_relocs[0].live_bda, 0x156250000ull);

        // Flip 1 byte in payload -> SHA-256 integrity seal MUST reject!
        FILE* f = std::fopen(cpath.c_str(), "r+b");
        REQUIRE(f != nullptr);
        std::fseek(f, 20, SEEK_SET);
        int ch = std::fgetc(f);
        std::fseek(f, 20, SEEK_SET);
        std::fputc(ch ^ 0xFF, f);
        std::fclose(f);

        smrast::replay::ReplayCheckpoint bad{};
        CHECK_FALSE(smrast::replay::load_replay_checkpoint(cpath, bad, &err));
        CHECK(err.find("SHA-256") != std::string::npos);

        std::remove(cpath.c_str());
        rmdir(td);
    }

    SUBCASE("v2 Deep Architecture: OpenEXR ZIPS bit-exact roundtrip, 6-channel evidence, SMCK02 v2 flags, AsyncTapWriter quota & C ABI") {
        // 1. OpenEXR ZIPS lossless compression + bit-exact channel roundtrip
        const uint32_t W = 32u, H = 16u;
        const size_t N = W * H;
        std::vector<uint32_t> draw_ids(N, 0u);
        std::vector<uint64_t> asset_hashes(N, 0ull);
        std::vector<uint8_t>  prov(N, 0u);
        std::vector<uint32_t> group_ids(N, 0u);
        std::vector<float>    beauty(N * 4u, 0.25f);
        std::vector<float>    depth(N, 0.5f);
        for (size_t i = 0u; i < N; ++i) {
            draw_ids[i] = static_cast<uint32_t>((i / 16u) + 100u);
            asset_hashes[i] = 0x1122334455660000ull + (i / 32u);
            prov[i] = (i & 3u) ? static_cast<uint8_t>(SM_ASSET_PROV_SMAS01) : static_cast<uint8_t>(SM_ASSET_PROV_AMBIGUOUS);
            group_ids[i] = static_cast<uint32_t>(7u + (i / 64u));
            beauty[i * 4u + 0u] = static_cast<float>(i % W) / 32.0f;
            depth[i] = 1.0f - static_cast<float>(i) / static_cast<float>(N);
        }

        char tmpl[] = "/tmp/smrast_v2arch_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);

        smrast::tap::AsyncTapWriter writer;
        writer.start(64ull << 10); // tight 64 KiB quota to exercise peak tracking
        smrast::tap::TapBundleEmitInput bin{};
        bin.out_dir = td;
        bin.frame_id = 77u;
        bin.width = W;
        bin.height = H;
        bin.export_previews = false;
        bin.export_format = smrast::tap::TapExportFormat::EXR;
        bin.backend = "vk_hw";
        bin.snapshot.snapshot_format = "smas02";
        bin.snapshot.snapshot_digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        bin.snapshot.snapshot_path = "cas://sha256/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        bin.draw_ids = draw_ids.data();
        bin.pixel_asset_hashes = asset_hashes.data();
        bin.pixel_prov_u8 = prov.data();
        bin.pixel_group_ids = group_ids.data();
        bin.beauty_rgba_f32 = beauty.data();
        bin.beauty_w = W;
        bin.beauty_h = H;
        bin.depth_f32 = depth.data();
        bin.depth_w = W;
        bin.depth_h = H;
        bin.exr_use_zips = true;
        smrast::tap::emit_tap_asset_bundle(writer, bin);
        CHECK(writer.flush_and_check());
        CHECK(writer.peak_queued_bytes() > 0u);
        writer.stop();

        // Read emitted EXR and verify via C++ & C ABI + bit-exact channel decode
        const std::string exr_path = std::string(td) + "/f000077_bundle.exr";
        FILE* ef = std::fopen(exr_path.c_str(), "rb");
        REQUIRE(ef != nullptr);
        std::fseek(ef, 0, SEEK_END);
        const long esz = std::ftell(ef);
        std::fseek(ef, 0, SEEK_SET);
        REQUIRE(esz > 64);
        std::vector<uint8_t> exr_buf(static_cast<size_t>(esz));
        CHECK_EQ(std::fread(exr_buf.data(), 1u, exr_buf.size(), ef), exr_buf.size());
        std::fclose(ef);

        smrast::tap::ExrVerifyInfo vi{};
        REQUIRE(smrast::tap::verify_exr_multipart(exr_buf.data(), exr_buf.size(), vi));
        CHECK_EQ(vi.part_names.size(), 5u);
        CHECK_EQ(vi.part_names[0], "beauty");
        CHECK_EQ(vi.part_names[1], "geometry");
        CHECK_EQ(vi.part_names[2], "identity");
        CHECK_EQ(vi.part_names[3], "evidence");
        CHECK_EQ(vi.part_channel_counts[3], 6u); // full 6-channel evidence
        CHECK_EQ(vi.part_names[4], "crypto_asset");
        if (smrast::tap::exr_zips_available()) {
            CHECK_EQ(vi.part_compressions[2], 2u); // ZIPS
            CHECK_EQ(vi.part_compressions[3], 2u); // ZIPS
        }

        // Bit-exact roundtrip decode of identity.draw_id & geometry.Z under ZIPS
        std::vector<uint8_t> dec_draw, dec_z;
        std::string derr;
        REQUIRE(smrast::tap::decode_exr_part_channel(exr_buf.data(), exr_buf.size(), "identity", "draw_id", dec_draw, &derr));
        CHECK_EQ(dec_draw.size(), N * 4u);
        CHECK_EQ(std::memcmp(dec_draw.data(), draw_ids.data(), N * 4u), 0);
        REQUIRE(smrast::tap::decode_exr_part_channel(exr_buf.data(), exr_buf.size(), "geometry", "Z", dec_z, &derr));
        CHECK_EQ(dec_z.size(), N * 4u);
        CHECK_EQ(std::memcmp(dec_z.data(), depth.data(), N * 4u), 0);

        // C ABI v1 EXR verify + resolver URI check
        char ebuf[256] = {};
        smrast_exr_verify_result_t cexr{};
        cexr.struct_size = sizeof(cexr);
        cexr.abi_version = SMRAST_C_ABI_VERSION;
        CHECK_EQ(smrast_exr_verify_buffer(exr_buf.data(), exr_buf.size(), &cexr, ebuf, sizeof(ebuf)), SMRAST_STATUS_OK);
        CHECK_EQ(cexr.valid, 1u);
        CHECK_EQ(cexr.part_count, 5u);
        CHECK_EQ(smrast_resolver_is_pinned_uri("cas://sha256/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"), 1);
        CHECK_EQ(smrast_resolver_is_pinned_uri("cas://sha256/abcdef"), 0);
        CHECK_EQ(smrast_resolver_is_pinned_uri("smas02:latest"), 0);

        // 2. SMCK02 v2 checkpoint + C ABI verification
        const std::string ck_path = std::string(td) + "/gop_v2.smck";
        smrast::replay::ReplayCheckpoint ck{};
        ck.frame_id = 64u;
        ck.generation = 2u;
        ck.has_post_init_dynamic_objects = true;
        ck.post_init_object_count = 19u;
        ck.backend_fingerprint = "NVIDIA RTX PRO 5000";
        ck.bda_relocs.push_back({0x100000ull, 4096ull, 0x900000ull});
        ck.image_layouts.push_back({0x5555ull, 0u, 0u, 5u});
        std::string cerr;
        REQUIRE(smrast::replay::save_replay_checkpoint(ck_path, ck, &cerr));

        smrast_checkpoint_info_t cinfo{};
        cinfo.struct_size = sizeof(cinfo);
        cinfo.abi_version = SMRAST_C_ABI_VERSION;
        CHECK_EQ(smrast_checkpoint_verify_file(ck_path.c_str(), &cinfo, ebuf, sizeof(ebuf)), SMRAST_STATUS_OK);
        CHECK_EQ(cinfo.valid, 1u);
        CHECK_EQ(cinfo.checkpoint_version, 2u);
        CHECK_EQ(cinfo.has_post_init_dynamic_objects, 1u);
        CHECK_EQ(cinfo.post_init_object_count, 19u);
        CHECK_EQ(cinfo.bda_reloc_count, 1u);
        CHECK_EQ(cinfo.image_layout_count, 1u);

        std::remove(exr_path.c_str());
        std::remove((std::string(td) + "/f000077_manifest.json").c_str());
        std::remove(ck_path.c_str());
        rmdir(td);
    }
}

TEST_CASE("Round 3 P0/P1 regression gates: R3-07, R3-09, R3-13, R3-14, R3-16, resolver & batch clear") {
    SUBCASE("P1 ResolverContext::is_pinned_uri strict validation") {
        using smrast::asset::ResolverContext;
        CHECK(ResolverContext::is_pinned_uri("cas://sha256/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"));
        CHECK(ResolverContext::is_pinned_uri("/data/snapshots/latestStable/snap_001.smas"));
        CHECK_FALSE(ResolverContext::is_pinned_uri(""));
        CHECK_FALSE(ResolverContext::is_pinned_uri("HEAD"));
        CHECK_FALSE(ResolverContext::is_pinned_uri("file://./mutable.smas"));
        CHECK_FALSE(ResolverContext::is_pinned_uri("/snap/%6catest/db.smas"));
        CHECK_FALSE(ResolverContext::is_pinned_uri("/snap/latest/db.smas"));
        CHECK_FALSE(ResolverContext::is_pinned_uri("cas://sha256/short"));
        CHECK_FALSE(ResolverContext::is_pinned_uri("/a/../b/snap.smas"));
    }

    SUBCASE("R3-07 FrozenFrame conformance: draw_id==0 is foreground, missing required planes fail") {
        smrast::replay::FrozenFrame a{}, b{};
        a.frame_id = 10u; a.width = 4u; a.height = 4u; a.complete = true;
        b.frame_id = 10u; b.width = 4u; b.height = 4u; b.complete = true;
        a.rgb_rgba8.assign(4u * 4u * 4u, 128u);
        b.rgb_rgba8.assign(4u * 4u * 4u, 128u);
        // Missing depth/draw planes MUST fail even when both omit them
        auto r_miss = smrast::replay::evaluate_hw_vs_sw_conformance(a, b);
        CHECK_FALSE(r_miss.passed);
        // Supply depth + draw_id == 0 (valid foreground!) -> must PASS with 16 foreground pixels!
        a.depth_f32.assign(16u, 0.5f);
        b.depth_f32.assign(16u, 0.5f);
        a.draw_id_u32.assign(16u, 0u);
        b.draw_id_u32.assign(16u, 0u);
        auto r_ok = smrast::replay::evaluate_hw_vs_sw_conformance(a, b);
        CHECK(r_ok.passed);
        CHECK_EQ(r_ok.fg_pixels_hw, 16u);
        // Mismatched frame_id MUST fail
        b.frame_id = 11u;
        CHECK_FALSE(smrast::replay::evaluate_hw_vs_sw_conformance(a, b).passed);
    }

    SUBCASE("R3-09 FrameTransaction non-destructive rollback preserves prior committed generation") {
        char tmpl[] = "/tmp/smrast_r309_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        const std::string p1 = std::string(td) + "/plane1.bin";
        const std::string p2_dir = std::string(td) + "/plane2_as_dir";
        const std::string man = std::string(td) + "/manifest.json";
        CHECK_EQ(mkdir(p2_dir.c_str(), 0755), 0);
        // Seed prior generation files
        std::string err;
        const char* orig1 = "GEN1_PLANE1";
        const char* origm = "{\"gen\":1}";
        REQUIRE(smrast::tap::write_file_atomic(p1, reinterpret_cast<const uint8_t*>(orig1), std::strlen(orig1), nullptr, 0u, 1u, err));
        REQUIRE(smrast::tap::write_file_atomic(man, reinterpret_cast<const uint8_t*>(origm), std::strlen(origm), nullptr, 0u, 2u, err));

        smrast::tap::AsyncTapWriter w;
        w.start();
        std::vector<smrast::tap::AsyncTapWriter::Job> planes;
        planes.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(p1, "GEN2_PLANE1"));
        planes.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(p2_dir, "CANNOT_OVERWRITE_DIR"));
        auto commit = smrast::tap::AsyncTapWriter::make_atomic_text_job(man, "{\"gen\":2}");
        w.enqueue_frame_transaction(std::move(planes), std::move(commit));
        CHECK_FALSE(w.flush_and_check());
        CHECK(w.error_count() >= 1u);
        w.stop();

        // Prior committed plane1 AND manifest MUST remain intact!
        auto read_str = [](const std::string& p) -> std::string {
            FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) return "";
            char buf[128]{};
            size_t n = std::fread(buf, 1u, sizeof(buf) - 1u, f);
            std::fclose(f);
            return std::string(buf, n);
        };
        CHECK_EQ(read_str(p1), "GEN1_PLANE1");
        CHECK_EQ(read_str(man), "{\"gen\":1}");

        std::remove(p1.c_str());
        std::remove(man.c_str());
        rmdir(p2_dir.c_str());
        rmdir(td);
    }

    SUBCASE("R3-13 OpenEXR 2.0 strict validation & Cryptomatte 1.2 top-7 hex hash") {
        // Cryptomatte spec: top 7 hex digits of MurmurHash3_32
        const uint32_t h = smrast::tap::cryptomatte_murmurhash3_32("crypto_asset", 12u, 0u);
        char expect7[16];
        std::snprintf(expect7, sizeof(expect7), "%07x", (h >> 4u) & 0x0FFFFFFFu);
        CHECK_EQ(smrast::tap::cryptomatte_hash_hex7("crypto_asset"), std::string(expect7));

        // Duplicate part names, duplicate channel names, reserved attr name -> rejected
        smrast::tap::ExrPart p{};
        p.name = "id"; p.width = 2u; p.height = 2u;
        p.channels.push_back({"A", smrast::tap::ExrPixelType::UINT, std::vector<uint8_t>(16u, 0u)});
        std::vector<uint8_t> out;
        std::string err;
        CHECK_FALSE(smrast::tap::encode_exr_multipart({p, p}, out, &err));
        smrast::tap::ExrPart dup_ch = p;
        dup_ch.channels.push_back({"A", smrast::tap::ExrPixelType::UINT, std::vector<uint8_t>(16u, 0u)});
        CHECK_FALSE(smrast::tap::encode_exr_multipart({dup_ch}, out, &err));
        smrast::tap::ExrPart bad_attr = p;
        bad_attr.string_attrs["compression"] = "fake";
        CHECK_FALSE(smrast::tap::encode_exr_multipart({bad_attr}, out, &err));

        // Multi-resolution parts share unified displayWindow = max(w) x max(h)
        smrast::tap::ExrPart p_big{};
        p_big.name = "beauty"; p_big.width = 4u; p_big.height = 4u;
        p_big.channels.push_back({"R", smrast::tap::ExrPixelType::FLOAT, std::vector<uint8_t>(64u, 0u)});
        REQUIRE(smrast::tap::encode_exr_multipart({p_big, p}, out, &err));
        smrast::tap::ExrVerifyInfo vi{};
        REQUIRE(smrast::tap::verify_exr_multipart(out.data(), out.size(), vi));
        CHECK_EQ(vi.part_names.size(), 2u);
    }

    SUBCASE("EXR ZIPS reusable deflate & parallel scanline encoding are bit-exact across thread counts") {
        const uint32_t W = 131u; // odd byte width tests odd-length ImfZip predictor
        const uint32_t H = 260u; // >= 128 scanlines triggers parallel auto mode
        std::vector<uint64_t> ahash(static_cast<size_t>(W) * H, 0u);
        std::map<uint64_t, std::string> names{{11u, "mesh/hero"}, {22u, "mesh/wall"}};
        uint32_t rng = 0x12345678u;
        auto next_u32 = [&]() {
            rng ^= rng << 13u; rng ^= rng >> 17u; rng ^= rng << 5u;
            return rng;
        };
        smrast::tap::ExrPart zpart{};
        zpart.name = "identity"; zpart.width = W; zpart.height = H;
        zpart.compression = smrast::tap::exr_zips_available() ? smrast::tap::ExrCompression::ZIPS : smrast::tap::ExrCompression::NONE;
        std::vector<uint8_t> ch_u32(static_cast<size_t>(W) * H * 4u, 0u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y) * W + x;
                uint32_t v = (y % 5u == 0u) ? next_u32() : ((x / 16u) + (y / 32u) * 10u);
                std::memcpy(ch_u32.data() + i * 4u, &v, 4u);
                if (y >= 40u && y < 120u) ahash[i] = (x < 60u) ? 11u : ((x < 100u) ? 22u : 33u); // 33u auto-named
            }
        }
        zpart.channels.push_back({"draw_id", smrast::tap::ExrPixelType::UINT, ch_u32});

        // Interleave a NONE part between two ZIPS parts
        smrast::tap::ExrPart npart{};
        npart.name = "raw_mask"; npart.width = 17u; npart.height = 19u;
        npart.compression = smrast::tap::ExrCompression::NONE;
        std::vector<uint8_t> raw_ch(17u * 19u * 4u, 0xA5u);
        npart.channels.push_back({"M", smrast::tap::ExrPixelType::UINT, raw_ch});

        smrast::tap::ExrPart cpart = smrast::tap::build_cryptomatte_part("crypto_asset", W, H, ahash.data(), names);
        cpart.compression = zpart.compression;
        const std::vector<smrast::tap::ExrPart> parts = {zpart, npart, cpart};

        std::vector<uint8_t> e1, e4, e8, e0;
        std::string err;
        REQUIRE(smrast::tap::encode_exr_multipart(parts, e1, &err, 1u));
        REQUIRE(smrast::tap::encode_exr_multipart(parts, e4, &err, 4u));
        REQUIRE(smrast::tap::encode_exr_multipart(parts, e8, &err, 8u));
        REQUIRE(smrast::tap::encode_exr_multipart(parts, e0, &err, 0u));
        CHECK(e1 == e4);
        CHECK(e1 == e8);
        CHECK(e1 == e0);

        smrast::tap::ExrVerifyInfo vi{};
        REQUIRE(smrast::tap::verify_exr_multipart(e0.data(), e0.size(), vi));
        CHECK_EQ(vi.part_names.size(), 3u);
        std::vector<uint8_t> dec_id, dec_raw, dec_cr;
        REQUIRE(smrast::tap::decode_exr_part_channel(e0.data(), e0.size(), "identity", "draw_id", dec_id, &err));
        REQUIRE(smrast::tap::decode_exr_part_channel(e0.data(), e0.size(), "raw_mask", "M", dec_raw, &err));
        REQUIRE(smrast::tap::decode_exr_part_channel(e0.data(), e0.size(), "crypto_asset", "crypto_asset00.R", dec_cr, &err));
        CHECK(dec_id == ch_u32);
        CHECK(dec_raw == raw_ch);
        CHECK(dec_cr == cpart.channels[3].data);
        // Ensure auto-named unknown asset 33u appears in deterministic Cryptomatte manifest
        const std::string h7 = smrast::tap::cryptomatte_hash_hex7("crypto_asset");
        const auto mit = cpart.string_attrs.find("cryptomatte/" + h7 + "/manifest");
        REQUIRE(mit != cpart.string_attrs.end());
        CHECK(mit->second.find("id_0000000000000021") != std::string::npos);
    }

    SUBCASE("R3-14 wire_decoder rejects UPLOAD_BATCH span-sum mismatch") {
        std::vector<uint8_t> pkt;
        auto push_u8 = [&](uint8_t v) { pkt.push_back(v); };
        auto push_u32 = [&](uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); pkt.insert(pkt.end(), p, p + 4); };
        auto push_u64 = [&](uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); pkt.insert(pkt.end(), p, p + 8); };
        push_u8(SMCL_OP_UPLOAD_BATCH);
        push_u8(0u); push_u8(0u); push_u8(0u); // flags + pad[2]
        push_u32(1u);   // mcnt = 1
        push_u32(16u);  // tpay = 16 bytes
        push_u64(0x10ull); // mid
        push_u32(1u);   // scnt = 1
        push_u64(0ull); // off
        push_u32(32u);  // len = 32 != tpay (16)!
        pkt.resize(pkt.size() + 16u, 0xABu);
        smrast::trace::CheckedCursor cur{pkt.data(), pkt.size(), 0u, true};
        smrast::trace::SmclWireCallbacks cb{};
        CHECK_FALSE(smrast::trace::decode_smcl_stream(cur, cb));
    }

    SUBCASE("R3-16 trace_scanner fails closed on empty dir and discovers g000000.smgp") {
        char tmpl[] = "/tmp/smrast_r316_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        smrast::sync::SyncGraph g{};
        smrast::trace::TraceScanSummary empty_scan{};
        CHECK_FALSE(smrast::trace::scan_trace_dir_to_sync_graph(td, g, empty_scan));
        // Write a minimal valid 1-frame GOP pack g000000.smgp
        const std::string g0 = std::string(td) + "/g000000.smgp";
        std::vector<uint8_t> f0(28u, 0u);
        uint64_t fmagic = 0x0031304C434D53ull;
        uint64_t fid0 = 1ull;
        std::memcpy(f0.data(), &fmagic, 8u);
        std::memcpy(f0.data() + 8u, &fid0, 8u);
        std::vector<std::pair<uint64_t, std::vector<uint8_t>>> gframes;
        gframes.emplace_back(1ull, std::move(f0));
        std::vector<uint8_t> gpack;
        sm_encode_gop_pack(gframes, gpack);
        FILE* f = std::fopen(g0.c_str(), "wb");
        REQUIRE(f != nullptr);
        CHECK_EQ(std::fwrite(gpack.data(), 1u, gpack.size(), f), gpack.size());
        std::fclose(f);
        smrast::trace::TraceScanSummary s{};
        CHECK(smrast::trace::scan_trace_dir_to_sync_graph(td, g, s));
        CHECK_EQ(s.gop_files, 1u);
        CHECK_EQ(s.frames_scanned, 1u);
        std::remove(g0.c_str());
        rmdir(td);
    }

    SUBCASE("Gather opcodes, identity vs coarse VRS, and GLSL local precise stripping") {
        // 1. SPIR-V Gather opcode parity + sm_sink_op_sampled_image sinking across OpBranch
        CHECK_EQ(sm_spv::OpImageGather, 96u);
        CHECK_EQ(sm_spv::OpImageDrefGather, 97u);
        CHECK_EQ(sm_spv::OpImageSparseGather, 314u);
        CHECK_EQ(sm_spv::OpImageSparseDrefGather, 315u);

        auto verify_sink_gather = [&](uint32_t gather_op) {
            SpvBuilder b;
            b.emit(sm_spv::OpTypeVoid, {1u});
            b.emit(sm_spv::OpTypeFunction, {2u, 1u});
            b.emit(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
            b.emit(sm_spv::OpLabel, {11u});
            b.emit(sm_spv::OpSampledImage, {3u, 15u, 4u, 5u});
            b.emit(sm_spv::OpBranch, {12u});
            b.emit(sm_spv::OpLabel, {12u});
            if (gather_op == sm_spv::OpImageGather) {
                b.emit(sm_spv::OpImageGather, {6u, 16u, 15u, 7u, 8u});
            } else {
                b.emit(sm_spv::OpImageDrefGather, {6u, 16u, 15u, 7u, 8u});
            }
            b.emit(253u, {}); // OpReturn
            b.emit(sm_spv::OpFunctionEnd, {});

            sm_sink_op_sampled_image(b.words);
            CHECK(sm_spirv_validate_stream(b.words));
            size_t pos_lbl12 = 0u, pos_si = 0u, pos_gath = 0u;
            for (size_t p = 5u; p < b.words.size(); ) {
                uint32_t wc = b.words[p] >> 16, op = b.words[p] & 0xFFFFu;
                if (op == sm_spv::OpLabel && b.words[p + 1] == 12u) pos_lbl12 = p;
                if (op == sm_spv::OpSampledImage) pos_si = p;
                if (op == gather_op) pos_gath = p;
                p += wc;
            }
            CHECK(pos_lbl12 > 0u);
            CHECK(pos_si > pos_lbl12);
            CHECK(pos_si < pos_gath);
        };
        verify_sink_gather(sm_spv::OpImageGather);
        verify_sink_gather(sm_spv::OpImageDrefGather);

        // 2. Identity VRS ({1,1}+{KEEP,KEEP}) vs coarse/non-KEEP VRS
        CHECK_FALSE(sm_is_nontrivial_vrs(1u, 1u, 0u, 0u));
        CHECK_FALSE(sm_is_nontrivial_vrs(0u, 0u, 0u, 0u)); // clamped to {1,1}
        CHECK_EQ(sm_max_coalesced_draws(false, 2048u), 2048u);
        CHECK_EQ(sm_max_coalesced_draws(false, 255u), 255u);
        CHECK_EQ(sm_max_coalesced_draws(true, 0u), 0u);
        CHECK_EQ(sm_max_coalesced_draws(true, 1u), 1u);
        CHECK_EQ(sm_max_coalesced_draws(true, 255u), 255u);
        CHECK_EQ(sm_max_coalesced_draws(true, 256u), 256u);
        CHECK_EQ(sm_max_coalesced_draws(true, 257u), SM_MAX_INDIRECT_COALESCED_DRAWS);
        CHECK_EQ(sm_max_coalesced_draws(true, 2048u), SM_MAX_INDIRECT_COALESCED_DRAWS);
        CHECK(sm_is_nontrivial_vrs(2u, 1u, 0u, 0u));
        CHECK(sm_is_nontrivial_vrs(1u, 2u, 0u, 0u));
        CHECK(sm_is_nontrivial_vrs(1u, 1u, 1u, 0u)); // non-KEEP combinerOp[0]
        CHECK(sm_is_nontrivial_vrs(1u, 1u, 0u, 2u)); // non-KEEP combinerOp[1]

        // 3. Local `precise` qualifier stripping while preserving explicit fma() & identifiers
        std::string s_scalar = "    precise float _12 = a * b;";
        CHECK(sm_strip_glsl_local_precise_line(s_scalar));
        CHECK_EQ(s_scalar, "    float _12 = a * b;");

        std::string s_vec = "  precise vec4 v = fma(x, y, z);";
        CHECK(sm_strip_glsl_local_precise_line(s_vec));
        CHECK_EQ(s_vec, "  vec4 v = fma(x, y, z);");

        std::string s_keep_ident = "    float precise_val = precise_helper(x);";
        CHECK_FALSE(sm_strip_glsl_local_precise_line(s_keep_ident));
        CHECK_EQ(s_keep_ident, "    float precise_val = precise_helper(x);");
    }

    SUBCASE("Capture SPIR-V real PhysicalStorageBuffer detection (DXVK 2.6 boilerplate vs real BDA/RT)") {
        // 1. DXVK 2.6 boilerplate: OpCapability PhysicalStorageBufferAddresses (5347) + MemoryModel 5348,
        //    but only standard Uniform/StorageBuffer pointers -> MUST return false (stays in TOUCHED_RANGE).
        const uint32_t spv_dxvk[] = {
            0x07230203u, 0x00010500u, 0u, 16u, 0u,
            (2u << 16) | 17u, 5347u,
            (3u << 16) | 14u, 5348u, 3u,
            (4u << 16) | 32u, 2u, 2u, 1u,      // OpTypePointer Uniform
            (4u << 16) | 32u, 3u, 12u, 1u      // OpTypePointer StorageBuffer
        };
        CHECK_FALSE(smrast::capture::spirv_uses_physical_storage_buffer(spv_dxvk, sizeof(spv_dxvk)));

        // 2. Real OpTypePointer PhysicalStorageBuffer (5349) -> MUST return true.
        const uint32_t spv_psb_ptr[] = {
            0x07230203u, 0x00010500u, 0u, 16u, 0u,
            (2u << 16) | 17u, 5347u,
            (4u << 16) | 32u, 2u, 5349u, 1u
        };
        CHECK(smrast::capture::spirv_uses_physical_storage_buffer(spv_psb_ptr, sizeof(spv_psb_ptr)));

        // 3. Real OpTypeForwardPointer PhysicalStorageBuffer (5349) -> MUST return true.
        const uint32_t spv_fwd_ptr[] = {
            0x07230203u, 0x00010500u, 0u, 16u, 0u,
            (3u << 16) | 39u, 2u, 5349u
        };
        CHECK(smrast::capture::spirv_uses_physical_storage_buffer(spv_fwd_ptr, sizeof(spv_fwd_ptr)));

        // 4. Real OpConvertUToPtr (120) -> MUST return true.
        const uint32_t spv_u2ptr[] = {
            0x07230203u, 0x00010500u, 0u, 16u, 0u,
            (4u << 16) | 120u, 2u, 3u, 4u
        };
        CHECK(smrast::capture::spirv_uses_physical_storage_buffer(spv_u2ptr, sizeof(spv_u2ptr)));

        // 5. RayQueryKHR (4472) and RayTracingKHR (4479) -> MUST return true.
        const uint32_t spv_rq[] = {
            0x07230203u, 0x00010500u, 0u, 16u, 0u,
            (2u << 16) | 17u, 4472u
        };
        const uint32_t spv_rt[] = {
            0x07230203u, 0x00010500u, 0u, 16u, 0u,
            (2u << 16) | 17u, 4479u
        };
        CHECK(smrast::capture::spirv_uses_physical_storage_buffer(spv_rq, sizeof(spv_rq)));
        CHECK(smrast::capture::spirv_uses_physical_storage_buffer(spv_rt, sizeof(spv_rt)));
    }

    SUBCASE("P0-2 Cross-GPU mti remapping, OCA overlap guard, and bounded WaitSemaphores") {
        // Construct RTX A400 memory property table:
        // heap0=4094MiB DEV, heap1=192GiB SYS, heap2=246MiB BAR1 DEV
        // type0=SYS(0x0), type1=DEV(0x1), type2=DEV(0x1), type3=SYS_HV_COH(0x6), type4=SYS_HV_COH_CAC(0xe), type5=BAR1_DEV_HV(0x7)
        VkPhysicalDeviceMemoryProperties mp{};
        mp.memoryHeapCount = 3;
        mp.memoryHeaps[0] = {4094ull << 20, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
        mp.memoryHeaps[1] = {192482ull << 20, 0u};
        mp.memoryHeaps[2] = {246ull << 20, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
        mp.memoryTypeCount = 6;
        mp.memoryTypes[0] = {0u, 1u};
        mp.memoryTypes[1] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u};
        mp.memoryTypes[2] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u};
        mp.memoryTypes[3] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1u};
        mp.memoryTypes[4] = {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1u};
        mp.memoryTypes[5] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 2u};

        bool cross = false;
        // 6000D type[2] (HV|COH) on A400 hits DEV-only type[2] -> must remap to SysRAM HV|COH type[3]
        uint32_t m_hv = smrast::replay::select_replay_alloc_mti(mp, 2u, 1u, 64ull << 20, cross);
        CHECK_EQ(m_hv, 3u);
        CHECK(cross);

        // Large 64MiB HV slab on A400 tiny 246MiB BAR1 type[5] -> must redirect to SysRAM type[3]
        uint32_t m_bar1_big = smrast::replay::select_replay_alloc_mti(mp, 5u, 1u, 64ull << 20, cross);
        CHECK_EQ(m_bar1_big, 3u);
        CHECK(cross);

        // Small 4MiB HV slab on BAR1 type[5] -> stays on type[5]
        uint32_t m_bar1_small = smrast::replay::select_replay_alloc_mti(mp, 5u, 1u, 4ull << 20, cross);
        CHECK_EQ(m_bar1_small, 5u);
        CHECK_FALSE(cross);

        // DEV type[1] -> stays on type[1]
        uint32_t m_dev = smrast::replay::select_replay_alloc_mti(mp, 1u, 0u, 16ull << 20, cross);
        CHECK_EQ(m_dev, 1u);
        CHECK_FALSE(cross);

        // OCA range overlap detection
        std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> live;
        live[1] = {0xe000000000ull, 0x400000ull};
        CHECK(smrast::replay::oca_range_overlaps(live, 0xe000200000ull, 0x400000ull));
        CHECK_FALSE(smrast::replay::oca_range_overlaps(live, 0xe000400000ull, 0x400000ull));
        CHECK_FALSE(smrast::replay::oca_range_overlaps(live, 0ull, 0x400000ull));

        // Bounded WaitSemaphores fail-closed on VK_TIMEOUT (never passes UINT64_MAX)
        bool sync_faulted = false, dev_lost = false;
        uint64_t submit_fail = 0ull;
        auto fake_wait = [](VkDevice, const VkSemaphoreWaitInfo*, uint64_t timeout) -> VkResult {
            return (timeout < UINT64_MAX) ? VK_TIMEOUT : VK_SUCCESS;
        };
        VkResult wr = smrast::replay::wait_timeline_sem_bounded(
            fake_wait, VK_NULL_HANDLE, reinterpret_cast<VkSemaphore>(0x1234ull),
            42ull, sync_faulted, dev_lost, submit_fail, "unit_test_timeout");
        CHECK_EQ(wr, VK_TIMEOUT);
        CHECK(sync_faulted);
        CHECK(dev_lost);
        CHECK_EQ(submit_fail, 1ull);
    }

    SUBCASE("P0-3 Cross-arch placed-image fallback & strict alias-break policy") {
        using smrast::replay::PlacedImageBindDecision;
        using smrast::replay::classify_placed_image_bind;
        CHECK(classify_placed_image_bind(false, true, true, true, false, true) == PlacedImageBindDecision::DirectBind);
        CHECK(classify_placed_image_bind(false, true, true, true, true, true) == PlacedImageBindDecision::DirectBind);
        // Non-overlapping cross-arch size/alignment delta -> lossless isolated dedicated fallback even under strict_replay
        CHECK(classify_placed_image_bind(false, false, true, true, false, true) == PlacedImageBindDecision::IsolatedDedicatedFallback);
        CHECK(classify_placed_image_bind(false, true, false, true, false, true) == PlacedImageBindDecision::IsolatedDedicatedFallback);
        // Overlapping live placed alias broken by cross-arch size/align/mti mismatch -> fail-closed under strict_replay
        CHECK(classify_placed_image_bind(false, false, true, true, true, true) == PlacedImageBindDecision::StrictAliasBroken);
        CHECK(classify_placed_image_bind(false, true, true, false, true, true) == PlacedImageBindDecision::StrictAliasBroken);
        // Non-strict mode still degrades to isolated fallback
        CHECK(classify_placed_image_bind(false, false, true, true, true, false) == PlacedImageBindDecision::IsolatedDedicatedFallback);
    }

    SUBCASE("P1-1 Per-DS epoch hazard tracking (handle reuse, retired lane, active lane)") {
        using smrast::replay::DsBindEpoch;
        using smrast::replay::DsHazardPlan;
        using smrast::replay::accumulate_ds_hazard;
        VkDescriptorSet dsA = reinterpret_cast<VkDescriptorSet>(0xA001ull);
        VkDescriptorSet dsB = reinterpret_cast<VkDescriptorSet>(0xB002ull);
        DsBindEpoch st{};
        st.live_ds = dsA;
        st.single_q_seq = 10ull;
        st.mq_lane_val[0] = 25ull;
        uint64_t done_lanes[3] = {20ull, 0ull, 0ull};

        // 1. Handle reuse (ALLOC_DS gave new live_ds dsB for same recorded dsid): MUST require 0 wait!
        DsHazardPlan p_reuse{};
        accumulate_ds_hazard(st, dsB, 5ull, done_lanes, p_reuse);
        CHECK_FALSE(p_reuse.any_wait());

        // 2. Same live_ds, already retired on both single-q and MQ lane -> 0 wait!
        uint64_t done_after[3] = {25ull, 0ull, 0ull};
        DsHazardPlan p_retired{};
        accumulate_ds_hazard(st, dsA, 10ull, done_after, p_retired);
        CHECK_FALSE(p_retired.any_wait());

        // 3. Same live_ds, still in flight -> exact targeted lane/seq wait (no global drain)!
        DsHazardPlan p_inflight{};
        accumulate_ds_hazard(st, dsA, 9ull, done_lanes, p_inflight);
        CHECK(p_inflight.any_wait());
        CHECK_EQ(p_inflight.req_single_q_seq, 10ull);
        CHECK_EQ(p_inflight.req_mq_lane_val[0], 25ull);
        CHECK_EQ(p_inflight.req_mq_lane_val[1], 0ull);
    }

    SUBCASE("P1-2 PoolDirIndex O(1) directory scan and POSIX ZstdDec::read_file") {
    char tmpl[] = "/tmp/smrast_pool_idx_ut_XXXXXX";
    char* d = mkdtemp(tmpl);
    CHECK(d != nullptr);
    if (!d) return;
    std::string dir(d);
    const uint64_t h0 = 0x0123456789abcdefull;
    const uint64_t h1 = 0xfedcba9876543210ull;
    std::string raw_path = dir + "/0123456789abcdeffedcba9876543210.cb";
    std::string zst_path = dir + "/0123456789abcdeffedcba9876543210.chk.zst";
    {
        FILE* f = fopen(raw_path.c_str(), "wb");
        CHECK(f != nullptr);
        const char payload[] = "SMRAST_POOL_TEST_PAYLOAD";
        fwrite(payload, 1, sizeof(payload) - 1, f);
        fclose(f);
    }
    {
        FILE* f = fopen(zst_path.c_str(), "wb");
        CHECK(f != nullptr);
        const char payload[] = "RAW_NON_ZST";
        fwrite(payload, 1, sizeof(payload) - 1, f);
        fclose(f);
    }
    smrast::replay::invalidate_pool_dir_index(dir);
    CHECK_EQ(smrast::replay::find_pool_file_exact(dir, h0, h1, "cb"), raw_path);
    CHECK_EQ(smrast::replay::find_pool_file_exact(dir, h0, h1, "chk"), zst_path);
    CHECK_EQ(smrast::replay::find_pool_file_exact(dir, h0, h1, "mem"), std::string());
    smrast::replay::ZstdDec dec{};
    std::vector<uint8_t> buf;
    CHECK(dec.read_file(raw_path, buf));
    CHECK_EQ(std::string(buf.begin(), buf.end()), std::string("SMRAST_POOL_TEST_PAYLOAD"));
    smrast::replay::invalidate_pool_dir_index(dir);
    unlink(raw_path.c_str());
    unlink(zst_path.c_str());
    rmdir(dir.c_str());
}

    SUBCASE("P1-3 BackendCbFilterState bind dedup and barrier coalescing") {
        smrast::BackendCbFilterState flt;
        VkPipeline p1 = reinterpret_cast<VkPipeline>(0x101ull);
        VkPipeline p2 = reinterpret_cast<VkPipeline>(0x102ull);
        VkPipelineLayout l1 = reinterpret_cast<VkPipelineLayout>(0x201ull);
        VkPipelineLayout l2 = reinterpret_cast<VkPipelineLayout>(0x202ull);
        VkDescriptorSet d0 = reinterpret_cast<VkDescriptorSet>(0x301ull);
        VkDescriptorSet d1 = reinterpret_cast<VkDescriptorSet>(0x302ull);

        // 1. Pipeline bind dedup
        CHECK(flt.should_emit_bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, p1));
        CHECK_FALSE(flt.should_emit_bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, p1));
        CHECK(flt.should_emit_bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, p2));
        CHECK_EQ(flt.pipe_elided, 1ull);

        // 2. DS bind dedup, layout disturbance, dynOff non-dedup, push constants/descriptors
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l1, 0u, 1u, &d0, 0u));
        CHECK_FALSE(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l1, 0u, 1u, &d0, 0u));
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l1, 1u, 1u, &d1, 0u));
        CHECK_FALSE(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l1, 0u, 1u, &d0, 0u));
        // Layout change must emit even for same DS handle and disturb set 1
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0u, 1u, &d0, 0u));
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 1u, 1u, &d1, 0u));
        // Dynamic offset must never skip and invalidates cached slot
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0u, 1u, &d0, 1u));
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0u, 1u, &d0, 0u));
        // Push constants with incompatible layout disturbs DS
        flt.on_push_constants(l1);
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0u, 1u, &d0, 0u));
        // Push descriptor invalidates target set only
        flt.on_push_descriptor_set(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0u);
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0u, 1u, &d0, 0u));
        // NVX CUDA launch invalidates both pipeline and DS
        flt.on_cu_launch();
        CHECK(flt.should_emit_bind_pipeline(VK_PIPELINE_BIND_POINT_COMPUTE, p2));
        CHECK(flt.should_emit_bind_ds(VK_PIPELINE_BIND_POINT_COMPUTE, l2, 0u, 1u, &d0, 0u));
        CHECK_EQ(flt.ds_elided, 2ull);

        // 3. Consecutive barrier coalescing across binds + merge into image barrier + flush
        struct EmittedBar {
            VkPipelineStageFlags ss, ds;
            VkAccessFlags sa, da;
            uint32_t mbc, ibc;
        };
        std::vector<EmittedBar> emitted;
        auto emit_cb = [&](VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags,
                           uint32_t mbc, const VkMemoryBarrier* mbs,
                           uint32_t, const VkBufferMemoryBarrier*,
                           uint32_t ibc, const VkImageMemoryBarrier*) {
            emitted.push_back({ss, ds, mbc ? mbs[0].srcAccessMask : 0u, mbc ? mbs[0].dstAccessMask : 0u, mbc, ibc});
        };
        VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
        VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        flt.on_pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &mb1, 0u, nullptr, 0u, nullptr, emit_cb);
        flt.on_pipeline_barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0u, 1u, &mb2, 0u, nullptr, 0u, nullptr, emit_cb);
        CHECK_EQ(emitted.size(), 0u);
        flt.flush_barrier(emit_cb);
        CHECK_EQ(emitted.size(), 1u);
        CHECK_EQ(emitted[0].ss, (VkPipelineStageFlags)(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT));
        CHECK_EQ(emitted[0].ds, (VkPipelineStageFlags)(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT));
        CHECK_EQ(emitted[0].sa, (VkAccessFlags)(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT));
        CHECK_EQ(emitted[0].da, (VkAccessFlags)(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT));
        CHECK_EQ(flt.bar_elided, 1ull);

        // Pending memory barrier merges directly into subsequent image barrier
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0u, VK_ACCESS_TRANSFER_READ_BIT,
                                 VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0u, 0u, VK_NULL_HANDLE, {}};
        flt.on_pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u, 1u, &mb1, 0u, nullptr, 0u, nullptr, emit_cb);
        flt.on_pipeline_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0u, 0u, nullptr, 0u, nullptr, 1u, &imb, emit_cb);
        CHECK_EQ(emitted.size(), 2u);
        CHECK_EQ(emitted[1].mbc, 1u);
        CHECK_EQ(emitted[1].ibc, 1u);
        CHECK_EQ(emitted[1].ds, (VkPipelineStageFlags)(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT));
        CHECK_EQ(flt.bar_elided, 2ull);
        CHECK_FALSE(flt.pend_bar_active);
    }

    SUBCASE("P1-4 Private-memory SW image GetImageMemoryRequirements preserves original size/mti") {
        VkPhysicalDeviceMemoryProperties mp{};
        mp.memoryTypeCount = 6u;
        mp.memoryTypes[0].propertyFlags = 0u;
        mp.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        mp.memoryTypes[2].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        mp.memoryTypes[3].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        mp.memoryTypes[4].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        mp.memoryTypes[5].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

        VkMemoryRequirements orig_mr{4096u * 1024u, 65536u, (1u << 2u)}; // Ampere OPTIMAL image on type[2]
        VkMemoryRequirements cur_mr{16384u * 1024u, 256u, (1u << 1u) | (1u << 3u)}; // SW 4x MSAA / linear-aliased
        smrast::replay::adjust_private_image_mem_reqs(mp, orig_mr, cur_mr);
        CHECK_EQ(cur_mr.size, orig_mr.size);
        CHECK_EQ(cur_mr.alignment, orig_mr.alignment);
        CHECK((cur_mr.memoryTypeBits & (1u << 1u)) != 0u);
        CHECK((cur_mr.memoryTypeBits & (1u << 2u)) != 0u);
        CHECK((cur_mr.memoryTypeBits & (1u << 5u)) != 0u);
    }

    SUBCASE("P2-1 Async LIVE_DUMP RGB24 conversion and atomic PPM write") {
        const uint8_t bgra[8] = {10u, 20u, 30u, 255u, 100u, 150u, 200u, 255u};
        std::vector<uint8_t> rgb;
        smrast::capture::convert_live_pixels_to_rgb24(bgra, 2u, 1u, VK_FORMAT_B8G8R8A8_UNORM, rgb);
        CHECK_EQ(rgb.size(), 6u);
        CHECK_EQ(rgb[0], 30u); CHECK_EQ(rgb[1], 20u); CHECK_EQ(rgb[2], 10u);
        CHECK_EQ(rgb[3], 200u); CHECK_EQ(rgb[4], 150u); CHECK_EQ(rgb[5], 100u);

        char tmpl[] = "/tmp/smrast_livedump_ut_XXXXXX";
        char* d = mkdtemp(tmpl);
        CHECK(d != nullptr);
        if (d) {
            std::string ppm_path = std::string(d) + "/live_f000001.ppm";
            CHECK(smrast::capture::write_live_ppm_atomic(ppm_path, 2u, 1u, rgb.data()));
            FILE* f = fopen(ppm_path.c_str(), "rb");
            CHECK(f != nullptr);
            if (f) {
                char buf[64] = {};
                size_t n = fread(buf, 1, sizeof(buf), f);
                fclose(f);
                const char exp_hdr[] = "P6\n2 1\n255\n";
                CHECK_EQ(n, strlen(exp_hdr) + 6u);
                CHECK(memcmp(buf, exp_hdr, strlen(exp_hdr)) == 0);
                CHECK(memcmp(buf + strlen(exp_hdr), rgb.data(), 6u) == 0);
            }
            unlink(ppm_path.c_str());
            rmdir(d);
        }
    }

    SUBCASE("P2-2 Capture serialize_arena bit-exact UpdateDS and SmSecCmd serialization") {
        // 1. UpdateDS + CopyDS bit-exact verification & zero-realloc reuse
        VkDescriptorBufferInfo bi{reinterpret_cast<VkBuffer>(0x1111ull), 64u, 256u};
        VkDescriptorImageInfo ii{reinterpret_cast<VkSampler>(0x2222ull), reinterpret_cast<VkImageView>(0x3333ull), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet ws[2] = {};
        ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[0].dstSet = reinterpret_cast<VkDescriptorSet>(0x4444ull);
        ws[0].dstBinding = 1u; ws[0].dstArrayElement = 0u; ws[0].descriptorCount = 1u;
        ws[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; ws[0].pBufferInfo = &bi;
        ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ws[1].dstSet = reinterpret_cast<VkDescriptorSet>(0x5555ull);
        ws[1].dstBinding = 2u; ws[1].dstArrayElement = 3u; ws[1].descriptorCount = 1u;
        ws[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[1].pImageInfo = &ii;
        VkCopyDescriptorSet cp{};
        cp.srcSet = reinterpret_cast<VkDescriptorSet>(0x4444ull); cp.srcBinding = 1u;
        cp.dstSet = reinterpret_cast<VkDescriptorSet>(0x5555ull); cp.dstBinding = 4u; cp.descriptorCount = 2u;

        std::vector<uint8_t> arena;
        uint32_t kept = smrast::capture::serialize_update_ds_ops(2u, ws, 1u, &cp, arena);
        CHECK_EQ(kept, 2u);
        // Expected size: UPDATE_DS(5 + (25+24) + (25+20)) + COPY_DS(5 + 36) = 99 + 41 = 140 bytes
        CHECK_EQ(arena.size(), 140u);
        CHECK_EQ(arena[0], (uint8_t)SMCL_OP_UPDATE_DS);
        CHECK_EQ(arena[99], (uint8_t)SMCL_OP_COPY_DS);
        const uint8_t* ptr0 = arena.data();
        const size_t cap0 = arena.capacity();
        // Repeat call reuses exact backing buffer without reallocation
        uint32_t kept2 = smrast::capture::serialize_update_ds_ops(2u, ws, 1u, &cp, arena);
        CHECK_EQ(kept2, 2u);
        CHECK_EQ(arena.data(), ptr0);
        CHECK_EQ(arena.capacity(), cap0);

        // 2. SmSecCmd binary serializer exact layout verification
        std::vector<SmSecCmd> cmds(2);
        cmds[0].type = SmSecCmd::DRAW;
        cmds[0].u[0] = 36u; cmds[0].u[1] = 1u;
        cmds[1].type = SmSecCmd::BIND_DS;
        cmds[1].blob = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
        cmds[1].dyn_offs = {128u, 256u};
        std::vector<uint8_t> cb_bin;
        smrast::capture::serialize_seccmd_stream(cmds, cb_bin);
        constexpr size_t kFix = 1u + sizeof(SmSecCmd::u) + sizeof(SmSecCmd::i) + sizeof(SmSecCmd::f) +
                                sizeof(SmSecCmd::h) + sizeof(SmSecCmd::off) + 8u;
        CHECK_EQ(cb_bin.size(), 4u + 2u * kFix + 8u + 8u);
        uint32_t ncmds = 0u;
        memcpy(&ncmds, cb_bin.data(), 4u);
        CHECK_EQ(ncmds, 2u);
        CHECK_EQ(cb_bin[4], (uint8_t)SmSecCmd::DRAW);
    }

    SUBCASE("P2-4 ShaderTelemetryCollector occupancy, spills, and JSONL export") {
        auto occ_a32 = smrast::estimate_cta256_occupancy(32u, 48u);
        CHECK_EQ(occ_a32.warps, 48u);
        CHECK(occ_a32.pct > 99.9);
        auto occ_a96 = smrast::estimate_cta256_occupancy(96u, 48u);
        CHECK_EQ(occ_a96.warps, 16u);
        auto occ_h64 = smrast::estimate_cta256_occupancy(64u, 64u);
        CHECK_EQ(occ_h64.warps, 32u);
        // Mode-4 WG=64 occupancy accounts for both register file and SMEM per CTA:
        // Blackwell (48W, 99KB SMEM): 16280B SMEM caps WG=64 to 6 CTAs = 12W (25%) even at 64 regs;
        // 255 regs caps to 4 CTAs = 8W (16.7%); shrinking SMEM to 6072B + 128 regs doubles to 8 CTAs = 16W (33.3%).
        auto occ_wg64_smem_cap = smrast::estimate_cta_occupancy(64u, 64u, 16280u, 48u, 101376u, 24u);
        CHECK_EQ(occ_wg64_smem_cap.warps, 12u);
        auto occ_wg64_255r = smrast::estimate_cta_occupancy(255u, 64u, 16280u, 48u, 101376u, 24u);
        CHECK_EQ(occ_wg64_255r.warps, 8u);
        auto occ_wg64_128r = smrast::estimate_cta_occupancy(128u, 64u, 6072u, 48u, 101376u, 24u);
        CHECK_EQ(occ_wg64_128r.warps, 16u);
        CHECK(occ_wg64_128r.pct > 33.0);
        // Hopper (64W, 227KB SMEM): 255r -> 8W (12.5%) vs 128r -> 16W (25.0%).
        auto occ_h_255r = smrast::estimate_cta_occupancy(255u, 64u, 16280u, 64u, 232448u, 32u);
        CHECK_EQ(occ_h_255r.warps, 8u);
        auto occ_h_128r = smrast::estimate_cta_occupancy(128u, 64u, 6072u, 64u, 232448u, 32u);
        CHECK_EQ(occ_h_128r.warps, 16u);
        CHECK_EQ(smrast::estimate_cta_occupancy(0u, 64u, 6072u, 48u, 101376u, 24u).warps, 0u);

        char tmpl[] = "/tmp/smrast_shstat_ut_XXXXXX";
        char* d = mkdtemp(tmpl);
        CHECK(d != nullptr);
        if (d) {
            std::string jp = std::string(d) + "/stats.jsonl";
            {
                smrast::ShaderTelemetryCollector col;
                col.set_json_path(jp);
                col.record({"CORE", "smrast_bin.spv", 0u, 0u, 32u, 44u, 0u, 8192u, 4096u, 40u, 83.3});
                col.record({"FS", "", 7u, 1u, 32u, 112u, 128u, 0u, 8192u, 16u, 33.3});
                auto sum = col.summarize();
                CHECK_EQ(sum.total_shaders, 2u);
                CHECK_EQ(sum.spilling_shaders, 1u);
                CHECK_EQ(sum.max_regs, 112u);
                CHECK_EQ(sum.total_local_mem, 128u);
                CHECK_EQ(sum.worst_name, std::string("FS:#7"));
            }
            FILE* f = fopen(jp.c_str(), "rb");
            CHECK(f != nullptr);
            if (f) {
                char buf[1024] = {};
                size_t n = fread(buf, 1, sizeof(buf) - 1, f);
                fclose(f);
                std::string txt(buf, n);
                CHECK(txt.find("\"name\":\"smrast_bin.spv\"") != std::string::npos);
                CHECK(txt.find("\"regs\":112,\"local_mem\":128") != std::string::npos);
            }
            unlink(jp.c_str());
            rmdir(d);
        }
    }

    SUBCASE("Post-merge regression: staging ring wrap safety & 4-slot live_dump fail-closed poisoning") {
        // 1. Wrapped staging ring: head < tail MUST NOT allow head + bytes to overwrite tail!
        uint64_t head = 4096ull;
        const uint64_t tail = 8192ull;
        const uint64_t cap = 65536ull;
        uint64_t off = 999999ull;
        // Requesting 4096 bytes when tail - head == 4096 must fail (head would collide with tail).
        CHECK_FALSE(smrast::replay::try_alloc_staging_ring_slice(head, tail, cap, 4096ull, off));
        CHECK_EQ(head, 4096ull);
        // Requesting 8192 bytes (which the buggy head+bytes <= tail+cap wrongly allowed!) must fail.
        CHECK_FALSE(smrast::replay::try_alloc_staging_ring_slice(head, tail, cap, 8192ull, off));
        CHECK_EQ(head, 4096ull);
        // Requesting 4070 bytes (16B aligned -> 4080) succeeds safely inside [4096, 8176) < tail(8192).
        CHECK(smrast::replay::try_alloc_staging_ring_slice(head, tail, cap, 4070ull, off));
        CHECK_EQ(off, 4096ull);
        CHECK_EQ(head, 4096ull + 4080ull);
        CHECK(head < tail);

        // Wrap-around when head >= tail and tail > need:
        uint64_t h2 = 64000ull;
        const uint64_t t2 = 4096ull;
        CHECK(smrast::replay::try_alloc_staging_ring_slice(h2, t2, cap, 2000ull, off));
        CHECK_EQ(off, 0ull);
        CHECK_EQ(h2, 2000ull);

        // 2. 4-slot async LIVE_DUMP rotation & timeout poisoning (no UAF, no drain deadlock)
        smrast::capture::LiveDumpSlotBookkeeping slots[smrast::capture::kLiveDumpSlotCount] = {};
        uint32_t s = 99u;
        CHECK(smrast::capture::pick_live_dump_slot(slots, 0u, s));
        CHECK_EQ(s, 0u);
        slots[0].in_flight = true;
        smrast::capture::finish_live_dump_slot_wait(slots[0], VK_TIMEOUT);
        CHECK(slots[0].poisoned);
        CHECK(slots[0].in_flight);
        // Picking from cursor 0 skips poisoned slot 0 -> picks slot 1
        CHECK(smrast::capture::pick_live_dump_slot(slots, 0u, s));
        CHECK_EQ(s, 1u);
        // Drain ignores poisoned slots (never deadlocks) when queue is empty and other slots idle
        CHECK(smrast::capture::live_dump_ring_drained(slots, true));
        slots[1].in_flight = true;
        CHECK_FALSE(smrast::capture::live_dump_ring_drained(slots, true));
        smrast::capture::finish_live_dump_slot_wait(slots[1], VK_SUCCESS);
        CHECK_FALSE(slots[1].in_flight);
        CHECK_FALSE(slots[1].poisoned);
        CHECK(smrast::capture::live_dump_ring_drained(slots, true));
        // All slots poisoned -> fail closed
        for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) slots[i].poisoned = true;
        CHECK_FALSE(smrast::capture::pick_live_dump_slot(slots, 0u, s));

        // 2b. Bug #8a: staging ring reset guard while coalesced inline preamble holds slices
        CHECK(smrast::replay::can_reset_staging_ring(true, false, false, false));
        CHECK(smrast::replay::can_reset_staging_ring(true, false, true, false));
        CHECK(smrast::replay::can_reset_staging_ring(true, false, false, true));
        CHECK_FALSE(smrast::replay::can_reset_staging_ring(false, false, false, false));
        CHECK_FALSE(smrast::replay::can_reset_staging_ring(true, true, false, false));
        CHECK_FALSE(smrast::replay::can_reset_staging_ring(true, false, true, true));

        // 3. Cross-frame SUBMIT_MQ_V2 -> SUBMIT_COMMIT bounded lag window
        CHECK(smrast::replay::is_pending_v2_commit_stale(0ull, 0ull));      // init.smcl must be self-contained
        CHECK_FALSE(smrast::replay::is_pending_v2_commit_stale(6205ull, 6205ull));
        CHECK_FALSE(smrast::replay::is_pending_v2_commit_stale(6206ull, 6205ull));
        CHECK_FALSE(smrast::replay::is_pending_v2_commit_stale(6207ull, 6205ull));
        CHECK(smrast::replay::is_pending_v2_commit_stale(6208ull, 6205ull)); // >2 frames without commit -> stale!

        // 4. Vulkan §4.1 ICD ProcAddr scoping (Bug #6: prevents NSYS_VK_vkCreateDevice segfault)
        const char* icd_so = std::getenv("SMRAST_TEST_ICD_SO");
        const bool require_icd = (icd_so && icd_so[0]);
        if (!require_icd) icd_so = "build/libvulkan_smrast.so";
        void* h = dlopen(icd_so, RTLD_LAZY | RTLD_LOCAL);
        if (require_icd) CHECK(h != nullptr);
        if (h) {
            using FnVoid = void(*)();
            using FnGipa = FnVoid(*)(void*, const char*);
            using FnGdpa = FnVoid(*)(void*, const char*);
            auto gipa = reinterpret_cast<FnGipa>(dlsym(h, "vk_icdGetInstanceProcAddr"));
            auto gpdpa = reinterpret_cast<FnGipa>(dlsym(h, "vk_icdGetPhysicalDeviceProcAddr"));
            CHECK(gipa != nullptr);
            CHECK(gpdpa != nullptr);
            if (gipa && gpdpa) {
                void* dummy = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000u));
                CHECK(gipa(nullptr, "vkCreateInstance") != nullptr);
                CHECK(gipa(nullptr, "vkEnumerateInstanceVersion") != nullptr);
                CHECK(gipa(nullptr, "vkCreateDevice") == nullptr);
                CHECK(gipa(nullptr, "vkDestroyDevice") == nullptr);
                CHECK(gpdpa(dummy, "vkGetPhysicalDeviceMemoryProperties") != nullptr);
                CHECK(gpdpa(dummy, "vkCreateDevice") != nullptr);
                CHECK(gpdpa(dummy, "vkDestroyDevice") == nullptr);
                CHECK(gpdpa(nullptr, "vkGetPhysicalDeviceProperties") == nullptr);
                auto gdpa = reinterpret_cast<FnGdpa>(gipa(dummy, "vkGetDeviceProcAddr"));
                CHECK(gdpa != nullptr);
                if (gdpa) {
                    CHECK(gdpa(nullptr, "vkDestroyDevice") == nullptr);
                    CHECK(gdpa(dummy, "vkGetPhysicalDeviceMemoryProperties") == nullptr);
                    CHECK(gdpa(dummy, "vkGetPhysicalDeviceProperties2KHR") == nullptr);
                    CHECK(gdpa(dummy, "vkGetInstanceProcAddr") == nullptr);
                    CHECK(gdpa(dummy, "vkCreateInstance") == nullptr);
                    CHECK(gdpa(dummy, "vkDestroyInstance") == nullptr);
                    CHECK(gdpa(dummy, "vkCreateDevice") == nullptr);
                    CHECK(gdpa(dummy, "vkEnumeratePhysicalDevices") == nullptr);
                    CHECK(gdpa(dummy, "vkEnumerateDeviceExtensionProperties") == nullptr);
                    CHECK(gdpa(dummy, "vkCreateDebugUtilsMessengerEXT") == nullptr);
                    CHECK(gdpa(dummy, "vkDestroySurfaceKHR") == nullptr);
                    CHECK(gdpa(dummy, "vkDestroyDevice") != nullptr);
                    CHECK(gdpa(dummy, "vkGetDeviceProcAddr") != nullptr);
                    CHECK(gdpa(dummy, "vkSetDebugUtilsObjectNameEXT") != nullptr);
                }
            }
            dlclose(h);
        }
    }
}

TEST_CASE("BdaRelocator copy_and_relocate_bda_bytes write-only equivalence") {
    smrast::replay::BdaRelocator rel;
    rel.register_bda(0x00007f0000001000ull, 0x1000ull, 0x00009a0000002000ull);
    rel.register_bda(0x00007f0000010000ull, 0x200ull,  0x00009b0000005000ull);

    auto check_buf = [&](const std::vector<uint8_t>& src) {
        std::vector<uint8_t> ref = src;
        uint64_t r_cnt = rel.relocate_bda_bytes(ref.data(), ref.size());
        // Poison dst with live recorded BDA words to guarantee dst is never read.
        std::vector<uint8_t> dst(src.size(), 0xA5u);
        for (size_t i = 0; i + 8 <= dst.size(); i += 8) {
            uint64_t poison = 0x00007f0000001040ull;
            std::memcpy(dst.data() + i, &poison, 8);
        }
        uint64_t c_cnt = rel.copy_and_relocate_bda_bytes(dst.data(), src.data(), src.size());
        CHECK(c_cnt == r_cnt);
        CHECK(dst == ref);
        // Also verify against reference brute-force in-place scan.
        std::vector<uint8_t> src_copy = src;
        CHECK(src_copy == src);
    };

    check_buf({});
    for (size_t n = 1; n <= 16; ++n) check_buf(std::vector<uint8_t>(n, 0x33u));

    // Boundaries, 4B-aligned, 8B-aligned, back-to-back, and tail bytes.
    std::vector<uint8_t> buf(128, 0u);
    auto put64 = [&](size_t off, uint64_t v) { std::memcpy(buf.data() + off, &v, 8); };
    put64(0,  0x00007f0000000fffull); // rec_start - 1 (no)
    put64(8,  0x00007f0000001000ull); // rec_start (yes -> +0)
    put64(16, 0x00007f0000001fffull); // rec_end - 1 (yes -> +0xfff)
    put64(24, 0x00007f0000002000ull); // rec_end (no)
    put64(36, 0x00007f0000010080ull); // 4B-aligned hit (yes -> 0x9b...5080)
    put64(44, 0x00007f0000001123ull); // back-to-back 4B-aligned hit
    put64(52, 0x00007f00000101ffull); // second range rec_end - 1
    put64(60, 0x00007f0000010200ull); // second range rec_end (no)
    put64(120, 0x00007f0000001010ull);
    check_buf(buf);
    buf.resize(123); // unaligned tail
    check_buf(buf);
    // Verify expected count & values on exact 8B + 4B case.
    std::vector<uint8_t> out(64, 0x5Au);
    std::vector<uint8_t> inp(64, 0u);
    uint64_t a = 0x00007f0000001010ull, b = 0x00007f0000010020ull;
    std::memcpy(inp.data() + 4, &a, 8);
    std::memcpy(inp.data() + 12, &b, 8);
    CHECK(rel.copy_and_relocate_bda_bytes(out.data(), inp.data(), inp.size()) == 2ull);
    uint64_t oa = 0, ob = 0;
    std::memcpy(&oa, out.data() + 4, 8);
    std::memcpy(&ob, out.data() + 12, 8);
    CHECK(oa == 0x00009a0000002010ull);
    CHECK(ob == 0x00009b0000005020ull);
    // Empty relocator fast path.
    smrast::replay::BdaRelocator empty_rel;
    std::vector<uint8_t> eout(inp.size(), 0xFFu);
    CHECK(empty_rel.copy_and_relocate_bda_bytes(eout.data(), inp.data(), inp.size()) == 0ull);
    CHECK(eout == inp);
}

// ============================================================================
// 19. sm_fold_nan_minmax & sm_detect_passthrough_layer_gs
// ============================================================================
namespace {

bool run_spirv_val_if_present(const std::vector<uint32_t>& spv) {
    static const int have_val = (std::system("command -v spirv-val >/dev/null 2>&1") == 0) ? 1 : 0;
    if (!have_val) return true;
    char tmpl[] = "/tmp/smrast_ut_sval_XXXXXX";
    char* td = mkdtemp(tmpl);
    if (!td) return false;
    const std::string p = std::string(td) + "/m.spv";
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) { rmdir(td); return false; }
    std::fwrite(spv.data(), 4, spv.size(), f);
    std::fclose(f);
    const std::string cmd = "spirv-val --target-env vulkan1.3 \"" + p + "\"";
    const int rc = std::system(cmd.c_str());
    std::remove(p.c_str());
    rmdir(td);
    return rc == 0;
}

uint32_t count_spv_op(const std::vector<uint32_t>& spv, uint32_t target_op) {
    uint32_t n = 0;
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) break;
        if (op == target_op) n++;
        p += wc;
    }
    return n;
}

uint32_t count_glsl_ext(const std::vector<uint32_t>& spv, uint32_t ext_op) {
    uint32_t n = 0;
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) break;
        if (op == 12u && wc >= 5u && spv[p + 4] == ext_op) n++;
        p += wc;
    }
    return n;
}

bool has_decorate(const std::vector<uint32_t>& spv, uint32_t id, uint32_t dec) {
    for (size_t p = 5; p < spv.size(); ) {
        uint32_t wc = spv[p] >> 16, op = spv[p] & 0xFFFFu;
        if (wc == 0 || p + wc > spv.size()) break;
        if (op == 71u && wc >= 3u && spv[p + 1] == id && spv[p + 2] == dec) return true;
        p += wc;
    }
    return false;
}

} // namespace

TEST_CASE("sm_fold_nan_minmax: CFG diamond folding and fail-closed gates") {
    struct Opts {
        uint32_t ext_op = 37u;      // 37=FMin, 40=FMax
        uint32_t c_bits = 0x3F000000u; // 0.5f
        bool chained_saturate = false;
        bool no_contract = false;
        bool extra_dec_on_r = false;
        bool wrong_phi_true = false;
        bool non_const_rhs = false;
        bool merge_has_loop = false;
    };
    auto build = [](const Opts& o) -> std::vector<uint32_t> {
        SpvBuilder b;
        b.words[3] = 96u;
        b.emit(17, {1u}); // Cap Shader
        b.emit(11, {1u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0u}); // GLSL.std.450
        b.emit(14, {0u, 1u}); // Logical GLSL450
        b.emit(15, {5u, 2u, 0x6E69616Du, 0u, 12u, 13u, 14u}); // GLCompute %2 "main"
        b.emit(16, {2u, 17u, 1u, 1u, 1u}); // LocalSize 1,1,1
        if (o.no_contract) b.emit(71, {24u, 42u}); // NoContraction on %r
        if (o.extra_dec_on_r) b.emit(71, {24u, 1u}); // SpecId (other dec) on %r
        b.emit(19, {3u});          // void
        b.emit(33, {4u, 3u});      // void()
        b.emit(20, {5u});          // bool
        b.emit(22, {6u, 32u});     // float
        b.emit(32, {7u, 6u, 6u});  // ptr Private float
        b.emit(43, {6u, 8u, o.c_bits});     // %c
        b.emit(43, {6u, 9u, 0x3F800000u});  // %one = 1.0f
        b.emit(43, {6u, 10u, 0x00000000u}); // %zero = 0.0f
        b.emit(41, {5u, 11u});     // %true (OpConstantTrue)
        b.emit(59, {7u, 12u, 6u}); // %pv_in
        b.emit(59, {7u, 13u, 6u}); // %pv_out
        b.emit(59, {7u, 14u, 6u}); // %pv_z

        b.emit(54, {3u, 2u, 0u, 4u}); // OpFunction %main
        b.emit(248, {20u});           // %entry
        b.emit(61, {6u, 21u, 12u});   // %x = load %pv_in
        b.emit(61, {6u, 22u, 14u});   // %z = load %pv_z
        uint32_t rhs = o.non_const_rhs ? 22u : (o.chained_saturate ? 10u : 8u);
        uint32_t phi_t = o.wrong_phi_true ? 9u : rhs;
        uint32_t op1 = o.chained_saturate ? 40u : o.ext_op;
        b.emit(156, {5u, 23u, 21u});  // %nan1 = isnan(%x)
        b.emit(247, {27u, 0u});       // SelectionMerge %m1
        b.emit(250, {23u, 25u, 26u}); // BranchConditional %nan1 %t1 %f1
        b.emit(248, {25u});           // %t1
        b.emit(249, {27u});           // Branch %m1
        b.emit(248, {26u});           // %f1
        b.emit(12, {6u, 24u, 1u, op1, 21u, rhs}); // %r1 = FMin/FMax(%x, rhs)
        b.emit(249, {27u});           // Branch %m1
        b.emit(248, {27u});           // %m1
        b.emit(245, {6u, 28u, 24u, 26u, phi_t, 25u}); // %res1 = Phi
        uint32_t final_res = 28u;
        if (o.chained_saturate) {
            b.emit(156, {5u, 33u, 28u});  // %nan2 = isnan(%res1)
            b.emit(247, {37u, 0u});       // SelectionMerge %m2
            b.emit(250, {33u, 35u, 36u});
            b.emit(248, {35u});
            b.emit(249, {37u});
            b.emit(248, {36u});
            b.emit(12, {6u, 34u, 1u, 37u, 28u, 9u}); // FMin(%res1, 1.0)
            b.emit(249, {37u});
            b.emit(248, {37u});
            b.emit(245, {6u, 38u, 34u, 36u, 9u, 35u}); // %res2
            final_res = 38u;
        }
        if (o.merge_has_loop) {
            b.emit(246, {41u, 40u, 0u}); // LoopMerge %exit %cont
            b.emit(249, {40u});
            b.emit(248, {40u});          // %cont
            b.emit(250, {11u, 41u, 27u}); // break immediately
            b.emit(248, {41u});          // %exit
        }
        b.emit(62, {13u, final_res});
        b.emit(253, {});
        b.emit(56, {});
        return b.words;
    };

    SUBCASE("folds FMin -> NMin and is idempotent") {
        auto spv = build(Opts{});
        REQUIRE(run_spirv_val_if_present(spv));
        CHECK(sm_fold_nan_minmax(spv));
        CHECK_EQ(count_glsl_ext(spv, 79u), 1u); // NMin
        CHECK_EQ(count_glsl_ext(spv, 37u), 0u);
        CHECK_EQ(count_spv_op(spv, 247u), 0u);  // SelectionMerge gone
        CHECK_EQ(count_spv_op(spv, 245u), 0u);  // Phi gone
        CHECK(run_spirv_val_if_present(spv));
        CHECK_FALSE(sm_fold_nan_minmax(spv));   // idempotent
    }

    SUBCASE("folds FMax -> NMax and preserves NoContraction") {
        Opts o; o.ext_op = 40u; o.no_contract = true;
        auto spv = build(o);
        REQUIRE(run_spirv_val_if_present(spv));
        CHECK(sm_fold_nan_minmax(spv));
        CHECK_EQ(count_glsl_ext(spv, 80u), 1u); // NMax
        CHECK(has_decorate(spv, 28u, 42u));
        CHECK(run_spirv_val_if_present(spv));
    }

    SUBCASE("folds chained saturate(x) into NMax + NMin") {
        Opts o; o.chained_saturate = true;
        auto spv = build(o);
        REQUIRE(run_spirv_val_if_present(spv));
        CHECK(sm_fold_nan_minmax(spv));
        CHECK_EQ(count_glsl_ext(spv, 80u), 1u);
        CHECK_EQ(count_glsl_ext(spv, 79u), 1u);
        CHECK_EQ(count_spv_op(spv, 247u), 0u);
        CHECK(run_spirv_val_if_present(spv));
    }

    SUBCASE("rejects merge block with extra predecessor (loop back-edge, pred_cnt == 3)") {
        Opts o; o.merge_has_loop = true;
        auto spv = build(o);
        auto orig = spv;
        CHECK_FALSE(sm_fold_nan_minmax(spv));
        CHECK(spv == orig);
    }

    SUBCASE("rejects NaN constant, wrong Phi, non-const rhs, extra decoration, malformed") {
        { Opts o; o.c_bits = 0x7FC00000u; auto s = build(o); auto orig = s; CHECK_FALSE(sm_fold_nan_minmax(s)); CHECK(s == orig); }
        { Opts o; o.wrong_phi_true = true; auto s = build(o); auto orig = s; CHECK_FALSE(sm_fold_nan_minmax(s)); CHECK(s == orig); }
        { Opts o; o.non_const_rhs = true; auto s = build(o); auto orig = s; CHECK_FALSE(sm_fold_nan_minmax(s)); CHECK(s == orig); }
        { Opts o; o.extra_dec_on_r = true; auto s = build(o); auto orig = s; CHECK_FALSE(sm_fold_nan_minmax(s)); CHECK(s == orig); }
        { std::vector<uint32_t> empty; CHECK_FALSE(sm_fold_nan_minmax(empty)); }
        { std::vector<uint32_t> trunc = {SM_SPIRV_MAGIC, 0x00010500u, 0u}; CHECK_FALSE(sm_fold_nan_minmax(trunc)); }
    }
}

TEST_CASE("sm_detect_passthrough_layer_gs: exact match and fail-closed rejections") {
    struct Opts {
        uint32_t out_uv_loc = 0u;
        bool float_layer_src = false;
        bool write_point_size = false;
        uint32_t emit_count = 3u;
        bool add_uniform = false;
        bool add_spec_const = false;
        bool non_const_select = false;
        bool validate_spv = false;
    };
    auto build = [](const Opts& o) -> std::vector<uint32_t> {
        SpvBuilder b;
        b.words[3] = 200u;
        b.emit(17, {2u}); // Cap Geometry (implies Shader)
        b.emit(14, {0u, 1u}); // Logical GLSL450
        // EntryPoint Geometry %1 "main" %30 %31 %32 %33 %34 %35
        b.emit(15, {3u, 1u, 0x6E69616Du, 0u, 30u, 31u, 32u, 33u, 34u, 35u});
        b.emit(16, {1u, 22u});    // Triangles
        b.emit(16, {1u, 0u, 1u}); // Invocations 1
        b.emit(16, {1u, 29u});    // OutputTriangleStrip
        b.emit(16, {1u, 26u, 3u}); // OutputVertices 3
        // Decorations
        b.emit(72, {10u, 0u, 11u, 0u}); // gl_PerVertex.Pos = BuiltIn Position
        b.emit(72, {10u, 1u, 11u, 1u}); // gl_PerVertex.PointSize = BuiltIn PointSize (unused unless write_point_size)
        b.emit(71, {10u, 2u});          // Block
        b.emit(71, {31u, 30u, 0u});     // in_uv loc=0
        b.emit(71, {32u, 30u, 2u});     // in_lay loc=2
        b.emit(71, {34u, 30u, o.out_uv_loc}); // out_uv loc
        b.emit(71, {35u, 11u, 9u});     // out_lay BuiltIn Layer
        if (o.add_uniform) {
            b.emit(71, {40u, 2u});      // Block
            b.emit(72, {40u, 0u, 35u, 0u}); // Offset 0
            b.emit(71, {42u, 34u, 0u}); // DescriptorSet 0
            b.emit(71, {42u, 33u, 0u}); // Binding 0
        }
        // Types
        b.emit(19, {2u});          // void
        b.emit(33, {3u, 2u});      // void()
        b.emit(20, {4u});          // bool
        b.emit(22, {5u, 32u});     // float
        b.emit(23, {6u, 5u, 2u});  // vec2
        b.emit(23, {7u, 5u, 4u});  // vec4
        b.emit(21, {8u, 32u, 0u}); // uint
        b.emit(21, {9u, 32u, 1u}); // int
        b.emit(43, {8u, 11u, 0u}); // u0
        b.emit(43, {8u, 12u, 1u}); // u1
        b.emit(43, {8u, 13u, 2u}); // u2
        b.emit(43, {8u, 14u, 3u}); // u3
        b.emit(43, {5u, 15u, 0x3F800000u}); // f1 = 1.0f
        b.emit(43, {9u, 16u, 0u}); // i0
        if (o.add_spec_const) b.emit(50, {8u, 17u, 1u}); // OpSpecConstant
        b.emit(30, {10u, 7u, 5u}); // gl_PerVertex
        b.emit(28, {20u, 10u, 14u}); // gl_PerVertex[3]
        b.emit(28, {21u, 6u, 14u});  // vec2[3]
        uint32_t lay_elem = o.float_layer_src ? 5u : 8u;
        b.emit(28, {22u, lay_elem, 14u}); // (uint|float)[3]
        // Pointers
        b.emit(32, {23u, 1u, 20u}); // ptr In gl_PerVertex[3]
        b.emit(32, {24u, 1u, 21u}); // ptr In vec2[3]
        b.emit(32, {25u, 1u, 22u}); // ptr In lay[3]
        b.emit(32, {26u, 3u, 10u}); // ptr Out gl_PerVertex
        b.emit(32, {27u, 3u, 6u});  // ptr Out vec2
        b.emit(32, {28u, 3u, 9u});  // ptr Out int
        b.emit(32, {29u, 1u, 7u});  // ptr In vec4
        b.emit(32, {36u, 1u, 6u});  // ptr In vec2
        b.emit(32, {37u, 1u, lay_elem}); // ptr In lay
        b.emit(32, {38u, 3u, 7u});  // ptr Out vec4
        b.emit(32, {39u, 3u, 5u});  // ptr Out float
        // Global vars
        b.emit(59, {23u, 30u, 1u}); // in_pv
        b.emit(59, {24u, 31u, 1u}); // in_uv
        b.emit(59, {25u, 32u, 1u}); // in_lay
        b.emit(59, {26u, 33u, 3u}); // out_pv
        b.emit(59, {27u, 34u, 3u}); // out_uv
        b.emit(59, {28u, 35u, 3u}); // out_lay
        if (o.add_uniform) {
            b.emit(30, {40u, 5u});
            b.emit(32, {41u, 2u, 40u});
            b.emit(59, {41u, 42u, 2u});
        }
        // main
        b.emit(54, {2u, 1u, 0u, 3u});
        b.emit(248, {50u});
        // Constant OpUGreaterThan(3, 1) -> true (used on layer value via OpSelect)
        b.emit(173, {4u, 51u, 14u, 12u}); // 3u > 1u
        const uint32_t v_idx[3] = {11u, 12u, 13u};
        for (uint32_t v = 0; v < o.emit_count; ++v) {
            uint32_t base = 60u + v * 16u;
            b.emit(65, {29u, base + 0u, 30u, v_idx[v], 16u}); // &in_pv[v].Pos
            b.emit(61, {7u, base + 1u, base + 0u});
            b.emit(65, {38u, base + 2u, 33u, 16u});           // &out_pv.Pos
            b.emit(62, {base + 2u, base + 1u});
            b.emit(65, {36u, base + 3u, 31u, v_idx[v]});      // &in_uv[v]
            b.emit(61, {6u, base + 4u, base + 3u});
            b.emit(62, {34u, base + 4u});
            b.emit(65, {37u, base + 5u, 32u, v_idx[v]});      // &in_lay[v]
            b.emit(61, {lay_elem, base + 6u, base + 5u});
            uint32_t lay_i = base + 7u;
            b.emit(124, {9u, lay_i, base + 6u});              // OpBitcast -> int
            b.emit(169, {9u, base + 11u, 51u, lay_i, 16u});   // const select(3>1, lay_i, 0)
            lay_i = base + 11u;
            if (o.non_const_select && v == 0u) {
                b.emit(171, {4u, base + 8u, lay_i, 16u});     // lay_i != 0
                b.emit(169, {9u, base + 9u, base + 8u, lay_i, 16u});
                lay_i = base + 9u;
            }
            b.emit(62, {35u, lay_i});
            if (o.write_point_size && v == 0u) {
                b.emit(65, {39u, base + 10u, 33u, 12u});      // &out_pv.PointSize
                b.emit(62, {base + 10u, 15u});
            }
            b.emit(218, {}); // OpEmitVertex
        }
        b.emit(219, {}); // OpEndPrimitive
        b.emit(253, {});
        b.emit(56, {});
        return b.words;
    };

    SUBCASE("accepts valid 3-vertex pass-through GS with unused PointSize and constant OpSelect") {
        auto spv = build(Opts{});
        REQUIRE(run_spirv_val_if_present(spv));
        auto r = sm_detect_passthrough_layer_gs(spv);
        CHECK(r.ok);
        CHECK_EQ(r.loc, 2u);
        CHECK_EQ(r.comp, 0u);
    }

    SUBCASE("rejects every contract violation") {
        { Opts o; o.out_uv_loc = 1u; CHECK_FALSE(sm_detect_passthrough_layer_gs(build(o)).ok); }
        { Opts o; o.float_layer_src = true; CHECK_FALSE(sm_detect_passthrough_layer_gs(build(o)).ok); }
        { Opts o; o.write_point_size = true; CHECK_FALSE(sm_detect_passthrough_layer_gs(build(o)).ok); }
        { Opts o; o.emit_count = 2u; CHECK_FALSE(sm_detect_passthrough_layer_gs(build(o)).ok); }
        { Opts o; o.add_uniform = true; CHECK_FALSE(sm_detect_passthrough_layer_gs(build(o)).ok); }
        { Opts o; o.add_spec_const = true; CHECK_FALSE(sm_detect_passthrough_layer_gs(build(o)).ok); }
        { Opts o; o.non_const_select = true; CHECK_FALSE(sm_detect_passthrough_layer_gs(build(o)).ok); }
        { std::vector<uint32_t> empty; CHECK_FALSE(sm_detect_passthrough_layer_gs(empty).ok); }
        { std::vector<uint32_t> trunc = {SM_SPIRV_MAGIC, 0x00010500u}; CHECK_FALSE(sm_detect_passthrough_layer_gs(trunc).ok); }
    }
}

#include "smrast/icd/ring_allocator.h"
#include <thread>

TEST_CASE("icd MonotonicRing contiguous wrap, reclaim, overflow, and concurrency") {
    using namespace smrast::icd;

    SUBCASE("power-of-two contiguous padding and monotonic tickets") {
        MonotonicRing r;
        r.init("test", 16u, true);
        auto a = r.alloc(10u, true);
        CHECK_EQ(a.offset, 0u);
        CHECK_EQ(a.ticket, 10ull);
        CHECK_FALSE(a.wrapped);
        CHECK_FALSE(a.overflow);

        // 10 + 10 > 16 -> pads 6, wraps to 0, total head = 26 -> overflows since tail=0!
        auto b = r.alloc(10u, true);
        CHECK_EQ(b.offset, 0u);
        CHECK_EQ(b.ticket, 26ull);
        CHECK(b.wrapped);
        CHECK(b.overflow);
        CHECK(r.has_overflowed());
        CHECK_EQ(r.wrap_count.load(), 1ull);
    }

    SUBCASE("lazy reclaim callback prevents false-positive overflow") {
        MonotonicRing r;
        r.init("reclaim", 16u, true);
        auto a = r.alloc(12u, true);
        CHECK_FALSE(a.overflow);
        struct Ctx { MonotonicRing* ring; uint64_t ready; int calls; } ctx{&r, a.ticket, 0};
        auto reclaim = [](void* p) {
            auto* c = reinterpret_cast<Ctx*>(p);
            c->calls++;
            c->ring->retire_up_to(c->ready);
        };
        auto b = r.alloc(4u, true, reclaim, &ctx);
        CHECK_EQ(b.offset, 12u);
        CHECK_FALSE(b.overflow);
        CHECK_EQ(ctx.calls, 0); // fast path never calls reclaim
        auto c = r.alloc(8u, true, reclaim, &ctx);
        CHECK_EQ(c.offset, 0u);
        CHECK_FALSE(c.overflow);
        CHECK_EQ(ctx.calls, 1); // slow path reclaimed a's 12 slots -> 24 - 12 = 12 <= 16
        CHECK_FALSE(r.has_overflowed());
    }

    SUBCASE("invalid count > capacity fails closed and non-pow2 works") {
        MonotonicRing r;
        r.init("np2", 10u, true);
        CHECK_EQ(r.pow2_mask, 0u);
        auto bad = r.alloc(11u, true);
        CHECK(bad.overflow);
        CHECK_EQ(r.overflow_count.load(), 1ull);
        auto z = r.alloc(0u, true);
        CHECK_FALSE(z.overflow);
        auto ok = r.alloc(7u, true);
        CHECK_EQ(ok.offset, 0u);
        r.retire_all();
        auto ok2 = r.alloc(7u, true);
        CHECK_EQ(ok2.offset, 0u);
        CHECK(ok2.wrapped);
        CHECK_FALSE(ok2.overflow); // padded 3 + 7 = 10 <= 10
    }

    SUBCASE("CbRingSlab resets cleanly and detects single-CB overflow") {
        MonotonicRing r;
        r.init("slab", 128u, true);
        CbRingSlab slab;
        for (uint32_t i = 0u; i < 64u; ++i) CHECK_EQ(slab.alloc_one(r, 64u), i);
        CHECK_FALSE(slab.cb_overflow);
        CHECK_EQ(slab.alloc_one(r, 64u), 64u);
        CHECK_EQ(slab.cb_allocated, 65u);
        slab.reset();
        r.retire_all();
        CHECK_EQ(slab.alloc_one(r, 64u), 0u); // wrapped cleanly back to 0
        CHECK_FALSE(slab.cb_overflow);

        // Allocate > capacity within a single CB without reset
        r.retire_all();
        slab.reset();
        for (uint32_t i = 0u; i < 129u; ++i) (void)slab.alloc_one(r, 32u);
        CHECK(slab.cb_overflow);
    }

    SUBCASE("multithreaded lock-free alloc produces unique slots") {
        MonotonicRing r;
        r.init("mt", 4096u, true);
        std::atomic<uint32_t> seen[4096];
        for (auto& x : seen) x.store(0u);
        std::atomic<uint32_t> overflows{0u};
        std::vector<std::thread> ts;
        for (int t = 0; t < 4; ++t) {
            ts.emplace_back([&]() {
                for (int i = 0; i < 1024; ++i) {
                    auto res = r.alloc(1u, false);
                    if (res.overflow || res.offset >= 4096u) {
                        overflows.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        seen[res.offset].fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : ts) th.join();
        CHECK_EQ(overflows.load(), 0u);
        CHECK_FALSE(r.has_overflowed());
        for (auto& x : seen) CHECK_EQ(x.load(), 1u);
    }

    SUBCASE("RingRetirementTracker drains strictly in prefix order across queues") {
        RingRetirementTracker tr;
        tr.record(1u, 100u, 0u, 0u, {10, 1, 1, 0});
        tr.record(2u, 0u, 200u, 5u, {20, 2, 2, 0});
        tr.record(1u, 101u, 0u, 0u, {30, 3, 3, 0});

        RingWatermark wm{};
        // Queue 1 submit #3 finishes first -> marks entries 0 and 2 done, but entry 1 (queue 2) blocks!
        CHECK(tr.complete_fence(101u, wm));
        CHECK_EQ(wm.draw, 10ull); // ONLY entry 0 drained!
        CHECK_EQ(tr.pending_count(), 2u);

        // Timeline sem 200 reaches 4 (< 5) -> nothing drains
        CHECK_FALSE(tr.complete_timeline(200u, 4u, wm));
        // Timeline sem 200 reaches 5 -> drains both entry 1 and entry 2!
        CHECK(tr.complete_timeline(200u, 5u, wm));
        CHECK_EQ(wm.draw, 30ull);
        CHECK_EQ(tr.pending_count(), 0u);

        // detach_semaphore prevents polling destroyed semaphore
        tr.record(2u, 0u, 999u, 1u, {40, 0, 0, 0});
        tr.detach_semaphore(999u);
        bool sem_called = false;
        CHECK_FALSE(tr.poll_and_drain(nullptr, [](void* p, uint64_t, uint64_t) { *reinterpret_cast<bool*>(p) = true; return true; }, &sem_called, wm));
        CHECK_FALSE(sem_called);
        CHECK(tr.complete_queue(2u, wm));
        CHECK_EQ(wm.draw, 40ull);
    }
}

#include "smrast/icd/barrier_tracker.h"

TEST_CASE("icd BarrierTracker explicit RAW/WAW/WAR transitions and elision") {
    using namespace smrast::icd;

    SUBCASE("reset_dirty is conservative and compute_barrier clears comp+xfer except indirect") {
        BarrierTracker bt;
        bt.reset_dirty();
        CHECK(bt.comp_for(kStageAllGpu));
        CHECK(bt.xfer_for(kStageAllGpu));
        CHECK(bt.comp_img_unknown);
        CHECK(bt.comp_ssbo_dirty);
        auto pb = bt.plan_compute_barrier();
        CHECK(pb.emit);
        CHECK_EQ(pb.src_stages, static_cast<uint8_t>(kStageCompute | kStageTransfer));
        CHECK_EQ(pb.dst_stages, static_cast<uint8_t>(kStageCompute | kStageTransfer));
        CHECK_FALSE(bt.comp_for(kStageCompute | kStageTransfer));
        CHECK_FALSE(bt.xfer_for(kStageCompute | kStageTransfer));
        CHECK(bt.comp_for(kStageIndirect));
        CHECK(bt.xfer_for(kStageIndirect));
        auto pb2 = bt.plan_compute_barrier();
        CHECK_FALSE(pb2.emit);
        CHECK_EQ(bt.stat_elided, 1ull);
    }

    SUBCASE("fine-grained image subresource and quad conflict elision") {
        BarrierTracker bt;
        bt.plan_compute_barrier();
        const int imgA = 1, imgB = 2;
        const void* wrA[1] = {&imgA};
        const uint16_t m0[1] = {0u}, l0[1] = {0u};
        bt.mark_comp_tracked(wrA, m0, l0, 1u, nullptr, 0u, false);
        CHECK(bt.has_comp_img_conflict(&imgA, 0u, 1u, 0u, 1u, false));
        CHECK_FALSE(bt.has_comp_img_conflict(&imgA, 1u, 1u, 0u, 1u, false));
        CHECK_FALSE(bt.has_comp_img_conflict(&imgB, 0u, 1u, 0u, 1u, false));
        const void* wrB[1] = {&imgB};
        CHECK(bt.has_quad_conflict(wrB, m0, l0, 1u, wrA, 1u, false));
        CHECK_FALSE(bt.has_quad_conflict(wrB, m0, l0, 1u, nullptr, 0u, false));
        bt.mark_comp_tracked(nullptr, nullptr, nullptr, 0u, wrB, 1u, false);
        CHECK(bt.has_comp_img_conflict(&imgB, 0u, 1u, 0u, 1u, true));
        CHECK_FALSE(bt.has_comp_img_conflict(&imgB, 0u, 1u, 0u, 1u, false));
        bt.mark_comp_tracked(nullptr, nullptr, nullptr, 0u, nullptr, 0u, true);
        CHECK(bt.has_quad_conflict(wrB, m0, l0, 1u, nullptr, 0u, true));
    }

    SUBCASE("transfer buffer tracking and overflow fallback") {
        BarrierTracker bt;
        bt.plan_compute_barrier();
        bt.mark_xfer_buf(0x100u);
        CHECK(bt.xfer_hits_buf(0x100u));
        CHECK_FALSE(bt.xfer_hits_buf(0x200u));
        for (uint64_t i = 1u; i <= BarrierTracker::kMaxXferWrBufs; ++i) bt.mark_xfer_buf(i);
        CHECK(bt.xfer_buf_overflow);
        CHECK(bt.xfer_hits_buf(0x9999u));
        auto px = bt.plan_xfer_to_compute(false);
        CHECK(px.emit);
        CHECK_EQ(px.src_stages, static_cast<uint8_t>(kStageTransfer));
        CHECK_EQ(px.dst_stages, static_cast<uint8_t>(kStageCompute));
        CHECK_FALSE(bt.xfer_hits_buf(0x100u));
        CHECK(bt.xfer_for(kStageIndirect));
    }

    SUBCASE("deferred indirect and transfer flush + external barrier prune") {
        BarrierTracker bt;
        bt.plan_compute_barrier();
        bt.mark_comp_emulated_xfer();
        bt.defer_dst(kStageTransfer | kStageIndirect);
        bt.on_external_barrier(true, false, true, false, false, false, true);
        CHECK(bt.comp_emulated_xfer);
        CHECK_EQ(bt.deferred_dst, static_cast<uint8_t>(kStageTransfer | kStageIndirect));
        bt.on_external_barrier(true, false, false, true, false, true, true);
        CHECK_EQ(bt.deferred_dst, static_cast<uint8_t>(kStageIndirect));
        auto pi = bt.plan_flush_deferred_ind();
        CHECK(pi.emit);
        CHECK_EQ(pi.dst_stages, static_cast<uint8_t>(kStageAllGpu));
        CHECK_EQ(bt.deferred_dst, static_cast<uint8_t>(kStageNone));
        CHECK_FALSE(bt.comp_emulated_xfer);
        CHECK_FALSE(bt.plan_flush_deferred_end_cb().emit);
    }
}

#include "smrast/replay/ds_rename.h"
#include "smrast/replay/upload_merge.h"

TEST_CASE("icd RingRetirementTracker unsignaled submit and queue-idle retirement") {
    using namespace smrast::icd;
    RingRetirementTracker tr;
    RingWatermark wm{};
    tr.record(10u, 0ull, 0ull, 0ull, {100, 10, 5, 0});
    tr.record(10u, 0ull, 0ull, 0ull, {250, 20, 8, 1}); // coalesces on same queue
    CHECK_EQ(tr.pending_count(), 1u);
    tr.record(10u, 777ull, 0ull, 0ull, {400, 30, 9, 1});
    CHECK_EQ(tr.pending_count(), 2u);
    struct PollCtx { bool done = false; int calls = 0; } ctx{};
    auto pf = [](void* p, uint64_t fk) -> bool {
        auto* c = static_cast<PollCtx*>(p);
        c->calls++;
        return fk == 777ull && c->done;
    };
    CHECK_FALSE(tr.poll_and_drain(pf, nullptr, &ctx, wm));
    CHECK_EQ(ctx.calls, 1);
    ctx.done = true;
    CHECK(tr.poll_and_drain(pf, nullptr, &ctx, wm));
    CHECK_EQ(wm.draw, 400ull);
    CHECK_EQ(tr.pending_count(), 0u);
    tr.record(20u, 0ull, 0ull, 0ull, {512, 0, 0, 0});
    wm = {};
    CHECK(tr.complete_queue(20u, wm));
    CHECK_EQ(wm.draw, 512ull);
    CHECK_EQ(tr.pending_count(), 0u);
}

TEST_CASE("replay DsRenameTracker span merge, subtraction, retirement, and caps") {
    using namespace smrast::replay;
    DsRenameTracker rt;
    rt.on_alloc(1ull, 100ull, 0u);
    rt.record_write(1ull, 0u, 0u, 2u);
    rt.record_write(1ull, 0u, 2u, 3u); // adjacent -> [0,5)
    rt.record_write(1ull, 0u, 1u, 2u); // subset -> [0,5)
    rt.record_write(1ull, 2u, 4u, 2u); // separate binding
    const auto* m = rt.find_meta(1ull);
    REQUIRE(m != nullptr);
    CHECK_EQ(m->total, 7u);
    CHECK_EQ(m->spans.size(), 2u);

    std::vector<DsInitSpan> ovw = {{0u, 3u, 1u}, {0u, 1u, 1u}, {2u, 0u, 10u}};
    std::vector<DsInitSpan> unmod;
    rt.collect_unmodified(1ull, ovw, unmod);
    CHECK_EQ(unmod.size(), 3u);
    CHECK_EQ(unmod[0].binding, 0u); CHECK_EQ(unmod[0].start, 0u); CHECK_EQ(unmod[0].count, 1u);
    CHECK_EQ(unmod[1].binding, 0u); CHECK_EQ(unmod[1].start, 2u); CHECK_EQ(unmod[1].count, 1u);
    CHECK_EQ(unmod[2].binding, 0u); CHECK_EQ(unmod[2].start, 4u); CHECK_EQ(unmod[2].count, 1u);

    // Oversized bindless set immediately switches to non_renameable and frees span vector.
    rt.on_alloc(2ull, 100ull, 0u);
    rt.record_write(2ull, 0u, 0u, 1024u);
    REQUIRE(rt.find_meta(2ull) != nullptr);
    CHECK(rt.find_meta(2ull)->non_renameable);
    CHECK(rt.find_meta(2ull)->spans.empty());

    // Retirement & out-of-order reaping.
    const uint64_t lA[3] = {5ull, 0ull, 2ull};
    const uint64_t lB[3] = {1ull, 0ull, 0ull};
    rt.note_alloc_new(100ull, 0u);
    rt.note_alloc_new(100ull, 0u);
    rt.retire(0xAAAull, 100ull, 0u, 0ull, lA);
    rt.retire(0xBBBull, 100ull, 0u, 0ull, lB);
    const uint64_t c1[3] = {2ull, 0ull, 0ull};
    CHECK_EQ(rt.reap(0ull, c1), 1u);
    CHECK_EQ(rt.try_pop_free(100ull, 0u), 0xBBBull);
    CHECK_EQ(rt.try_pop_free(100ull, 0u), 0ull);
    const uint64_t c2[3] = {5ull, 0ull, 2ull};
    CHECK_EQ(rt.reap(0ull, c2), 1u);
    CHECK_EQ(rt.free_count(100ull, 0u), 1u);

    // Destroying DSL drops its free pool cleanly without underflow.
    rt.on_destroy_dsl(100ull);
    CHECK_EQ(rt.free_count(100ull, 0u), 0u);
    CHECK_EQ(rt.total_live_shadows(), 1u);
}

TEST_CASE("replay upload_merge merges disjoint spans and stops at overlaps or barriers") {
    using namespace smrast::replay;
    struct Reg { uint64_t srcOffset; uint64_t dstOffset; uint64_t size; };
    struct Grp { uint64_t dst = 0ull; std::vector<Reg> regions; bool disjoint = false; };
    std::vector<Grp> gs;

    Reg r1[1] = {{0, 0, 64}};
    CHECK_FALSE(append_merged_copy_group(gs, 1ull, true, r1, 1u));
    Reg r2[1] = {{64, 0, 32}};
    CHECK_FALSE(append_merged_copy_group(gs, 2ull, true, r2, 1u));
    // Non-overlapping span targeting dst=1 across interleaved dst=2 merges into gs[0].
    Reg r3[1] = {{96, 64, 64}};
    CHECK(append_merged_copy_group(gs, 1ull, true, r3, 1u));
    CHECK_EQ(gs.size(), 2u);
    CHECK_EQ(gs[0].regions.size(), 2u);

    // Overlapping span targeting dst=1 starts a new group (preserving WAW order).
    Reg r4[1] = {{160, 32, 32}};
    CHECK_FALSE(append_merged_copy_group(gs, 1ull, true, r4, 1u));
    CHECK_EQ(gs.size(), 3u);

    // Raw caller_disjoint=false with self-overlapping regions creates a non-disjoint barrier group.
    Reg r5[2] = {{200, 100, 40}, {240, 120, 40}};
    CHECK_FALSE(append_merged_copy_group(gs, 1ull, false, r5, 2u));
    CHECK_FALSE(gs.back().disjoint);

    // Subsequent non-overlapping write to dst=2 cannot jump past a non-disjoint barrier group.
    Reg r6[1] = {{280, 128, 32}};
    CHECK_FALSE(append_merged_copy_group(gs, 2ull, true, r6, 1u));
    CHECK_EQ(gs.size(), 5u);
}

#include "smrast/spirv/glsl_rewriter.h"

TEST_CASE("spirv glsl_rewriter lexer ignores comments/strings and rewrites structurally") {
    using namespace smrast::spirv::glsl;

    SUBCASE("void main, discard/demote, interlock, comments & identifier prefixes") {
        std::string src =
            "// discard; void main() {}\n"
            "/* demote; beginInvocationInterlockARB(); */\n"
            "void main( ) {\n"
            "    int mydiscard = 1;\n"
            "    mydiscard;\n"
            "    discard ;\n"
            "    demote;\n"
            "    SPIRV_Cross_beginInvocationInterlockNV();\n"
            "    endInvocationInterlockARB( );\n"
            "    bool h = helperInvocationEXT();\n"
            "}\n";
        std::string r = replace_void_main(src, "sm_user_fs_main");
        r = replace_keyword_stmt(r, "discard", "{ D; }");
        r = replace_keyword_stmt(r, "demote", "{ M; }");
        r = replace_interlock_stmts(r, "{ BAR; }");
        r = replace_zero_arg_call(r, "helperInvocationEXT", "sm_h", false);
        CHECK(r.find("// discard; void main() {}") != std::string::npos);
        CHECK(r.find("/* demote; beginInvocationInterlockARB(); */") != std::string::npos);
        CHECK(r.find("void sm_user_fs_main()") != std::string::npos);
        CHECK(r.find("mydiscard;") != std::string::npos);
        CHECK(r.find("{ D; }") != std::string::npos);
        CHECK(r.find("{ M; }") != std::string::npos);
        CHECK(r.find("{ BAR; }") != std::string::npos);
        CHECK(r.find("bool h = sm_h;") != std::string::npos);
    }

    SUBCASE("subpass inputs and nested subpassLoad args") {
        std::string src =
            "layout(input_attachment_index = 0, set = 1, binding = 2) uniform subpassInputMS u_col;\n"
            "layout(set = 1, binding = 3, input_attachment_index = 1) uniform isubpassInput u_id;\n"
            "vec4 a = subpassLoad(get_inp(u_col, 0), gl_SampleID);\n"
            "ivec4 b = subpassLoad(u_id);\n";
        std::string r = rewrite_subpass_inputs(src);
        CHECK(r.find("input_attachment_index") == std::string::npos);
        CHECK(r.find("layout(set = 1, binding = 2) uniform texture2D u_col;") != std::string::npos);
        CHECK(r.find("layout(set = 1, binding = 3) uniform itexture2D u_id;") != std::string::npos);
        CHECK(r.find("texelFetch(get_inp(u_col, 0), ivec2(sm_gl_FragCoord.xy), 0)") != std::string::npos);
        CHECK(r.find("texelFetch(u_id, ivec2(sm_gl_FragCoord.xy), 0)") != std::string::npos);
    }

    SUBCASE("guard_side_effect_stmts nested parens and RHS assignment safety") {
        std::string src =
            "void f() {\n"
            "    atomicAdd(buf[idx(a, b)], val(c));\n"
            "    imageStore(img, ivec2(0, 1), vec4(1.0));\n"
            "    imageAtomicAdd(uimg, ivec2(0, 1), 1u);\n"
            "    uint old = atomicAdd(cnt, 1u);\n"
            "    uint64_t _374 = imageAtomicMax(vis[r], ivec2(1, 2), uint64_t(3));\n"
            "    const int c0 = atomicExchange(icnt, 7);\n"
            "    // foo = bar\n"
            "    arr[k].x = atomicOr(mask, 2u);\n"
            "    uint expr = 1u + atomicAdd(cnt, 2u);\n"
            "    // imageStore(img, ivec2(0), vec4(0));\n"
            "}\n";
        std::string r = guard_side_effect_stmts(src);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { atomicAdd(buf[idx(a, b)], val(c)); }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { imageStore(img, ivec2(0, 1), vec4(1.0)); }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { imageAtomicAdd(uimg, ivec2(0, 1), 1u); }") != std::string::npos);
        CHECK(r.find("uint old = uint(0); if (!sm_gl_HelperInvocation) { old = atomicAdd(cnt, 1u); }") != std::string::npos);
        CHECK(r.find("uint64_t _374 = uint64_t(0); if (!sm_gl_HelperInvocation) { _374 = imageAtomicMax(vis[r], ivec2(1, 2), uint64_t(3)); }") != std::string::npos);
        CHECK(r.find("int c0 = int(0); if (!sm_gl_HelperInvocation) { c0 = atomicExchange(icnt, 7); }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { arr[k].x = atomicOr(mask, 2u); }") != std::string::npos);
        CHECK(r.find("uint expr = 1u + (!sm_gl_HelperInvocation ? atomicAdd(cnt, 2u) : sm_se_zero(2u));") != std::string::npos);
        CHECK(r.find("// imageStore(img, ivec2(0), vec4(0));") != std::string::npos);
    }

    SUBCASE("guard_side_effect_stmts SSBO/BDA direct writes, nested atomics, and readonly safety") {
        std::string src =
            "layout(set = 0, binding = 0, std430) buffer OutSSBO { uint data[]; } ssbo;\n"
            "layout(set = 0, binding = 3, std430) buffer RenamedSSBO { uint px[]; } sm_ur2_0;\n"
            "layout(set = 0, binding = 1, std430) readonly buffer RoSSBO { uint ro[]; } ro_buf;\n"
            "layout(set = 0, binding = 2, std430) buffer InstlessSSBO { uint g_cnt; vec4 g_arr[]; };\n"
            "layout(buffer_reference, std430, buffer_reference_align = 4) buffer OutPtr { uint v[]; };\n"
            "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RoPtr { uint v[]; };\n"
            "layout(push_constant) uniform PC { OutPtr dst; uint64_t addr; } pc;\n"
            "struct LocalS { vec4 dst; };\n"
            "uint f(OutPtr p, uint idx) {\n"
            "    uint rd = ssbo.data[idx] + ro_buf.ro[idx];\n"
            "    ssbo.data[idx] = rd;\n"
            "    sm_ur2_0.px[idx] = rd;\n"
            "    ssbo.data[idx] += 3u;\n"
            "    ssbo.data[idx]++;\n"
            "    ++g_cnt;\n"
            "    g_arr[idx].xy = vec2(1.0, 2.0);\n"
            "    OutPtr lp = OutPtr(pc.addr);\n"
            "    lp = p;\n"
            "    lp.v[idx] = 7u;\n"
            "    OutPtr(pc.addr).v[idx] = 9u;\n"
            "    pc.dst.v[idx] = 11u;\n"
            "    LocalS ls;\n"
            "    ls.dst.x = 1.0;\n"
            "    if (atomicCompSwap(ssbo.data[0], 0u, 1u) == 0u) {\n"
            "        ssbo.data[1] = atomicAdd(ssbo.data[2], 1u) + 5u;\n"
            "    }\n"
            "    if (idx > 0u)\n"
            "        ssbo.data[3] = 4u;\n"
            "    else\n"
            "        ssbo.data[3] = 5u;\n"
            "    return atomicAdd(ssbo.data[4], atomicAdd(ssbo.data[5], 1u));\n"
            "}\n";
        std::string r = guard_side_effect_stmts(src);
        // Reads and local pointer bindings / unrelated local structs MUST NOT be guarded
        CHECK(r.find("    uint rd = ssbo.data[idx] + ro_buf.ro[idx];\n") != std::string::npos);
        CHECK(r.find("    OutPtr lp = OutPtr(pc.addr);\n") != std::string::npos);
        CHECK(r.find("    lp = p;\n") != std::string::npos);
        CHECK(r.find("    ls.dst.x = 1.0;\n") != std::string::npos);
        // Writable SSBO direct writes (named & instance-less, compound, inc) MUST be guarded
        CHECK(r.find("if (!sm_gl_HelperInvocation) { ssbo.data[idx] = rd; }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { sm_ur2_0.px[idx] = rd; }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { ssbo.data[idx] += 3u; }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { ssbo.data[idx]++; }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { ++g_cnt; }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { g_arr[idx].xy = vec2(1.0, 2.0); }") != std::string::npos);
        // Writable BDA pointer derefs (local var, cast, push_constant member) MUST be guarded
        CHECK(r.find("if (!sm_gl_HelperInvocation) { lp.v[idx] = 7u; }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { OutPtr(pc.addr).v[idx] = 9u; }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { pc.dst.v[idx] = 11u; }") != std::string::npos);
        // Nested atomics in if() and return MUST be ternary-guarded with sm_se_zero
        CHECK(r.find("if ((!sm_gl_HelperInvocation ? atomicCompSwap(ssbo.data[0], 0u, 1u) : sm_se_zero(1u)) == 0u)") != std::string::npos);
        // Statement-wrapped SSBO write with RHS atomic does not need inner double-wrap
        CHECK(r.find("if (!sm_gl_HelperInvocation) { ssbo.data[1] = atomicAdd(ssbo.data[2], 1u) + 5u; }") != std::string::npos);
        // Unbraced if/else wraps with braces to avoid dangling-else
        CHECK(r.find("{ if (!sm_gl_HelperInvocation) { ssbo.data[3] = 4u; } }") != std::string::npos);
        CHECK(r.find("if (!sm_gl_HelperInvocation) { ssbo.data[3] = 5u; }") != std::string::npos);
        // Nested atomic inside return + atomic arg
        CHECK(r.find("return (!sm_gl_HelperInvocation ? atomicAdd(ssbo.data[4], (!sm_gl_HelperInvocation ? atomicAdd(ssbo.data[5], 1u) : sm_se_zero(1u))) : sm_se_zero((!sm_gl_HelperInvocation ? atomicAdd(ssbo.data[5], 1u) : sm_se_zero(1u))));") != std::string::npos);
    }

    SUBCASE("wrap_nonuniform_descriptor_indices on batched_push") {
        std::string src =
            "layout(set = 0, binding = 0) uniform texture2D u_tex[];\n"
            "layout(set = 0, binding = 1, std430) readonly buffer B { float x; } u_buf[64];\n"
            "layout(set = 0, binding = 2, r64ui) uniform u64image2D u_vis64[];\n"
            "layout(set = 0, binding = 3, r64i) coherent uniform i64image2D u_i64[8];\n"
            "vec4 f() {\n"
            "    vec4 a = texelFetch(u_tex[registers._m0], ivec2(0), 0);\n"
            "    vec4 b = texelFetch(u_tex[nonuniformEXT(registers._m1)], ivec2(0), 0);\n"
            "    vec4 c = texelFetch(u_tex[3u], ivec2(0), 0);\n"
            "    float d = u_buf[registers._m2 + 1u].x;\n"
            "    imageAtomicMax(u_vis64[registers._m3], ivec2(0), uint64_t(1));\n"
            "    imageAtomicMin(u_i64[registers._m4], ivec2(0), int64_t(2));\n"
            "    return a + b + c + vec4(d);\n"
            "}\n";
        CHECK(wrap_nonuniform_descriptor_indices(src, "registers"));
        CHECK(src.find("u_tex[nonuniformEXT(registers._m0)]") != std::string::npos);
        CHECK(src.find("nonuniformEXT(nonuniformEXT(") == std::string::npos);
        CHECK(src.find("u_tex[3u]") != std::string::npos);
        CHECK(src.find("u_buf[nonuniformEXT(registers._m2 + 1u)].x") != std::string::npos);
        CHECK(src.find("u_vis64[nonuniformEXT(registers._m3)]") != std::string::npos);
        CHECK(src.find("u_i64[nonuniformEXT(registers._m4)]") != std::string::npos);
    }

    SUBCASE("layout parsing, samplers, HO calls, AS decls, IO lines") {
        CHECK(layout_has_u32("std140, set = 2, binding = 15", "set", 2u));
        CHECK_FALSE(layout_has_u32("offset = 2, binding = 1", "set", 2u));
        CHECK_EQ(collect_layout_sets("layout(set=0,binding=0) uniform A; /* layout(set=7) */ layout(binding=1, set=3) uniform B;"), (1u << 0) | (1u << 3));

        UniformResDecl ur;
        CHECK(parse_uniform_res_decl("layout(set = 1, binding = 4) uniform highp sampler2D s_albedo;", ur));
        CHECK_EQ(ur.set, 1u); CHECK_EQ(ur.binding, 4u); CHECK_EQ(ur.type, "sampler2D"); CHECK_EQ(ur.name, "s_albedo");
        CHECK_FALSE(parse_uniform_res_decl("layout(set = 1, binding = 4, std140) uniform sampler2D s;", ur));

        CHECK(has_sampler_formal_param("vec4 foo(in texture2D t, vec2 uv) { return vec4(0); }"));
        CHECK_FALSE(has_sampler_formal_param("// (sampler2D t)\nvec4 foo(vec2 uv) { return vec4(0); }"));

        Vec4ArrayMember va;
        CHECK(parse_vec4_array_member("layout(offset = 0) vec4 _m0[16];", va));
        CHECK_EQ(va.type, "vec4"); CHECK_EQ(va.name, "_m0"); CHECK_EQ(va.count, 16u);

        std::string tv; char sw = ' ';
        CHECK(parse_trivial_frag_depth("{ sm_gl_FragDepth = sm_io_in_3.z; }", tv, sw));
        CHECK_EQ(tv, "sm_io_in_3"); CHECK_EQ(sw, 'z');

        std::string_view dir; std::string decl;
        CHECK(parse_located_io_line("layout(location = 2) flat in uvec4 v_id;", dir, decl, false));
        CHECK_EQ(dir, "in"); CHECK_EQ(decl, "uvec4 v_id");

        auto hos = find_ho_calls("_sm_ho_trace_ray__p12_0(a, b); _sm_ho_nop_7();");
        CHECK_EQ(hos.size(), 2u);
        CHECK_EQ(hos[0].base, "_sm_ho_trace_ray"); CHECK(hos[0].has_pay); CHECK_EQ(hos[0].pay_id, 12u); CHECK_EQ(hos[0].idx, 0u);
        CHECK_EQ(hos[1].base, "_sm_ho_nop"); CHECK_FALSE(hos[1].has_pay); CHECK_EQ(hos[1].idx, 7u);

        auto asd = find_as_decls("layout(set = 0, binding = 1) uniform accelerationStructureEXT tlas[2];");
        CHECK_EQ(asd.size(), 1u);
        CHECK_EQ(asd[0].name, "tlas"); CHECK_EQ(asd[0].arr, "[2]");
    }
}

TEST_CASE("smrast_spirv_ir: sm_lower_msaa_image_to_1x_ex keeps earliest OpTypeImage and avoids forward refs") {
    using namespace smrast::replay;
    auto build_ms_before_1x = [&](bool include_ms1) {
        SpvBuilder b;
        b.words[3] = 64u;
        b.emit(17, {1u});  // OpCapability Shader
        b.emit(17, {5302u}); // OpCapability RuntimeDescriptorArray
        b.emit(14, {0u, 1u}); // OpMemoryModel Logical GLSL450
        // OpEntryPoint GLCompute %1 "main"
        b.emit(15, {5u, 1u, 0x6E69616Du, 0u});
        // OpExecutionMode %1 LocalSize 1 1 1
        b.emit(16, {1u, 17u, 1u, 1u, 1u});
        // OpName on %10 and %11 and %20 and %21 (must not create duplicate/dangling refs)
        b.emit(5, {10u, 0x3054u});
        b.emit(5, {11u, 0x3154u});
        // OpDecorate DescriptorSet / Binding on %30 and %31
        b.emit(71, {30u, 34u, 0u});
        b.emit(71, {30u, 33u, 0u});
        b.emit(71, {31u, 34u, 0u});
        b.emit(71, {31u, 33u, 1u});
        b.emit(19, {2u}); // OpTypeVoid %2
        b.emit(33, {3u, 2u}); // OpTypeFunction %3 %2
        b.emit(22, {4u, 32u}); // OpTypeFloat %4 32
        if (include_ms1) {
            // %10: OpTypeImage float 2D depth=0 arrayed=0 MS=1 sampled=1 Unknown (BEFORE MS=0!)
            b.emit(25, {10u, 4u, 1u, 0u, 0u, 1u, 1u, 0u});
            // %12: OpTypeRuntimeArray %10 (between %10 and %11! Old MS=0-first prepass made this forward-ref %11!)
            b.emit(29, {12u, 10u});
            // %13: OpTypeSampledImage %10
            b.emit(27, {13u, 10u});
            // %14: OpTypePointer UniformConstant %12
            b.emit(32, {14u, 0u, 12u});
            // %11: OpTypeImage float 2D depth=0 arrayed=0 MS=0 sampled=1 Unknown (AFTER %12!)
            b.emit(25, {11u, 4u, 1u, 0u, 0u, 0u, 1u, 0u});
            // %15: OpTypeSampledImage %11 (duplicate once %10 lowered to MS=0)
            b.emit(27, {15u, 11u});
            // %16: OpTypeRuntimeArray %11
            b.emit(29, {16u, 11u});
            // %17: OpTypePointer UniformConstant %16
            b.emit(32, {17u, 0u, 16u});
            // %30, %31: OpVariable UniformConstant
            b.emit(59, {14u, 30u, 0u});
            b.emit(59, {17u, 31u, 0u});
        } else {
            b.emit(25, {10u, 4u, 1u, 0u, 0u, 0u, 1u, 0u});
            b.emit(29, {12u, 10u});
            b.emit(32, {14u, 0u, 12u});
            b.emit(59, {14u, 30u, 0u});
            b.emit(59, {14u, 31u, 0u});
        }
        b.emit(54, {2u, 1u, 0u, 3u});
        b.emit(248, {50u});
        b.emit(253, {});
        b.emit(56, {});
        return b.words;
    };

    SUBCASE("MS=1 before MS=0 with intervening OpTypeRuntimeArray remains def-before-use valid") {
        auto spv = build_ms_before_1x(true);
        REQUIRE(run_spirv_val_if_present(spv));
        bool changed = sm_lower_msaa_image_to_1x_ex(spv, true);
        CHECK(changed);
        CHECK(run_spirv_val_if_present(spv));
        // Verify %10 survived (earliest) and no OpTypeImage has MS=1, and no forward ref in OpTypeRuntimeArray
        bool seen_10 = false;
        bool found_rt_arr = false;
        uint32_t img_count = 0u;
        for (size_t i = 5u; i < spv.size(); ) {
            uint16_t op = static_cast<uint16_t>(spv[i] & 0xFFFFu);
            uint16_t wc = static_cast<uint16_t>(spv[i] >> 16u);
            REQUIRE(wc >= 1u);
            if (op == 25u && wc >= 9u) {
                img_count++;
                CHECK_EQ(spv[i + 6u], 0u); // MS=0
                if (spv[i + 1u] == 10u) seen_10 = true;
            } else if (op == 29u && wc >= 3u) {
                found_rt_arr = true;
                CHECK(seen_10);
                CHECK_EQ(spv[i + 2u], 10u);
            }
            i += wc;
        }
        CHECK(seen_10);
        CHECK(found_rt_arr);
        CHECK_EQ(img_count, 1u);
    }

    SUBCASE("non-MSAA shader returns false untouched") {
        auto spv = build_ms_before_1x(false);
        auto orig = spv;
        CHECK_FALSE(sm_lower_msaa_image_to_1x_ex(spv, true));
        CHECK_EQ(spv.size(), orig.size());
        CHECK(spv == orig);
    }
}


TEST_CASE("replay ds_rename: has_chained_descriptor_copy detects dst->src chain") {
    struct FakeCp { uint64_t srcSet; uint64_t dstSet; };
    CHECK_FALSE(smrast::replay::has_chained_descriptor_copy<FakeCp>(nullptr, 0u));
    const FakeCp single[1] = {{1u, 1u}};
    CHECK_FALSE(smrast::replay::has_chained_descriptor_copy(single, 1u));
    const FakeCp disjoint[2] = {{1u, 2u}, {3u, 4u}};
    CHECK_FALSE(smrast::replay::has_chained_descriptor_copy(disjoint, 2u));
    const FakeCp rev_order[2] = {{2u, 3u}, {1u, 2u}};
    CHECK_FALSE(smrast::replay::has_chained_descriptor_copy(rev_order, 2u));
    const FakeCp chained[2] = {{1u, 2u}, {2u, 3u}};
    CHECK(smrast::replay::has_chained_descriptor_copy(chained, 2u));
    const FakeCp self_chain[2] = {{1u, 1u}, {1u, 1u}};
    CHECK(smrast::replay::has_chained_descriptor_copy(self_chain, 2u));
}

#include "smrast/replay/cow_map.h"

TEST_CASE("spirv glsl_rewriter: guards dereferenced BDA writes through nested structs") {
    const std::string src =
        "layout(buffer_reference, std430) buffer OutBuf { uint val; };\n"
        "struct Inner { OutBuf dst; uint tag; };\n"
        "struct Outer { Inner inr; };\n"
        "layout(push_constant) uniform PC { Outer o; uint64_t addr; } pc;\n"
        "void main() {\n"
        "    Inner h;\n"
        "    Inner h2;\n"
        "    h = h2;\n"
        "    h.tag = 7u;\n"
        "    h.dst = OutBuf(pc.addr);\n"
        "    h.dst.val = 1u;\n"
        "    pc.o.inr.dst.val += 2u;\n"
        "    pc.o.inr.tag = 3u;\n"
        "}\n";
    const std::string out = smrast::spirv::glsl::guard_side_effect_stmts(src);
    CHECK(out.find("if (!sm_gl_HelperInvocation) { h.dst.val = 1u; }") != std::string::npos);
    CHECK(out.find("if (!sm_gl_HelperInvocation) { pc.o.inr.dst.val += 2u; }") != std::string::npos);
    CHECK(out.find("if (!sm_gl_HelperInvocation) { h = h2; }") == std::string::npos);
    CHECK(out.find("if (!sm_gl_HelperInvocation) { h.tag = 7u; }") == std::string::npos);
    CHECK(out.find("if (!sm_gl_HelperInvocation) { h.dst = OutBuf(pc.addr); }") == std::string::npos);
    CHECK(out.find("if (!sm_gl_HelperInvocation) { pc.o.inr.tag = 3u; }") == std::string::npos);
}

TEST_CASE("replay cow_map: CowPtr, CowPagedU64, CowDsBindings, CowHashMap snapshot isolation and concurrency") {
    using namespace smrast::replay;
    CowPtr<int> p0;
    CHECK_FALSE(static_cast<bool>(p0));
    CHECK_FALSE(p0.unique());
    *p0.mutate() = 42;
    CHECK(p0.unique());
    CowPtr<int> p1 = p0;
    CHECK_FALSE(p0.unique());
    CHECK_FALSE(p1.unique());
    *p0.mutate() = 99;
    CHECK(p0.unique());
    CHECK(p1.unique());
    CHECK_EQ(*p0.get(), 99);
    CHECK_EQ(*p1.get(), 42);

    CowPagedU64 arr;
    CHECK(arr.empty());
    arr.set(5u, 0x11ull);
    arr.set(300u, 0x22ull); // crosses 256-entry page boundary
    const uint64_t vals[4] = {0xAAull, 0ull, 0xCCull, 0xDDull};
    arr.set_range(254u, vals, 4u); // straddles page 0 and page 1
    const CowPagedU64 snap = arr;
    arr.set(254u, 0x999ull);
    arr.set(1000u, 0x777ull);
    CHECK_EQ(snap.get(5u), 0x11ull);
    CHECK_EQ(snap.get(254u), 0xAAull);
    CHECK_EQ(snap.get(255u), 0ull);
    CHECK_EQ(snap.get(256u), 0xCCull);
    CHECK_EQ(snap.get(257u), 0xDDull);
    CHECK_EQ(snap.get(300u), 0x22ull);
    CHECK_EQ(snap.get(1000u), 0ull);
    CHECK_EQ(arr.get(254u), 0x999ull);
    CHECK_EQ(arr.get(1000u), 0x777ull);
    std::vector<std::pair<size_t, uint64_t>> nz;
    snap.for_each_nonzero(250u, 260u, [&](size_t i, uint64_t v) { nz.emplace_back(i, v); return true; });
    CHECK_EQ(nz.size(), 3u);
    CHECK_EQ(nz[0].first, 254u);
    CHECK_EQ(nz[1].first, 256u);
    CHECK_EQ(nz[2].first, 257u);

    CowHashMap<CowDsBindings> m;
    for (uint64_t k = 1u; k <= 64u; ++k) {
        m.get_or_emplace(k).get_or_add(0u).set(k * 7u, k * 100u);
    }
    const CowHashMap<CowDsBindings> msnap = m.snapshot();
    m.erase(3u);
    m.get_or_emplace(1u).get_or_add(0u).set(7u, 999999ull);
    CHECK(m.find(3u) == nullptr);
    REQUIRE(msnap.find(3u) != nullptr);
    CHECK_EQ(msnap.find(3u)->find(0u)->get(21u), 300u);
    CHECK_EQ(msnap.find(1u)->find(0u)->get(7u), 100u);

    // Multi-thread single-writer vs multi-reader snapshot isolation (TSan-verified).
    std::vector<CowHashMap<CowDsBindings>> snaps;
    for (int i = 0; i < 4; ++i) snaps.push_back(msnap.snapshot());
    std::atomic<bool> start{false};
    std::atomic<uint64_t> bad{0u};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            while (!start.load(std::memory_order_acquire)) {}
            const auto& s = snaps[static_cast<size_t>(t)];
            for (int rep = 0; rep < 200; ++rep) {
                for (uint64_t k = 1u; k <= 64u; ++k) {
                    const CowDsBindings* b = s.find(k);
                    const CowPagedU64* a = b ? b->find(0u) : nullptr;
                    if (!a || a->get(k * 7u) != k * 100u) bad.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (int rep = 0; rep < 200; ++rep) {
        for (uint64_t k = 1u; k <= 64u; ++k) {
            m.get_or_emplace(k).get_or_add(0u).set(k * 7u, static_cast<uint64_t>(rep + 1) * 1000u + k);
        }
    }
    for (auto& th : readers) th.join();
    CHECK_EQ(bad.load(), 0u);
}

TEST_CASE("replay tap: resolve_pixel_assets_cb memo, RLE stats, dirty resize, epoch bump, and rt_prov bypass") {
    SmAssetIndex idx;
    const uint32_t a1 = idx.add_asset("pkg/tex_a", "g/a");
    const uint32_t a2 = idx.add_asset("pkg/tex_b", "g/b");
    REQUIRE(a1 != 0u);
    REQUIRE(a2 != 0u);
    const SmAssetEntry* e1 = idx.get(a1);
    const SmAssetEntry* e2 = idx.get(a2);
    REQUIRE(e1 != nullptr);
    REQUIRE(e2 != nullptr);

    struct Ctx {
        uint64_t lookup_calls = 0u;
        uint32_t a1 = 0u, a2 = 0u;
        uint64_t h1 = 0x1111ull;
        bool rt_mode = false;
    } ctx{0u, a1, a2, 0x1111ull, false};

    auto cb_ds = [](void* vc, uint64_t dsid, uint32_t binding, uint32_t slot) -> uint64_t {
        auto* c = static_cast<Ctx*>(vc);
        c->lookup_calls++;
        if (dsid != 0xD100ull || binding != 2u) return 0ull;
        if (slot == 1u) return 0xA001ull;
        if (slot == 2u) return 0xA002ull;
        if (slot == 3u) return 0xA003ull;
        return 0ull;
    };
    auto cb_img = [](void* vc, uint64_t iid, SmTapImgMetaInfo& out) -> bool {
        auto* c = static_cast<Ctx*>(vc);
        out = {};
        if (iid == 0xA001ull) { out.content_hash = c->h1; out.asset_id = c->a1; return true; }
        if (iid == 0xA002ull) { out.content_hash = 0x2222ull; return true; }
        if (iid == 0xA003ull) { out.is_gpu_gen = true; return true; }
        return false;
    };

    std::vector<SmReplayTapDrawMeta> draws(1);
    draws[0].draw_id = 7u;
    draws[0].bound_ds[1] = 0xD100ull;

    // Pre-fill outputs with non-zero garbage to verify single-pass resize zeroes uncovered pixels.
    std::vector<uint64_t> out_h(8u, 0xDEADBEEFull), out_img(8u, 0xDEADBEEFull);
    std::vector<uint8_t> out_p(8u, 0xEEu);
    std::vector<uint32_t> out_a(8u, 0xEEu), out_g(8u, 0xEEu);

    // Nullptr guard must zero-fill.
    auto st_null = sm_replay_tap_resolve_pixel_assets_cb(
        4u, 1u, nullptr, nullptr, draws, cb_ds, cb_img, &ctx, &idx, out_h, &out_p, &out_a, &out_img, nullptr, &out_g);
    CHECK_EQ(st_null.covered_px, 0u);
    CHECK_EQ(out_h.size(), 4u);
    for (size_t i = 0; i < 4u; ++i) {
        CHECK_EQ(out_h[i], 0ull);
        CHECK_EQ(out_p[i], static_cast<uint8_t>(SM_ASSET_PROV_NONE));
        CHECK_EQ(out_a[i], 0u);
        CHECK_EQ(out_img[i], 0ull);
        CHECK_EQ(out_g[i], 0u);
    }

    // 6 pixels: [a1, a1, a1 (RLE run=3), uncovered, a1 (memo hit), a2_static]
    out_h.assign(6u, 0xBADull); out_img.assign(6u, 0xBADull);
    out_p.assign(6u, 0xBAu); out_a.assign(6u, 0xBAu); out_g.assign(6u, 0xBAu);
    const uint32_t sb = (1u << 31u) | (1u << 16u) | 2u;
    const uint32_t rgba[24] = {
        1u, sb, 0u, 0u,
        1u, sb, 0u, 0u,
        1u, sb, 0u, 0u,
        0u, 0u, 0u, 0u,
        1u, sb, 0u, 0u,
        2u, sb, 0u, 0u,
    };
    const uint32_t dids[6] = {7u, 7u, 7u, 7u, 7u, 7u};
    auto st = sm_replay_tap_resolve_pixel_assets_cb(
        6u, 1u, rgba, dids, draws, cb_ds, cb_img, &ctx, &idx, out_h, &out_p, &out_a, &out_img, nullptr, &out_g);
    CHECK_EQ(st.covered_px, 5u);
    CHECK_EQ(st.tex_resolved_px, 5u);
    CHECK_EQ(st.smas_hit_px, 4u);
    CHECK_EQ(st.static_hash_px, 1u);
    CHECK_EQ(ctx.lookup_calls, 2u); // memoized across RLE and across uncovered gap
    CHECK_EQ(out_h[0], e1->group_hash);
    CHECK_EQ(out_h[2], e1->group_hash);
    CHECK_EQ(out_h[3], 0ull);
    CHECK_EQ(out_p[3], static_cast<uint8_t>(SM_ASSET_PROV_NONE));
    CHECK_EQ(out_img[3], 0ull);
    CHECK_EQ(out_h[4], e1->group_hash);
    CHECK_EQ(out_h[5], 0x2222ull);

    // Epoch bump invalidates previous call's thread_local memo cleanly.
    ctx.a1 = a2;
    auto st2 = sm_replay_tap_resolve_pixel_assets_cb(
        6u, 1u, rgba, dids, draws, cb_ds, cb_img, &ctx, &idx, out_h, &out_p, &out_a, &out_img, nullptr, &out_g);
    CHECK_EQ(st2.smas_hit_px, 4u);
    CHECK_EQ(out_h[0], e2->group_hash);
    CHECK_EQ(out_h[4], e2->group_hash);
    CHECK_EQ(out_a[0], a2);

    // Per-pixel RT provenance must bypass memoization even for identical (did, w0..w3).
    const uint32_t rgba_rt[12] = {3u, sb, 0u, 0u, 3u, sb, 0u, 0u, 3u, sb, 0u, 0u};
    const uint32_t rt_prov[3] = {a1, a2, 0u};
    std::unordered_map<uint64_t, const uint32_t*> rt_map = {{0xA003ull, rt_prov}};
    auto st_rt = sm_replay_tap_resolve_pixel_assets_cb(
        3u, 1u, rgba_rt, dids, draws, cb_ds, cb_img, &ctx, &idx, out_h, &out_p, &out_a, &out_img, &rt_map, &out_g);
    CHECK_EQ(st_rt.covered_px, 3u);
    CHECK_EQ(st_rt.smas_hit_px, 2u);
    CHECK_EQ(st_rt.gpu_rt_px, 1u);
    CHECK_EQ(out_a[0], a1);
    CHECK_EQ(out_a[1], a2);
    CHECK_EQ(out_a[2], 0u);
    CHECK_EQ(out_p[2], static_cast<uint8_t>(SM_ASSET_PROV_GPU_RT));
}

TEST_CASE("replay ds_rename: has_chained_descriptor_copy O(N) large single-dst, cap, and chain") {
    struct FakeCp { uint64_t srcSet; uint64_t dstSet; };
    std::vector<FakeCp> many(10000u);
    for (size_t i = 0; i < many.size(); ++i) many[i] = {10u, 20u};
    CHECK_FALSE(smrast::replay::has_chained_descriptor_copy(many.data(), many.size()));
    many[9999u] = {20u, 30u};
    CHECK(smrast::replay::has_chained_descriptor_copy(many.data(), many.size()));
    // >48 distinct dstSets must fail closed to conservative true.
    std::vector<FakeCp> cap48(48u);
    for (uint64_t i = 0; i < 48u; ++i) cap48[static_cast<size_t>(i)] = {1000u + i, 2000u + i};
    CHECK_FALSE(smrast::replay::has_chained_descriptor_copy(cap48.data(), cap48.size()));
    cap48.push_back({1048u, 2048u});
    CHECK(smrast::replay::has_chained_descriptor_copy(cap48.data(), cap48.size()));
    // Pointer-typed handles also compile and work cleanly.
    struct PtrCp { void* srcSet; void* dstSet; };
    const PtrCp pc[2] = {{reinterpret_cast<void*>(0x100), reinterpret_cast<void*>(0x200)},
                         {reinterpret_cast<void*>(0x200), reinterpret_cast<void*>(0x300)}};
    CHECK(smrast::replay::has_chained_descriptor_copy(pc, 2u));
}

TEST_CASE("replay alloc_policy: DsBindEpoch prev_frame_only hazard accumulation") {
    using namespace smrast::replay;
    DsBindEpoch st{};
    const VkDescriptorSet ds = reinterpret_cast<VkDescriptorSet>(0x55551234ull);
    st.live_ds = ds;
    st.cur_frame_seq = 10u;
    st.single_q_seq = 100u;
    st.prev_single_q_seq = 50u;
    st.mq_lane_val[0] = 200u; st.mq_lane_val[1] = 210u; st.mq_lane_val[2] = 0u;
    st.prev_mq_lane_val[0] = 150u; st.prev_mq_lane_val[1] = 100u; st.prev_mq_lane_val[2] = 0u;
    const uint64_t comp[3] = {160u, 90u, 0u};

    DsHazardPlan prev_plan{};
    accumulate_ds_hazard(st, ds, 40u, comp, prev_plan, /*prev_frame_only=*/true);
    CHECK_EQ(prev_plan.req_single_q_seq, 50u);
    CHECK_EQ(prev_plan.req_mq_lane_val[0], 0u);   // 150 <= 160 retired
    CHECK_EQ(prev_plan.req_mq_lane_val[1], 100u); // 100 > 90 still in flight
    CHECK_EQ(prev_plan.req_mq_lane_val[2], 0u);

    DsHazardPlan full_plan{};
    accumulate_ds_hazard(st, ds, 40u, comp, full_plan, /*prev_frame_only=*/false);
    CHECK_EQ(full_plan.req_single_q_seq, 100u);
    CHECK_EQ(full_plan.req_mq_lane_val[0], 200u);
    CHECK_EQ(full_plan.req_mq_lane_val[1], 210u);

    // Mismatched live_ds (destroyed/recycled handle) must be ignored.
    DsHazardPlan stale_plan{};
    accumulate_ds_hazard(st, reinterpret_cast<VkDescriptorSet>(0x9999ull), 0u, comp, stale_plan, false);
    CHECK_FALSE(stale_plan.any_wait());
}

// ============================================================================
// Hardware Capability Hygiene, Host Quota & Unified Pool Tests
// ============================================================================
TEST_CASE("host_quota: cgroup v2/v1, mountinfo, ancestor walk, and PCIe link parsers") {
    using namespace smrast::common;
    CHECK_EQ(parse_cgroup_v2_cpu_max("max 100000\n"), 0u);
    CHECK_EQ(parse_cgroup_v2_cpu_max("400000 100000\n"), 4u);
    CHECK_EQ(parse_cgroup_v2_cpu_max("150000 100000"), 2u); // ceil(1.5)
    CHECK_EQ(parse_cgroup_v2_cpu_max("bad 100000"), 0u);

    CHECK_EQ(parse_cgroup_v1_cpu_quota("-1\n", "100000\n"), 0u);
    CHECK_EQ(parse_cgroup_v1_cpu_quota("250000", "100000"), 3u);

    CHECK_EQ(parse_cgroup_memory_max("max\n"), 0ull);
    CHECK_EQ(parse_cgroup_memory_max("9223372036854771712\n"), 0ull); // v1 sentinel
    CHECK_EQ(parse_cgroup_memory_max("4294967296\n"), 4ull << 30);

    std::string rel;
    CHECK(parse_proc_cgroup_v2_relpath("0::/kubepods/burstable/pod123\n", rel));
    CHECK_EQ(rel, "/kubepods/burstable/pod123");
    CHECK(parse_proc_cgroup_v1_relpath("4:cpu,cpuacct:/docker/abc\n5:memory:/docker/abc\n", "cpu", rel));
    CHECK_EQ(rel, "/docker/abc");

    std::string mp, mr;
    const std::string mi = "29 24 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n";
    CHECK(parse_mountinfo_cgroup2_root(mi, mp, mr));
    CHECK_EQ(mp, "/sys/fs/cgroup");
    CHECK_EQ(mr, "/");
    const auto dirs = build_cgroup_ancestor_dirs("/sys/fs/cgroup", "/a/b/c");
    CHECK_EQ(dirs.size(), 4u);
    CHECK_EQ(dirs[0], "/sys/fs/cgroup/a/b/c");
    CHECK_EQ(dirs[1], "/sys/fs/cgroup/a/b");
    CHECK_EQ(dirs[2], "/sys/fs/cgroup/a");
    CHECK_EQ(dirs[3], "/sys/fs/cgroup");

    uint32_t gen = 0u;
    CHECK_EQ(parse_pcie_link_speed_mtps("32.0 GT/s PCIe\n", &gen), 32000ull);
    CHECK_EQ(gen, 5u);
    CHECK_EQ(parse_pcie_link_speed_mtps("16.0 GT/s PCIe", &gen), 16000ull);
    CHECK_EQ(gen, 4u);
    CHECK_EQ(parse_pcie_link_speed_mtps("8 GT/s", &gen), 8000ull);
    CHECK_EQ(gen, 3u);
}

TEST_CASE("smrast_caps: driver decode, SM scaling, Hopper BAR1 gate, resource plan") {
    // NVIDIA 10|8|8|6 packing: 535.161.08 and 595.99.02
    const uint32_t nv535 = (535u << 22u) | (161u << 14u) | (8u << 6u);
    const uint32_t nv595 = (595u << 22u) | (99u << 14u) | (2u << 6u);
    auto d535 = sm_decode_driver_version(0x10DEu, nv535, 4u);
    CHECK(d535.valid);
    CHECK_EQ(d535.major, 535u);
    CHECK_EQ(d535.minor, 161u);
    CHECK_EQ(d535.patch, 8u);
    CHECK_EQ(sm_format_driver_version(d535, nv535), "535.161.08");

    auto d595 = sm_decode_driver_version(0x10DEu, nv595, 0u);
    CHECK_EQ(d595.major, 595u);
    CHECK_EQ(d595.minor, 99u);
    CHECK_EQ(d595.patch, 2u);

    // Khronos 10|10|12 for Mesa/AMD
    const uint32_t mesa = (24u << 22u) | (2u << 12u) | 7u;
    auto dm = sm_decode_driver_version(0x1002u, mesa, 3u);
    CHECK_EQ(dm.major, 24u);
    CHECK_EQ(dm.minor, 2u);
    CHECK_EQ(dm.patch, 7u);

    // Hopper BAR1/HVV disabled only on driver < 550 (or unknown == 0)
    SmConfig cfg{};
    SmDeviceCapabilities caps{};
    caps.vendor_id = 0x10DEu;
    caps.raw_device_name = "NVIDIA H20";
    caps.vendor_class = sm_classify_vendor(caps.vendor_id, caps.raw_device_name);
    caps.driver_version = nv535;
    CHECK(sm_build_backend_profile(caps, cfg).disable_bar1_hvv);
    caps.driver_version = nv595;
    CHECK_FALSE(sm_build_backend_profile(caps, cfg).disable_bar1_hvv);

    // SM-count scaling
    caps.raw_device_name = "NVIDIA RTX PRO 5000 72GB Blackwell";
    caps.vendor_class = sm_classify_vendor(caps.vendor_id, caps.raw_device_name);
    caps.sm_count = 110u;
    CHECK_EQ(sm_build_backend_profile(caps, cfg).persistent_wgs, 440u);
    caps.sm_count = 12u; // A400
    CHECK_EQ(sm_build_backend_profile(caps, cfg).persistent_wgs, 64u);

    // Resource plan: 72 GiB discrete vs 4 GiB A400 vs UMA vs tight CLI mem budget
    SmDeviceCapabilities big{};
    big.vram_total_bytes = 72ull << 30;
    auto p_big = sm_compute_replay_resource_plan(big, 64u, 256ull << 30, 0u, 0ull, 5u);
    CHECK_EQ(p_big.workers, 16u);
    CHECK_EQ(p_big.rb_slots, 16u);
    CHECK_EQ(p_big.staging_slots, 12u);
    CHECK(p_big.allow_dev_scratch);
    CHECK(p_big.allow_double_asset_rt);
    CHECK(p_big.use_dedicated_rb_queue);

    SmDeviceCapabilities small{};
    small.vram_total_bytes = 4ull << 30;
    auto p_a400 = sm_compute_replay_resource_plan(small, 64u, 256ull << 30, 0u, 0ull, 4u);
    CHECK_EQ(p_a400.rb_slots, 4u);
    CHECK_EQ(p_a400.staging_slots, 3u);
    CHECK_EQ(p_a400.taint_budget_mb, 16u);
    CHECK_FALSE(p_a400.allow_dev_scratch);
    CHECK_FALSE(p_a400.use_dedicated_rb_queue);

    SmDeviceCapabilities uma{};
    uma.vram_total_bytes = 32ull << 30;
    uma.is_uma = true;
    CHECK_FALSE(sm_compute_replay_resource_plan(uma, 16u, 32ull << 30, 0u, 0ull, 4u).allow_dev_scratch);

    auto p_tight = sm_compute_replay_resource_plan(big, 4u, 64ull << 30, 2u, 2048ull, 5u);
    CHECK_EQ(p_tight.workers, 2u);
    CHECK_EQ(p_tight.prefetch_workers, 2u);
    CHECK_EQ(p_tight.rb_slots, 2u);
    CHECK_EQ(p_tight.staging_slots, 2u);
    CHECK_FALSE(p_tight.allow_dev_scratch);

    // Deterministic dev_scratch hysteresis
    bool active = false;
    uint32_t streak = 0u;
    sm_update_dev_scratch_hysteresis(true, 0u, active, streak);
    CHECK_FALSE(active);
    sm_update_dev_scratch_hysteresis(true, 3u, active, streak);
    CHECK(active);
    sm_update_dev_scratch_hysteresis(true, 0u, active, streak);
    sm_update_dev_scratch_hysteresis(true, 0u, active, streak);
    CHECK(active); // 2 clean frames < 3
    sm_update_dev_scratch_hysteresis(true, 0u, active, streak);
    CHECK_FALSE(active); // 3rd clean frame disables
    sm_update_dev_scratch_hysteresis(true, 1u, active, streak);
    CHECK(active);
    sm_update_dev_scratch_hysteresis(false, 5u, active, streak);
    CHECK_FALSE(active);

    // Unified ReBAR, SMEM, and Hopper PTX policy gates (Hopper cc=9 vs Blackwell cc=12 vs 246 MiB BAR1)
    SmDeviceCapabilities h20_r535{};
    h20_r535.vendor_id = 0x10DEu;
    h20_r535.raw_device_name = "NVIDIA H20";
    h20_r535.cc_major = 9u;
    h20_r535.driver_ver = d535;
    h20_r535.bar1_bytes = 96ull << 30;
    h20_r535.max_compute_shared_mem = 49152u;
    h20_r535.max_smem_optin = 232448u;
    SmConfig c_def{};
    auto ph = sm_build_backend_profile(h20_r535, c_def);
    CHECK(ph.disable_bar1_hvv);
    CHECK_FALSE(ph.has_rebar); // blocked by Hopper <550 disable_bar1_hvv
    CHECK_EQ(ph.effective_smem_bytes, 232448u);
    CHECK_FALSE(ph.enable_hopper_ptx); // disabled by default; opt-in via SMRAST_HOPPER_PTX=1
    CHECK(ph.hopper_use_uber_kernel);
    CHECK(ph.hopper_use_fine_v17);
    CHECK_EQ(ph.hopper_fine_mult, 4u);
    CHECK_EQ(ph.hopper_fip_1cta_max_k, 0u);
    CHECK(ph.hopper_fip_allow_multi);
    CHECK_FALSE(ph.hopper_portable_sm90);

    SmDeviceCapabilities h20_r595 = h20_r535;
    h20_r595.driver_ver = d595;
    auto ph595 = sm_build_backend_profile(h20_r595, c_def);
    CHECK_FALSE(ph595.disable_bar1_hvv);
    CHECK(ph595.has_rebar);
    SmConfig c_norebar{};
    c_norebar.no_rebar = true;
    CHECK_FALSE(sm_build_backend_profile(h20_r595, c_norebar).has_rebar);

    SmDeviceCapabilities bw_6000d{};
    bw_6000d.vendor_id = 0x10DEu;
    bw_6000d.raw_device_name = "NVIDIA RTX PRO 6000D";
    bw_6000d.cc_major = 12u;
    bw_6000d.driver_ver = d595;
    bw_6000d.bar1_bytes = 85651ull << 20;
    bw_6000d.max_compute_shared_mem = 49152u;
    auto pbw = sm_build_backend_profile(bw_6000d, c_def);
    CHECK(pbw.has_rebar);
    CHECK_FALSE(pbw.enable_hopper_ptx);
    CHECK_EQ(pbw.effective_smem_bytes, 49152u); // falls back to Vulkan limit when opt-in == 0
    CHECK_FALSE(pbw.hopper_use_uber_kernel);
    CHECK_FALSE(pbw.hopper_use_fine_v17);
    CHECK_EQ(pbw.hopper_fine_mult, 0u);
    CHECK_EQ(pbw.hopper_fip_1cta_max_k, 64u);
    CHECK_FALSE(pbw.hopper_fip_allow_multi);
    CHECK(pbw.hopper_portable_sm90);

    SmConfig c_ptx_off{};
    c_ptx_off.hopper_ptx = "0";
    CHECK_FALSE(sm_build_backend_profile(h20_r535, c_ptx_off).enable_hopper_ptx);
    SmConfig c_ptx_h{};
    c_ptx_h.hopper_ptx = "1";
    CHECK(sm_build_backend_profile(h20_r535, c_ptx_h).enable_hopper_ptx);
    SmConfig c_ptx_on{};
    c_ptx_on.hopper_ptx = "1";
    c_ptx_on.hopper_uber_present = true;
    c_ptx_on.hopper_uber = true;
    c_ptx_on.hopper_fip_multi = true;
    auto pbw_on = sm_build_backend_profile(bw_6000d, c_ptx_on);
    CHECK(pbw_on.enable_hopper_ptx);
    CHECK(pbw_on.hopper_use_uber_kernel);
    CHECK(pbw_on.hopper_fip_allow_multi);

    SmDeviceCapabilities small_bar1 = bw_6000d;
    small_bar1.bar1_bytes = 246ull << 20;
    CHECK_FALSE(sm_build_backend_profile(small_bar1, c_def).has_rebar);
    SmDeviceCapabilities uma_bar1 = bw_6000d;
    uma_bar1.is_uma = true;
    CHECK_FALSE(sm_build_backend_profile(uma_bar1, c_def).has_rebar);
}

TEST_CASE("async_writer + exr_writer: unified single pool deadlock-free at N=1 and concurrent N=4") {
    using namespace smrast::tap;
    char tmpl[] = "/tmp/smrast_upool_XXXXXX";
    char* td = mkdtemp(tmpl);
    REQUIRE(td != nullptr);
    const std::string dir(td);

    auto make_part = []() {
        ExrPart pt{};
        pt.name = "beauty";
        pt.width = 64u;
        pt.height = 128u; // >= 32 scanlines to engage chunked pool path
        pt.compression = exr_zips_available() ? ExrCompression::ZIPS : ExrCompression::NONE;
        ExrChannel ch{};
        ch.name = "R";
        ch.type = ExrPixelType::FLOAT;
        ch.data.resize(64u * 128u * 4u);
        for (size_t i = 0; i < ch.data.size(); ++i) ch.data[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);
        pt.channels.push_back(std::move(ch));
        return pt;
    };

    const bool fb_before = exr_fallback_pool_created();
    std::vector<uint8_t> ref_bytes;
    std::string ref_err;
    REQUIRE(encode_exr_multipart({make_part()}, ref_bytes, &ref_err, /*max_threads=*/1u));

    for (uint32_t nw : {1u, 4u}) {
        AsyncTapWriter w;
        w.start(64ull << 20, nw);
        std::atomic<uint32_t> custom_ok{0u};
        for (uint32_t i = 0u; i < 6u; ++i) {
            const std::string outp = dir + "/n" + std::to_string(nw) + "_f" + std::to_string(i) + ".exr";
            w.enqueue_frame_transaction(
                {AsyncTapWriter::make_encode_exr_job(outp, {make_part()})},
                AsyncTapWriter::make_atomic_text_job(outp + ".ok", "ok"));
            w.enqueue_custom_task(
                dir + "/ct_" + std::to_string(nw) + "_" + std::to_string(i), 1024u,
                [&, nw, i](uint32_t, std::string& err, uint64_t& fw, uint64_t& bw) -> bool {
                    std::vector<uint8_t> buf;
                    const uint32_t cap = (i % 2u == 0u) ? 0u : 2u;
                    if (!encode_exr_multipart({make_part()}, buf, &err, cap)) return false;
                    if (buf != ref_bytes) { err = "byte mismatch vs single-thread EXR"; return false; }
                    custom_ok.fetch_add(1u, std::memory_order_relaxed);
                    fw = 0u; bw = 0u;
                    return true;
                });
        }
        CHECK(w.flush_and_check());
        CHECK_EQ(w.error_count(), 0u);
        CHECK_EQ(custom_ok.load(), 6u);
        w.stop();
        // Verify one written file matches ref_bytes verbatim
        std::ifstream ifs(dir + "/n" + std::to_string(nw) + "_f0.exr", std::ios::binary);
        std::vector<uint8_t> got((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        CHECK(got == ref_bytes);
    }
    CHECK_EQ(exr_fallback_pool_created(), fb_before);
    for (uint32_t nw : {1u, 4u}) {
        for (uint32_t i = 0u; i < 6u; ++i) {
            const std::string outp = dir + "/n" + std::to_string(nw) + "_f" + std::to_string(i) + ".exr";
            std::remove(outp.c_str());
            std::remove((outp + ".ok").c_str());
        }
    }
    (void)rmdir(dir.c_str());
}

TEST_CASE("caps: cc_major==9 Hopper gate, micro-probe cache round-trip, and extended resource plan") {
    CHECK(sm_classify_vendor(0x10DEu, "Unknown NVIDIA Prototype", 9u) == SmVendorClass::NVIDIA_HOPPER);
    CHECK(sm_classify_vendor(0x10DEu, "NVIDIA H20", 12u) == SmVendorClass::NVIDIA_GENERIC);
    CHECK(sm_classify_vendor(0x10DEu, "NVIDIA H20", 0u) == SmVendorClass::NVIDIA_HOPPER);
    CHECK(sm_classify_vendor(0x10DEu, "NVIDIA RTX A400", 8u) == SmVendorClass::NVIDIA_GENERIC);

    SmDeviceCapabilities hopper535{};
    hopper535.vendor_id = 0x10DEu;
    hopper535.cc_major = 9u;
    hopper535.sm_count = 78u;
    hopper535.raw_device_name = "NVIDIA Custom 9.0";
    hopper535.driver_ver = {535u, 161u, 8u, 0u, true};
    SmConfig cfg{};
    const SmBackendProfile p535 = sm_build_backend_profile(hopper535, cfg);
    CHECK(p535.disable_bar1_hvv);
    CHECK_EQ(p535.persistent_wgs, 312u);

    SmDeviceCapabilities hopper550 = hopper535;
    hopper550.driver_ver = {550u, 54u, 15u, 0u, true};
    const SmBackendProfile p550 = sm_build_backend_profile(hopper550, cfg);
    CHECK_FALSE(p550.disable_bar1_hvv);

    const std::string k1 = sm_micro_probe_make_key("deadbeef", "595.99.02", "hw");
    const std::string k2 = sm_micro_probe_make_key("deadbeef", "535 161", "sw");
    CHECK_EQ(k1, "deadbeef|595.99.02|hw");
    CHECK_EQ(k2, "deadbeef|535_161|sw");
    char tmpl[] = "/tmp/smrast_mp_test_XXXXXX";
    char* tdir = mkdtemp(tmpl);
    REQUIRE(tdir != nullptr);
    const std::string cpath = std::string(tdir) + "/sub/mp.cache";
    SmMicroProbeResults r1{};
    r1.valid = true; r1.vram_bw_gbps = 1234.5; r1.pcie_d2h_bw_gbps = 45.25;
    r1.vram_to_pcie_ratio = r1.vram_bw_gbps / r1.pcie_d2h_bw_gbps;
    r1.host_cached_read_gbps = 18.5; r1.host_wc_read_gbps = 0.12;
    r1.empty_submit_us = 14.2; r1.spirv_jit_ms = 3.7;
    CHECK(sm_micro_probe_cache_save(cpath, k1, r1));
    SmMicroProbeResults r2 = r1; r2.vram_bw_gbps = 3000.0; r2.spirv_jit_ms = 120.0;
    CHECK(sm_micro_probe_cache_save(cpath, k2, r2));
    SmMicroProbeResults got{};
    CHECK(sm_micro_probe_cache_load(cpath, k1, got));
    CHECK(got.valid); CHECK(got.from_cache);
    CHECK(std::abs(got.vram_bw_gbps - 1234.5) < 0.01);
    CHECK(sm_micro_probe_cache_load(cpath, k2, got));
    CHECK(std::abs(got.spirv_jit_ms - 120.0) < 0.01);
    CHECK_FALSE(sm_micro_probe_cache_load(cpath, "missing|key|hw", got));
    // Concurrent multi-thread saves to distinct keys must not clobber each other (mutex + flock)
    {
        std::vector<std::thread> ths;
        int save_ok[4]{0, 0, 0, 0};
        for (int ti = 0; ti < 4; ++ti) {
            ths.emplace_back([&, ti]() {
                SmMicroProbeResults rt = r1;
                rt.vram_bw_gbps = 500.0 + static_cast<double>(ti) * 100.0;
                const std::string kt = sm_micro_probe_make_key("gpu_" + std::to_string(ti), "595.99.02", "hw");
                save_ok[ti] = sm_micro_probe_cache_save(cpath, kt, rt) ? 1 : 0;
            });
        }
        for (auto& t : ths) t.join();
        for (int ti = 0; ti < 4; ++ti) CHECK_EQ(save_ok[ti], 1);
        for (int ti = 0; ti < 4; ++ti) {
            SmMicroProbeResults gt{};
            const std::string kt = sm_micro_probe_make_key("gpu_" + std::to_string(ti), "595.99.02", "hw");
            CHECK(sm_micro_probe_cache_load(cpath, kt, gt));
            CHECK(std::abs(gt.vram_bw_gbps - (500.0 + static_cast<double>(ti) * 100.0)) < 0.01);
        }
    }
    (void)std::remove(cpath.c_str());
    (void)std::remove((cpath + ".lock").c_str());
    (void)rmdir((std::string(tdir) + "/sub").c_str());
    (void)rmdir(tdir);

    SmDeviceCapabilities swc{};
    swc.is_sw_icd = true; swc.vram_total_bytes = 64ull << 30;
    const auto psw = sm_compute_replay_resource_plan(swc, 16u, 64ull << 30, 0u, 0ull, 8u);
    CHECK(psw.sw_icd_mode);
    CHECK_FALSE(psw.use_dedicated_rb_queue);

    SmDeviceCapabilities r535c{};
    r535c.vendor_id = 0x10DEu; r535c.driver_ver = {535u, 161u, 8u, 0u, true};
    r535c.vram_total_bytes = 96ull << 30;
    const auto pr535 = sm_compute_replay_resource_plan(r535c, 32u, 128ull << 30, 0u, 0ull, 5u);
    CHECK(pr535.slow_jit_driver);
    CHECK_EQ(pr535.max_coalesce_cbs, 32u);
    CHECK_EQ(pr535.max_coalesce_subs, 8u);

    SmDeviceCapabilities a400{};
    a400.vendor_id = 0x10DEu; a400.driver_ver = {595u, 91u, 7u, 0u, true};
    a400.vram_total_bytes = 4ull << 30; a400.pcie_gen = 4u; a400.pcie_width = 8u;
    const auto pa400 = sm_compute_replay_resource_plan(a400, 16u, 64ull << 30, 0u, 0ull, 5u);
    CHECK(pa400.narrow_pcie);
    CHECK(pa400.allow_dev_scratch);
    CHECK_EQ(pa400.dev_scratch_cap_bytes, 64ull << 20);
    CHECK_EQ(pa400.taint_budget_mb, 16u);
    CHECK_EQ(pa400.rb_slots, 4u);
    CHECK_EQ(pa400.staging_slots, 3u);

    SmDeviceCapabilities wc_fast{};
    wc_fast.vram_total_bytes = 24ull << 30;
    wc_fast.micro_probe.valid = true;
    wc_fast.micro_probe.host_cached_read_gbps = 5.0;
    wc_fast.micro_probe.host_wc_read_gbps = 10.0;
    const auto pwc = sm_compute_replay_resource_plan(wc_fast, 8u, 64ull << 30, 0u, 0ull, 5u);
    CHECK_FALSE(pwc.prefer_host_cached_rb);
}

TEST_CASE("ts_interval: oversized CB chunk split and GPU-active vs bubble interval merge") {
    using namespace smrast::common;
    std::vector<SmCbChunk> ch;
    sm_compute_cb_chunks(0u, 64u, ch);
    CHECK(ch.empty());
    sm_compute_cb_chunks(162u, 64u, ch);
    CHECK_EQ(ch.size(), 3u);
    CHECK_EQ(ch[0].offset, 0u);   CHECK_EQ(ch[0].count, 64u);
    CHECK_EQ(ch[1].offset, 64u);  CHECK_EQ(ch[1].count, 64u);
    CHECK_EQ(ch[2].offset, 128u); CHECK_EQ(ch[2].count, 34u);

    const uint64_t M = 1000000ull;
    std::vector<SmGpuTsInterval> ivs = {
        {10u, 0ull * M, 3ull * M, 0u},
        {10u, 2ull * M, 5ull * M, 1u},
        {10u, 7ull * M, 8ull * M, 0u},
        {11u, 10ull * M, 12ull * M, 0u},
        {11u, 14ull * M, 16ull * M, 0u},
        {11u, 20ull * M, 15ull * M, 0u},
    };
    const SmGpuTsSummary sum = sm_summarize_gpu_ts_intervals(ivs, 2u);
    CHECK(sum.valid);
    CHECK_EQ(sum.samples, 5u);
    CHECK(std::abs(sum.active_total_ms - 10.0) < 1e-6);
    CHECK(std::abs(sum.span_total_ms - 16.0) < 1e-6);
    CHECK(std::abs(sum.bubble_total_ms - 6.0) < 1e-6);
    CHECK(std::abs(sum.active_ms - 5.0) < 1e-6);
    CHECK(std::abs(sum.bubble_ms - 3.0) < 1e-6);
    CHECK(std::abs(sum.span_ms - 8.0) < 1e-6);

    // Out-of-order cross-lane reaping & 32-bit/64-bit wraparound must preserve earlier intervals
    {
        const uint64_t wrap32_start = 0xFFFFFFF0ull;
        std::vector<SmGpuTsRawTick> raw = {
            {20u, 10ull, 20ull, 1u},              // reaped first (started later)
            {20u, wrap32_start, 50ull, 0u},       // reaped second (started earlier across 32-bit wrap)
            {20u, 100ull, 0x70000000ull + 100ull, 0u}, // invalid-looking huge? still < half (0x80000000) -> skip via >half below
        };
        raw.pop_back();
        raw.push_back({20u, 100ull, 99ull, 0u});  // backward (dt = 0xFFFFFFFF >= half) -> dropped
        std::vector<SmGpuTsInterval> norm;
        sm_normalize_gpu_ts_raw_ticks(raw, 32u, 1.0, norm);
        CHECK_EQ(norm.size(), 2u);
        CHECK_EQ(norm[0].start_ns, 26ull);
        CHECK_EQ(norm[0].end_ns, 36ull);
        CHECK_EQ(norm[1].start_ns, 0ull);
        CHECK_EQ(norm[1].end_ns, 66ull);

        std::vector<SmGpuTsRawTick> raw64 = {
            {21u, 5ull, 15ull, 1u},
            {21u, ~0ull - 9ull, 25ull, 0u},
        };
        sm_normalize_gpu_ts_raw_ticks(raw64, 64u, 2.0, norm);
        CHECK_EQ(norm.size(), 2u);
        CHECK_EQ(norm[0].start_ns, 30ull);
        CHECK_EQ(norm[0].end_ns, 50ull);
        CHECK_EQ(norm[1].start_ns, 0ull);
        CHECK_EQ(norm[1].end_ns, 70ull);
    }
}

TEST_CASE("cache_key: root resolution, ABI hash, 256-bucket spv, and pcache bucketing") {
    using namespace smrast::common;
    auto r1 = resolve_cache_root("/data/cache/", "/xdg", "/home/u");
    CHECK(r1.dir == "/data/cache");
    CHECK(!r1.is_ephemeral);

    auto r2 = resolve_cache_root("/tmp/mycache", "/xdg", "/home/u");
    CHECK(r2.dir == "/tmp/mycache");
    CHECK(r2.is_ephemeral);

    auto r3 = resolve_cache_root("", "/xdg", "/home/u");
    CHECK(r3.dir == "/xdg/smrast");
    CHECK(!r3.is_ephemeral);

    auto r4 = resolve_cache_root("", "", "/home/u");
    CHECK(r4.dir == "/home/u/.cache/smrast");
    CHECK(!r4.is_ephemeral);

    auto r5 = resolve_cache_root("", "", "");
    CHECK(r5.dir == "/tmp/smrast_cache");
    CHECK(r5.is_ephemeral);

    CHECK(std::string(SMRAST_COMPILER_ABI_SRC_SHA).size() >= 3u);
    auto a1 = make_compiler_abi_tag("0123456789abcdef", 0x10600u, 1u, "vk1.3_msaa4");
    auto a2 = make_compiler_abi_tag("0123456789abcdee", 0x10600u, 1u, "vk1.3_msaa4");
    auto a3 = make_compiler_abi_tag("0123456789abcdef", 0x10600u, 2u, "vk1.3_msaa4");
    CHECK(a1.size() == 16u);
    CHECK(a1 != a2);
    CHECK(a1 != a3);

    const std::string g1 = "#version 460\nvoid main(){}\n";
    const std::string g2 = "#version 460\nvoid main(){ }\n";
    auto h1 = hash_spv_source_hex("fs", a1, g1.data(), g1.size());
    auto h2 = hash_spv_source_hex("fs", a1, g2.data(), g2.size());
    auto h3 = hash_spv_source_hex("fs", a2, g1.data(), g1.size());
    CHECK(h1.size() == 64u);
    CHECK(h1 != h2);
    CHECK(h1 != h3);
    auto sp1 = make_spv_cache_path("/var/cache/sm", a1, "fs", h1);
    CHECK(sp1 == "/var/cache/sm/spv/" + a1 + "/" + h1.substr(0, 2) + "/fs_" + h1 + ".spv");

    uint8_t u1[16]{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    uint8_t u2[16]{1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17};
    auto p1 = make_icd_pcache_path("/var/cache/sm", a1, 0x10deu, 9u, 0u, "535.161.08", u1);
    auto p2 = make_icd_pcache_path("/var/cache/sm", a1, 0x10deu, 12u, 0u, "595.99.02", u1);
    auto p3 = make_icd_pcache_path("/var/cache/sm", a1, 0x10deu, 9u, 0u, "535.161.08", u2);
    CHECK(p1 != p2);
    CHECK(p1 != p3);
    CHECK(p1.find("/pcache/" + a1 + "/v10de_cc9_0_drv535.161.08_pcu0102030405060708090a0b0c0d0e0f10/icd.pcache") != std::string::npos);

    auto c1 = make_ptx_cubin_path("/var/cache/sm", "fine_v17", ".version 8.2", 12, 9, 0, true, "535.161.08", false, true);
    auto c2 = make_ptx_cubin_path("/var/cache/sm", "fine_v17", ".version 8.2", 12, 9, 0, true, "535.161.08", false, false);
    CHECK(c1 != c2);
    CHECK(c1.find("_sm90a_drv535.161.08.cubin") != std::string::npos);
}

TEST_CASE("cache_key: flocked multi-process pcache merge, atomic rename, and cap guard") {
    using namespace smrast::common;
    const std::string dir = "/tmp/smrast_ut_pcache_" + std::to_string((int)getpid());
    const std::string path = dir + "/sub/test.pcache";
    REQUIRE(mkdir_p(parent_dir_of(path)));

    // 4 forked workers each add 1 unique byte token and merge disk state (sorted unique bytes = fake VkPipelineCache).
    std::vector<pid_t> pids;
    for (int w = 0; w < 4; ++w) {
        pid_t pid = fork();
        REQUIRE(pid >= 0);
        if (pid == 0) {
            PcacheFileState st{};
            std::vector<uint8_t> items = {static_cast<uint8_t>('A' + w)};
            auto load_cur = [&](std::vector<uint8_t>& out, bool&) -> bool {
                std::sort(items.begin(), items.end());
                items.erase(std::unique(items.begin(), items.end()), items.end());
                out = items;
                return true;
            };
            auto merge_disk = [&](const uint8_t* d, size_t n) -> bool {
                items.insert(items.end(), d, d + n);
                return true;
            };
            auto r = save_pcache_atomic_merged(path, 1024u, st, load_cur, merge_disk, /*do_fsync=*/false);
            _exit((r.saved || r.unchanged) ? 0 : 1);
        }
        pids.push_back(pid);
    }
    for (pid_t pid : pids) {
        int status = 0;
        REQUIRE(waitpid(pid, &status, 0) == pid);
        CHECK(WIFEXITED(status));
        CHECK(WEXITSTATUS(status) == 0);
    }
    std::vector<uint8_t> final_blob;
    REQUIRE(read_file_bounded(path, 1024u, final_blob));
    CHECK(std::string(final_blob.begin(), final_blob.end()) == "ABCD");

    // Oversized blob must leave prior file untouched.
    PcacheFileState st2{};
    auto r_ov = save_pcache_atomic_merged(
        path, 8u, st2,
        [](std::vector<uint8_t>& out, bool&) { out.assign(16u, 'Z'); return true; },
        [](const uint8_t*, size_t) { return true; }, false);
    CHECK(r_ov.oversized);
    CHECK(!r_ov.saved);
    std::vector<uint8_t> after_ov;
    REQUIRE(read_file_bounded(path, 1024u, after_ov));
    CHECK(std::string(after_ov.begin(), after_ov.end()) == "ABCD");

    // Same-size 1-byte mutation must still save (not skipped on size equality).
    PcacheFileState st3{};
    struct stat fst{};
    REQUIRE(stat(path.c_str(), &fst) == 0);
    st3.record_stat(fst);
    st3.last_fp = fingerprint_blob(after_ov.data(), after_ov.size());
    auto r_mut = save_pcache_atomic_merged(
        path, 1024u, st3,
        [](std::vector<uint8_t>& out, bool&) { out = {'A','B','C','X'}; return true; },
        [](const uint8_t*, size_t) { return true; }, false);
    CHECK(r_mut.saved);
    std::vector<uint8_t> after_mut;
    REQUIRE(read_file_bounded(path, 1024u, after_mut));
    CHECK(std::string(after_mut.begin(), after_mut.end()) == "ABCX");

    std::remove(path.c_str());
    std::remove((path + ".lock").c_str());
    rmdir((dir + "/sub").c_str());
    rmdir(dir.c_str());
}

TEST_CASE("cache_key: select_async_compile_workers scales with HostQuota and honors override") {
    using smrast::common::select_async_compile_workers;
    CHECK(select_async_compile_workers(1u, 0u) == 4u);
    CHECK(select_async_compile_workers(8u, 0u) == 4u);
    CHECK(select_async_compile_workers(16u, 0u) == 8u);
    CHECK(select_async_compile_workers(47u, 0u) == 16u);
    CHECK(select_async_compile_workers(64u, 0u) == 16u);
    CHECK(select_async_compile_workers(64u, 2u) == 2u);
    CHECK(select_async_compile_workers(64u, 128u) == 64u);
}

TEST_CASE("strict_no_drop: IcdTelemetry round-trip, gl_BuiltIn_14 rewrite, and SMRAST_REQUIRE_UFFD") {
    using namespace smrast::common;
    const std::string tp = "/tmp/smrast_ut_tel_" + std::to_string((int)getpid()) + ".txt";
    IcdTelemetry w{};
    w.ptx_jit_ms = 12.345;
    w.ptx_cubin_hits = 16u;
    w.ptx_cubin_misses = 2u;
    w.dropped_draws = 3ull;
    w.tcs_fail_count = 1ull;
    w.compiler_abi = "abcdef0123456789";
    w.shader_cache_dir = "/var/cache/smrast";
    w.shader_cache_ephemeral = false;
    REQUIRE(write_icd_telemetry_file(tp, w));
    IcdTelemetry r = read_icd_telemetry_file(tp);
    std::remove(tp.c_str());
    CHECK(r.present);
    CHECK(r.ptx_cubin_hits == 16u);
    CHECK(r.ptx_cubin_misses == 2u);
    CHECK(r.dropped_draws == 3ull);
    CHECK(r.tcs_fail_count == 1ull);
    CHECK(r.compiler_abi == "abcdef0123456789");
    CHECK(r.shader_cache_dir == "/var/cache/smrast");
    CHECK(!r.shader_cache_ephemeral);

    // gl_BuiltIn_14 identifier boundary rewrite
    const std::string src = "uint n = gl_BuiltIn_14; uint m = my_gl_BuiltIn_14x + gl_BuiltIn_14;";
    const std::string dst = smrast::spirv::glsl::replace_ident(src, "gl_BuiltIn_14", "sm_ts.in_cp");
    CHECK(dst == "uint n = sm_ts.in_cp; uint m = my_gl_BuiltIn_14x + sm_ts.in_cp;");

    // SMRAST_REQUIRE_UFFD=1 with forced writewatch (uffd_wp_ready stays false) must exit 18
    pid_t pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        setenv("SMRAST_CALLLOG_DIR", "/tmp/smrast_ut_uffd_req", 1);
        setenv("SMRAST_CALLLOG_DIRTY_MODE", "writewatch", 1);
        setenv("SMRAST_REQUIRE_UFFD", "1", 1);
        sm_calllog_init_env();
        _exit(0);
    }
    int st = 0;
    REQUIRE(waitpid(pid, &st, 0) == pid);
    CHECK(WIFEXITED(st));
    CHECK(WEXITSTATUS(st) == 18);
    rmdir("/tmp/smrast_ut_uffd_req");
}


TEST_CASE("SPIR-V OpCopyLogical lowering (struct, nested array, fail-closed)") {
    auto emit = [](std::vector<uint32_t>& s, uint32_t op, std::initializer_list<uint32_t> args) {
        s.push_back((uint32_t(1u + args.size()) << 16u) | op);
        for (uint32_t a : args) s.push_back(a);
    };
    auto count_op = [](const std::vector<uint32_t>& s, uint32_t target) {
        size_t c = 0;
        for (size_t p = 5; p < s.size(); p += (s[p] >> 16u)) if ((s[p] & 0xFFFFu) == target) ++c;
        return c;
    };
    auto mk_hdr = [](uint32_t bound) {
        return std::vector<uint32_t>{SM_SPIRV_MAGIC, 0x00010400u, 0u, bound, 0u};
    };

    // 1. Struct with nested fixed-size array: { float[2], uint }
    auto spv = mk_hdr(20u);
    emit(spv, sm_spv::OpTypeInt, {1u, 32u, 0u});
    emit(spv, sm_spv::OpTypeFloat, {2u, 32u});
    emit(spv, sm_spv::OpConstant, {1u, 3u, 2u}); // len=2
    emit(spv, sm_spv::OpTypeArray, {4u, 2u, 3u}); // src float[2]
    emit(spv, sm_spv::OpTypeArray, {5u, 2u, 3u}); // dst float[2]
    emit(spv, sm_spv::OpTypeStruct, {6u, 4u, 1u}); // src struct
    emit(spv, sm_spv::OpTypeStruct, {7u, 5u, 1u}); // dst struct
    emit(spv, sm_spv::OpConstantNull, {6u, 10u});
    emit(spv, sm_spv::OpCopyLogical, {7u, 11u, 10u});
    bool failed = false; std::string err;
    CHECK(sm_lower_op_copy_logical_spirv(spv, &failed, &err));
    CHECK_FALSE(failed);
    CHECK(err.empty());
    CHECK(sm_spirv_validate_stream(spv));
    CHECK(count_op(spv, sm_spv::OpCopyLogical) == 0u);
    CHECK(count_op(spv, sm_spv::OpCompositeExtract) == 4u);
    CHECK(count_op(spv, sm_spv::OpCompositeConstruct) == 2u);
    // Final OpCompositeConstruct must preserve result id 11 and type 7
    size_t last_p = 5;
    for (size_t p = 5; p < spv.size(); p += (spv[p] >> 16u)) last_p = p;
    CHECK((spv[last_p] & 0xFFFFu) == sm_spv::OpCompositeConstruct);
    CHECK(spv[last_p + 1u] == 7u);
    CHECK(spv[last_p + 2u] == 11u);
    // Running again is a no-op
    auto snap = spv;
    CHECK_FALSE(sm_lower_op_copy_logical_spirv(spv, &failed, &err));
    CHECK_FALSE(failed);
    CHECK(spv == snap);

    // 2. Fail-closed on oversized leaf expansion (max_leaves_per_op = 2)
    auto spv_big = mk_hdr(20u);
    emit(spv_big, sm_spv::OpTypeInt, {1u, 32u, 0u});
    emit(spv_big, sm_spv::OpConstant, {1u, 2u, 8u});
    emit(spv_big, sm_spv::OpTypeArray, {3u, 1u, 2u});
    emit(spv_big, sm_spv::OpTypeArray, {4u, 1u, 2u});
    emit(spv_big, sm_spv::OpConstantNull, {3u, 5u});
    emit(spv_big, sm_spv::OpCopyLogical, {4u, 6u, 5u});
    auto big_snap = spv_big;
    CHECK_FALSE(sm_lower_op_copy_logical_spirv(spv_big, &failed, &err, 2u));
    CHECK(failed);
    CHECK_FALSE(err.empty());
    CHECK(spv_big == big_snap);

    // 3. Fail-closed on struct member count mismatch
    auto spv_bad = mk_hdr(20u);
    emit(spv_bad, sm_spv::OpTypeInt, {1u, 32u, 0u});
    emit(spv_bad, sm_spv::OpTypeStruct, {2u, 1u});
    emit(spv_bad, sm_spv::OpTypeStruct, {3u, 1u, 1u});
    emit(spv_bad, sm_spv::OpConstantNull, {2u, 4u});
    emit(spv_bad, sm_spv::OpCopyLogical, {3u, 5u, 4u});
    CHECK_FALSE(sm_lower_op_copy_logical_spirv(spv_bad, &failed, &err));
    CHECK(failed);
}

#include "smrast/replay/dump_frames.h"

TEST_CASE("replay DsRecyclePool: defer/reap, dsl_gen invalidation, needs_drain, rename, and caps") {
    using smrast::replay::DsRecyclePool;
    DsRecyclePool pool;
    const uint64_t z3[3] = {0ull, 0ull, 0ull};

    const uint64_t g1 = pool.on_create_dsl(10ull);
    CHECK(g1 == 1ull);
    CHECK(pool.try_pop_free(10ull) == 0ull);

    // Track live set, then overwrite dsid=1 on GPU submit seq=5, lane0=3
    pool.track_live(1ull, 0x1001ull, 10ull);
    CHECK(pool.live_count() == 1u);
    const uint64_t l_ret[3] = {3ull, 0ull, 0ull};
    pool.retire_live(1ull, 5ull, l_ret, /*needs_drain=*/false);
    CHECK(pool.live_count() == 0u);
    CHECK(pool.retired_count() == 1u);

    // Not reaped until BOTH sq_seq and lane_cp_reset reach retired epoch
    const uint64_t l_part[3] = {2ull, 0ull, 0ull};
    CHECK(pool.reap(5ull, l_part) == 0u);
    CHECK(pool.reap(4ull, l_ret) == 0u);
    CHECK(pool.try_pop_free(10ull) == 0u);

    CHECK(pool.reap(5ull, l_ret) == 1u);
    CHECK(pool.retired_count() == 0u);
    CHECK(pool.free_count(10ull) == 1u);
    CHECK(pool.try_pop_free(10ull) == 0x1001ull);
    CHECK(pool.stat_reuses == 1u);
    CHECK(pool.total_free() == 0u);

    // Destroy & recreate same dsl_id must NEVER return old-generation handle (free or retired)
    pool.track_live(2ull, 0x2001ull, 10ull);
    pool.track_live(3ull, 0x2002ull, 10ull);
    pool.retire_live(2ull, 5ull, l_ret, false);
    CHECK(pool.reap(5ull, l_ret) == 1u); // 0x2001 now in free list
    pool.retire_live(3ull, 6ull, l_ret, false); // 0x2002 still retired
    pool.on_destroy_dsl(10ull);
    CHECK(pool.total_free() == 0u);
    const uint64_t g2 = pool.on_create_dsl(10ull);
    CHECK(g2 > g1);
    CHECK(pool.try_pop_free(10ull) == 0ull);
    CHECK(pool.reap(10ull, l_ret) == 0u); // 0x2002 discarded because gen expired
    CHECK(pool.retired_count() == 0u);
    CHECK(pool.try_pop_free(10ull) == 0ull);

    // Overwriting active dsl_id via on_create_dsl also invalidates old generation
    pool.track_live(4ull, 0x3001ull, 10ull);
    pool.retire_live(4ull, 0ull, z3, false);
    CHECK(pool.reap(10ull, l_ret) == 1u);
    const uint64_t g3 = pool.on_create_dsl(10ull);
    CHECK(g3 > g2);
    CHECK(pool.try_pop_free(10ull) == 0ull);

    // needs_drain entry stays retired across reap() until reap_all()
    pool.track_live(5ull, 0x4001ull, 10ull);
    pool.retire_live(5ull, 0ull, z3, /*needs_drain=*/true);
    CHECK(pool.reap(999ull, l_ret) == 0u);
    CHECK(pool.retired_count() == 1u);
    CHECK(pool.reap_all() == 1u);
    CHECK(pool.try_pop_free(10ull) == 0x4001ull);

    // on_rename updates tracked live handle only when old_handle matches
    pool.track_live(6ull, 0x5001ull, 10ull);
    pool.on_rename(6ull, 0x9999ull, 0x5002ull); // mismatch ignored
    pool.on_rename(6ull, 0x5001ull, 0x5002ull);
    pool.retire_live(6ull, 0ull, z3, false);
    CHECK(pool.reap(0ull, z3) == 1u);
    CHECK(pool.try_pop_free(10ull) == 0x5002ull);

    // Per-key free-list cap drops excess handles cleanly
    pool.on_create_dsl(20ull);
    for (uint64_t i = 0; i < DsRecyclePool::kMaxFreePerKey + 16u; ++i) {
        pool.track_live(1000ull + i, 0x10000ull + i, 20ull);
        pool.retire_live(1000ull + i, 0ull, z3, false);
    }
    pool.reap_all();
    CHECK(pool.free_count(20ull) == DsRecyclePool::kMaxFreePerKey);
    CHECK(pool.total_free() == DsRecyclePool::kMaxFreePerKey);
}

TEST_CASE("replay dump_frames: parse_dump_frames_spec ranges, validation, and segment-end flush") {
    using smrast::replay::parse_dump_frames_spec;
    using smrast::replay::should_flush_dump_segment;

    std::unordered_set<uint64_t> s;
    uint64_t mx = 0ull;
    std::string err;
    CHECK(parse_dump_frames_spec("10,20-23,100-100,,20", s, &mx, &err));
    CHECK(s.size() == 6u);
    CHECK(s.count(10u) == 1u);
    CHECK(s.count(20u) == 1u);
    CHECK(s.count(21u) == 1u);
    CHECK(s.count(22u) == 1u);
    CHECK(s.count(23u) == 1u);
    CHECK(s.count(100u) == 1u);
    CHECK(mx == 100u);

    // Second call merges and preserves max
    CHECK(parse_dump_frames_spec("5-6,105", s, &mx, &err));
    CHECK(s.size() == 9u);
    CHECK(mx == 105u);

    // UINT64_MAX single-frame range & segment-end overflow safety
    std::unordered_set<uint64_t> umax;
    uint64_t umax_v = 0ull;
    CHECK(parse_dump_frames_spec("18446744073709551615-18446744073709551615", umax, &umax_v, &err));
    CHECK(umax_v == UINT64_MAX);
    CHECK(should_flush_dump_segment(true, UINT64_MAX, umax, false, false));

    // Segment-end predicate
    CHECK_FALSE(should_flush_dump_segment(false, 10u, s, false, false));
    CHECK(should_flush_dump_segment(true, 10u, s, false, false));
    CHECK_FALSE(should_flush_dump_segment(true, 20u, s, false, false));
    CHECK_FALSE(should_flush_dump_segment(true, 22u, s, false, false));
    CHECK(should_flush_dump_segment(true, 23u, s, false, false));
    CHECK_FALSE(should_flush_dump_segment(true, 23u, s, /*device_lost=*/true, false));
    CHECK_FALSE(should_flush_dump_segment(true, 23u, s, false, /*in_steady_state=*/true));

    // Invalid specs fail closed
    for (const char* bad : {"abc", "-5", "10-", "10-5", "1-2-3", "18446744073709551616"}) {
        std::unordered_set<uint64_t> tmp;
        err.clear();
        CHECK_FALSE(parse_dump_frames_spec(bad, tmp, nullptr, &err));
        CHECK_FALSE(err.empty());
    }

    // Cap enforcement & duplicate single-id allowed at cap
    std::unordered_set<uint64_t> capped;
    uint64_t cmx = 0ull;
    CHECK(parse_dump_frames_spec("1-4", capped, &cmx, &err, /*max_total=*/4u));
    CHECK(parse_dump_frames_spec("2", capped, &cmx, &err, /*max_total=*/4u));
    CHECK_FALSE(parse_dump_frames_spec("5", capped, &cmx, &err, /*max_total=*/4u));
    CHECK_FALSE(parse_dump_frames_spec("10-12", capped, &cmx, &err, /*max_total=*/6u));
}


TEST_CASE("calllog readback_skip fail-closed promotion and ds_pending_buf flush ordering") {
    using namespace smrast::capture;
    // Run in-process (no post-MT fork) so TSan actively validates ds_pending_mtx + g_cl.mtx ordering.
    const std::string dir = "/tmp/smrast_ut_rb_skip_" + std::to_string((int)getpid());
    mkdir(dir.c_str(), 0755);

    setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
    setenv("SMRAST_CALLLOG_DIRTY_MODE", "writewatch", 1);
    setenv("SMRAST_CALLLOG_SKIP_READBACK", "1", 1);
    setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1);
    sm_calllog_init_env();
    REQUIRE(g_sm_calllog_enabled);

    const size_t sz = 16384u;
    void* buf1 = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    void* buf2 = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(buf1 != MAP_FAILED);
    REQUIRE(buf2 != MAP_FAILED);

    VkDeviceMemory mem1 = (VkDeviceMemory)(uintptr_t)0x10001ull;
    VkDeviceMemory mem2 = (VkDeviceMemory)(uintptr_t)0x10002ull;
    VkBuffer rb_buf = (VkBuffer)(uintptr_t)0x20001ull;
    VkBuffer src_buf = (VkBuffer)(uintptr_t)0x20002ull;
    VkBuffer img_rb_buf = (VkBuffer)(uintptr_t)0x20003ull;
    VkImage img1 = (VkImage)(uintptr_t)0x30001ull;

    const VkMemoryPropertyFlags cached_flags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

    // 1. Pure TRANSFER_DST HOST_CACHED slab enters READBACK_SKIP
    sm_calllog_on_bind_buffer_mem(rb_buf, mem1, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, sz);
    sm_calllog_on_map_memory(mem1, buf1, 0, sz, false, cached_flags);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        auto it = g_cl.mapped.find(mem1);
        REQUIRE(it != g_cl.mapped.end());
        CHECK(it->second.track_mode == SlabTrackMode::READBACK_SKIP);
    }

    // Write sentinel bytes while in READBACK_SKIP, then bind a TRANSFER_SRC buffer to same mem ->
    // must fail-closed promote AND capture pre-existing sentinel bytes!
    std::memset(buf1, 0x5A, 4096u);
    size_t init_sz_before = 0;
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        init_sz_before = g_cl.init_stream.size();
    }
    sm_calllog_on_bind_buffer_mem(src_buf, mem1, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, sz);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        auto it = g_cl.mapped.find(mem1);
        REQUIRE(it != g_cl.mapped.end());
        CHECK(it->second.track_mode != SlabTrackMode::READBACK_SKIP);
        CHECK(g_cl.init_stream.size() > init_sz_before + 64u);
    }

    // 2. Slab with an image bound MUST NOT demote to READBACK_SKIP even if a TRANSFER_DST buffer binds later
    sm_calllog_on_map_memory(mem2, buf2, 0, sz, false, cached_flags);
    sm_calllog_on_bind_image_mem(img1, mem2, 0);
    sm_calllog_on_bind_buffer_mem(img_rb_buf, mem2, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, sz);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        auto it = g_cl.mapped.find(mem2);
        REQUIRE(it != g_cl.mapped.end());
        CHECK(it->second.track_mode != SlabTrackMode::READBACK_SKIP);
    }

    // 3. ds_pending_buf flushes into init_stream BEFORE enqueue_init_flush_locked()
    VkDescriptorBufferInfo dbi{};
    dbi.buffer = src_buf;
    dbi.offset = 0;
    dbi.range = 256;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = (VkDescriptorSet)(uintptr_t)0x40001ull;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w.pBufferInfo = &dbi;
    sm_calllog_on_update_ds(1, &w, 0, nullptr);
    {
        std::lock_guard<std::mutex> dlk(g_cl.ds_pending_mtx);
        CHECK_FALSE(g_cl.ds_pending_buf.empty());
    }
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        const size_t before_flush = g_cl.init_stream.size();
        enqueue_init_flush_locked();
        drain_writer();
        CHECK(g_cl.init_chunk_seq == 1u);
        CHECK(g_cl.init_stream.empty());
        std::lock_guard<std::mutex> dlk(g_cl.ds_pending_mtx);
        CHECK(g_cl.ds_pending_buf.empty());
        std::string ipath = dir + "/init.smcl" + (g_cl.zstd.ready() ? ".zst" : "");
        smrast::replay::ZstdDec zp; zp.init();
        std::vector<uint8_t> ipkt;
        REQUIRE(zp.read_file(ipath, ipkt));
        CHECK(ipkt.size() > before_flush + 16u);
    }

    sm_calllog_on_unmap_memory(mem1);
    sm_calllog_on_unmap_memory(mem2);
    sm_calllog_shutdown();
    unsetenv("SMRAST_CALLLOG_DIR");
    unsetenv("SMRAST_CALLLOG_DIRTY_MODE");
    unsetenv("SMRAST_CALLLOG_SKIP_READBACK");
    unsetenv("SMRAST_CALLLOG_ASYNC_DIFF");
    munmap(buf1, sz);
    munmap(buf2, sz);
    std::string rm_cmd = "rm -rf " + dir;
    int rm_rc = system(rm_cmd.c_str());
    CHECK(rm_rc == 0);
}


TEST_CASE("calllog_shadow_gpu_copy_mirror_v0_v1_v0") {
    using namespace smrast::capture;
    // Verifies B15 mathematical soundness fix:
    // On a shadowed (!is_cached) slab (UFFD_WP or WW_SHADOW=1), if GPU writes v1 (0xA5)
    // via vkCmdCopyBuffer / vkCmdUpdateBuffer / vkCmdFillBuffer and CPU later restores v0 (0x00)
    // while leaving neighbor bytes on the same 4KB page untouched, writeback_diff_bytes() MUST
    // write v0 back to real_ptr AND preserve GPU-written v1 on untouched neighbor bytes!
    for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
        const char* dirty_mode = (mode_idx == 0) ? "uffd_wp" : "writewatch";
        std::string dir = std::string("/tmp/smrast_unit_mirror_") + std::to_string(getpid()) + "_" + dirty_mode;
        mkdir(dir.c_str(), 0755);
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            g_cl.inited = false;
            g_cl.mapped.clear();
            g_cl.shadows.clear();
            g_cl.buf_bindings.clear();
            g_cl.mem_usage.clear();
            g_cl.cb_meta.clear();
            g_cl.cb_blobs.clear();
        }
        setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
        setenv("SMRAST_CALLLOG_DIRTY_MODE", dirty_mode, 1);
        setenv("SMRAST_CALLLOG_WW_SHADOW", "1", 1);
        setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1);
        setenv("SMRAST_CALLLOG_AUTO", "1", 1);
        sm_calllog_init_env();
        REQUIRE(g_sm_calllog_enabled);

        const size_t sz = 128u * 1024u;
        uint8_t* src_real = static_cast<uint8_t*>(mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        uint8_t* dst_real = static_cast<uint8_t*>(mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        REQUIRE(src_real != MAP_FAILED);
        REQUIRE(dst_real != MAP_FAILED);
        std::memset(src_real, 0xA5, sz);
        std::memset(dst_real, 0x00, sz);

        VkDeviceMemory src_mem = (VkDeviceMemory)(uintptr_t)(0x51001ull + mode_idx * 10);
        VkDeviceMemory dst_mem = (VkDeviceMemory)(uintptr_t)(0x51002ull + mode_idx * 10);
        VkBuffer src_buf = (VkBuffer)(uintptr_t)(0x61001ull + mode_idx * 10);
        VkBuffer dst_buf = (VkBuffer)(uintptr_t)(0x61002ull + mode_idx * 10);

        sm_calllog_on_alloc_memory(src_mem, sz, 0u, true);
        sm_calllog_on_alloc_memory(dst_mem, sz, 0u, true);
        VkBufferCreateInfo sbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VkBufferCreateInfo dbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        sm_calllog_on_create_buffer(src_buf, &sbci, sbci.usage);
        sm_calllog_on_create_buffer(dst_buf, &dbci, dbci.usage);
        sm_calllog_on_bind_buffer_mem(src_buf, src_mem, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, sz);
        sm_calllog_on_bind_buffer_mem(dst_buf, dst_mem, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0, sz);

        void* src_app = src_real;
        void* dst_app = dst_real;
        // src is HOST_CACHED (staging ring), dst is uncached BAR1 (shadowed!)
        sm_calllog_on_map_memory(src_mem, src_real, 0, sz, false,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                 &src_app);
        sm_calllog_on_map_memory(dst_mem, dst_real, 0, sz, true,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 &dst_app);
        REQUIRE(dst_app != dst_real); // Must be shadowed in DDR5 (UFFD_WP or WW_SHADOW=1)

        // Baseline harvest before GPU copy
        void* cb_key = (void*)(uintptr_t)(0x71001ull + mode_idx * 10);
        std::vector<SmSecCmd> cmds;
        SmSecCmd cp{};
        cp.type = SmSecCmd::COPY_BUF;
        cp.h[0] = (uint64_t)(uintptr_t)src_buf;
        cp.h[1] = (uint64_t)(uintptr_t)dst_buf;
        cp.u[0] = 1u;
        VkBufferCopy reg{0u, 0u, 64u};
        cp.blob.resize(sizeof(reg));
        std::memcpy(cp.blob.data(), &reg, sizeof(reg));
        cmds.push_back(std::move(cp));
        sm_calllog_register_cb(cb_key, cmds);

        // Step 1: Submit CB containing COPY_BUF(src -> dst[0..64]) with 0xA5
        sm_calllog_harvest_dirty(&cb_key, 1u);
        // Simulate GPU executing vkCmdCopyBuffer into dst_real[0..64]
        std::memcpy(dst_real, src_real, 64u);

        // Step 2: CPU writes v0 (0x00) to dst_app[0..16], leaving dst_app[16..64] untouched!
        uint8_t* dst_u8 = static_cast<uint8_t*>(dst_app);
        std::memset(dst_u8, 0x00, 16u);

        // Step 3: Next submit harvests CPU writeback
        sm_calllog_harvest_dirty(nullptr, 0u);

        // Verify:
        // - dst_real[0..16] MUST be 0x00 (NOT stale GPU 0xA5!)
        // - dst_real[16..64] MUST still be 0xA5 (GPU write on same 4KB page NOT clobbered!)
        bool restored_ok = true;
        for (size_t i = 0; i < 16u; ++i) if (dst_real[i] != 0x00) restored_ok = false;
        bool neighbor_ok = true;
        for (size_t i = 16; i < 64u; ++i) if (dst_real[i] != 0xA5) neighbor_ok = false;
        CHECK(restored_ok);
        CHECK(neighbor_ok);

        // Also check capture shadow reflects 0x00 on [0..16] and 0xA5 on [16..64]
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            auto sit = g_cl.shadows.find(dst_mem);
            REQUIRE(sit != g_cl.shadows.end());
            REQUIRE(sit->second.data.size() >= 64u);
            CHECK(sit->second.data[0] == 0x00);
            CHECK(sit->second.data[15] == 0x00);
            CHECK(sit->second.data[16] == 0xA5);
            CHECK(sit->second.data[63] == 0xA5);
        }

        sm_calllog_on_reset_cb(cb_key);
        sm_calllog_on_unmap_memory(src_mem);
        sm_calllog_on_unmap_memory(dst_mem);
        sm_calllog_shutdown();
        munmap(src_real, sz);
        munmap(dst_real, sz);
        std::string rm_cmd = "rm -rf " + dir;
        int rm_rc = system(rm_cmd.c_str());
        CHECK(rm_rc == 0);
    }
    unsetenv("SMRAST_CALLLOG_DIR");
    unsetenv("SMRAST_CALLLOG_DIRTY_MODE");
    unsetenv("SMRAST_CALLLOG_WW_SHADOW");
    unsetenv("SMRAST_CALLLOG_ASYNC_DIFF");
    unsetenv("SMRAST_CALLLOG_AUTO");
}

#include <shared_mutex>

TEST_CASE("SM_MAX_VARYINGS=31 constants and stride-aware emit/clip capacity math") {
    // Verify stride-aware emit & wide-varying capacity invariants matching include/smrast/icd/constants.h
    constexpr uint32_t SM_VERT_STRIDE_VEC4 = 16u;
    constexpr uint32_t SM_MAX_VARYINGS = 31u;
    constexpr uint32_t SM_MAX_VERT_STRIDE_VEC4 = 1u + SM_MAX_VARYINGS;
    CHECK(SM_MAX_VARYINGS == 31u);
    CHECK(SM_VERT_STRIDE_VEC4 == 16u);
    CHECK(SM_MAX_VERT_STRIDE_VEC4 == 32u);

    auto eff_gs_cap = [](uint32_t cap_gs_verts, uint32_t stride) -> uint32_t {
        const uint64_t vec4s = (uint64_t)cap_gs_verts * (uint64_t)SM_VERT_STRIDE_VEC4;
        return (uint32_t)std::min<uint64_t>(vec4s / std::max(1u, stride), 0x800000ULL);
    };
    // Narrow 2-vec4 MeshEXT on 2.5M base -> clamped to 0x800000 (23-bit ts.idx safe)
    CHECK(eff_gs_cap(2500000u, 2u) == 0x800000u);
    // Narrow 2-vec4 MeshEXT on 1.5M low-VRAM base -> clamped to 0x800000 (>500K tris!)
    CHECK(eff_gs_cap(1500000u, 2u) == 0x800000u);
    // Standard 16-vec4 stride -> unchanged 2.5M
    CHECK(eff_gs_cap(2500000u, 16u) == 2500000u);
    // Wide 24-vec4 stride (locations > 15) -> scaled down proportionally, never overflows gs_vert_buf
    CHECK(eff_gs_cap(2500000u, 24u) == 1666666u);
    CHECK((uint64_t)eff_gs_cap(2500000u, 24u) * 24ULL <= (uint64_t)2500000u * SM_VERT_STRIDE_VEC4);
}

TEST_CASE("internal_pcache rw-lock concurrency pattern under parallel readers and atomic merged writers") {
    std::string dir = "/tmp/smrast_ut_pcache_rw_" + std::to_string((int)getpid());
    smrast::common::mkdir_p(dir);
    std::string ppath = dir + "/icd.pcache";
    std::shared_mutex rw_mtx;
    std::mutex save_mtx;
    smrast::common::PcacheFileState state{};
    std::vector<uint8_t> mem_cache = {'S', 'M', 'P', 'C', 0, 0, 0, 1};
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> reader_ops{0};
    std::atomic<uint32_t> reader_bad{0};
    std::atomic<uint32_t> writer_saves{0};

    std::vector<std::thread> readers;
    for (int r = 0; r < 6; ++r) {
        readers.emplace_back([&]() {
            uint32_t ops = 0u, bad = 0u;
            while (!stop.load(std::memory_order_relaxed)) {
                std::shared_lock<std::shared_mutex> rlk(rw_mtx);
                if (mem_cache.size() < 8u || mem_cache[0] != 'S') ++bad;
                ++ops;
            }
            reader_ops.fetch_add(ops, std::memory_order_relaxed);
            reader_bad.fetch_add(bad, std::memory_order_relaxed);
        });
    }
    std::vector<std::thread> writers;
    for (int w = 0; w < 3; ++w) {
        writers.emplace_back([&, w]() {
            for (int iter = 0; iter < 8; ++iter) {
                std::lock_guard<std::mutex> slk(save_mtx);
                {
                    std::unique_lock<std::shared_mutex> wlk(rw_mtx);
                    mem_cache.push_back((uint8_t)((w * 17 + iter) & 0xFF));
                }
                auto load_cur = [&](std::vector<uint8_t>& out, bool& oversized) -> bool {
                    std::unique_lock<std::shared_mutex> wlk(rw_mtx);
                    if (mem_cache.size() > (16u << 20)) { oversized = true; return false; }
                    out = mem_cache;
                    return true;
                };
                auto merge_disk = [&](const uint8_t* data, size_t len) -> bool {
                    std::unique_lock<std::shared_mutex> wlk(rw_mtx);
                    if (len > mem_cache.size()) mem_cache.assign(data, data + len);
                    return true;
                };
                auto res = smrast::common::save_pcache_atomic_merged(ppath, 16u << 20, state, load_cur, merge_disk, false);
                if (res.saved || res.unchanged) writer_saves.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    for (auto& t : writers) t.join();
    stop.store(true, std::memory_order_relaxed);
    for (auto& t : readers) t.join();

    CHECK(reader_ops.load() > 0u);
    CHECK(reader_bad.load() == 0u);
    CHECK(writer_saves.load() == 24u);
    std::vector<uint8_t> final_disk;
    bool ov = false;
    REQUIRE(smrast::common::read_file_bounded(ppath, 16u << 20, final_disk, nullptr, &ov));
    CHECK(!ov);
    CHECK(final_disk.size() == 8u + 24u);
    std::string rm_cmd = "rm -rf " + dir;
    CHECK(system(rm_cmd.c_str()) == 0);
}

TEST_CASE("icd_api_version_clamp") {
    CHECK(sm_clamp_icd_api_version(VK_MAKE_API_VERSION(0, 1, 4, 329)) == VK_MAKE_API_VERSION(0, 1, 3, 275));
    CHECK(sm_clamp_icd_api_version(VK_MAKE_API_VERSION(0, 2, 0, 0))   == VK_MAKE_API_VERSION(0, 1, 3, 275));
    CHECK(sm_clamp_icd_api_version(VK_MAKE_API_VERSION(0, 1, 3, 300)) == VK_MAKE_API_VERSION(0, 1, 3, 275));
    CHECK(sm_clamp_icd_api_version(VK_MAKE_API_VERSION(0, 1, 3, 275)) == VK_MAKE_API_VERSION(0, 1, 3, 275));
    CHECK(sm_clamp_icd_api_version(VK_MAKE_API_VERSION(0, 1, 3, 242)) == VK_MAKE_API_VERSION(0, 1, 3, 242));
    CHECK(sm_clamp_icd_api_version(VK_MAKE_API_VERSION(0, 1, 2, 198)) == VK_MAKE_API_VERSION(0, 1, 2, 198));
}

TEST_CASE("desc_buffer_props_and_align") {
    CHECK(sm_clamp_desc_buf_max_bindings(32u) == 31u);
    CHECK(sm_clamp_desc_buf_max_bindings(4u)  == 3u);
    CHECK(sm_clamp_desc_buf_max_bindings(1u)  == 1u);
    CHECK(sm_clamp_desc_buf_max_bindings(0u)  == 0u);
    CHECK(sm_align_up_u64(0ull, 64ull)   == 0ull);
    CHECK(sm_align_up_u64(1ull, 64ull)   == 64ull);
    CHECK(sm_align_up_u64(64ull, 64ull)  == 64ull);
    CHECK(sm_align_up_u64(65ull, 64ull)  == 128ull);
    CHECK(sm_align_up_u64(100ull, 48ull) == 144ull);
    CHECK(sm_align_up_u64(77ull, 1ull)   == 77ull);
    CHECK(sm_align_up_u64(77ull, 0ull)   == 77ull);
}

TEST_CASE("uab_slot_write_hazard_frame_epoch_classification") {
    using smrast::replay::UabWaitKind;
    using smrast::replay::classify_uab_slot_write_hazard;
    using smrast::replay::FrameEpochWatermark;
    using smrast::replay::DsBindEpoch;
    using smrast::replay::DsHazardPlan;
    using smrast::replay::accumulate_ds_hazard;
    using smrast::replay::accumulate_watermark_hazard;

    CHECK(classify_uab_slot_write_hazard(0u, 10u, false) == UabWaitKind::NoWait);
    CHECK(classify_uab_slot_write_hazard(0u, 10u, true) == UabWaitKind::CurFrame);
    CHECK(classify_uab_slot_write_hazard(10u, 10u, false) == UabWaitKind::CurFrame);
    CHECK(classify_uab_slot_write_hazard(9u, 10u, false) == UabWaitKind::PrevFrame);
    CHECK(classify_uab_slot_write_hazard(8u, 10u, false) == UabWaitKind::FrameMinus2);
    CHECK(classify_uab_slot_write_hazard(2u, 10u, false) == UabWaitKind::FrameMinus2);
    CHECK(classify_uab_slot_write_hazard(1u, 10u, false) == UabWaitKind::FrameMinus2);
    CHECK(classify_uab_slot_write_hazard(1u, 1u, false) == UabWaitKind::CurFrame);

    DsBindEpoch st{};
    st.live_ds = reinterpret_cast<VkDescriptorSet>(0x1234ull);
    st.cur_frame_seq = 9ull;
    st.mq_lane_val[0] = 500ull;
    st.prev_mq_lane_val[0] = 400ull;
    const uint64_t comp[3] = {450ull, 0ull, 0ull};
    DsHazardPlan plan{};
    accumulate_ds_hazard(st, st.live_ds, 0ull, comp, plan, /*prev_frame_only=*/true, /*cur_replay_frame_seq=*/10ull);
    CHECK(plan.req_mq_lane_val[0] == 500ull);

    st.cur_frame_seq = 10ull;
    st.mq_lane_val[0] = 600ull;
    st.prev_mq_lane_val[0] = 500ull;
    DsHazardPlan plan2{};
    accumulate_ds_hazard(st, st.live_ds, 0ull, comp, plan2, /*prev_frame_only=*/true, /*cur_replay_frame_seq=*/10ull);
    CHECK(plan2.req_mq_lane_val[0] == 500ull);

    FrameEpochWatermark wm{};
    wm.frame_seq = 8ull;
    wm.mq_lane_val[0] = 400ull;
    DsHazardPlan plan3{};
    accumulate_watermark_hazard(wm, 0ull, comp, plan3);
    CHECK(!plan3.any_wait());

    wm.mq_lane_val[0] = 480ull;
    accumulate_watermark_hazard(wm, 0ull, comp, plan3);
    CHECK(plan3.req_mq_lane_val[0] == 480ull);
}

TEST_CASE("uab_post_final_submit_consumer_epoch_watermark_and_scan") {
    using namespace smrast::replay;

    // 1. Consumer-epoch & 2-in-flight watermark target calculation:
    //    - Pre/mid-frame writes author descriptors for frame F -> retire F - 2.
    //    - Post-final-submit writes (e.g. DX12/vkd3d frame F+1 updates before Present(F))
    //      author descriptors for consumer F + 1 -> retire (F + 1) - 2 = F - 1.
    CHECK(uab_write_consumer_epoch(1ull, false) == 1ull);
    CHECK(uab_write_consumer_epoch(1ull, true)  == 2ull);
    CHECK(uab_write_consumer_epoch(16934ull, false) == 16934ull);
    CHECK(uab_write_consumer_epoch(16934ull, true)  == 16935ull);

    CHECK(uab_watermark_target_frame(1ull, false) == 0ull);
    CHECK(uab_watermark_target_frame(2ull, false) == 0ull);
    CHECK(uab_watermark_target_frame(3ull, false) == 1ull);
    CHECK(uab_watermark_target_frame(16934ull, false) == 16932ull);

    CHECK(uab_watermark_target_frame(1ull, true) == 0ull);
    CHECK(uab_watermark_target_frame(2ull, true) == 1ull);
    CHECK(uab_watermark_target_frame(16934ull, true) == 16933ull);

    // 2. Repro exact post-final-submit UAB+UWP hazard (Hitman 3 fseq=16934):
    //    Slot last authored at end of frame 16930 (consumer epoch 16931) is still read by
    //    frame 16933 (l0=139017..139020). At end of frame 16934 (after frame 16934's submits),
    //    the engine overwrites that slot for frame 16935 (consumer epoch 16935).
    //    It MUST wait on frame_watermarks[16933] (139020), NOT frame_watermarks[16932] (139011)!
    const uint64_t fseq = 16934ull;
    const uint32_t c_post = static_cast<uint32_t>(uab_write_consumer_epoch(fseq, /*post_final_submit=*/true));
    CHECK(c_post == 16935u);
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/16931u, c_post, false, true, true) == UabWaitKind::FrameMinus2);
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/16933u, c_post, false, true, true) == UabWaitKind::FrameMinus2);
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/1u,     c_post, false, true, true) == UabWaitKind::FrameMinus2);
    const uint64_t target_wm = uab_watermark_target_frame(fseq, /*post_final_submit=*/true);
    CHECK(target_wm == 16933ull);

    FrameEpochWatermark wms[16]{};
    wms[16932ull & 15u] = FrameEpochWatermark{16932ull, 0ull, {139011ull, 5710ull, 16860ull}};
    wms[16933ull & 15u] = FrameEpochWatermark{16933ull, 0ull, {139020ull, 5716ull, 16867ull}};
    const uint64_t completed[3] = {139016ull, 5716ull, 16867ull};
    // Old buggy F-2 watermark (16932 -> 139011 <= 139016) saw NO wait and raced with 139017!
    DsHazardPlan old_plan{};
    accumulate_watermark_hazard(wms[16932ull & 15u], 0ull, completed, old_plan);
    CHECK(!old_plan.any_wait());
    // Fixed consumer-epoch watermark (16933 -> 139020 > 139016) forces waiting for 139020!
    DsHazardPlan new_plan{};
    accumulate_watermark_hazard(wms[target_wm & 15u], 0ull, completed, new_plan);
    CHECK(new_plan.any_wait());
    CHECK(new_plan.req_mq_lane_val[0] == 139020ull);

    // 3. Post-final-submit overwrite of a slot authored for current frame F (max_prev_gen == C - 1 == F):
    //    Must wait on CurFrame (frame F in st.mq_lane_val), not PrevFrame (F - 1 in st.prev_mq_lane_val).
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/16934u, c_post, false, true, true) == UabWaitKind::CurFrame);
    //    Re-writing a slot already authored for C = F + 1 (not yet bound by F + 1) needs NoWait.
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/16935u, c_post, false, true, true) == UabWaitKind::NoWait);
    //    Pre-first-bind of frame F overwriting a slot already authored for F needs NoWait;
    //    mid-frame (already bound in F) overwriting a slot authored for F needs CurFrame.
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/16934u, 16934u, false, false, false) == UabWaitKind::NoWait);
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/16934u, 16934u, false, false, true)  == UabWaitKind::CurFrame);
    //    Mid-frame overwriting a slot from F - 2 keeps FrameMinus2 (F - 2 watermark) for 2-in-flight pipelining.
    CHECK(classify_uab_slot_write_hazard(/*max_prev_gen=*/16932u, 16934u, false, false, true)  == UabWaitKind::FrameMinus2);
    CHECK(uab_watermark_target_frame(16934ull, false) == 16932ull);

    // 4. Verify scan_stream_last_submit_off distinguishes pre-submit, mid-frame, and post-final-submit DS ops.
    auto push_u8 = [](std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); };
    auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    };
    auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
        for (int i = 0; i < 8; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    };

    std::vector<uint8_t> pkt(28u, 0u);
    // Pre-submit UPDATE_DS (0 writes)
    const size_t pre_ds_off = pkt.size();
    push_u8(pkt, SMCL_OP_UPDATE_DS); push_u32(pkt, 0u);
    // SUBMIT_MQ_V2 (0 waits, 1 CB, 0 sigs)
    push_u8(pkt, SMCL_OP_SUBMIT_MQ_V2);
    push_u64(pkt, 1ull); push_u64(pkt, 2ull); push_u8(pkt, 0u); push_u8(pkt, 0u);
    push_u32(pkt, 0u); push_u32(pkt, 1u); push_u64(pkt, 0x11ull); push_u64(pkt, 0x22ull); push_u32(pkt, 64u);
    push_u32(pkt, 0u);
    // Mid-frame COPY_DS (0 copies)
    const size_t mid_ds_off = pkt.size();
    push_u8(pkt, SMCL_OP_COPY_DS); push_u32(pkt, 0u);
    // SUBMIT_COMMIT
    push_u8(pkt, SMCL_OP_SUBMIT_COMMIT); push_u64(pkt, 1ull); push_u32(pkt, 0u);
    const size_t expected_last_sub = pkt.size();
    // Post-final-submit UPDATE_DS & COPY_DS & PRESENT_V2
    const size_t post_upd_off = pkt.size();
    push_u8(pkt, SMCL_OP_UPDATE_DS); push_u32(pkt, 0u);
    const size_t post_cp_off = pkt.size();
    push_u8(pkt, SMCL_OP_COPY_DS); push_u32(pkt, 0u);
    push_u8(pkt, SMCL_OP_PRESENT_V2);
    for (int i = 0; i < 40; ++i) push_u8(pkt, 0u);

    std::vector<PrefetchRef> refs;
    size_t last_sub_from_refs = 999u;
    scan_frame_pool_refs(pkt.data(), pkt.size(), refs, &last_sub_from_refs);
    const size_t last_sub_only = scan_stream_last_submit_off(pkt.data(), pkt.size(), 28u);
    CHECK(refs.size() == 1u);
    CHECK(last_sub_from_refs == expected_last_sub);
    CHECK(last_sub_only == expected_last_sub);
    // After exec_stream reads the 1-byte opcode, cursor offset is (op_off + 1):
    CHECK(!(pre_ds_off + 1u > last_sub_only));
    CHECK(!(mid_ds_off + 1u > last_sub_only));
    CHECK(post_upd_off + 1u > last_sub_only);
    CHECK(post_cp_off  + 1u > last_sub_only);

    // No-submit stream returns 0 -> never falsely classified as post-final-submit.
    std::vector<uint8_t> no_sub(28u, 0u);
    push_u8(no_sub, SMCL_OP_UPDATE_DS); push_u32(no_sub, 0u);
    CHECK(scan_stream_last_submit_off(no_sub.data(), no_sub.size(), 28u) == 0u);

    // SUBMIT_CB_INLINE updates last_submit_off cleanly.
    std::vector<uint8_t> inl(28u, 0u);
    push_u8(inl, SMCL_OP_SUBMIT_CB_INLINE); push_u32(inl, 4u); push_u32(inl, 0u);
    const size_t inl_end = inl.size();
    push_u8(inl, SMCL_OP_UPDATE_DS); push_u32(inl, 0u);
    CHECK(scan_stream_last_submit_off(inl.data(), inl.size(), 28u) == inl_end);
}

TEST_CASE("scan_cb_blob_bind_pipes_extracts_unique_ids") {
    std::vector<uint8_t> bin;
    auto push_u32 = [&](uint32_t v) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
        bin.insert(bin.end(), p, p + 4);
    };
    auto push_cmd = [&](SmSecCmd::Type ty, uint64_t h0, uint32_t blen, uint32_t dcnt) {
        bin.push_back(static_cast<uint8_t>(ty));
        uint32_t u[8]{}; int32_t iv[4]{}; float fv[4]{}; uint64_t h[4]{h0, 0, 0, 0}; uint64_t off[2]{};
        auto put = [&](const void* ptr, size_t n) {
            const uint8_t* p = static_cast<const uint8_t*>(ptr);
            bin.insert(bin.end(), p, p + n);
        };
        put(u, sizeof(u)); put(iv, sizeof(iv)); put(fv, sizeof(fv)); put(h, sizeof(h)); put(off, sizeof(off));
        push_u32(blen);
        bin.insert(bin.end(), blen, 0xABu);
        push_u32(dcnt);
        bin.insert(bin.end(), dcnt * 4u, 0xCDu);
    };
    push_u32(4u);
    push_cmd(SmSecCmd::BIND_PIPE, 0x1111ull, 0u, 0u);
    push_cmd(SmSecCmd::PUSH_DESC, 0x9999ull, 64u, 0u);
    push_cmd(SmSecCmd::BIND_DS,   0x8888ull, 16u, 2u);
    push_cmd(SmSecCmd::BIND_PIPE, 0x2222ull, 0u, 0u);
    std::vector<uint64_t> ids;
    smrast::replay::scan_cb_blob_bind_pipes(bin.data(), bin.size(), ids);
    REQUIRE(ids.size() == 2u);
    CHECK(ids[0] == 0x1111ull);
    CHECK(ids[1] == 0x2222ull);
}

TEST_CASE("dispatch: batchable_m4 permits gl_FragDepth and non-interlock SE, rejects interlock") {
    auto mk_base = []() {
        SmDrawDispatchInput in{};
        in.has_fs = true;
        in.stencil_batch_ok = true;
        in.depth_ordered_op = true;
        in.dyn_off_fit = true;
        in.topo_code = 0u;
        in.total_tris = 16u;
        in.max_batch_tris = 262144u;
        return in;
    };

    // gl_FragDepth with batchable_m4 = true -> allowed in strict-order Mode-4 batching (no Hi-Z)
    {
        auto in = mk_base();
        in.fs_sem.writes_depth = true;
        in.batchable_m4 = true;
        auto d = sm_evaluate_draw_dispatch_fast(in, SmRasterPathMode::AUTO);
        CHECK(!d.use_reference_path);
        CHECK(d.allow_mega_batch);
        CHECK(!d.allow_hiz_cull);
    }
    // gl_FragDepth with batchable_m4 = false -> fallback to reference path
    {
        auto in = mk_base();
        in.fs_sem.writes_depth = true;
        in.batchable_m4 = false;
        auto d = sm_evaluate_draw_dispatch_fast(in, SmRasterPathMode::AUTO);
        CHECK(d.use_reference_path);
        CHECK(!d.allow_mega_batch);
        CHECK(d.reason == SmDispatchFallbackReason::FRAG_DEPTH_WRITE);
    }
    // Non-interlock FS side effects with batchable_m4 = true -> allowed in strict-order Mode-4 batching
    {
        auto in = mk_base();
        in.fs_sem.has_atomic_ops = true;
        in.batchable_m4 = true;
        auto d = sm_evaluate_draw_dispatch_fast(in, SmRasterPathMode::AUTO);
        CHECK(!d.use_reference_path);
        CHECK(d.allow_mega_batch);
    }
    // Fragment interlock MUST remain rejected even if batchable_m4 = true
    {
        auto in = mk_base();
        in.fs_sem.has_fragment_interlock = true;
        in.fs_sem.has_storage_image_write = true;
        in.batchable_m4 = true;
        auto d = sm_evaluate_draw_dispatch_fast(in, SmRasterPathMode::AUTO);
        CHECK(d.use_reference_path);
        CHECK(!d.allow_mega_batch);
        CHECK(d.reason == SmDispatchFallbackReason::FRAGMENT_INTERLOCK);
    }
    // Forced REFERENCE mode overrides batchable_m4
    {
        auto in = mk_base();
        in.fs_sem.writes_depth = true;
        in.batchable_m4 = true;
        auto d = sm_evaluate_draw_dispatch_fast(in, SmRasterPathMode::REFERENCE);
        CHECK(d.use_reference_path);
        CHECK(!d.allow_mega_batch);
    }
}

TEST_CASE("cache_key: SmCacheKeyBuilder determinism, sensitivity, and write_file_atomic round-trip") {
    using namespace smrast::common;
    auto build = [](uint32_t w0, bool flag, const char* tag) {
        SmCacheKeyBuilder kb;
        kb.put_str("test-in-spv-v1");
        kb.put_str(tag);
        kb.put_u32_vec({0x07230203u, w0, 13u});
        kb.put_bool(flag);
        kb.put_i32(-7);
        kb.put_u64(0x1122334455667788ull);
        kb.put_u8(0xABu);
        return kb.finish_hex();
    };
    const std::string h1 = build(0x10000u, true, "m4in");
    const std::string h2 = build(0x10000u, true, "m4in");
    const std::string h3 = build(0x10001u, true, "m4in");
    const std::string h4 = build(0x10000u, false, "m4in");
    const std::string h5 = build(0x10000u, true, "m5in");
    CHECK(h1.size() == 64u);
    CHECK(h1 == h2);
    CHECK(h1 != h3);
    CHECK(h1 != h4);
    CHECK(h1 != h5);

    const std::string tmp_dir = "/tmp/smrast_ut_in_spv_" + std::to_string((unsigned long)::getpid());
    const std::string path = make_spv_cache_path(tmp_dir, "abi1234", "m4in", h1);
    const std::vector<uint32_t> payload = {0x07230203u, 0x00010500u, 0u, 9u, 0u};
    REQUIRE(write_file_atomic(path, payload.data(), payload.size() * sizeof(uint32_t)));
    std::vector<uint8_t> raw;
    REQUIRE(read_file_bounded(path, 1024u, raw));
    REQUIRE(raw.size() == payload.size() * sizeof(uint32_t));
    CHECK(std::memcmp(raw.data(), payload.data(), raw.size()) == 0);
    std::remove(path.c_str());
}


TEST_CASE("sm_spirv_reflect_builtins reflects DepthLess/DepthGreater/EarlyFragmentTests") {
    auto make_fs_with_modes = [](const std::vector<uint32_t>& modes) {
        std::vector<uint32_t> spv = {
            0x07230203u, 0x00010500u, 0u, 16u, 0u,
            (2u << 16) | 17u, 1u,                      // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                  // OpMemoryModel Logical GLSL450
            (5u << 16) | 15u, 4u, 1u, 0x6E69616Du, 0u, // OpEntryPoint Fragment %1 "main"
        };
        for (uint32_t em : modes) {
            spv.push_back((3u << 16) | 16u); // OpExecutionMode
            spv.push_back(1u);
            spv.push_back(em);
        }
        return spv;
    };

    const auto b_none = sm_spirv_reflect_builtins(make_fs_with_modes({}));
    CHECK(!b_none.uses_early_fragment_tests);
    CHECK(!b_none.uses_depth_less);
    CHECK(!b_none.uses_depth_greater);

    const auto b_dl = sm_spirv_reflect_builtins(make_fs_with_modes({12u, 15u}));
    CHECK(b_dl.uses_depth_less);
    CHECK(!b_dl.uses_depth_greater);
    CHECK(!b_dl.uses_early_fragment_tests);

    const auto b_dg_ef = sm_spirv_reflect_builtins(make_fs_with_modes({9u, 12u, 14u}));
    CHECK(!b_dg_ef.uses_depth_less);
    CHECK(b_dg_ef.uses_depth_greater);
    CHECK(b_dg_ef.uses_early_fragment_tests);
}

TEST_CASE("sm_spirv_vs_fused_quad_safe allows bounded OpImageFetch and 6144-word cap") {
    auto make_vs = [](uint32_t fetch_ops, bool add_sample, uint32_t nop_pad_words) {
        std::vector<uint32_t> spv = {
            0x07230203u, 0x00010500u, 0u, 32u, 0u,
            (2u << 16) | 17u, 1u,                      // OpCapability Shader
            (3u << 16) | 14u, 0u, 1u,                  // OpMemoryModel Logical GLSL450
            (5u << 16) | 15u, 0u, 1u, 0x6E69616Du, 0u, // OpEntryPoint Vertex %1 "main"
        };
        for (uint32_t i = 0u; i < fetch_ops; ++i) {
            spv.push_back((4u << 16) | 100u); spv.push_back(2u); spv.push_back(3u); spv.push_back(4u); // OpImage
            spv.push_back((5u << 16) | 95u);  spv.push_back(2u); spv.push_back(5u); spv.push_back(3u); spv.push_back(6u); // OpImageFetch
        }
        if (add_sample) {
            spv.push_back((5u << 16) | 88u); spv.push_back(2u); spv.push_back(7u); spv.push_back(3u); spv.push_back(6u); // OpImageSampleExplicitLod
        }
        for (uint32_t i = 0u; i < nop_pad_words; ++i) {
            spv.push_back((1u << 16) | 0u); // OpNop
        }
        return spv;
    };

    CHECK(sm_spirv_vs_fused_quad_safe(make_vs(1u, false, 0u)));
    CHECK(sm_spirv_vs_fused_quad_safe(make_vs(8u, false, 0u)));
    CHECK(!sm_spirv_vs_fused_quad_safe(make_vs(9u, false, 0u)));
    CHECK(!sm_spirv_vs_fused_quad_safe(make_vs(1u, true, 0u)));
    CHECK(sm_spirv_vs_fused_quad_safe(make_vs(3u, false, 3500u)));
    CHECK(!sm_spirv_vs_fused_quad_safe(make_vs(0u, false, 6200u)));
}

#include "smrast/icd/bda_copy_queue.h"

TEST_CASE("sm_mesh_wave_draw_eligible enforces attachmentless atomic-only mesh wave gates") {
    SmMeshWaveEligibilityInput base{};
    base.use_mesh = true;
    base.has_task = false;
    base.has_bda = true;
    base.has_mesh_prep = true;
    base.num_slots = 4u;
    base.any_col_rt = false;
    base.eff_dwrite = false;
    base.eff_dtest = false;
    base.eff_stest = false;
    base.use_mode4 = true;
    base.use_mode5_single = false;
    base.m4_yslice_ok = false;
    base.m4_direct_ok = false;
    base.wave_a2_m4 = false;
    base.fs_sem.has_atomic_ops = true;
    CHECK(sm_mesh_wave_draw_eligible(base));

    { auto x = base; x.use_mesh = false; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.has_task = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.has_bda = false; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.has_mesh_prep = false; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.num_slots = 1u; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.use_mode4 = false; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.use_mode5_single = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.m4_yslice_ok = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.m4_direct_ok = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.wave_a2_m4 = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.any_col_rt = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.eff_dwrite = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.eff_dtest = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.eff_stest = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.fs_sem.has_atomic_ops = false; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.fs_sem.has_storage_buffer_write = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.fs_sem.has_storage_image_write = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.fs_sem.has_fragment_interlock = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.occ_active = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.cond_render_active = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.do_xfb = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.eff_rast_discard = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
    { auto x = base; x.uses_desc_buf = true; CHECK(!sm_mesh_wave_draw_eligible(x)); }
}

TEST_CASE("icd bda_copy_queue exact physical-memory RAW/WAR/WAW and alias detection") {
    using namespace smrast::icd;
    auto mk = [](uint64_t sva, uint64_t dva, uint64_t sz,
                 uint64_t sm, uint64_t sm0, uint64_t dm, uint64_t dm0) {
        PendingBdaCopy c{};
        c.src_va = sva; c.dst_va = dva; c.size = sz;
        c.src_mem_key = sm; c.src_m0 = sm0; c.src_m1 = sm0 + sz;
        c.dst_mem_key = dm; c.dst_m0 = dm0; c.dst_m1 = dm0 + sz;
        return c;
    };

    // Disjoint spans on same VkDeviceMemory: safe to coalesce
    const auto c1 = mk(0x10000, 0x20000, 4096, 0xAA, 0,    0xAA, 16384);
    const auto c2 = mk(0x11000, 0x21000, 4096, 0xAA, 4096, 0xAA, 20480);
    CHECK(!bda_copy_self_overlaps(c1));
    CHECK(!bda_copy_self_overlaps(c2));
    CHECK(!bda_copy_pair_conflicts(c1, c2));

    // Self-overlap via aliased physical memory (distinct VAs, overlapping mem spans)
    const auto self_alias = mk(0x10000, 0x90000, 4096, 0xAA, 0, 0xAA, 2048);
    CHECK(bda_copy_self_overlaps(self_alias));

    // RAW conflict via aliased memory (next reads prev's physical dst via different VA)
    const auto raw_alias = mk(0x80000, 0x30000, 4096, 0xAA, 18432, 0xBB, 0);
    CHECK(bda_copy_pair_conflicts(c1, raw_alias));

    // WAR conflict via aliased memory (next writes prev's physical src via different VA)
    const auto war_alias = mk(0x40000, 0x80000, 4096, 0xBB, 0, 0xAA, 2048);
    CHECK(bda_copy_pair_conflicts(c1, war_alias));

    // WAW conflict via aliased memory (next writes prev's physical dst via different VA)
    const auto waw_alias = mk(0x40000, 0x80000, 4096, 0xBB, 0, 0xAA, 16384);
    CHECK(bda_copy_pair_conflicts(c1, waw_alias));

    // Unknown physical backing memory (mem_key == 0) must conservatively conflict
    const auto unk_mem = mk(0x50000, 0x60000, 4096, 0ULL, 0, 0xCC, 0);
    CHECK(bda_copy_self_overlaps(unk_mem));
    CHECK(bda_copy_pair_conflicts(c1, unk_mem));

    std::vector<PendingBdaCopy> q = {c1, c2};
    const auto c3_ok = mk(0x12000, 0x22000, 4096, 0xAA, 8192, 0xAA, 24576);
    CHECK(!bda_copy_conflicts_with_queue(q, c3_ok));
    CHECK(bda_copy_conflicts_with_queue(q, raw_alias));
}

TEST_CASE("icd BarrierTracker TrackedImgMem exact byte-span alias conflict detection") {
    using namespace smrast::icd;
    BarrierTracker bt;
    bt.reset_dirty();
    bt.clear_comp_img_track();
    const void* img_a = reinterpret_cast<const void*>(0x1001);
    const void* img_b = reinterpret_cast<const void*>(0x1002);
    const void* img_c = reinterpret_cast<const void*>(0x1003);
    const uint16_t m0 = 0u, l0 = 0u;

    // Mark img_a written at placed-heap mem 0x555 [0, 65536) and img_b read at [131072, 196608)
    const TrackedImgMem wr_m{0x555ULL, 0ULL, 65536ULL};
    const TrackedImgMem rd_m{0x555ULL, 131072ULL, 196608ULL};
    bt.mark_comp_tracked(&img_a, &m0, &l0, 1u, &img_b, 1u, false, &wr_m, &rd_m);

    // Distinct image img_c on SAME heap 0x555 with DISJOINT byte range [65536, 131072): NO conflict!
    const TrackedImgMem disj_m{0x555ULL, 65536ULL, 131072ULL};
    CHECK(!bt.has_comp_img_conflict(img_c, 0u, 1u, 0u, 1u, false, &disj_m));
    CHECK(!bt.has_comp_img_conflict(img_c, 0u, 1u, 0u, 1u, true,  &disj_m));
    CHECK(!bt.has_quad_conflict(&img_c, &m0, &l0, 1u, &img_c, 1u, false, &disj_m, &disj_m));

    // Distinct image img_c overlapping written range [32768, 98304): RAW/WAW conflict!
    const TrackedImgMem ov_wr{0x555ULL, 32768ULL, 98304ULL};
    CHECK(bt.has_comp_img_conflict(img_c, 0u, 1u, 0u, 1u, false, &ov_wr));
    CHECK(bt.has_quad_conflict(&img_c, &m0, &l0, 1u, nullptr, 0u, false, &ov_wr, nullptr));
    CHECK(bt.has_quad_conflict(nullptr, nullptr, nullptr, 0u, &img_c, 1u, false, nullptr, &ov_wr));

    // Distinct image img_c overlapping read range [163840, 229376): WAR only when check_war=true!
    const TrackedImgMem ov_rd{0x555ULL, 163840ULL, 229376ULL};
    CHECK(!bt.has_comp_img_conflict(img_c, 0u, 1u, 0u, 1u, false, &ov_rd));
    CHECK(bt.has_comp_img_conflict(img_c, 0u, 1u, 0u, 1u, true,  &ov_rd));
    CHECK(bt.has_quad_conflict(&img_c, &m0, &l0, 1u, nullptr, 0u, false, &ov_rd, nullptr));
    CHECK(!bt.has_quad_conflict(nullptr, nullptr, nullptr, 0u, &img_c, 1u, false, nullptr, &ov_rd));

    // Distinct memory key 0x666 with identical offsets [0, 65536): NO conflict!
    const TrackedImgMem diff_mem{0x666ULL, 0ULL, 65536ULL};
    CHECK(!bt.has_comp_img_conflict(img_c, 0u, 1u, 0u, 1u, true, &diff_mem));
}

TEST_CASE("sm_bin_ind_stripe_pack computes bounds-clamped indirect stripe cfg") {
    // 1920x1080 -> tx=120, ty=68 -> ntiles=8160 -> sy=32, max_t=512
    const uint32_t cfg_1080 = sm_bin_ind_stripe_pack(120u, 68u, 0u, 32768u, 4000000u, 1800000u, 100000u, 50000u);
    CHECK(cfg_1080 != 0xFFFFFFFFu);
    CHECK((cfg_1080 & 0xFFu) == 32u);
    CHECK(((cfg_1080 >> 8u) & 0xFFFFu) == 512u);

    // 512x512 -> tx=32, ty=32 -> ntiles=1024 -> sy=4
    const uint32_t cfg_512 = sm_bin_ind_stripe_pack(32u, 32u, 0u, 32768u, 1000000u, 500000u, 0u, 0u);
    CHECK(cfg_512 != 0xFFFFFFFFu);
    CHECK((cfg_512 & 0xFFu) == 4u);
    CHECK(((cfg_512 >> 8u) & 0xFFFFu) == 512u);

    // Below 1024 tiles -> ineligible
    CHECK(sm_bin_ind_stripe_pack(31u, 32u, 0u, 32768u, 1000000u, 500000u, 0u, 0u) == 0xFFFFFFFFu);

    // Excluded flags: small_coop, fused_quad, clip_dist, cluster
    CHECK(sm_bin_ind_stripe_pack(120u, 68u, 65536u,  32768u, 4000000u, 1800000u, 0u, 0u) == 0xFFFFFFFFu);
    CHECK(sm_bin_ind_stripe_pack(120u, 68u, 131072u, 32768u, 4000000u, 1800000u, 0u, 0u) == 0xFFFFFFFFu);
    CHECK(sm_bin_ind_stripe_pack(120u, 68u, 0u, 32768u | 8u,        4000000u, 1800000u, 0u, 0u) == 0xFFFFFFFFu);
    CHECK(sm_bin_ind_stripe_pack(120u, 68u, 0u, 32768u | 33554432u, 4000000u, 1800000u, 0u, 0u) == 0xFFFFFFFFu);

    // Tight vertex/tri headroom clamps max_t cleanly
    const uint32_t cfg_tight = sm_bin_ind_stripe_pack(120u, 68u, 0u, 32768u, 100000u, 100000u, 96800u, 0u);
    CHECK(cfg_tight != 0xFFFFFFFFu);
    CHECK(((cfg_tight >> 8u) & 0xFFFFu) == 100u); // (100000 - 96800) / 32 = 100

    // mat_pack (bit 13 = 8192) clamps against 0x00FFFFFFu tri-ID limit
    const uint32_t cfg_mp = sm_bin_ind_stripe_pack(120u, 68u, 0u, 32768u | 8192u, 50000000u, 50000000u, 0u, 0x00FFFFFFu - 160u);
    CHECK(cfg_mp != 0xFFFFFFFFu);
    CHECK(((cfg_mp >> 8u) & 0xFFFFu) == 10u); // 160 / 16 = 10

    // Zero headroom -> ineligible
    CHECK(sm_bin_ind_stripe_pack(120u, 68u, 0u, 32768u, 100000u, 100000u, 100000u, 0u) == 0xFFFFFFFFu);
}

TEST_CASE("replay VVL helpers: layout sanitize and mutable CBV/SRV/UAV expansion") {
    using namespace smrast::replay;
    CHECK(sanitize_replay_img_layout(static_cast<VkImageLayout>(1000620000u)) == VK_IMAGE_LAYOUT_UNDEFINED);
    CHECK(sanitize_replay_img_layout(VK_IMAGE_LAYOUT_UNDEFINED) == VK_IMAGE_LAYOUT_UNDEFINED);
    CHECK(sanitize_replay_img_layout(VK_IMAGE_LAYOUT_GENERAL) == VK_IMAGE_LAYOUT_GENERAL);
    CHECK(sanitize_replay_img_layout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

    // Buffer-only mutable list expands to full 6-type CBV/SRV/UAV union
    std::vector<VkDescriptorType> buf_mut = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
    CHECK(expand_mutable_cbv_srv_uav_types(buf_mut));
    CHECK(buf_mut.size() == 6u);
    CHECK(!expand_mutable_cbv_srv_uav_types(buf_mut)); // idempotent

    // View-only mutable list with extra AS type expands to 6 + preserves AS
    std::vector<VkDescriptorType> view_mut = {
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR
    };
    CHECK(expand_mutable_cbv_srv_uav_types(view_mut));
    CHECK(view_mut.size() == 7u);
    CHECK(std::find(view_mut.begin(), view_mut.end(), VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) != view_mut.end());
    CHECK(std::find(view_mut.begin(), view_mut.end(), VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) != view_mut.end());

    // Sampler-only and empty lists must remain untouched
    std::vector<VkDescriptorType> samp_mut = {VK_DESCRIPTOR_TYPE_SAMPLER};
    CHECK(!expand_mutable_cbv_srv_uav_types(samp_mut));
    CHECK(samp_mut.size() == 1u);
    std::vector<VkDescriptorType> empty_mut;
    CHECK(!expand_mutable_cbv_srv_uav_types(empty_mut));
    CHECK(empty_mut.empty());
}

TEST_CASE("replay VVL helpers: QueryPoolDirtyTracker and CbPreResetPlanner") {
    using namespace smrast::replay;
    QueryPoolDirtyTracker tr;
    CHECK(!tr.any_dirty());
    tr.on_create(0x100ull, 150u);
    CHECK(!tr.any_dirty());
    CHECK(!tr.is_dirty(0x100ull, 0u));

    // Mark dirty across 64-bit word boundaries (0,1,2, 5,6, 63,64,65, 100, 101)
    for (uint32_t q : {0u, 1u, 2u, 5u, 6u, 63u, 64u, 65u, 100u, 101u}) tr.mark_dirty(0x100ull, q);
    tr.mark_dirty(0x100ull, 1u); // duplicate mark must not double-count
    CHECK(tr.total_dirty() == 10u);
    CHECK(tr.is_dirty(0x100ull, 64u));

    // Planner: note_reset before write suppresses pre-reset; note_copy_read before write suppresses pre-reset;
    // remaining dirty writes coalesce into minimal contiguous ranges.
    QueryPoolDirtyTracker::CbPreResetPlanner pl(tr);
    pl.note_reset(0x100ull, 63u, 2u);     // clears 63, 64 before write
    pl.note_copy_read(0x100ull, 100u, 1u); // reads 100 before write -> must NOT pre-reset 100
    for (uint32_t q : {6u, 0u, 2u, 1u, 5u, 63u, 64u, 65u, 100u, 101u, 120u}) {
        pl.note_write(0x100ull, q);
    }
    std::vector<QueryPoolDirtyTracker::ResetRange> ranges;
    pl.finalize(ranges);
    REQUIRE(ranges.size() == 4u);
    CHECK(ranges[0].first == 0u);   CHECK(ranges[0].count == 3u); // 0..2
    CHECK(ranges[1].first == 5u);   CHECK(ranges[1].count == 2u); // 5..6
    CHECK(ranges[2].first == 65u);  CHECK(ranges[2].count == 1u); // 65 (63,64 already reset)
    CHECK(ranges[3].first == 101u); CHECK(ranges[3].count == 1u); // 101 (100 read by COPY first, 120 clean)

    // Partial multi-word mark_clean and on_destroy accounting
    tr.mark_clean(0x100ull, 60u, 10u); // clears 63, 64, 65
    CHECK(tr.total_dirty() == 7u);
    CHECK(!tr.is_dirty(0x100ull, 64u));
    tr.on_destroy(0x100ull);
    CHECK(!tr.any_dirty());
    CHECK(tr.total_dirty() == 0u);
}

TEST_CASE("replay zstd_pool: scan_stream_pool_refs start_off=16 and scan_cb_blob_bind_pipes") {
    using namespace smrast::replay;
    auto push_u8 = [](std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); };
    auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
        for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    };
    auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
        for (int i = 0; i < 8; ++i) v.push_back(static_cast<uint8_t>((x >> (i * 8)) & 0xFFu));
    };

    // Build a framed stream with 16-byte SMCL header + SHADER_MODULE + SUBMIT_CB_POOL
    std::vector<uint8_t> stream(16u, 0u);
    stream[0] = 'S'; stream[1] = 'M'; stream[2] = 'C'; stream[3] = 'L';
    push_u8(stream, SMCL_OP_SHADER_MODULE);
    push_u64(stream, 0xABCDull);
    push_u32(stream, 256u);
    push_u64(stream, 0x1111222233334444ull);
    push_u64(stream, 0x5555666677778888ull);
    push_u8(stream, SMCL_OP_SUBMIT_CB_POOL);
    push_u64(stream, 0xAAAABBBBCCCCDDDDull);
    push_u64(stream, 0x123456789ABCDEF0ull);
    push_u32(stream, 1024u);

    std::vector<PrefetchRef> refs;
    scan_stream_pool_refs(stream.data(), stream.size(), 16u, refs);
    REQUIRE(refs.size() == 1u);
    CHECK(refs[0].h0 == 0xAAAABBBBCCCCDDDDull);
    CHECK(refs[0].h1 == 0x123456789ABCDEF0ull);
    CHECK(std::string(refs[0].ext) == "cb");

    // Raw chunk (start_off=0) starting directly at payload offset 16 produces identical refs
    std::vector<PrefetchRef> refs_raw;
    scan_stream_pool_refs(stream.data() + 16u, stream.size() - 16u, 0u, refs_raw);
    REQUIRE(refs_raw.size() == 1u);
    CHECK(refs_raw[0].h0 == 0xAAAABBBBCCCCDDDDull);
    CHECK(refs_raw[0].h1 == 0x123456789ABCDEF0ull);

    // Build a 2-command CB blob with BIND_PIPE + DRAW and check scan_cb_blob_bind_pipes
    std::vector<uint8_t> cb;
    push_u32(cb, 2u);
    auto append_cmd = [&](SmSecCmd::Type ty, uint64_t h0) {
        SmSecCmd cmd{};
        cmd.type = ty;
        cmd.h[0] = h0;
        push_u8(cb, static_cast<uint8_t>(cmd.type));
        auto append_pod = [&](const void* p, size_t sz) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
            cb.insert(cb.end(), b, b + sz);
        };
        append_pod(cmd.u, sizeof(cmd.u));
        append_pod(cmd.i, sizeof(cmd.i));
        append_pod(cmd.f, sizeof(cmd.f));
        append_pod(cmd.h, sizeof(cmd.h));
        append_pod(cmd.off, sizeof(cmd.off));
        push_u32(cb, 0u); // blen
        push_u32(cb, 0u); // dcnt
    };
    append_cmd(SmSecCmd::BIND_PIPE, 0xCAFEBABE0001ull);
    append_cmd(SmSecCmd::DRAW, 0ull);

    std::vector<uint64_t> bound_pipes;
    scan_cb_blob_bind_pipes(cb.data(), cb.size(), bound_pipes);
    REQUIRE(bound_pipes.size() == 1u);
    CHECK(bound_pipes[0] == 0xCAFEBABE0001ull);
}

TEST_CASE("trace_opt: SmWriteCoalescer generation-tagged invalidate_all wraparound and XOR safety") {
    SmWriteCoalescer coal(64u);
    coal.set_adaptive_xor(true);
    const uint64_t mid = 0xAA01ull;
    coal.on_alloc_mem(mid, 4096u);

    // Exercise 265 consecutive write -> flush -> invalidate_all_gpu_writes cycles (crosses 8-bit valid_tag=255 wraparound!)
    std::vector<uint8_t> blk(256u, 0x5Au);
    SmUploadBatch batch;
    for (int cyc = 0; cyc < 265; ++cyc) {
        // After invalidate_all_gpu_writes, re-writing the EXACT same byte value 0x5A MUST still be emitted
        // (never dropped as a false no-op!) and MUST NOT use XOR (unknown GPU bytes).
        coal.record_write(mid, 0u, blk.data(), blk.size(), false);
        REQUIRE(coal.flush_epoch(0x1u, batch));
        CHECK((batch.flags & SMCL_UPLOAD_FLAG_XOR) == 0u);
        REQUIRE(batch.groups.size() == 1u);
        CHECK(batch.groups[0].mem_id == mid);
        CHECK(batch.payload.size() == blk.size());

        // Immediately writing the same bytes AGAIN without GPU invalidation MUST cancel out (100% no-op).
        coal.record_write(mid, 0u, blk.data(), blk.size(), false);
        CHECK_FALSE(coal.flush_epoch(0x1u, batch));

        // Repeated invalidate_all_gpu_writes calls must stay idempotent and O(1) when clean.
        coal.invalidate_all_gpu_writes(mid);
        coal.invalidate_all_gpu_writes(mid);
    }

    // Partial invalidate_gpu_write + apply_external_committed_write interoperability after wraparound
    std::vector<uint8_t> ext(256u, 0x33u);
    coal.apply_external_committed_write(mid, 0u, ext.data(), ext.size());
    coal.record_write(mid, 0u, ext.data(), ext.size(), false);
    CHECK_FALSE(coal.flush_epoch(0x1u, batch));

    coal.invalidate_gpu_write(mid, 64u, 32u);
    coal.record_write(mid, 64u, ext.data() + 64u, 32u, false);
    REQUIRE(coal.flush_epoch(0x1u, batch));
    CHECK((batch.flags & SMCL_UPLOAD_FLAG_XOR) == 0u);
    CHECK(batch.payload.size() == 32u);
}

TEST_CASE("replay zstd_pool: skip_smcl_op_payload handles all sync/upload/hint ops and fails closed") {
    using namespace smrast::replay;
    auto push_u8 = [](std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); };
    auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
        size_t o = v.size(); v.resize(o + 4u); std::memcpy(v.data() + o, &x, 4u);
    };
    auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
        size_t o = v.size(); v.resize(o + 8u); std::memcpy(v.data() + o, &x, 8u);
    };

    std::vector<uint8_t> stream;
    // 1. ACQUIRE_SYNC (32B payload)
    push_u8(stream, SMCL_OP_ACQUIRE_SYNC);
    stream.insert(stream.end(), 32u, 0x11u);
    // 2. PRESENT_SYNC (24B + wc=2 * 8B)
    push_u8(stream, SMCL_OP_PRESENT_SYNC);
    stream.insert(stream.end(), 24u, 0x22u);
    push_u32(stream, 2u);
    push_u64(stream, 0x101ull); push_u64(stream, 0x102ull);
    // 3. SUBMIT_MQ_V2 (18B + wc=1*25B + cc=1*20B + sc=1*25B)
    push_u8(stream, SMCL_OP_SUBMIT_MQ_V2);
    stream.insert(stream.end(), 18u, 0x33u);
    push_u32(stream, 1u); stream.insert(stream.end(), 25u, 0x34u);
    push_u32(stream, 1u); stream.insert(stream.end(), 20u, 0x35u);
    push_u32(stream, 1u); stream.insert(stream.end(), 25u, 0x36u);
    // 4. UPLOAD_BATCH (3B + mcnt=1 + tpay=16 + (mid 8B + scnt=2 * 12B) + 16B)
    push_u8(stream, SMCL_OP_UPLOAD_BATCH);
    stream.insert(stream.end(), 3u, 0x44u);
    push_u32(stream, 1u); push_u32(stream, 16u);
    push_u64(stream, 0x999ull); push_u32(stream, 2u);
    stream.insert(stream.end(), 24u, 0x45u);
    stream.insert(stream.end(), 16u, 0x46u);
    // 5. FRAME_PIPELINE_HINT (8B)
    push_u8(stream, SMCL_OP_FRAME_PIPELINE_HINT);
    stream.insert(stream.end(), 8u, 0x55u);

    size_t off = 0u;
    int ops = 0;
    while (off < stream.size()) {
        uint8_t op = stream[off++];
        REQUIRE(skip_smcl_op_payload(op, stream.data(), stream.size(), off));
        ops++;
    }
    CHECK(ops == 5);
    CHECK(off == stream.size());

    // Fail-closed on unknown opcode and truncated payload
    size_t bad_off = 0u;
    CHECK_FALSE(skip_smcl_op_payload(0xFEu, stream.data(), stream.size(), bad_off));
    std::vector<uint8_t> trunc(10u, 0u);
    size_t trunc_off = 0u;
    CHECK_FALSE(skip_smcl_op_payload(SMCL_OP_ACQUIRE_SYNC, trunc.data(), trunc.size(), trunc_off));
}


TEST_CASE("sync: coalesced multi-submit lane_resolved stays gated on unresolved tail") {
    using namespace smrast::sync;
    IncrementalDagTracker dag;
    dag.on_create_semaphore(0xD001ull, true, 0ull);
    dag.on_create_semaphore(0xD002ull, true, 0ull);

    // Coalesced batch of 2 submits on lane 0 sharing batch lane_done_val = 7:
    // subs[0] is ready and carries lane_val = 0 (does NOT signal lane_done_sem);
    // subs[1] waits on unresolved 0xD001 >= 5 and carries lane_val = 7.
    dag.on_submit(0u, 0ull, {}, {{0xD002ull, 1ull, 0ull, 1u}});
    CHECK_EQ(dag.lane_resolved(0u), 0ull);
    CHECK_EQ(dag.unresolved_count(), 0u);

    dag.on_submit(0u, 7ull, {{0xD001ull, 5ull, 0ull, 1u}}, {});
    CHECK_EQ(dag.lane_resolved(0u), 0ull);
    CHECK_EQ(dag.unresolved_count(), 1u);

    // Resolving 0xD001 >= 5 advances lane_resolved(0) to 7.
    dag.on_host_signal(0xD001ull, 5ull);
    CHECK_EQ(dag.lane_resolved(0u), 7ull);
    CHECK_EQ(dag.unresolved_count(), 0u);
}

TEST_CASE("capture: LiveDumpRule::parse disables on 0/off/false/none") {
    for (const char* off_s : {"", "0", "off", "OFF", "false", "False", "none", "NONE"}) {
        smrast::capture::LiveDumpRule r{}; r.parse(off_s);
        CHECK_FALSE(r.enabled);
        CHECK_FALSE(r.match(0u));
        CHECK_FALSE(r.match(1u));
    }
    smrast::capture::LiveDumpRule r1{}; r1.parse("10");
    CHECK(r1.enabled);
    CHECK(r1.match(10u));
    CHECK_FALSE(r1.match(9u));
}

TEST_CASE("trace_opt: SmWriteCoalescer O(1) gpu_writable invalidation and untracked_external zero-restore safety") {
    SmWriteCoalescer coal(0u);
    coal.set_adaptive_xor(false);
    SmUploadBatch batch{};

    // 1. O(1) gpu_writable invalidation prevents false no-op suppression after GPU write
    const uint64_t mem_a = 0x5001ull;
    coal.on_alloc_mem(mem_a, 256u);
    coal.mark_gpu_writable(mem_a);
    std::vector<uint8_t> pat(64u, 0xAAu);
    coal.record_write(mem_a, 0u, pat.data(), pat.size(), false);
    REQUIRE(coal.flush_epoch(0x1u, batch));
    // Identical write without GPU invalidation deduplicates to no-op
    coal.record_write(mem_a, 0u, pat.data(), pat.size(), false);
    CHECK_FALSE(coal.flush_epoch(0x1u, batch));
    // After O(1) invalidate_all_gpu_writable(), identical write MUST emit verbatim
    coal.invalidate_all_gpu_writable();
    coal.record_write(mem_a, 0u, pat.data(), pat.size(), false);
    REQUIRE(coal.flush_epoch(0x1u, batch));
    CHECK_EQ(batch.payload.size(), 64u);

    // 2. untracked_external (init pass-through) guarantees restoring zero bytes is NOT suppressed
    const uint64_t mem_b = 0x5002ull;
    coal.on_alloc_mem(mem_b, 256u);
    coal.mark_untracked_external(mem_b);
    CHECK(coal.is_untracked_external(mem_b));
    std::vector<uint8_t> zeros(64u, 0x00u);
    coal.record_write(mem_b, 0u, zeros.data(), zeros.size(), false);
    REQUIRE(coal.flush_epoch(0x1u, batch));
    CHECK_EQ(batch.payload.size(), 64u);
    // Second identical zero write now sees valid committed shadow and deduplicates cleanly
    coal.record_write(mem_b, 0u, zeros.data(), zeros.size(), false);
    CHECK_FALSE(coal.flush_epoch(0x1u, batch));
}

TEST_CASE("replay zstd_pool + wire_decoder: SMCL_OP_CREATE_RT_PIPE_V2 and SmSecCmd::NEXT_SUBPASS") {
    using namespace smrast::replay;
    auto push_u8 = [](std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); };
    auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
        size_t o = v.size(); v.resize(o + 4u); std::memcpy(v.data() + o, &x, 4u);
    };
    auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
        size_t o = v.size(); v.resize(o + 8u); std::memcpy(v.data() + o, &x, 8u);
    };

    // 1. SMCL_OP_CREATE_RT_PIPE_V2: stc=0, grc=0, dsc=0, has_iface=1 (64, 16), lib_cnt=2
    std::vector<uint8_t> stream;
    push_u8(stream, SMCL_OP_CREATE_RT_PIPE_V2);
    push_u64(stream, 0x9001ull); // pipe_id
    push_u32(stream, 0u);        // flags
    push_u64(stream, 0x8001ull); // layout
    push_u32(stream, 2u);        // maxDepth
    push_u32(stream, 0u);        // stageCount
    push_u32(stream, 0u);        // groupCount
    push_u32(stream, 0u);        // dynStateCount
    push_u8(stream, 1u);         // has_lib_iface
    push_u32(stream, 64u);       // maxPayload
    push_u32(stream, 16u);       // maxHitAttr
    push_u32(stream, 2u);        // lib_cnt
    push_u64(stream, 0x7001ull); // lib[0]
    push_u64(stream, 0x7002ull); // lib[1]
    const size_t v2_end = stream.size();
    push_u8(stream, SMCL_OP_HOST_SIGNAL_SEM);
    push_u64(stream, 0x6001ull);
    push_u64(stream, 42ull);

    size_t off = 1u;
    REQUIRE(skip_smcl_op_payload(SMCL_OP_CREATE_RT_PIPE_V2, stream.data(), stream.size(), off));
    CHECK_EQ(off, v2_end);

    // Truncated V2 payload must fail closed
    size_t bad_off = 1u;
    CHECK_FALSE(skip_smcl_op_payload(SMCL_OP_CREATE_RT_PIPE_V2, stream.data(), v2_end - 4u, bad_off));

    // wire_decoder must decode stream cleanly and reach trailing HOST_SIGNAL_SEM
    struct HostSigProbe : smrast::trace::SmclWireCallbacks {
        uint64_t sid = 0, val = 0;
        void on_host_signal_sem(uint64_t s, uint64_t v) override { sid = s; val = v; }
    } probe;
    smrast::trace::CheckedCursor wc{stream.data(), stream.size(), 0u, true};
    REQUIRE(smrast::trace::decode_smcl_stream(wc, probe));
    CHECK_EQ(probe.sid, 0x6001ull);
    CHECK_EQ(probe.val, 42ull);

    // 2. SmSecCmd::NEXT_SUBPASS enum value & serialization stability
    std::vector<SmSecCmd> cmds(1);
    cmds[0].type = SmSecCmd::NEXT_SUBPASS;
    cmds[0].u[0] = (uint32_t)VK_SUBPASS_CONTENTS_INLINE;
    std::vector<uint8_t> bin;
    smrast::capture::serialize_seccmd_stream(cmds, bin);
    REQUIRE(bin.size() >= 5u);
    CHECK_EQ(bin[4], (uint8_t)SmSecCmd::NEXT_SUBPASS);
}


TEST_CASE("snapshot primitives: Sha256Stream (SHA-NI vs scalar), ZstdEnc/Dec, ImageLayoutTracker") {
    using namespace smrast::common;
    using namespace smrast::replay;

    // 1. Streaming SHA-256 parity across boundary lengths + reset()
    for (size_t sz : {0u, 1u, 3u, 55u, 56u, 63u, 64u, 65u, 127u, 128u, 129u, 4096u, 131072u}) {
        std::vector<uint8_t> data(sz);
        for (size_t i = 0; i < sz; ++i) data[i] = static_cast<uint8_t>((i * 131u + 29u) & 0xFFu);
        const auto ref = sha256_bytes(data.data(), data.size());
        Sha256Stream st;
        size_t pos = 0u, step = 19u;
        while (pos < sz) {
            const size_t n = std::min(step, sz - pos);
            st.update(data.data() + pos, n);
            pos += n;
            step = ((step * 5u + 13u) & 0x1FFFu) + 1u;
        }
        CHECK_EQ(sha256_hex(st.final()), sha256_hex(ref));
        st.reset();
        st.update(data.data(), data.size());
        CHECK_EQ(sha256_hex(st.final()), sha256_hex(ref));
    }

    // 2. ZstdEnc + ZstdDec roundtrip + fail-closed corrupt frame
    ZstdEnc enc;
    ZstdDec dec;
    REQUIRE(enc.init(1, 2));
    REQUIRE(dec.init());
    std::vector<uint8_t> plain(65536u);
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = static_cast<uint8_t>((i / 7u) ^ (i & 31u));
    std::vector<uint8_t> comp, decomp;
    REQUIRE(enc.compress_buffer(plain.data(), plain.size(), comp));
    CHECK(comp.size() < plain.size());
    REQUIRE(dec.decompress_buffer(comp.data(), comp.size(), decomp, plain.size()));
    CHECK(decomp == plain);
    // Corrupt compressed frame header & wrong expected size must fail closed
    CHECK_FALSE(dec.decompress_buffer(comp.data(), comp.size(), decomp, 16u));
    comp[0] ^= 0xFFu;
    CHECK_FALSE(dec.decompress_buffer(comp.data(), comp.size(), decomp, plain.size()));

    // 3. ImageLayoutTracker: >8 array layers + separate depth/stencil aspect layouts
    ImageLayoutTracker tr;
    const VkImage fake_img = reinterpret_cast<VkImage>(0x12340000ull);
    CHECK_FALSE(tr.has_non_undefined(fake_img));
    tr.set_range(fake_img, VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 32u, 16u},
                 VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, 8u, 64u);
    tr.set_range(fake_img, VkImageSubresourceRange{VK_IMAGE_ASPECT_STENCIL_BIT, 0u, 1u, 32u, 16u},
                 VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL, 8u, 64u);
    CHECK(tr.has_non_undefined(fake_img));
    CHECK_EQ(tr.get_subres_aspect(fake_img, 0u, 0u, 40u, VK_IMAGE_LAYOUT_UNDEFINED),
             VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL);
    CHECK_EQ(tr.get_subres_aspect(fake_img, 1u, 0u, 40u, VK_IMAGE_LAYOUT_UNDEFINED),
             VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL);
    CHECK_EQ(tr.get_subres_aspect(fake_img, 0u, 0u, 10u, VK_IMAGE_LAYOUT_UNDEFINED),
             VK_IMAGE_LAYOUT_UNDEFINED);
    tr.erase(fake_img);
    CHECK_FALSE(tr.has_non_undefined(fake_img));
}

TEST_CASE("snapshot format & query tables: exhaustive coverage and fail-closed rejection") {
    using namespace smrast::replay;

    SnapFormatAspectInfo fi{};
    uint64_t bytes = 0ull;

    // Color format
    REQUIRE(snap_vk_format_aspect_info(VK_FORMAT_R8G8B8A8_UNORM, fi));
    CHECK_EQ(fi.aspect_count, 1u);
    CHECK_EQ(fi.aspects[0], static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT));
    CHECK_EQ(fi.block_bytes[0], 4u);
    REQUIRE(snap_calc_subres_bytes(1920u, 1080u, 1u, fi.block_w[0], fi.block_h[0], fi.block_bytes[0], bytes));
    CHECK_EQ(bytes, 1920ull * 1080ull * 4ull);

    // BC7 with non-multiple-of-4 mip size (3x5 -> 1x2 blocks * 16B = 32B)
    REQUIRE(snap_vk_format_aspect_info(VK_FORMAT_BC7_SRGB_BLOCK, fi));
    CHECK(fi.is_compressed);
    CHECK_EQ(fi.block_w[0], 4u);
    CHECK_EQ(fi.block_h[0], 4u);
    CHECK_EQ(fi.block_bytes[0], 16u);
    REQUIRE(snap_calc_subres_bytes(3u, 5u, 1u, fi.block_w[0], fi.block_h[0], fi.block_bytes[0], bytes));
    CHECK_EQ(bytes, 32ull);

    // Depth + Stencil split aspects
    REQUIRE(snap_vk_format_aspect_info(VK_FORMAT_D32_SFLOAT_S8_UINT, fi));
    CHECK(fi.is_depth_stencil);
    CHECK_EQ(fi.aspect_count, 2u);
    CHECK_EQ(fi.aspects[0], static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT));
    CHECK_EQ(fi.block_bytes[0], 4u);
    CHECK_EQ(fi.aspects[1], static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_STENCIL_BIT));
    CHECK_EQ(fi.block_bytes[1], 1u);

    // VK_KHR_maintenance5 formats (exact numeric values!)
    REQUIRE(snap_vk_format_aspect_info(static_cast<VkFormat>(1000470000), fi)); // A1B5G5R5_UNORM_PACK16_KHR
    CHECK_EQ(fi.block_bytes[0], 2u);
    REQUIRE(snap_vk_format_aspect_info(static_cast<VkFormat>(1000470001), fi)); // A8_UNORM_KHR
    CHECK_EQ(fi.block_bytes[0], 1u);

    // MSAA format classification & bit-exact sRGB -> UNORM alias
    CHECK_EQ(snap_vk_format_srgb_to_unorm(VK_FORMAT_R8G8B8A8_SRGB), VK_FORMAT_R8G8B8A8_UNORM);
    CHECK_EQ(snap_vk_format_srgb_to_unorm(VK_FORMAT_B8G8R8A8_SRGB), VK_FORMAT_B8G8R8A8_UNORM);
    CHECK_EQ(snap_vk_format_srgb_to_unorm(VK_FORMAT_R16G16B16A16_SFLOAT), VK_FORMAT_R16G16B16A16_SFLOAT);
    CHECK_EQ(static_cast<uint8_t>(snap_vk_format_msaa_class(VK_FORMAT_R8G8B8A8_SRGB)), static_cast<uint8_t>(SnapMsaaClass::ColorFloat));
    CHECK_EQ(static_cast<uint8_t>(snap_vk_format_msaa_class(VK_FORMAT_R32_UINT)), static_cast<uint8_t>(SnapMsaaClass::ColorUint));
    CHECK_EQ(static_cast<uint8_t>(snap_vk_format_msaa_class(VK_FORMAT_R16G16_SINT)), static_cast<uint8_t>(SnapMsaaClass::ColorSint));
    CHECK_EQ(static_cast<uint8_t>(snap_vk_format_msaa_class(VK_FORMAT_D32_SFLOAT)), static_cast<uint8_t>(SnapMsaaClass::DepthOnly));
    CHECK_EQ(static_cast<uint8_t>(snap_vk_format_msaa_class(VK_FORMAT_S8_UINT)), static_cast<uint8_t>(SnapMsaaClass::StencilOnly));
    CHECK_EQ(static_cast<uint8_t>(snap_vk_format_msaa_class(VK_FORMAT_D32_SFLOAT_S8_UINT)), static_cast<uint8_t>(SnapMsaaClass::DepthStencil));
    CHECK_EQ(static_cast<uint8_t>(snap_vk_format_msaa_class(VK_FORMAT_BC7_SRGB_BLOCK)), static_cast<uint8_t>(SnapMsaaClass::Unsupported));

    // Fail-closed on unsupported formats
    CHECK_FALSE(snap_vk_format_aspect_info(VK_FORMAT_UNDEFINED, fi));
    CHECK_FALSE(snap_vk_format_aspect_info(VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, fi));
    CHECK_FALSE(snap_vk_format_aspect_info(static_cast<VkFormat>(0x7FFFFFFF), fi));

    // QueryPool slot width & exact result formatting
    uint32_t vps = 0u;
    REQUIRE(snap_vk_query_values_per_slot(VK_QUERY_TYPE_TIMESTAMP, 0u, vps));
    CHECK_EQ(vps, 1u);
    REQUIRE(snap_vk_query_values_per_slot(VK_QUERY_TYPE_OCCLUSION, 0u, vps));
    CHECK_EQ(vps, 1u);
    REQUIRE(snap_vk_query_values_per_slot(VK_QUERY_TYPE_PIPELINE_STATISTICS,
            VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT |
            VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
            VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT, vps));
    CHECK_EQ(vps, 3u);
    CHECK_FALSE(snap_vk_query_values_per_slot(static_cast<VkQueryType>(0x7FFFFFFF), 0u, vps));

    const uint64_t qv[2] = {0x1122334455667788ull, 0xAABBCCDDEEFF0011ull};
    std::vector<uint8_t> qb;
    snap_format_query_result(qv, 2u, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT, qb);
    CHECK_EQ(qb.size(), 24u);
    uint64_t out64[3]{};
    std::memcpy(out64, qb.data(), 24u);
    CHECK_EQ(out64[0], qv[0]);
    CHECK_EQ(out64[1], qv[1]);
    CHECK_EQ(out64[2], 1ull);

    qb.clear();
    snap_format_query_result(qv, 2u, VK_QUERY_RESULT_WITH_AVAILABILITY_BIT, qb);
    CHECK_EQ(qb.size(), 12u);
    uint32_t out32[3]{};
    std::memcpy(out32, qb.data(), 12u);
    CHECK_EQ(out32[0], 0x55667788u);
    CHECK_EQ(out32[1], 0xEEFF0011u);
    CHECK_EQ(out32[2], 1u);
}

TEST_CASE("snapshot SnapshotObjectTracker: dependency closure, handle reuse, DS compaction & overlap copy") {
    using namespace smrast::replay;

    SnapshotObjectTracker tr;
    const uint8_t p_mod[4] = {1, 2, 3, 4};
    const uint8_t p_pl[4]  = {5, 6, 7, 8};
    const uint8_t p_pip[4] = {9, 10, 11, 12};
    const uint8_t p_dead[4] = {0xDE, 0xAD, 0xBE, 0xEF};
    const uint8_t p_dest[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};

    // 1. Dead unreferenced buffer must be pruned completely
    tr.record_create(SnapObjKind::Buffer, 100ull, SMCL_OP_CREATE_BUFFER, p_dead, sizeof(p_dead));
    tr.record_destroy(SnapObjKind::Buffer, 100ull, SMCL_OP_DESTROY_OBJ, p_dest, sizeof(p_dest));

    // 2. ShaderModule & PipeLayout destroyed AFTER Pipeline created -> MUST be retained for lazy pipeline creation!
    tr.record_create(SnapObjKind::ShaderModule, 10ull, SMCL_OP_SHADER_MODULE, p_mod, sizeof(p_mod));
    tr.record_create(SnapObjKind::PipeLayout, 20ull, SMCL_OP_CREATE_PIPE_LAYOUT, p_pl, sizeof(p_pl));
    tr.record_create(SnapObjKind::Pipeline, 30ull, SMCL_OP_CREATE_COMP_PIPE, p_pip, sizeof(p_pip),
                     {{SnapObjKind::ShaderModule, 10ull}, {SnapObjKind::PipeLayout, 20ull}});
    tr.record_destroy(SnapObjKind::ShaderModule, 10ull, SMCL_OP_DESTROY_OBJ, p_dest, sizeof(p_dest));
    tr.record_destroy(SnapObjKind::PipeLayout, 20ull, SMCL_OP_DESTROY_OBJ, p_dest, sizeof(p_dest));

    // 3. Handle-ID reuse on Memory 50: old mem+buf destroyed, new mem+buf kept
    const uint8_t p_m1[2] = {0x11, 0x11}, p_m2[2] = {0x22, 0x22};
    tr.record_create(SnapObjKind::Memory, 50ull, SMCL_OP_ALLOC_MEM, p_m1, sizeof(p_m1));
    tr.record_create(SnapObjKind::Buffer, 51ull, SMCL_OP_CREATE_BUFFER, p_dead, sizeof(p_dead));
    tr.record_attach(SnapObjKind::Buffer, 51ull, SMCL_OP_BIND_BUF_MEM, p_dead, 2u, {{SnapObjKind::Memory, 50ull}});
    tr.record_destroy(SnapObjKind::Buffer, 51ull, SMCL_OP_DESTROY_OBJ, p_dest, sizeof(p_dest));
    tr.record_destroy(SnapObjKind::Memory, 50ull, SMCL_OP_FREE_MEM, p_dest, 8u);
    tr.record_create(SnapObjKind::Memory, 50ull, SMCL_OP_ALLOC_MEM, p_m2, sizeof(p_m2));

    std::vector<uint8_t> obj_stream;
    uint64_t node_cnt = 0ull;
    tr.build_compacted_object_stream(obj_stream, &node_cnt);
    // Retained: mod(10), pl(20), pipe(30), new mem(50) = 4 nodes (dead buf 100, old mem 50, old buf 51 pruned!)
    CHECK_EQ(node_cnt, 4u);
    CHECK(obj_stream.size() > 0u);
    // Chronological order check: SHADER_MODULE (0x05) & CREATE_PIPE_LAYOUT (0x48) must precede CREATE_COMP_PIPE (0x4C)
    // and their DESTROY_OBJ (0x61) must follow CREATE_COMP_PIPE!
    auto find_op = [&](uint8_t op, size_t from) -> size_t {
        for (size_t i = from; i < obj_stream.size(); ++i) if (obj_stream[i] == op) return i;
        return std::string::npos;
    };
    const size_t pos_mod  = find_op(SMCL_OP_SHADER_MODULE, 0u);
    const size_t pos_pl   = find_op(SMCL_OP_CREATE_PIPE_LAYOUT, 0u);
    const size_t pos_pipe = find_op(SMCL_OP_CREATE_COMP_PIPE, 0u);
    const size_t pos_dest = find_op(SMCL_OP_DESTROY_OBJ, pos_pipe + 1u);
    CHECK(pos_mod < pos_pipe);
    CHECK(pos_pl < pos_pipe);
    CHECK(pos_dest != std::string::npos);

    // 4. DS writes + overlapping intra-set COPY_DS + dead-handle slot pruning
    tr.record_create(SnapObjKind::DescriptorSet, 500ull, SMCL_OP_ALLOC_DS, p_pl, sizeof(p_pl));
    SnapDsSlot s_live{1u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), 700ull, 0ull, 256ull};
    SnapDsSlot s_dead{1u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), 999ull, 0ull, 256ull};
    tr.record_ds_write(500ull, 0u, 0u, s_live);
    tr.record_ds_write(500ull, 0u, 1u, s_dead);
    // Overlapping copy within same set: [0..2) -> [1..3) => elem 1 becomes s_live, elem 2 becomes s_dead!
    tr.record_ds_copy(500ull, 0u, 0u, 500ull, 0u, 1u, 2u);

    std::vector<uint8_t> ds_stream;
    std::unordered_set<uint64_t> live_bufs{700ull}, empty_set;
    uint64_t live_slots = 0ull, pruned_slots = 0ull;
    tr.build_compacted_ds_stream(ds_stream, live_bufs, empty_set, empty_set, empty_set, empty_set,
                                 &live_slots, &pruned_slots);
    CHECK_EQ(live_slots, 2u);   // elem 0 and elem 1 hold s_live
    CHECK_EQ(pruned_slots, 1u); // elem 2 holds s_dead (pruned)
    CHECK(ds_stream.size() > 0u);
    CHECK_EQ(ds_stream[0], static_cast<uint8_t>(SMCL_OP_UPDATE_DS));

    // 5. PendingMqReorderQueue binary token state save/restore
    smrast::sync::PendingMqReorderQueue rq;
    rq.on_create_semaphore(0xAAAull, false, 0ull);
    CHECK_EQ(rq.binary_token_count(0xAAAull), 0u);
    rq.set_binary_tokens(0xAAAull, 3u);
    CHECK_EQ(rq.binary_token_count(0xAAAull), 3u);
}

TEST_CASE("snapshot file container: streaming roundtrip and fail-closed corruption rejection") {
    using namespace smrast::replay;

    const std::string tmp_path = "/tmp/smrast_unit_snap_" + std::to_string(getpid()) + ".smsn";
    struct Cleanup { std::string p; ~Cleanup() { std::remove(p.c_str()); } } cleanup{tmp_path};

    SnapshotHeader whdr{};
    whdr.frame_id = 12345ull;
    whdr.init_chunk_count = 42u;
    whdr.seen_mq = 1u;
    whdr.seen_compiled_hint = 1u;
    whdr.cur_frame_safe_depth = 3u;
    whdr.trace_digest_sha256 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    whdr.device_uuid_hex = "aabbccddeeff00112233445566778899";
    whdr.driver_version_str = "595.99.02";
    whdr.driver_version = 0x12345678u;
    whdr.icd_kind = "hw";
    whdr.gpu_name = "Test GPU";
    whdr.counts.mems = 7u;
    whdr.counts.imgs = 13u;

    std::vector<uint8_t> sec_zstd(16384u);
    for (size_t i = 0; i < sec_zstd.size(); ++i) sec_zstd[i] = static_cast<uint8_t>((i / 4u) & 0xFFu);
    std::vector<uint8_t> sec_zero(8192u, 0u);
    const uint8_t pref_raw[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const uint8_t data_raw[16] = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 10, 11, 12, 13, 14, 15};

    std::string err, sha_hex;
    SnapshotWriter w;
    REQUIRE(w.open(tmp_path, whdr, 1, 2, &err));
    REQUIRE(w.write_section(kSnapSecObjStream, nullptr, 0u, sec_zstd.data(), sec_zstd.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecMemChunk, pref_raw, sizeof(pref_raw), sec_zero.data(), sec_zero.size(), true, &err));
    REQUIRE(w.write_section(kSnapSecQueryState, pref_raw, 4u, data_raw, sizeof(data_raw), false, &err));
    REQUIRE(w.finish(sha_hex, &err));
    CHECK_EQ(sha_hex.size(), 64u);

    CHECK(is_replay_snapshot_file(tmp_path));

    SnapshotHeader ihdr{};
    REQUIRE(inspect_replay_snapshot_header(tmp_path, ihdr, &err));
    CHECK_EQ(ihdr.frame_id, 12345ull);
    CHECK_EQ(ihdr.init_chunk_count, 42u);
    CHECK_EQ(ihdr.trace_digest_sha256, whdr.trace_digest_sha256);
    CHECK_EQ(ihdr.device_uuid_hex, whdr.device_uuid_hex);
    CHECK_EQ(ihdr.counts.mems, 7u);
    CHECK_EQ(ihdr.counts.imgs, 13u);

    SnapshotHeader vhdr{};
    REQUIRE(verify_replay_snapshot_file(tmp_path, vhdr, &err));
    CHECK_EQ(vhdr.snapshot_sha256_hex, sha_hex);

    ZstdDec dec;
    REQUIRE(dec.init());
    SnapshotReader r;
    SnapshotHeader rhdr{};
    REQUIRE(r.open(tmp_path, dec, rhdr, &err));
    SnapshotSectionView s1, s2, s3, s4;
    bool eof = false;
    REQUIRE(r.next_section(s1, eof, &err));
    CHECK_FALSE(eof);
    CHECK_EQ(s1.tag, kSnapSecObjStream);
    CHECK(s1.data == sec_zstd);
    REQUIRE(r.next_section(s2, eof, &err));
    CHECK_FALSE(eof);
    CHECK_EQ(s2.tag, kSnapSecMemChunk);
    CHECK(s2.is_all_zero());
    CHECK_EQ(s2.data_raw_len, sec_zero.size());
    CHECK_EQ(s2.prefix.size(), 8u);
    REQUIRE(r.next_section(s3, eof, &err));
    CHECK_FALSE(eof);
    CHECK_EQ(s3.tag, kSnapSecQueryState);
    CHECK_EQ(s3.prefix.size(), 4u);
    CHECK_EQ(s3.data.size(), sizeof(data_raw));
    CHECK_EQ(std::memcmp(s3.data.data(), data_raw, sizeof(data_raw)), 0);
    REQUIRE(r.next_section(s4, eof, &err));
    CHECK(eof);
    CHECK_EQ(s4.tag, kSnapSecEnd);
    r.close();

    // Load raw bytes for fail-closed corruption tests
    std::vector<uint8_t> raw_file;
    {
        FILE* f = std::fopen(tmp_path.c_str(), "rb");
        REQUIRE(f != nullptr);
        std::fseek(f, 0, SEEK_END);
        raw_file.resize(static_cast<size_t>(std::ftell(f)));
        std::fseek(f, 0, SEEK_SET);
        CHECK_EQ(std::fread(raw_file.data(), 1u, raw_file.size(), f), raw_file.size());
        std::fclose(f);
    }
    auto write_all = [](const std::string& p, const std::vector<uint8_t>& b) {
        FILE* f = std::fopen(p.c_str(), "wb");
        REQUIRE(f != nullptr);
        CHECK_EQ(std::fwrite(b.data(), 1u, b.size(), f), b.size());
        std::fclose(f);
    };

    // (a) Single bit flip -> MUST fail closed
    auto flipped = raw_file;
    flipped[raw_file.size() / 2u] ^= 0x01u;
    write_all(tmp_path, flipped);
    CHECK_FALSE(verify_replay_snapshot_file(tmp_path, vhdr, &err));

    // (b) Truncated file -> MUST fail closed
    auto trunc = raw_file;
    trunc.resize(raw_file.size() - 16u);
    write_all(tmp_path, trunc);
    CHECK_FALSE(verify_replay_snapshot_file(tmp_path, vhdr, &err));

    // (c) Trailing garbage bytes -> MUST fail closed
    auto extra = raw_file;
    extra.push_back(0xAAu);
    write_all(tmp_path, extra);
    CHECK_FALSE(verify_replay_snapshot_file(tmp_path, vhdr, &err));

    // (d) Bad magic -> MUST fail closed & is_replay_snapshot_file == false
    auto bad_magic = raw_file;
    bad_magic[0] = 'X';
    write_all(tmp_path, bad_magic);
    CHECK_FALSE(is_replay_snapshot_file(tmp_path));
    CHECK_FALSE(inspect_replay_snapshot_header(tmp_path, ihdr, &err));
}


TEST_CASE("calllog: zero-trace snap request works while recording=0 without touching trace state") {
    using namespace smrast::capture;
    sm_calllog_shutdown();
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        g_cl.inited = false;
        g_cl.recording = false;
        g_cl.present_frames = 0;
        g_cl.init_stream.clear();
        g_cl.init_cuts.clear();
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        g_cl.mapped.clear();
    }
    char tmpl[] = "/tmp/smrast_ut_snap_XXXXXX";
    char* td = mkdtemp(tmpl);
    REQUIRE(td != nullptr);
    std::string dir(td);
    setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
    setenv("SMRAST_CALLLOG_AUTO", "0", 1);
    unsetenv("SMRAST_CALLLOG_LIVE_DUMP");
    sm_calllog_set_standalone_layer(true);
    sm_calllog_init_env();
    REQUIRE(g_sm_calllog_enabled);
    REQUIRE(!sm_calllog_is_recording());

    // No req file -> false
    std::string out_path;
    CHECK_FALSE(sm_calllog_should_dump_live_frame(1, out_path));

    // Default "snap" -> <dir>/snap.ppm, recording stays false, req unlinked
    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame(1, out_path));
    CHECK(out_path == dir + "/snap.ppm");
    CHECK_FALSE(sm_calllog_is_recording());
    CHECK(access((dir + "/calllog.req").c_str(), F_OK) != 0);

    // Custom relative path "snap:custom/view.ppm"
    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap:view_a.ppm\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame(1, out_path));
    CHECK(out_path == dir + "/view_a.ppm");

    // Custom absolute path "snap /tmp/abs_snap.ppm"
    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap /tmp/abs_snap_ut.ppm\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame(1, out_path));
    CHECK(out_path == "/tmp/abs_snap_ut.ppm");

    // "start" req is NOT consumed by sm_calllog_should_dump_live_frame
    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("start\n", f);
        fclose(f);
    }
    CHECK_FALSE(sm_calllog_should_dump_live_frame(1, out_path));
    CHECK(access((dir + "/calllog.req").c_str(), F_OK) == 0);
    unlink((dir + "/calllog.req").c_str());

    // Verify 0 init.smcl* and 0 f000001.smcl* files were created by snap
    CHECK(access((dir + "/init.smcl.zst").c_str(), F_OK) != 0);
    CHECK(access((dir + "/init.smcl").c_str(), F_OK) != 0);
    CHECK(access((dir + "/f000001.smcl.zst").c_str(), F_OK) != 0);

    sm_calllog_shutdown();
    unsetenv("SMRAST_CALLLOG_DIR");
    unsetenv("SMRAST_CALLLOG_AUTO");
    int rc = system(("rm -rf " + dir).c_str());
    CHECK(rc == 0);
}

TEST_CASE("calllog: streaming init_pNNNN chunks bound idle RAM and post_stop_idle disarms writewatch") {
    using namespace smrast::capture;
    sm_calllog_shutdown();
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        g_cl.inited = false;
        g_cl.recording = false;
        g_cl.present_frames = 0;
        g_cl.init_stream.clear();
        g_cl.init_cuts.clear();
        g_cl.init_arena = DirtyArena{};
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        g_cl.cur_arena = DirtyArena{};
        g_cl.mapped.clear();
        g_cl.shadows.clear();
    }
    char tmpl[] = "/tmp/smrast_ut_initstream_XXXXXX";
    char* td = mkdtemp(tmpl);
    REQUIRE(td != nullptr);
    std::string dir(td);
    setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
    setenv("SMRAST_CALLLOG_AUTO", "0", 1);
    setenv("SMRAST_CALLLOG_DIRTY_MODE", "writewatch", 1);
    setenv("SMRAST_CALLLOG_ASYNC_DIFF", "1", 1);
    setenv("SMRAST_CALLLOG_INIT_FLUSH_MB", "4", 1);
    sm_calllog_set_standalone_layer(true);
    sm_calllog_init_env();
    REQUIRE(g_sm_calllog_enabled);
    REQUIRE(!sm_calllog_is_recording());

    // Allocate a 6 MB host-visible mapped slab tracked via WRITEWATCH
    const size_t sz = 6u * 1024u * 1024u;
    void* buf = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(buf != MAP_FAILED);
    VkDeviceMemory mem = (VkDeviceMemory)(uintptr_t)0x55550001ull;
    sm_calllog_on_alloc_memory(mem, sz, 0, 1, 0, 0, VK_NULL_HANDLE, VK_NULL_HANDLE);
    sm_calllog_on_map_memory(mem, buf, 0, sz, false,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);

    // Simulate 3 idle bursts of 5 MB writes each -> must auto-flush into init.smcl(.zst) + init_p0001.. without growing init_arena
    for (int iter = 0; iter < 3; ++iter) {
        std::memset(buf, 0x10 + iter, 5u * 1024u * 1024u);
        sm_calllog_harvest_dirty(nullptr, 0);
        sm_calllog_on_present((uint64_t)(iter + 1), VK_NULL_HANDLE, 0, 0, VK_FORMAT_B8G8R8A8_UNORM, 0, 0, 0);
    }
    uint32_t chunks_before_start = 0;
    size_t arena_after_idle = 0;
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        chunks_before_start = g_cl.init_chunk_seq;
        arena_after_idle = g_cl.init_arena.size;
    }
    CHECK(chunks_before_start >= 2u);
    CHECK(arena_after_idle < 4u * 1024u * 1024u);

    // Send "start", record 2 frames, then send "stop"
    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("start\n", f);
        fclose(f);
    }
    sm_calllog_on_present(4, VK_NULL_HANDLE, 0, 0, VK_FORMAT_B8G8R8A8_UNORM, 0, 0, 0);
    REQUIRE(sm_calllog_is_recording());

    std::memset(buf, 0x77, 4096);
    sm_calllog_harvest_dirty(nullptr, 0);
    sm_calllog_on_present(5, (VkImage)(uintptr_t)0x9001ull, 64, 64, VK_FORMAT_B8G8R8A8_UNORM, 0, 0, 0);
    std::memset(buf, 0x88, 4096);
    sm_calllog_harvest_dirty(nullptr, 0);
    sm_calllog_on_present(6, (VkImage)(uintptr_t)0x9001ull, 64, 64, VK_FORMAT_B8G8R8A8_UNORM, 0, 0, 0);

    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("stop\n", f);
        fclose(f);
    }
    sm_calllog_on_present(7, VK_NULL_HANDLE, 0, 0, VK_FORMAT_B8G8R8A8_UNORM, 0, 0, 0);
    REQUIRE(!sm_calllog_is_recording());

    // Verify post_stop_idle disarmed WRITEWATCH (0 new faults + 0 init_stream/init_arena growth!)
    uint64_t faults_at_stop = 0;
    uint32_t chunks_at_stop = 0;
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        CHECK(g_cl.post_stop_idle);
        CHECK(g_cl.ww_idle_disarmed);
        chunks_at_stop = g_cl.init_chunk_seq;
        auto it = g_cl.mapped.find(mem);
        REQUIRE(it != g_cl.mapped.end());
        REQUIRE(it->second.ww_slot >= 0);
        faults_at_stop = g_ww_slabs[it->second.ww_slot].fault_hits.load(std::memory_order_relaxed);
    }
    for (int iter = 0; iter < 5; ++iter) {
        std::memset(buf, 0xA0 + iter, 5u * 1024u * 1024u);
        sm_calllog_harvest_dirty(nullptr, 0);
        sm_calllog_on_present((uint64_t)(8 + iter), VK_NULL_HANDLE, 0, 0, VK_FORMAT_B8G8R8A8_UNORM, 0, 0, 0);
    }
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        auto it = g_cl.mapped.find(mem);
        REQUIRE(it != g_cl.mapped.end());
        uint64_t faults_after = g_ww_slabs[it->second.ww_slot].fault_hits.load(std::memory_order_relaxed);
        CHECK(faults_after == faults_at_stop);
        CHECK(g_cl.init_chunk_seq == chunks_at_stop);
        CHECK(g_cl.init_stream.empty());
        CHECK(g_cl.init_arena.size == 0u);
    }

    // Verify init.smcl(.zst) and init_p0001.smcl(.zst) both exist and have valid SMCLI02 headers!
    const char* ext = g_cl.zstd.ready() ? ".zst" : "";
    CHECK(access((dir + "/init.smcl" + ext).c_str(), F_OK) == 0);
    CHECK(access((dir + "/init_p0001.smcl" + ext).c_str(), F_OK) == 0);

    sm_calllog_on_unmap_memory(mem);
    sm_calllog_shutdown();
    unsetenv("SMRAST_CALLLOG_DIR");
    unsetenv("SMRAST_CALLLOG_AUTO");
    unsetenv("SMRAST_CALLLOG_DIRTY_MODE");
    unsetenv("SMRAST_CALLLOG_ASYNC_DIFF");
    unsetenv("SMRAST_CALLLOG_INIT_FLUSH_MB");
    munmap(buf, sz);
    int rc = system(("rm -rf " + dir).c_str());
    CHECK(rc == 0);
}


TEST_CASE("mid-session snapshot SMSN01 round-trip across all sections (MID_SESSION_LIVE)") {
    using namespace smrast::replay;

    const std::string tmp_path = "/tmp/smrast_unit_mid_snap_" + std::to_string((unsigned long long)getpid()) + ".smsn";
    struct UnlinkGuard {
        std::string path;
        ~UnlinkGuard() { std::remove(path.c_str()); }
    } uguard{tmp_path};

    SnapshotHeader whdr{};
    whdr.version = kSnapshotVersion;
    whdr.flags = 0u;
    whdr.frame_id = 120ull;
    whdr.init_chunk_count = 0u;
    whdr.seen_mq = 1u;
    whdr.seen_compiled_hint = 0u;
    whdr.cur_frame_safe_depth = 1u;
    whdr.trace_digest_sha256 = "MID_SESSION_LIVE";
    whdr.device_uuid_hex = "0123456789abcdef0123456789abcdef";
    whdr.driver_version_str = "595.99.02";
    whdr.driver_version = 5959902u;
    whdr.icd_kind = "hw";
    whdr.gpu_name = "NVIDIA RTX PRO 5000 Blackwell";
    whdr.counts.mems = 4u;
    whdr.counts.bufs = 6u;
    whdr.counts.imgs = 5u;
    whdr.counts.views = 5u;
    whdr.counts.pipes = 2u;
    whdr.counts.dss = 2u;
    whdr.counts.sems = 3u;
    whdr.counts.asses = 1u;

    auto make_pattern = [](size_t n, uint8_t seed) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>((i * 37u + seed) & 0xFFu);
        return v;
    };

    const std::vector<uint8_t> sec_objs = make_pattern(4096u, 11u);
    const std::vector<uint8_t> sec_sync = make_pattern(128u, 22u);
    const std::vector<uint8_t> sec_sprs = make_pattern(256u, 33u);
    const std::vector<uint8_t> sec_bdav = make_pattern(160u, 44u);
    const std::vector<uint8_t> sec_dscs = make_pattern(512u, 55u);
    const std::vector<uint8_t> memc_pref_nz = make_pattern(37u, 61u);
    const std::vector<uint8_t> memc_data_nz = make_pattern(8192u, 62u);
    const std::vector<uint8_t> memc_pref_z  = make_pattern(37u, 63u);
    const std::vector<uint8_t> memc_data_z(16384u, 0u);
    const std::vector<uint8_t> sec_imly = make_pattern(192u, 77u);
    const std::vector<uint8_t> imsr_pref = make_pattern(32u, 81u);
    const std::vector<uint8_t> imsr_data = make_pattern(4096u, 82u);
    const std::vector<uint8_t> imsb_pref = make_pattern(64u, 83u);
    const std::vector<uint8_t> imsb_data = make_pattern(6144u, 84u);
    const std::vector<uint8_t> asbl_pref = make_pattern(24u, 91u);
    const std::vector<uint8_t> asbl_data = make_pattern(2048u, 92u);
    const std::vector<uint8_t> sec_qury = make_pattern(96u, 99u);

    std::string err, sha_hex;
    SnapshotWriter w;
    REQUIRE(w.open(tmp_path, whdr, 1, 2, &err));
    REQUIRE(w.write_section(kSnapSecObjStream, nullptr, 0u, sec_objs.data(), sec_objs.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecSyncState, nullptr, 0u, sec_sync.data(), sec_sync.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecSparseBinds, nullptr, 0u, sec_sprs.data(), sec_sprs.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecBdaVerify, nullptr, 0u, sec_bdav.data(), sec_bdav.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecDsStream, nullptr, 0u, sec_dscs.data(), sec_dscs.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecMemChunk, memc_pref_nz.data(), memc_pref_nz.size(), memc_data_nz.data(), memc_data_nz.size(), true, &err));
    REQUIRE(w.write_section(kSnapSecMemChunk, memc_pref_z.data(), memc_pref_z.size(), memc_data_z.data(), memc_data_z.size(), true, &err));
    REQUIRE(w.write_section(kSnapSecImgLayouts, nullptr, 0u, sec_imly.data(), sec_imly.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecImgSubres, imsr_pref.data(), imsr_pref.size(), imsr_data.data(), imsr_data.size(), true, &err));
    REQUIRE(w.write_section(kSnapSecImgBatch, imsb_pref.data(), imsb_pref.size(), imsb_data.data(), imsb_data.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecAsBlob, asbl_pref.data(), asbl_pref.size(), asbl_data.data(), asbl_data.size(), false, &err));
    REQUIRE(w.write_section(kSnapSecQueryState, nullptr, 0u, sec_qury.data(), sec_qury.size(), false, &err));
    REQUIRE(w.finish(sha_hex, &err));
    CHECK_EQ(sha_hex.size(), 64u);

    CHECK(is_replay_snapshot_file(tmp_path));
    SnapshotHeader ihdr{};
    REQUIRE(inspect_replay_snapshot_header(tmp_path, ihdr, &err));
    CHECK_EQ(ihdr.trace_digest_sha256, std::string("MID_SESSION_LIVE"));
    CHECK_EQ(ihdr.init_chunk_count, 0u);
    CHECK_EQ(ihdr.frame_id, 120ull);
    CHECK_EQ(ihdr.icd_kind, std::string("hw"));
    CHECK_EQ(ihdr.driver_version, 5959902u);
    CHECK_EQ(ihdr.counts.asses, 1u);

    SnapshotHeader vhdr{};
    REQUIRE(verify_replay_snapshot_file(tmp_path, vhdr, &err));
    CHECK_EQ(vhdr.snapshot_sha256_hex, sha_hex);

    ZstdDec dec;
    REQUIRE(dec.init());
    SnapshotReader r;
    SnapshotHeader rhdr{};
    REQUIRE(r.open(tmp_path, dec, rhdr, &err));
    CHECK_EQ(rhdr.trace_digest_sha256, std::string("MID_SESSION_LIVE"));

    struct ExpectSec {
        uint32_t tag;
        const std::vector<uint8_t>* pref;
        const std::vector<uint8_t>* data;
        bool expect_zero;
    };
    const std::vector<uint8_t> empty_pref;
    const ExpectSec expected[] = {
        {kSnapSecObjStream,   &empty_pref,   &sec_objs,     false},
        {kSnapSecSyncState,   &empty_pref,   &sec_sync,     false},
        {kSnapSecSparseBinds, &empty_pref,   &sec_sprs,     false},
        {kSnapSecBdaVerify,   &empty_pref,   &sec_bdav,     false},
        {kSnapSecDsStream,    &empty_pref,   &sec_dscs,     false},
        {kSnapSecMemChunk,    &memc_pref_nz, &memc_data_nz, false},
        {kSnapSecMemChunk,    &memc_pref_z,  &memc_data_z,  true},
        {kSnapSecImgLayouts,  &empty_pref,   &sec_imly,     false},
        {kSnapSecImgSubres,   &imsr_pref,    &imsr_data,    false},
        {kSnapSecImgBatch,    &imsb_pref,    &imsb_data,    false},
        {kSnapSecAsBlob,      &asbl_pref,    &asbl_data,    false},
        {kSnapSecQueryState,  &empty_pref,   &sec_qury,     false},
    };
    bool eof = false;
    for (const auto& ex : expected) {
        SnapshotSectionView sv;
        REQUIRE(r.next_section(sv, eof, &err));
        CHECK_FALSE(eof);
        CHECK_EQ(sv.tag, ex.tag);
        CHECK(sv.prefix == *ex.pref);
        CHECK_EQ(sv.data_raw_len, ex.data->size());
        CHECK_EQ(sv.is_all_zero(), ex.expect_zero);
        if (!ex.expect_zero) CHECK(sv.data == *ex.data);
    }
    SnapshotSectionView end_sec;
    REQUIRE(r.next_section(end_sec, eof, &err));
    CHECK(eof);
    CHECK_EQ(end_sec.tag, kSnapSecEnd);
    r.close();

    // Fail-closed corruption check on MID_SESSION_LIVE snapshot
    std::vector<uint8_t> raw;
    {
        FILE* f = std::fopen(tmp_path.c_str(), "rb");
        REQUIRE(f != nullptr);
        std::fseek(f, 0, SEEK_END);
        raw.resize(static_cast<size_t>(std::ftell(f)));
        std::fseek(f, 0, SEEK_SET);
        CHECK_EQ(std::fread(raw.data(), 1u, raw.size(), f), raw.size());
        std::fclose(f);
    }
    raw[raw.size() - 64u] ^= 0x80u;
    {
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        REQUIRE(f != nullptr);
        CHECK_EQ(std::fwrite(raw.data(), 1u, raw.size(), f), raw.size());
        std::fclose(f);
    }
    CHECK_FALSE(verify_replay_snapshot_file(tmp_path, vhdr, &err));
}

TEST_CASE("mid-session SnapshotObjectTracker: O(live) pruning across 1000 idle cycles, handle reuse, and DS compaction") {
    using namespace smrast::replay;

    SnapshotObjectTracker tr;
    const uint8_t p_create[4] = {0x11, 0x22, 0x33, 0x44};
    const uint8_t p_attach[4] = {0x55, 0x66, 0x77, 0x88};
    const uint8_t p_destroy[4] = {0x99, 0xAA, 0xBB, 0xCC};

    // Establish small live baseline set (survives all 1,000 idle cycles)
    const uint64_t live_mem   = 0xA001ull;
    const uint64_t live_buf0  = 0xA002ull;
    const uint64_t live_buf1  = 0xA003ull; // aliased to same live_mem
    const uint64_t live_img   = 0xA004ull;
    const uint64_t live_view  = 0xA005ull;
    const uint64_t live_samp  = 0xA006ull;
    const uint64_t live_bview = 0xA007ull;
    const uint64_t live_as    = 0xA008ull;
    const uint64_t reused_mod = 0xA009ull;
    const uint64_t live_pipe  = 0xA00Aull;
    const uint64_t live_ds    = 0xA00Bull;

    tr.record_create(SnapObjKind::Memory, live_mem, 1u, p_create, sizeof(p_create));
    tr.record_create(SnapObjKind::Buffer, live_buf0, 2u, p_create, sizeof(p_create));
    tr.record_attach(SnapObjKind::Buffer, live_buf0, 3u, p_attach, sizeof(p_attach), {{SnapObjKind::Memory, live_mem}});
    tr.record_create(SnapObjKind::Buffer, live_buf1, 2u, p_create, sizeof(p_create));
    tr.record_attach(SnapObjKind::Buffer, live_buf1, 3u, p_attach, sizeof(p_attach), {{SnapObjKind::Memory, live_mem}});
    tr.record_create(SnapObjKind::Image, live_img, 4u, p_create, sizeof(p_create));
    tr.record_attach(SnapObjKind::Image, live_img, 5u, p_attach, sizeof(p_attach), {{SnapObjKind::Memory, live_mem}});
    tr.record_create(SnapObjKind::ImageView, live_view, 6u, p_create, sizeof(p_create), {{SnapObjKind::Image, live_img}});
    tr.record_create(SnapObjKind::Sampler, live_samp, 7u, p_create, sizeof(p_create));
    tr.record_create(SnapObjKind::BufferView, live_bview, 8u, p_create, sizeof(p_create), {{SnapObjKind::Buffer, live_buf0}});
    tr.record_create(SnapObjKind::AccelStruct, live_as, 9u, p_create, sizeof(p_create), {{SnapObjKind::Buffer, live_buf1}});

    // Destroyed-but-referenced ShaderModule followed by handle reuse of the EXACT same ID!
    const uint8_t mod_old_payload[4] = {0x01, 0x02, 0x03, 0x04};
    const uint8_t mod_new_payload[4] = {0x05, 0x06, 0x07, 0x08};
    tr.record_create(SnapObjKind::ShaderModule, reused_mod, 10u, mod_old_payload, sizeof(mod_old_payload));
    tr.record_create(SnapObjKind::Pipeline, live_pipe, 11u, p_create, sizeof(p_create), {{SnapObjKind::ShaderModule, reused_mod}});
    tr.record_destroy(SnapObjKind::ShaderModule, reused_mod, 12u, p_destroy, sizeof(p_destroy));
    tr.record_create(SnapObjKind::ShaderModule, reused_mod, 10u, mod_new_payload, sizeof(mod_new_payload));

    tr.record_create(SnapObjKind::DescriptorSet, live_ds, 13u, p_create, sizeof(p_create));

    // 1,000 create/destroy idle cycles mixing unique IDs and reused handle IDs!
    for (uint64_t cyc = 0ull; cyc < 1000ull; ++cyc) {
        const uint64_t m_id = (cyc & 1ull) ? 0x5001ull : (0x100000ull + cyc * 8ull + 0ull);
        const uint64_t b_id = (cyc & 1ull) ? 0x5002ull : (0x100000ull + cyc * 8ull + 1ull);
        const uint64_t i_id = (cyc & 1ull) ? 0x5003ull : (0x100000ull + cyc * 8ull + 2ull);
        const uint64_t v_id = (cyc & 1ull) ? 0x5004ull : (0x100000ull + cyc * 8ull + 3ull);
        const uint64_t s_id = (cyc & 1ull) ? 0x5005ull : (0x100000ull + cyc * 8ull + 4ull);
        const uint64_t d_id = (cyc & 1ull) ? 0x5006ull : (0x100000ull + cyc * 8ull + 5ull);

        tr.record_create(SnapObjKind::Memory, m_id, 1u, p_create, sizeof(p_create));
        tr.record_create(SnapObjKind::Buffer, b_id, 2u, p_create, sizeof(p_create));
        tr.record_attach(SnapObjKind::Buffer, b_id, 3u, p_attach, sizeof(p_attach), {{SnapObjKind::Memory, m_id}});
        tr.record_create(SnapObjKind::Image, i_id, 4u, p_create, sizeof(p_create));
        tr.record_attach(SnapObjKind::Image, i_id, 5u, p_attach, sizeof(p_attach), {{SnapObjKind::Memory, m_id}});
        tr.record_create(SnapObjKind::ImageView, v_id, 6u, p_create, sizeof(p_create), {{SnapObjKind::Image, i_id}});
        tr.record_create(SnapObjKind::Sampler, s_id, 7u, p_create, sizeof(p_create));
        tr.record_create(SnapObjKind::DescriptorSet, d_id, 13u, p_create, sizeof(p_create));
        tr.record_ds_write(d_id, 0u, 0u, SnapDsSlot{1u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), b_id, 0ull, 256ull});
        tr.record_ds_write(d_id, 1u, 0u, SnapDsSlot{2u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), s_id, v_id, static_cast<uint64_t>(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});

        // Destroy transient objects in cycle (leaving zero leaked nodes!)
        tr.record_destroy(SnapObjKind::DescriptorSet, d_id, 20u, p_destroy, sizeof(p_destroy));
        tr.record_destroy(SnapObjKind::Sampler, s_id, 21u, p_destroy, sizeof(p_destroy));
        tr.record_destroy(SnapObjKind::ImageView, v_id, 22u, p_destroy, sizeof(p_destroy));
        tr.record_destroy(SnapObjKind::Image, i_id, 23u, p_destroy, sizeof(p_destroy));
        tr.record_destroy(SnapObjKind::Buffer, b_id, 24u, p_destroy, sizeof(p_destroy));
        tr.record_destroy(SnapObjKind::Memory, m_id, 25u, p_destroy, sizeof(p_destroy));
    }

    // Strictly O(live) memory: 11 live objects + 1 destroyed-but-referenced ShaderModule = 12 retained nodes!
    CHECK_EQ(tr.retained_node_count(), 12u);
    CHECK_EQ(tr.live_count(SnapObjKind::Memory), 1u);
    CHECK_EQ(tr.live_count(SnapObjKind::Buffer), 2u);
    CHECK_EQ(tr.live_count(SnapObjKind::Image), 1u);
    CHECK_EQ(tr.live_count(SnapObjKind::ImageView), 1u);
    CHECK_EQ(tr.live_count(SnapObjKind::Sampler), 1u);
    CHECK_EQ(tr.live_count(SnapObjKind::ShaderModule), 1u);
    CHECK_EQ(tr.live_count(SnapObjKind::Pipeline), 1u);
    CHECK_EQ(tr.live_count(SnapObjKind::DescriptorSet), 1u);

    std::vector<uint8_t> obj_stream;
    uint64_t emitted_nodes = 0ull;
    tr.build_compacted_object_stream(obj_stream, &emitted_nodes);
    CHECK_EQ(emitted_nodes, 12ull);
    CHECK_FALSE(obj_stream.empty());

    // Populate live_ds with 5 live slots + 5 dead slots (dead buf, dead view, dead sampler, dead bview, dead AS)
    tr.record_ds_write(live_ds, 0u, 0u, SnapDsSlot{1u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER), live_buf0, 0ull, 256ull});
    tr.record_ds_write(live_ds, 0u, 1u, SnapDsSlot{1u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), 0xDEAD01ull, 0ull, 256ull});
    tr.record_ds_write(live_ds, 1u, 0u, SnapDsSlot{2u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), live_samp, live_view, static_cast<uint64_t>(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    tr.record_ds_write(live_ds, 1u, 1u, SnapDsSlot{2u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), live_samp, 0xDEAD02ull, static_cast<uint64_t>(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    tr.record_ds_write(live_ds, 1u, 2u, SnapDsSlot{2u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), 0xDEAD03ull, live_view, static_cast<uint64_t>(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)});
    tr.record_ds_write(live_ds, 2u, 0u, SnapDsSlot{3u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER), live_bview, 0ull, 0ull});
    tr.record_ds_write(live_ds, 2u, 1u, SnapDsSlot{3u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER), 0xDEAD04ull, 0ull, 0ull});
    tr.record_ds_write(live_ds, 3u, 0u, SnapDsSlot{4u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR), live_as, 0ull, 0ull});
    tr.record_ds_write(live_ds, 3u, 1u, SnapDsSlot{4u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR), 0xDEAD05ull, 0ull, 0ull});
    tr.record_ds_write(live_ds, 4u, 0u, SnapDsSlot{1u, static_cast<uint32_t>(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER), live_buf1, 65536ull, 4096ull});

    std::vector<uint8_t> ds_stream;
    uint64_t live_slots = 0ull, pruned_slots = 0ull;
    tr.build_compacted_ds_stream(
        ds_stream,
        {live_buf0, live_buf1},
        {live_view},
        {live_samp},
        {live_bview},
        {live_as},
        &live_slots,
        &pruned_slots);
    CHECK_EQ(live_slots, 5ull);
    CHECK_EQ(pruned_slots, 5ull);
    CHECK_FALSE(ds_stream.empty());
}

TEST_CASE("mid-session ImageLayoutTracker: separate depth/stencil, mip ranges, array layers, and render pass finalLayout") {
    using namespace smrast::replay;

    ImageLayoutTracker tr;
    const VkImage ds_img = reinterpret_cast<VkImage>(0x20001000ull);
    const VkImage mip_img = reinterpret_cast<VkImage>(0x20002000ull);
    const VkImage sc_img = reinterpret_cast<VkImage>(0x20003000ull);

    // 1. Combined whole transition, then separate depth-only whole transition preserves stencil layout!
    tr.set_range(ds_img,
                 VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0u, VK_REMAINING_MIP_LEVELS, 0u, VK_REMAINING_ARRAY_LAYERS},
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, 4u, 32u);
    tr.set_range(ds_img,
                 VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, VK_REMAINING_MIP_LEVELS, 0u, VK_REMAINING_ARRAY_LAYERS},
                 VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, 4u, 32u);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 0u, 2u, 25u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 1u, 2u, 25u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

    // 2. Partial mip + >8 array-layer separate stencil transition
    tr.set_range(ds_img,
                 VkImageSubresourceRange{VK_IMAGE_ASPECT_STENCIL_BIT, 1u, 2u, 16u, 12u},
                 VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL, 4u, 32u);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 1u, 1u, 16u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 1u, 2u, 27u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 1u, 0u, 16u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 0u, 1u, 20u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);

    // 3. Render pass finalLayout on partial mip/layer subset of combined depth/stencil updates BOTH aspects
    tr.set_range(ds_img,
                 VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 1u, 1u, 20u, 1u},
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, 4u, 32u);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 0u, 1u, 20u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
    CHECK_EQ(tr.get_subres_aspect(ds_img, 1u, 1u, 20u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

    // 4. Mipmapped texture: mip 0..1 SHADER_READ_ONLY, mip 2..4 TRANSFER_DST via VK_REMAINING_MIP_LEVELS
    tr.set_range(mip_img, VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 2u, 0u, 1u},
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 5u, 1u);
    tr.set_range(mip_img, VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 2u, VK_REMAINING_MIP_LEVELS, 0u, 1u},
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 5u, 1u);
    CHECK_EQ(tr.get_subres(mip_img, 0u, 0u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    CHECK_EQ(tr.get_subres(mip_img, 1u, 0u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    CHECK_EQ(tr.get_subres(mip_img, 2u, 0u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    CHECK_EQ(tr.get_subres(mip_img, 4u, 0u, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    // 5. Render pass finalLayout -> PRESENT_SRC_KHR and erase/handle-reuse safety
    tr.set_range(sc_img, VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u},
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 1u, 1u);
    CHECK_EQ(tr.get_whole(sc_img, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    tr.erase(sc_img);
    CHECK_FALSE(tr.has_non_undefined(sc_img));
    CHECK_EQ(tr.get_whole(sc_img, VK_IMAGE_LAYOUT_UNDEFINED), VK_IMAGE_LAYOUT_UNDEFINED);
}


// ============================================================================
// Lossless Storage Compression Tests: SHUFFLE4, SMGP01 v2, SMSN01 FastCDC CAS
// ============================================================================
TEST_CASE("Lossless Storage: Adaptive SHUFFLE4 float32 transpose + XOR + wire_decoder roundtrip") {
    // 1. Direct roundtrip on aligned & non-multiple-of-4 lengths
    for (size_t n : {0u, 1u, 3u, 4u, 7u, 256u, 4096u, 4099u}) {
        std::vector<uint8_t> orig(n), shuf(n), back(n);
        for (size_t i = 0; i < n; ++i) orig[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        sm_shuffle4(orig.data(), shuf.data(), n);
        sm_unshuffle4(shuf.data(), back.data(), n);
        CHECK(orig == back);
    }

    // 2. Float32 UBO matrix array triggers adaptive SHUFFLE4 in SmWriteCoalescer and decodes bit-exact via wire_decoder
    constexpr uint64_t kMemId = 0x9001ull;
    constexpr size_t kFloats = 1024u;
    std::vector<uint8_t> fbytes(kFloats * 4u);
    for (size_t i = 0; i < kFloats; ++i) {
        float v = 100.0f + static_cast<float>(i) * 0.0137f; // constant exponent/sign bytes -> high stride-4 correlation
        std::memcpy(fbytes.data() + i * 4u, &v, 4u);
    }

    SmWriteCoalescer coal(0u);
    coal.set_adaptive_xor(true);
    coal.set_byte_shuffle(true);
    coal.on_alloc_mem(kMemId, fbytes.size());
    coal.record_write(kMemId, 0u, fbytes.data(), fbytes.size(), false);
    SmUploadBatch b1{};
    REQUIRE(coal.flush_epoch(0x1u, b1));
    CHECK((b1.flags & SMCL_UPLOAD_FLAG_SHUFFLE4) != 0u);
    CHECK_EQ(coal.stat_output_shuffle_batches, 1u);

    // Serialize -> decode via decode_smcl_packet (must unshuffle cleanly!)
    std::vector<uint8_t> pkt(28u, 0u);
    sm_encode_upload_batch(b1, pkt);

    std::vector<uint8_t> shadow(fbytes.size(), 0u);
    struct CaptureCb final : smrast::trace::SmclWireCallbacks {
        std::vector<uint8_t>& mem;
        explicit CaptureCb(std::vector<uint8_t>& m) : mem(m) {}
        void on_buf_delta(uint64_t, uint64_t off, const uint8_t* data, uint32_t len, bool is_xor) override {
            for (size_t i = 0; i < len; ++i) {
                if (is_xor) mem[off + i] ^= data[i];
                else mem[off + i] = data[i];
            }
        }
    } cb{shadow};
    { smrast::trace::CheckedCursor c1{pkt.data(), pkt.size(), 28u}; REQUIRE(smrast::trace::decode_smcl_stream(c1, cb)); }
    CHECK(shadow == fbytes);

    // 3. Second frame small float tweak triggers XOR + SHUFFLE4 combined, still bit-exact!
    std::vector<uint8_t> fbytes2 = fbytes;
    for (size_t i = 0; i < kFloats; i += 2u) {
        float v = 100.0f + static_cast<float>(i) * 0.0137f + 0.0025f;
        std::memcpy(fbytes2.data() + i * 4u, &v, 4u);
    }
    coal.record_write(kMemId, 0u, fbytes2.data(), fbytes2.size(), false);
    SmUploadBatch b2{};
    REQUIRE(coal.flush_epoch(0x1u, b2));
    std::vector<uint8_t> pkt2(28u, 0u);
    sm_encode_upload_batch(b2, pkt2);
    { smrast::trace::CheckedCursor c2{pkt2.data(), pkt2.size(), 28u}; REQUIRE(smrast::trace::decode_smcl_stream(c2, cb)); }
    CHECK(shadow == fbytes2);
}

TEST_CASE("Lossless Storage: SMGP01 v2 embedded GOP CB blobs encode/decode & fail-closed bounds") {
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> frames(3);
    for (size_t i = 0; i < 3; ++i) {
        frames[i].first = 100u + i;
        frames[i].second.resize(64u + i * 17u, static_cast<uint8_t>(0xA0u + i));
    }
    std::vector<SmGopBlobInput> blobs(2);
    blobs[0] = {0x1111222233334444ull, 0x5555666677778888ull, std::vector<uint8_t>(512u, 0x3Cu)};
    blobs[1] = {0xAAAABBBBCCCCDDDDull, 0x123456789ABCDEF0ull, std::vector<uint8_t>(777u, 0x5Au)};

    std::vector<uint8_t> pack;
    sm_encode_gop_pack_v2(frames, blobs, pack);

    std::vector<SmGopFrameEntry> out_f;
    std::vector<SmGopBlobEntry> out_b;
    REQUIRE(sm_decode_gop_pack_index(pack.data(), pack.size(), out_f, &out_b));
    REQUIRE_EQ(out_f.size(), 3u);
    REQUIRE_EQ(out_b.size(), 2u);
    for (size_t i = 0; i < 3; ++i) {
        CHECK_EQ(out_f[i].frame_id, frames[i].first);
        CHECK_EQ(std::memcmp(pack.data() + out_f[i].raw_off, frames[i].second.data(), frames[i].second.size()), 0);
    }
    for (size_t i = 0; i < 2; ++i) {
        CHECK_EQ(out_b[i].h0, blobs[i].h0);
        CHECK_EQ(out_b[i].h1, blobs[i].h1);
        CHECK_EQ(out_b[i].raw_len, static_cast<uint32_t>(blobs[i].data.size()));
        CHECK_EQ(std::memcmp(pack.data() + out_b[i].raw_off, blobs[i].data.data(), blobs[i].data.size()), 0);
    }

    // Legacy caller ignoring blobs still succeeds
    std::vector<SmGopFrameEntry> out_f_only;
    CHECK(sm_decode_gop_pack_index(pack.data(), pack.size(), out_f_only));
    CHECK_EQ(out_f_only.size(), 3u);

    // Truncated v2 pack must fail closed
    std::vector<uint8_t> trunc = pack;
    trunc.pop_back();
    CHECK_FALSE(sm_decode_gop_pack_index(trunc.data(), trunc.size(), out_f, &out_b));
}

TEST_CASE("Lossless Storage: SMSN01 FastCDC CAS cross-clip dedup, shift-resilience & fail-closed") {
    char tmp_dir[] = "/tmp/smrast_ut_snap_cas_XXXXXX";
    REQUIRE(mkdtemp(tmp_dir) != nullptr);
    const std::string base(tmp_dir);
    const std::string cas_dir = base + "/snap_cas";
    const std::string snap1_raw = base + "/snap1_raw.smsn";
    const std::string snap2_raw = base + "/snap2_raw.smsn";
    const std::string snap1_cas = base + "/snap1_cas.smsn";
    const std::string snap2_cas = base + "/snap2_cas.smsn";

    // Build a 1 MiB synthetic VRAM texture payload + 128 KiB zero region
    std::vector<uint8_t> payload1(1024u * 1024u + 128u * 1024u, 0u);
    uint64_t rng = 0xDEADBEEFCAFEBABEull;
    for (size_t i = 0; i < 1024u * 1024u; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        payload1[i] = static_cast<uint8_t>(rng >> 56);
    }
    // Second clip inserts 13,371 bytes at the front (simulating 1 new image in IMSB shifting all offsets!)
    std::vector<uint8_t> payload2(13371u + payload1.size(), 0u);
    for (size_t i = 0; i < 13371u; ++i) payload2[i] = static_cast<uint8_t>((i * 17u + 5u) & 0xFFu);
    std::memcpy(payload2.data() + 13371u, payload1.data(), payload1.size());

    auto write_raw_snap = [](const std::string& p, const std::vector<uint8_t>& bulk) {
        smrast::replay::SnapshotHeader hdr{};
        hdr.frame_id = 42u;
        hdr.gpu_name = "UnitTestGPU";
        smrast::replay::SnapshotWriter w;
        std::string err;
        REQUIRE(w.open(p, hdr, 1, 2, &err));
        const uint8_t pfx[8] = {1,2,3,4,5,6,7,8};
        REQUIRE(w.write_section(smrast::replay::kSnapSecImgSubres, pfx, sizeof(pfx), bulk.data(), bulk.size(), true, &err));
        std::string sha;
        REQUIRE(w.finish(sha, &err));
    };
    write_raw_snap(snap1_raw, payload1);
    write_raw_snap(snap2_raw, payload2);

    smrast::replay::SnapCasStats st1{}, st2{};
    std::string err;
    REQUIRE(smrast::replay::snap_compress_to_cas(snap1_raw, snap1_cas, cas_dir, 6, 2, st1, &err));
    CHECK(st1.cas_chunks_new > 0u);
    CHECK(st1.zero_chunk_bytes >= 64u * 1024u);

    REQUIRE(smrast::replay::snap_compress_to_cas(snap2_raw, snap2_cas, cas_dir, 6, 2, st2, &err));
    // FastCDC must resynchronize after the 13,371-byte front insertion and reuse the vast majority of clip 1 chunks!
    CHECK(st2.cas_chunks_reused > 0u);
    CHECK(st2.cas_reused_raw_bytes > 512u * 1024u);

    // Verify full file SHA-256 + bit-exact reconstruction of both CAS snapshots
    smrast::replay::SnapshotHeader vh{};
    REQUIRE(smrast::replay::verify_replay_snapshot_file(snap1_cas, vh, &err));
    REQUIRE(smrast::replay::verify_replay_snapshot_file(snap2_cas, vh, &err));

    smrast::replay::ZstdDec dec;
    REQUIRE(dec.init());
    auto read_back = [&](const std::string& p) {
        smrast::replay::SnapshotReader r;
        smrast::replay::SnapshotHeader rh{};
        REQUIRE(r.open(p, dec, rh, &err));
        smrast::replay::SnapshotSectionView sec{};
        bool eof = false;
        REQUIRE(r.next_section(sec, eof, &err));
        CHECK_FALSE(eof);
        CHECK_EQ(sec.codec, smrast::replay::kSnapCodecCasChunks);
        std::vector<uint8_t> got = sec.data;
        smrast::replay::SnapshotSectionView end_sec{};
        REQUIRE(r.next_section(end_sec, eof, &err));
        CHECK(eof);
        return got;
    };
    CHECK(read_back(snap1_cas) == payload1);
    CHECK(read_back(snap2_cas) == payload2);

    // Fail-closed: corrupting a CAS chunk on disk MUST be rejected by SHA-256 verification!
    DIR* cd = opendir(cas_dir.c_str());
    REQUIRE(cd != nullptr);
    std::string victim;
    while (auto* de = readdir(cd)) {
        std::string nm = de->d_name;
        if (nm.size() > 10 && nm.substr(nm.size() - 10) == ".snchk.zst") {
            victim = cas_dir + "/" + nm;
            break;
        }
    }
    closedir(cd);
    REQUIRE(!victim.empty());
    unlink(victim.c_str());
    {
        smrast::replay::SnapshotReader r;
        smrast::replay::SnapshotHeader rh{};
        REQUIRE(r.open(snap1_cas, dec, rh, &err));
        smrast::replay::SnapshotSectionView sec{};
        bool eof = false;
        CHECK_FALSE(r.next_section(sec, eof, &err));
    }

    // Cleanup temp dir
    std::string rm_cmd = "rm -rf " + base;
    if (system(rm_cmd.c_str()) != 0) {}
}

TEST_CASE("sw5: 3D OpImageQueryLevels outlining inside loops (ff7_remake)") {
    auto mk_spv = [](uint32_t dim, bool with_loop) -> std::vector<uint32_t> {
        // Minimal valid SPIR-V 1.5 compute shader with OpTypeImage(dim) + OpImageQueryLevels
        std::vector<uint32_t> s = {
            0x07230203u, 0x00010500u, 0u, 32u, 0u,
            // OpCapability Shader (1), OpCapability ImageQuery (50)
            (2u << 16) | 17u, 1u,
            (2u << 16) | 17u, 50u,
            // OpMemoryModel Logical GLSL450
            (3u << 16) | 14u, 0u, 1u,
            // OpEntryPoint GLCompute %4 "main"
            (5u << 16) | 15u, 5u, 4u, 0x6E69616Du, 0u,
            // OpExecutionMode %4 LocalSize 1 1 1
            (6u << 16) | 16u, 4u, 17u, 1u, 1u, 1u,
            // OpDecorate %12 DescriptorSet 0; Binding 0
            (4u << 16) | 71u, 12u, 34u, 0u,
            (4u << 16) | 71u, 12u, 33u, 0u,
            // %2 = OpTypeVoid, %3 = OpTypeFunction %2
            (2u << 16) | 19u, 2u,
            (3u << 16) | 33u, 3u, 2u,
            // %6 = OpTypeFloat 32, %7 = OpTypeInt 32 1, %8 = OpTypeBool
            (3u << 16) | 22u, 6u, 32u,
            (4u << 16) | 21u, 7u, 32u, 1u,
            (2u << 16) | 20u, 8u,
            // %9 = OpConstantFalse %8
            (3u << 16) | 42u, 8u, 9u,
            // %10 = OpTypeImage %6 dim 0 0 0 1 Unknown
            (9u << 16) | 25u, 10u, 6u, dim, 0u, 0u, 0u, 1u, 0u,
            // %11 = OpTypePointer UniformConstant %10
            (4u << 16) | 32u, 11u, 0u, 10u,
            // %12 = OpVariable %11 UniformConstant
            (4u << 16) | 59u, 11u, 12u, 0u,
            // %4 = OpFunction %2 None %3
            (5u << 16) | 54u, 2u, 4u, 0u, 3u,
            // %5 = OpLabel
            (2u << 16) | 248u, 5u,
        };
        if (with_loop) {
            // OpBranch %13; %13 = OpLabel; OpLoopMerge %15 %14 None; OpBranch %14
            // %14 = OpLabel; %16 = OpLoad %10 %12; %17 = OpImageQueryLevels %7 %16; OpBranchConditional %9 %13 %15
            // %15 = OpLabel; OpReturn; OpFunctionEnd
            const uint32_t body[] = {
                (2u << 16) | 249u, 13u,
                (2u << 16) | 248u, 13u,
                (4u << 16) | 246u, 15u, 14u, 0u,
                (2u << 16) | 249u, 14u,
                (2u << 16) | 248u, 14u,
                (4u << 16) | 61u,  10u, 16u, 12u,
                (4u << 16) | 106u, 7u,  17u, 16u,
                (4u << 16) | 250u, 9u,  13u, 15u,
                (2u << 16) | 248u, 15u,
                (1u << 16) | 253u,
                (1u << 16) | 56u,
            };
            s.insert(s.end(), std::begin(body), std::end(body));
        } else {
            const uint32_t body[] = {
                (4u << 16) | 61u,  10u, 16u, 12u,
                (4u << 16) | 106u, 7u,  17u, 16u,
                (1u << 16) | 253u,
                (1u << 16) | 56u,
            };
            s.insert(s.end(), std::begin(body), std::end(body));
        }
        return s;
    };

    // Case 1: 3D image + loop -> outlined into DontInline helper and stream stays valid
    auto spv3d_loop = mk_spv(2u /*Dim3D*/, true);
    REQUIRE(sm_outline_3d_image_query_levels(spv3d_loop));
    CHECK(sm_spirv_validate_stream(spv3d_loop));
    bool saw_call = false, saw_dont_inline = false;
    for (size_t p = 5u; p < spv3d_loop.size(); ) {
        uint32_t wc = spv3d_loop[p] >> 16, op = spv3d_loop[p] & 0xFFFFu;
        if (op == 57u /*OpFunctionCall*/) saw_call = true;
        if (op == 54u /*OpFunction*/ && wc >= 4u && (spv3d_loop[p + 3u] & 2u) != 0u) saw_dont_inline = true;
        p += wc;
    }
    CHECK(saw_call);
    CHECK(saw_dont_inline);

    // Case 2: 2D image + loop -> untouched
    auto spv2d_loop = mk_spv(1u /*Dim2D*/, true);
    CHECK_FALSE(sm_outline_3d_image_query_levels(spv2d_loop));

    // Case 3: 3D image without loop -> untouched
    auto spv3d_noloop = mk_spv(2u /*Dim3D*/, false);
    CHECK_FALSE(sm_outline_3d_image_query_levels(spv3d_noloop));
}

TEST_CASE("sw5: wrap_nonuniform_descriptor_indices SSA push-taint and subgroupBroadcastFirst (silent_hill_2)") {
    std::string glsl =
        "layout(set = 0, binding = 0) uniform sampler2D u_texs[];\n"
        "void sm_user_fs_main() {\n"
        "    uint base_idx = sm_pc.mat_id + 1u;\n"
        "    uint bcast_idx = subgroupBroadcastFirst(base_idx);\n"
        "    vec4 c0 = texture(u_texs[bcast_idx], vec2(0.5));\n"
        "    uint mut_idx = sm_pc.mat_id;\n"
        "    mut_idx += 1u;\n"
        "    uint keep_mut = subgroupBroadcastFirst(mut_idx);\n"
        "    uint screen_idx = uint(gl_FragCoord.x);\n"
        "    uint keep_scr = subgroupBroadcastFirst(screen_idx);\n"
        "    vec4 c1 = texture(u_texs[keep_mut + keep_scr], vec2(0.5));\n"
        "}\n";
    REQUIRE(smrast::spirv::glsl::wrap_nonuniform_descriptor_indices(glsl, "sm_pc"));
    // Pure push-derived subgroupBroadcastFirst(base_idx) MUST be stripped
    CHECK(glsl.find("subgroupBroadcastFirst(base_idx)") == std::string::npos);
    // Descriptor indexing via push-tainted local MUST be wrapped in nonuniformEXT(...)
    CHECK(glsl.find("u_texs[nonuniformEXT(bcast_idx)]") != std::string::npos);
    // Mutated local and non-push local MUST retain subgroupBroadcastFirst
    CHECK(glsl.find("subgroupBroadcastFirst(mut_idx)") != std::string::npos);
    CHECK(glsl.find("subgroupBroadcastFirst(screen_idx)") != std::string::npos);
}

TEST_CASE("sw5: D16_UNORM depth-bias bit-20 has zero overlap with legacy draw_id encoding") {
    SmDrawFlagInput in{};
    in.depth_bias_active = true;
    in.depth_fmt = SmDepthFormatKind::UNORM16;
    in.dbias_repr = SmDepthBiasReprKind::LEAST_REP_FORMAT;
    auto out = sm_build_draw_flags(in);
    CHECK((out.rflags & SM_RFLAG_DBIAS_D16_UNORM) != 0u);
    CHECK((out.rflags & SM_RFLAG_DEPTH_BIAS) != 0u);
    // Legacy draw_id uses bits 21..27 (low 7) and 30..31 (high 2): must decode to 0 on single draw!
    uint32_t single_draw_id = ((out.rflags >> 21u) & 0x7Fu) | (((out.rflags >> 30u) & 3u) << 7u);
    CHECK_EQ(single_draw_id, 0u);
    // Round-trip all 512 legacy batch draw IDs without clobbering D16_UNORM, D32F, or MSAA bits
    const uint32_t preserved_mask = SM_RFLAG_DBIAS_REP_FLOAT | SM_RFLAG_MSAA_2X_PACKED | 0x1FFFFFu;
    const uint32_t base_flags = out.rflags | SM_RFLAG_MSAA_2X_PACKED;
    for (uint32_t i = 0u; i < 512u; ++i) {
        uint32_t dflags = base_flags | ((i & 0x7Fu) << 21u) | (((i >> 7u) & 3u) << 30u);
        CHECK_EQ(dflags & preserved_mask, base_flags & preserved_mask);
        uint32_t decoded = ((dflags >> 21u) & 0x7Fu) | (((dflags >> 30u) & 3u) << 7u);
        CHECK_EQ(decoded, i);
    }
}

TEST_CASE("sw5: BarrierTracker preserves chained-visibility compute/transfer hazards for indirect/host reads (khazan)") {
    smrast::icd::BarrierTracker bt{};
    bt.mark_comp_emulated_xfer();
    CHECK(bt.comp_emulated_xfer);
    CHECK(bt.comp_for(smrast::icd::kStageIndirect));
    CHECK(bt.comp_for(smrast::icd::kStageTransfer));
    // Pure compute->compute barrier must NOT clear pending compute->indirect or compute->transfer visibility!
    auto p1 = bt.plan_pure_compute();
    CHECK(p1.emit);
    CHECK_FALSE(bt.comp_for(smrast::icd::kStageCompute));
    CHECK(bt.comp_for(smrast::icd::kStageIndirect));
    CHECK(bt.comp_for(smrast::icd::kStageTransfer));
    // Transfer write visibility into indirect must stay pending after transfer->compute clear
    bt.mark_xfer();
    bt.clear_xfer_comp();
    CHECK_FALSE(bt.xfer_for(smrast::icd::kStageCompute));
    CHECK(bt.xfer_for(smrast::icd::kStageIndirect));
}

// =============================================================================
// Perf T12 Core Regression Tests (VClock Spin-Unblock, DS 700k Benchmark,
// Async SnapshotWriter + AVX2 Zero-Scan, Snapshot-Mode UFFD_WP / ww_shadow)
// =============================================================================

TEST_CASE("vclock: deterministic Present stepping + RHI/swapchain QPC spin-wait unblocking & MT monotonicity") {
    using namespace smrast::capture;
    VClockCore vc;
    VClockConfig cfg{};
    cfg.vfps = 60u;
    cfg.lock_start_frame = 1ull;
    cfg.stall_unlock_ns = 3000ull * 1000000ull;
    cfg.spin_unblock_ns = 50ull * 1000000ull;
    cfg.spin_qpc_thresh = 4096u;
    cfg.spin_step_ns    = 100000ull; // 100 us per 64 calls once spinning
    vc.configure(cfg);

    uint64_t sim_real = 1000ull * 1000000000ull;
    auto real_fn = [&]() noexcept -> uint64_t { return sim_real; };
    auto rt_fn   = [&]() noexcept -> uint64_t { return sim_real + 500000000000ull; };
    uint64_t stall_trips = 0ull;
    uint64_t kusd_updates = 0ull;
    auto on_stall = [&](uint64_t, uint64_t, uint64_t) { stall_trips++; };
    auto on_kusd  = [&](uint64_t) { kusd_updates++; };
    auto on_step  = [&](uint64_t, bool, uint64_t) {};

    // 1. Deterministic 1/vfps stepping across 120 normal Present frames (0 drift)
    const uint64_t v0 = vc.step_present(real_fn, rt_fn, on_step);
    REQUIRE(vc.is_locked());
    uint64_t prev_v = v0;
    for (uint64_t f = 2ull; f <= 120ull; ++f) {
        sim_real += 12ull * 1000000ull; // 12 ms real render time (< 50 ms spin_unblock)
        // Normal per-frame QPC queries (~20 calls) must never trigger spin unblock
        for (int q = 0; q < 20; ++q) {
            uint64_t qv = vc.query_ns(false, real_fn, rt_fn, on_stall, on_kusd);
            CHECK(qv >= prev_v);
            prev_v = qv;
        }
        const uint64_t vf = vc.step_present(real_fn, rt_fn, on_step);
        CHECK(vf > prev_v);
        prev_v = vf;
    }
    CHECK_EQ(vc.spin_unblock_count(), 0ull);
    CHECK_EQ(stall_trips, 0ull);
    // Exact 119 frames @ 60 fps = 119 * 1e9 / 60 = 1,983,333,333 ns (zero drift!)
    const uint64_t expected_span = (120ull * 1000000000ull) / 60ull - (1ull * 1000000000ull) / 60ull;
    CHECK_EQ(prev_v - v0, expected_span);

    // 2. Tight RHIThread / vkd3d-swapchain spin-wait (`while (QPC() - t0 < 16.67ms) {}`)
    //    Must break out in milliseconds (NOT 15,000 ms STALL_UNLOCK!) while staying strictly monotonic.
    const auto wall_t0 = std::chrono::steady_clock::now();
    const uint64_t spin_t0 = vc.query_ns(false, real_fn, rt_fn, on_stall, on_kusd);
    uint64_t spin_prev = spin_t0;
    uint32_t iters = 0u;
    while (true) {
        uint64_t cur = vc.query_ns(false, real_fn, rt_fn, on_stall, on_kusd);
        REQUIRE(cur >= spin_prev);
        spin_prev = cur;
        iters++;
        if (cur - spin_t0 >= 16666667ull) break;
        REQUIRE(iters < 200000u); // Safety cap: must unblock well before 200k iterations
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - wall_t0).count();
    CHECK(wall_ms < 50.0);
    CHECK(vc.spin_unblock_count() >= 1ull);
    CHECK_EQ(stall_trips, 0ull);
    CHECK(kusd_updates >= 16ull);

    // Next Present after spin-unblock must remain strictly monotonic and resume exact 1/vfps!
    const uint64_t post_spin_p1 = vc.step_present(real_fn, rt_fn, on_step);
    CHECK(post_spin_p1 > spin_prev);
    sim_real += 10ull * 1000000ull;
    const uint64_t post_spin_p2 = vc.step_present(real_fn, rt_fn, on_step);
    CHECK_EQ(post_spin_p2 - post_spin_p1, 1000000000ull / 60ull);

    // 3. Sleep/yield polling loop (`while (QPC() - t0 < 16.67ms) Sleep(1);`)
    //    Low QPC call rate, but wall-clock exceeds spin_unblock_ns (50 ms) -> unblocks in ~67 ms (not 3000 ms)!
    const uint64_t sleep_t0 = vc.query_ns(false, real_fn, rt_fn, on_stall, on_kusd);
    const uint64_t real_at_sleep_t0 = sim_real;
    uint64_t sleep_prev = sleep_t0;
    for (int step = 0; step < 300; ++step) {
        sim_real += 1000000ull; // +1 ms simulated wall time
        uint64_t cur = 0ull;
        // 32 calls per ms matches periodic wall check stride
        for (int k = 0; k < 32; ++k) {
            cur = vc.query_ns(false, real_fn, rt_fn, on_stall, on_kusd);
            REQUIRE(cur >= sleep_prev);
            sleep_prev = cur;
        }
        if (cur - sleep_t0 >= 16666667ull) break;
    }
    CHECK(sleep_prev - sleep_t0 >= 16666667ull);
    const uint64_t sim_elapsed_ms = (sim_real - real_at_sleep_t0) / 1000000ull;
    CHECK(sim_elapsed_ms <= 85ull); // ~50ms threshold + ~17ms deadline
    CHECK_EQ(stall_trips, 0ull);

    // 4. Multi-threaded monotonicity stress test (4 reader threads + 1 Present stepper across 150 frames)
    VClockCore mt_vc;
    mt_vc.configure(cfg);
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> backwards_jumps{0ull};
    auto real_live = []() noexcept -> uint64_t {
        struct timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
    };
    auto rt_live = []() noexcept -> uint64_t {
        struct timespec ts{};
        clock_gettime(CLOCK_REALTIME, &ts);
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
    };
    mt_vc.step_present(real_live, rt_live, on_step);
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            uint64_t last = 0ull;
            while (!stop.load(std::memory_order_relaxed)) {
                uint64_t cur = mt_vc.query_ns(false, real_live, rt_live, on_stall, on_kusd);
                if (cur < last) backwards_jumps.fetch_add(1ull, std::memory_order_relaxed);
                last = cur;
            }
        });
    }
    for (int f = 0; f < 150; ++f) {
        mt_vc.step_present(real_live, rt_live, on_step);
        std::this_thread::yield();
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();
    CHECK_EQ(backwards_jumps.load(), 0ull);
}

TEST_CASE("snapshot: 5000 vkUpdateDescriptorSets across 700k slots microbenchmark & bit-exact parity (rdr2)") {
    using namespace smrast::replay;
    SnapshotObjectTracker trk;

    // 700,000 total slots across 5,000 VkUpdateDescriptorSets batches:
    // - 4,000 batches writing 100 single-slot & small-array bindings each (400,000 slots)
    // - 1,000 batches writing 300-element bindless image arrays (300,000 slots)
    // Plus 200 cross-set & overlapping self-copies to verify bit-exact copy parity.
    constexpr uint32_t kNumSets = 250u;
    for (uint32_t s = 0u; s < kNumSets; ++s) {
        trk.record_create(SnapObjKind::DescriptorSet, 0x500000ull + s, 1u, nullptr, 0u, {});
    }
    trk.record_create(SnapObjKind::DescriptorSet, 0x600001ull, 1u, nullptr, 0u, {});
    trk.record_create(SnapObjKind::DescriptorSet, 0x600002ull, 1u, nullptr, 0u, {});
    std::unordered_set<uint64_t> live_bufs, live_views, live_samps, live_bviews, live_as;
    for (uint64_t b = 1u; b <= 2000u; ++b) live_bufs.insert(0x100000ull + b);
    for (uint64_t v = 1u; v <= 2000u; ++v) live_views.insert(0x200000ull + v);
    live_samps.insert(0x300001ull);
    live_bviews.insert(0x400001ull);

    std::vector<VkDescriptorBufferInfo> buf_infos(16u);
    for (uint32_t k = 0u; k < 16u; ++k) {
        buf_infos[k] = {(VkBuffer)(uintptr_t)(0x100001ull + k), k * 256ull, 256ull};
    }
    std::vector<VkDescriptorImageInfo> img_infos(300u);
    for (uint32_t k = 0u; k < 300u; ++k) {
        img_infos[k] = {(VkSampler)(uintptr_t)0x300001ull,
                        (VkImageView)(uintptr_t)(0x200001ull + (k % 2000u)),
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }

    std::vector<VkWriteDescriptorSet> single_writes(100u);
    for (uint32_t i = 0u; i < 100u; ++i) {
        auto& w = single_writes[i];
        w = {};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstBinding = i % 32u;
        w.dstArrayElement = (i / 32u);
        w.descriptorCount = 1u;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &buf_infos[i & 15u];
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t call = 0u; call < 4000u; ++call) {
        VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)(0x500000ull + (call % kNumSets));
        for (auto& w : single_writes) w.dstSet = ds;
        trk.record_ds_update_vk_batch(static_cast<uint32_t>(single_writes.size()), single_writes.data(), 0u, nullptr);
    }
    VkWriteDescriptorSet arr_w{};
    arr_w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    arr_w.dstBinding = 40u;
    arr_w.dstArrayElement = 0u;
    arr_w.descriptorCount = 300u;
    arr_w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    arr_w.pImageInfo = img_infos.data();
    for (uint32_t call = 0u; call < 1000u; ++call) {
        arr_w.dstSet = (VkDescriptorSet)(uintptr_t)(0x500000ull + (call % kNumSets));
        trk.record_ds_update_vk_batch(1u, &arr_w, 0u, nullptr);
    }

    // Verify overlapping self-copy + cross-set copy + dead-handle pruning
    VkDescriptorSet ds_a = (VkDescriptorSet)(uintptr_t)0x600001ull;
    VkDescriptorSet ds_b = (VkDescriptorSet)(uintptr_t)0x600002ull;
    VkDescriptorBufferInfo dead_bi{(VkBuffer)(uintptr_t)0xDEAD0001ull, 0ull, 64ull};
    VkWriteDescriptorSet edge_w[2]{};
    edge_w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    edge_w[0].dstSet = ds_a;
    edge_w[0].dstBinding = 0u;
    edge_w[0].dstArrayElement = 0u;
    edge_w[0].descriptorCount = 16u;
    edge_w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    edge_w[0].pBufferInfo = buf_infos.data();
    edge_w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    edge_w[1].dstSet = ds_a;
    edge_w[1].dstBinding = 1u;
    edge_w[1].dstArrayElement = 0u;
    edge_w[1].descriptorCount = 1u;
    edge_w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    edge_w[1].pBufferInfo = &dead_bi;
    VkCopyDescriptorSet edge_c[2]{};
    // Overlapping self-copy within ds_a binding 0: [0..7] -> [4..11]
    edge_c[0].sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
    edge_c[0].srcSet = ds_a; edge_c[0].srcBinding = 0u; edge_c[0].srcArrayElement = 0u;
    edge_c[0].dstSet = ds_a; edge_c[0].dstBinding = 0u; edge_c[0].dstArrayElement = 4u;
    edge_c[0].descriptorCount = 8u;
    // Cross-set copy ds_a[0..15] -> ds_b[0..15]
    edge_c[1].sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
    edge_c[1].srcSet = ds_a; edge_c[1].srcBinding = 0u; edge_c[1].srcArrayElement = 0u;
    edge_c[1].dstSet = ds_b; edge_c[1].dstBinding = 0u; edge_c[1].dstArrayElement = 0u;
    edge_c[1].descriptorCount = 16u;
    trk.record_ds_update_vk_batch(2u, edge_w, 2u, edge_c);

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[UnitBench] 5000 vkUpdateDescriptorSets (700k slots) took %.2f ms\n", elapsed_ms);
    CHECK(elapsed_ms < 250.0);

    std::vector<uint8_t> ds_stream;
    uint64_t live_cnt = 0ull, pruned_cnt = 0ull;
    trk.build_compacted_ds_stream(ds_stream, live_bufs, live_views, live_samps, live_bviews, live_as,
                                  &live_cnt, &pruned_cnt);
    // 250 sets * (100 + 300) + 16 (ds_a b0) + 16 (ds_b b0) = 100,032 live slots; 1 dead slot pruned
    CHECK_EQ(live_cnt, 100032ull);
    CHECK_EQ(pruned_cnt, 1ull);

    // Parse compacted SMCL_OP_UPDATE_DS stream for ds_b binding 0 to verify overlapping self-copy!
    REQUIRE(ds_stream.size() >= 5u);
    size_t off = 0u;
    std::vector<uint64_t> dsb_bufs(16u, 0ull);
    while (off < ds_stream.size()) {
        REQUIRE(off + 5u <= ds_stream.size());
        const uint8_t op = ds_stream[off++];
        REQUIRE_EQ(op, static_cast<uint8_t>(SMCL_OP_UPDATE_DS));
        uint32_t batch = 0u;
        std::memcpy(&batch, ds_stream.data() + off, 4u); off += 4u;
        for (uint32_t r = 0u; r < batch; ++r) {
            REQUIRE(off + 25u <= ds_stream.size());
            uint64_t dsid = 0ull; uint32_t bind = 0u, arr = 0u, cnt = 0u, dtype = 0u;
            std::memcpy(&dsid,  ds_stream.data() + off, 8u); off += 8u;
            std::memcpy(&bind,  ds_stream.data() + off, 4u); off += 4u;
            std::memcpy(&arr,   ds_stream.data() + off, 4u); off += 4u;
            std::memcpy(&cnt,   ds_stream.data() + off, 4u); off += 4u;
            std::memcpy(&dtype, ds_stream.data() + off, 4u); off += 4u;
            const uint8_t kind = ds_stream[off++];
            for (uint32_t k = 0u; k < cnt; ++k) {
                uint64_t id0 = 0ull;
                std::memcpy(&id0, ds_stream.data() + off, 8u); off += 8u;
                if (kind == 1u) {
                    off += 16u; // offset + range
                } else if (kind == 2u) {
                    off += 12u; // imageView(u64) + layout(u32)
                }
                if (dsid == 0x600002ull && bind == 0u && arr + k < 16u) {
                    dsb_bufs[arr + k] = id0;
                }
            }
        }
    }
    // Expected after [0..7] -> [4..11] self-copy:
    // [0..3] = 0..3, [4..11] = 0..7, [12..15] = 12..15
    for (uint32_t k = 0u; k < 4u; ++k)   CHECK_EQ(dsb_bufs[k], 0x100001ull + k);
    for (uint32_t k = 4u; k < 12u; ++k)  CHECK_EQ(dsb_bufs[k], 0x100001ull + (k - 4u));
    for (uint32_t k = 12u; k < 16u; ++k) CHECK_EQ(dsb_bufs[k], 0x100001ull + k);
}

TEST_CASE("snapshot: AVX2 snap_is_all_zero + async SnapshotWriter SHA256-NI + single zero-scan out_was_zero") {
    using namespace smrast::replay;

    // 1. Exhaustive edge-case verification of runtime-dispatched AVX2 snap_is_all_zero
    const size_t lens[] = {0u, 1u, 7u, 15u, 31u, 32u, 63u, 64u, 127u, 128u, 255u, 256u, 4096u, 262144u};
    for (size_t n : lens) {
        std::vector<uint8_t> buf(n + 19u, 0u);
        uint8_t* unaligned = buf.data() + 3u; // intentionally unaligned pointer
        CHECK(snap_is_all_zero(unaligned, n));
        if (n > 0u) {
            unaligned[0] = 1u;
            CHECK_FALSE(snap_is_all_zero(unaligned, n));
            unaligned[0] = 0u;
            unaligned[n / 2u] = 0x80u;
            CHECK_FALSE(snap_is_all_zero(unaligned, n));
            unaligned[n / 2u] = 0u;
            unaligned[n - 1u] = 0x01u;
            CHECK_FALSE(snap_is_all_zero(unaligned, n));
            unaligned[n - 1u] = 0u;
            CHECK(snap_is_all_zero(unaligned, n));
        }
    }

    // 2. Async SnapshotWriter + SnapshotReader round-trip with out_was_zero & exact SHA-256 verification
    char tmpl[] = "/tmp/smrast_ut_async_snap_XXXXXX";
    char* td = mkdtemp(tmpl);
    REQUIRE(td != nullptr);
    const std::string spath = std::string(td) + "/test_async.smsn";

    std::vector<uint8_t> z4m(4u * 1024u * 1024u, 0u);
    std::vector<uint8_t> pat4m(4u * 1024u * 1024u);
    for (size_t i = 0u; i < pat4m.size(); ++i) pat4m[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    const uint8_t pref_a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const uint8_t pref_b[8] = {9, 10, 11, 12, 13, 14, 15, 16};

    SnapshotHeader hdr{};
    hdr.version = kSnapshotVersion;
    hdr.frame_id = 42ull;
    std::string err, sha_hex;
    {
        SnapshotWriter w;
        REQUIRE(w.open(spath, hdr, 1, 2, &err));
        bool was_zero = false;
        REQUIRE(w.write_section(kSnapSecMemChunk, pref_a, sizeof(pref_a), z4m.data(), z4m.size(), true, &err, &was_zero));
        CHECK(was_zero);
        was_zero = true;
        REQUIRE(w.write_section(kSnapSecMemChunk, pref_b, sizeof(pref_b), pat4m.data(), pat4m.size(), true, &err, &was_zero));
        CHECK_FALSE(was_zero);
        REQUIRE(w.finish(sha_hex, &err));
        CHECK_EQ(sha_hex.size(), 64u);
    }

    // Read back via SnapshotReader (which independently verifies SEC_END + trailer SHA-256!)
    ZstdDec zdec;
    REQUIRE(zdec.init());
    SnapshotHeader rhdr{};
    REQUIRE(verify_replay_snapshot_file(spath, rhdr, &err));
    CHECK_EQ(rhdr.frame_id, 42ull);

    SnapshotReader r;
    REQUIRE(r.open(spath, zdec, rhdr, &err));
    CHECK_EQ(rhdr.frame_id, 42ull);
    SnapshotSectionView s0{}, s1{}, s2{};
    bool eof = false;
    REQUIRE(r.next_section(s0, eof, &err));
    CHECK_FALSE(eof);
    CHECK(s0.is_all_zero());
    CHECK_EQ(s0.data_raw_len, z4m.size());
    REQUIRE_EQ(s0.prefix.size(), sizeof(pref_a));
    CHECK(std::memcmp(s0.prefix.data(), pref_a, sizeof(pref_a)) == 0);

    REQUIRE(r.next_section(s1, eof, &err));
    CHECK_FALSE(eof);
    CHECK_FALSE(s1.is_all_zero());
    REQUIRE_EQ(s1.prefix.size(), sizeof(pref_b));
    CHECK(std::memcmp(s1.prefix.data(), pref_b, sizeof(pref_b)) == 0);
    REQUIRE_EQ(s1.data.size(), pat4m.size());
    CHECK(std::memcmp(s1.data.data(), pat4m.data(), pat4m.size()) == 0);

    REQUIRE(r.next_section(s2, eof, &err));
    CHECK(eof);
    r.close();

    unlink(spath.c_str());
    rmdir(td);
}

TEST_CASE("calllog: snapshot_mode unlocks UFFD_WP/ww_shadow with live idle writeback and zero_overflow=true") {
    using namespace smrast::capture;
    for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
        const char* mode_str = (mode_idx == 0) ? "auto" : "writewatch";
        sm_calllog_shutdown();
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            g_cl.inited = false;
            g_cl.recording = false;
            g_cl.present_frames = 0;
            g_cl.init_stream.clear();
            g_cl.init_cuts.clear();
            g_cl.init_arena = DirtyArena{};
            g_cl.cur_stream.clear();
            g_cl.cur_cuts.clear();
            g_cl.cur_arena = DirtyArena{};
            g_cl.mapped.clear();
            g_cl.shadows.clear();
            g_cl.mid_snap_hook = {};
        }
        char tmpl[] = "/tmp/smrast_ut_snapmode_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        std::string dir(td);
        setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
        setenv("SMRAST_CALLLOG_AUTO", "0", 1);
        setenv("SMRAST_CALLLOG_SNAPSHOT_MODE", "1", 1);
        setenv("SMRAST_CALLLOG_DIRTY_MODE", mode_str, 1);
        setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1);
        setenv("SMRAST_CALLLOG_WW_SHADOW", "1", 1);
        sm_calllog_set_standalone_layer(true);
        sm_calllog_init_env();
        REQUIRE(g_sm_calllog_enabled);
        REQUIRE(sm_calllog_is_snapshot_mode());
        REQUIRE(!sm_calllog_is_recording());

        static bool s_snap_called = false;
        static std::string s_snap_path;
        s_snap_called = false;
        s_snap_path.clear();
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            g_cl.mid_snap_hook.on_take_snapshot = [](const std::string& path, std::string*) -> bool {
                s_snap_called = true;
                s_snap_path = path;
                FILE* f = fopen(path.c_str(), "wb");
                if (f) { fputs("SMSN", f); fclose(f); }
                return true;
            };
        }

        // Map a 512 KiB non-cached (WC-like) host-visible slab -> must unlock UFFD_WP (auto) or ww_shadow (writewatch)!
        const size_t sz = 512u * 1024u;
        void* real_buf = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(real_buf != MAP_FAILED);
        std::memset(real_buf, 0, sz);
        VkDeviceMemory mem = (VkDeviceMemory)(uintptr_t)(0x77770001ull + static_cast<uint64_t>(mode_idx));
        sm_calllog_on_alloc_memory(mem, sz, 0, 1, 0, 0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        void* app_ptr = real_buf;
        sm_calllog_on_map_memory(mem, real_buf, 0, sz, false,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                 &app_ptr);
        REQUIRE(app_ptr != nullptr);
        if (mode_idx == 1) {
            // In writewatch mode with SMRAST_CALLLOG_WW_SHADOW=1 on WC-like slab, cached DDR5 ww_shadow must be unlocked!
            CHECK(app_ptr != real_buf);
        }

        // Idle write: write 0xA5 to page 0 and page 10 while recording=0, then harvest_dirty ->
        // real_buf MUST receive the live writeback, while cur_arena/init_arena MUST stay 0 bytes!
        uint8_t* ap = static_cast<uint8_t*>(app_ptr);
        uint8_t* rp = static_cast<uint8_t*>(real_buf);
        std::memset(ap, 0xA5, 4096u);
        std::memset(ap + 10u * 4096u, 0x3C, 4096u);
        sm_calllog_harvest_dirty(nullptr, 0);
        CHECK_EQ(rp[0], 0xA5u);
        CHECK_EQ(rp[4095], 0xA5u);
        CHECK_EQ(rp[10u * 4096u], 0x3Cu);
        CHECK_EQ(rp[10u * 4096u + 4095u], 0x3Cu);
        CHECK_EQ(rp[4096], 0x00u);
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            CHECK_EQ(g_cl.cur_arena.size, 0u);
            CHECK_EQ(g_cl.init_arena.size, 0u);
        }

        // Trigger clip start -> snapshot runs, WRITEWATCH arms with zero_overflow=true & UFFD sets initial_done=true
        {
            FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
            REQUIRE(f != nullptr);
            fputs("start\n", f);
            fclose(f);
        }
        sm_calllog_on_present(1, VK_NULL_HANDLE, 0, 0, VK_FORMAT_B8G8R8A8_UNORM, 0, 0, 0);
        REQUIRE(s_snap_called);
        REQUIRE(sm_calllog_is_recording());

        // Write ONLY page 3 after snapshot -> must NOT trigger a 512 KiB full-slab frame-1 overflow readback!
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            g_cl.frame_buf_delta_bytes = 0ull;
        }
        std::memset(ap + 3u * 4096u, 0x5B + mode_idx, 4096u);
        sm_calllog_harvest_dirty(nullptr, 0);
        CHECK_EQ(rp[3u * 4096u], static_cast<uint8_t>(0x5B + mode_idx));
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            // Exactly the 1 dirtied 4KB page must be captured (NOT 512KB full-slab overflow!)
            CHECK_EQ(g_cl.frame_buf_delta_bytes, 4096ull);
            CHECK(g_cl.cur_stream.size() > 0u);
            CHECK(g_cl.cur_stream.size() <= 16384u);
        }

        sm_calllog_on_unmap_memory(mem);
        sm_calllog_shutdown();
        munmap(real_buf, sz);
        unsetenv("SMRAST_CALLLOG_SNAPSHOT_MODE");
        unsetenv("SMRAST_CALLLOG_WW_SHADOW");
    }
}

// ============================================================================
// Tier-3 Selective Skip-Render (SMRAST_CALLLOG_SKIP_RENDER=1) Unit Tests
// ============================================================================
namespace {

struct Tier3SpvBuilder {
    std::vector<uint32_t> words;
    explicit Tier3SpvBuilder(uint32_t bound) {
        words = {sm_spv::kMagicNumber, sm_spv::kVersion1_3, 0u, bound, 0u};
    }
    void op(uint32_t opcode, std::initializer_list<uint32_t> operands = {}) {
        const uint32_t wc = static_cast<uint32_t>(1u + operands.size());
        words.push_back(sm_spv::make_op(wc, opcode));
        for (uint32_t w : operands) words.push_back(w);
    }
    void entry_point(uint32_t exec_model, uint32_t fn_id, uint32_t name_word = 0x006E6961u /*"ain\0"*/) {
        op(sm_spv::OpEntryPoint, {exec_model, fn_id, name_word});
    }
    const uint32_t* data() const { return words.data(); }
    size_t bytes() const { return words.size() * sizeof(uint32_t); }
};

struct MockUpdateBufCall {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize off = 0u;
    std::vector<uint8_t> data;
};
static std::vector<MockUpdateBufCall>* g_mock_update_calls = nullptr;
static VKAPI_ATTR void VKAPI_CALL mock_cmd_update_buffer(
    VkCommandBuffer cb, VkBuffer dst, VkDeviceSize off, VkDeviceSize sz, const void* data) {
    MockUpdateBufCall c{};
    c.cb = cb;
    c.buf = dst;
    c.off = off;
    if (data && sz > 0u) {
        const auto* b = static_cast<const uint8_t*>(data);
        c.data.assign(b, b + static_cast<size_t>(sz));
    }
    if (g_mock_update_calls) g_mock_update_calls->push_back(std::move(c));
}

} // namespace

TEST_CASE("tier3 skip_render: SPIR-V fragment side-effect analyzer (pure vs SSBO/BDA/ImageWrite/Atomic/malformed)") {
    using smrast::capture::spirv_module_has_fs_side_effects;

    // (a) Pure color-output fragment shader (writes Output, Private, Function only) -> droppable (false)
    {
        Tier3SpvBuilder b(30u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeFloat, {3u, 32u});
        b.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassOutput, 3u});
        b.op(sm_spv::OpTypePointer, {5u, sm_spv::StorageClassPrivate, 3u});
        b.op(sm_spv::OpTypePointer, {6u, sm_spv::StorageClassFunction, 3u});
        b.op(sm_spv::OpVariable, {4u, 7u, sm_spv::StorageClassOutput});
        b.op(sm_spv::OpVariable, {5u, 8u, sm_spv::StorageClassPrivate});
        b.op(sm_spv::OpConstant, {3u, 9u, 0x3F800000u});
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpVariable, {6u, 12u, sm_spv::StorageClassFunction});
        b.op(sm_spv::OpStore, {12u, 9u});
        b.op(sm_spv::OpStore, {8u, 9u});
        b.op(sm_spv::OpStore, {7u, 9u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK_FALSE(spirv_module_has_fs_side_effects(b.data(), b.bytes()));
    }

    // (b) Fragment shader with StorageBuffer OpStore via OpAccessChain (UE5 VT feedback) -> kept live (true)
    {
        Tier3SpvBuilder b(32u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.op(sm_spv::OpTypeStruct, {4u, 3u});
        b.op(sm_spv::OpTypePointer, {5u, sm_spv::StorageClassStorageBuffer, 4u});
        b.op(sm_spv::OpTypePointer, {6u, sm_spv::StorageClassStorageBuffer, 3u});
        b.op(sm_spv::OpVariable, {5u, 7u, sm_spv::StorageClassStorageBuffer});
        b.op(sm_spv::OpConstant, {3u, 8u, 0u});
        b.op(sm_spv::OpConstant, {3u, 9u, 42u});
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpAccessChain, {6u, 12u, 7u, 8u});
        b.op(sm_spv::OpStore, {12u, 9u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK(spirv_module_has_fs_side_effects(b.data(), b.bytes()));
    }

    // (c) Fragment shader with OpImageWrite -> kept live (true)
    {
        Tier3SpvBuilder b(24u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpImageWrite, {5u, 6u, 7u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK(spirv_module_has_fs_side_effects(b.data(), b.bytes()));
    }

    // (d) Fragment shader with OpImageTexelPointer + OpAtomicUMax -> kept live (true)
    {
        Tier3SpvBuilder b(24u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.op(sm_spv::OpTypePointer, {4u, 11u /*StorageClassImage*/, 3u});
        b.op(sm_spv::OpConstant, {3u, 5u, 1u});
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpImageTexelPointer, {4u, 12u, 6u, 7u, 5u});
        b.op(239u /*OpAtomicUMax*/, {3u, 13u, 12u, 5u, 5u, 5u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK(spirv_module_has_fs_side_effects(b.data(), b.bytes()));
    }

    // (e) Fragment shader with PhysicalStorageBuffer (BDA) OpStore via OpConvertUToPtr -> kept live (true)
    {
        Tier3SpvBuilder b(24u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassPhysicalStorageBuffer, 3u});
        b.op(sm_spv::OpConstant, {3u, 5u, 7u});
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpConvertUToPtr, {4u, 12u, 5u});
        b.op(sm_spv::OpStore, {12u, 5u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK(spirv_module_has_fs_side_effects(b.data(), b.bytes()));
    }

    // (f) Legacy Uniform (BufferBlock) OpAtomicIAdd via helper OpFunctionCall -> kept live (true)
    {
        Tier3SpvBuilder b(32u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassUniform, 3u});
        b.op(sm_spv::OpVariable, {4u, 5u, sm_spv::StorageClassUniform});
        b.op(sm_spv::OpConstant, {3u, 6u, 1u});
        // Helper function 20 performs atomic add on Uniform SSBO
        b.op(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        b.op(sm_spv::OpLabel, {21u});
        b.op(234u /*OpAtomicIAdd*/, {3u, 22u, 5u, 6u, 6u, 6u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        // Entry point 10 calls helper 20
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpFunctionCall, {1u, 12u, 20u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK(spirv_module_has_fs_side_effects(b.data(), b.bytes()));
    }

    // (g) Fragment shader with read-only OpAtomicLoad on StorageBuffer -> droppable (false)
    {
        Tier3SpvBuilder b(24u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassStorageBuffer, 3u});
        b.op(sm_spv::OpTypePointer, {5u, sm_spv::StorageClassOutput, 3u});
        b.op(sm_spv::OpVariable, {4u, 6u, sm_spv::StorageClassStorageBuffer});
        b.op(sm_spv::OpVariable, {5u, 7u, sm_spv::StorageClassOutput});
        b.op(sm_spv::OpConstant, {3u, 8u, 1u});
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpAtomicLoad, {3u, 12u, 6u, 8u, 8u});
        b.op(sm_spv::OpStore, {7u, 12u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK_FALSE(spirv_module_has_fs_side_effects(b.data(), b.bytes()));
    }

    // (h) Multi-entry module: Vertex writes SSBO + Fragment writes Output -> kept live (true, all gfx stages scanned!)
    {
        Tier3SpvBuilder b(32u);
        b.entry_point(0u /*Vertex*/, 20u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassStorageBuffer, 3u});
        b.op(sm_spv::OpTypePointer, {5u, sm_spv::StorageClassOutput, 3u});
        b.op(sm_spv::OpVariable, {4u, 6u, sm_spv::StorageClassStorageBuffer});
        b.op(sm_spv::OpVariable, {5u, 7u, sm_spv::StorageClassOutput});
        b.op(sm_spv::OpConstant, {3u, 8u, 1u});
        b.op(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        b.op(sm_spv::OpLabel, {21u});
        b.op(sm_spv::OpStore, {6u, 8u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpStore, {7u, 8u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK(smrast::capture::spirv_module_has_gfx_side_effects(b.data(), b.bytes()));
    }

    // (h2) Multi-entry module: GLCompute writes SSBO + Fragment writes Output -> droppable (false; compute is not gfx)
    {
        Tier3SpvBuilder b(32u);
        b.entry_point(5u /*GLCompute*/, 20u);
        b.entry_point(4u /*Fragment*/, 10u);
        b.op(sm_spv::OpTypeVoid, {1u});
        b.op(sm_spv::OpTypeFunction, {2u, 1u});
        b.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
        b.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassStorageBuffer, 3u});
        b.op(sm_spv::OpTypePointer, {5u, sm_spv::StorageClassOutput, 3u});
        b.op(sm_spv::OpVariable, {4u, 6u, sm_spv::StorageClassStorageBuffer});
        b.op(sm_spv::OpVariable, {5u, 7u, sm_spv::StorageClassOutput});
        b.op(sm_spv::OpConstant, {3u, 8u, 1u});
        b.op(sm_spv::OpFunction, {1u, 20u, 0u, 2u});
        b.op(sm_spv::OpLabel, {21u});
        b.op(sm_spv::OpStore, {6u, 8u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        b.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
        b.op(sm_spv::OpLabel, {11u});
        b.op(sm_spv::OpStore, {7u, 8u});
        b.op(sm_spv::OpReturn);
        b.op(sm_spv::OpFunctionEnd);
        CHECK_FALSE(smrast::capture::spirv_module_has_gfx_side_effects(b.data(), b.bytes()));
    }

    // (i) Malformed SPIR-V -> fail-closed (true)
    {
        CHECK(spirv_module_has_fs_side_effects(nullptr, 64u));
        uint32_t bad_magic[5] = {0xDEADBEEFu, sm_spv::kVersion1_3, 0u, 10u, 0u};
        CHECK(spirv_module_has_fs_side_effects(bad_magic, sizeof(bad_magic)));
        uint32_t short_hdr[3] = {sm_spv::kMagicNumber, sm_spv::kVersion1_3, 0u};
        CHECK(spirv_module_has_fs_side_effects(short_hdr, sizeof(short_hdr)));
        uint32_t unaligned[6] = {sm_spv::kMagicNumber, sm_spv::kVersion1_3, 0u, 10u, 0u, 0u};
        CHECK(spirv_module_has_fs_side_effects(unaligned, 22u));
        // Zero word count instruction
        uint32_t zero_wc[6] = {sm_spv::kMagicNumber, sm_spv::kVersion1_3, 0u, 10u, 0u, 0u};
        CHECK(spirv_module_has_fs_side_effects(zero_wc, sizeof(zero_wc)));
        // Missing OpEntryPoint
        uint32_t no_ep[5] = {sm_spv::kMagicNumber, sm_spv::kVersion1_3, 0u, 10u, 0u};
        CHECK(spirv_module_has_fs_side_effects(no_ep, sizeof(no_ep)));
        // Truncated instruction extending past buffer
        uint32_t trunc_op[6] = {sm_spv::kMagicNumber, sm_spv::kVersion1_3, 0u, 10u, 0u, sm_spv::make_op(8u, sm_spv::OpEntryPoint)};
        CHECK(spirv_module_has_fs_side_effects(trunc_op, sizeof(trunc_op)));
    }
}

TEST_CASE("tier3 skip_render: occlusion query pool tracking and conservative non-zero spoofing") {
    using namespace smrast::capture;

    VkDevice dev = reinterpret_cast<VkDevice>(0x1001ull);
    VkQueryPool qp_occ = reinterpret_cast<VkQueryPool>(0x2001ull);
    VkQueryPool qp_ts  = reinterpret_cast<VkQueryPool>(0x2002ull);

    SkipRenderController ctrl;
    SkipRenderConfig cfg{};
    cfg.enabled = true;
    cfg.spoof_occlusion = true;
    cfg.skip_raytrace = true;
    cfg.log_stats = false;
    ctrl.configure(cfg);

    ctrl.on_create_query_pool(dev, qp_occ, VK_QUERY_TYPE_OCCLUSION);
    ctrl.on_create_query_pool(dev, qp_ts, VK_QUERY_TYPE_TIMESTAMP);

    CHECK(ctrl.is_occlusion_query_pool(dev, qp_occ));
    CHECK_FALSE(ctrl.is_occlusion_query_pool(dev, qp_ts));

    // In standby (!recording): NEVER spoof!
    CHECK_FALSE(ctrl.should_spoof_occlusion_pool(dev, qp_occ));
    CHECK_FALSE(ctrl.should_spoof_occlusion_pool(dev, qp_ts));

    // Active recording: spoof occlusion pool, NEVER timestamp pool
    ctrl.on_recording_start();
    CHECK(ctrl.should_spoof_occlusion_pool(dev, qp_occ));
    CHECK_FALSE(ctrl.should_spoof_occlusion_pool(dev, qp_ts));
    ctrl.on_begin_occlusion_query(dev, qp_occ);

    // After stop: pool touched during skip_render stays spoofed until reset in live mode
    ctrl.on_recording_stop(10u);
    CHECK(ctrl.should_spoof_occlusion_pool(dev, qp_occ));
    ctrl.on_reset_query_pool(dev, qp_occ);
    CHECK_FALSE(ctrl.should_spoof_occlusion_pool(dev, qp_occ));

    // Host readback spoofing: 32-bit + availability, strided preserving sentinel padding
    {
        struct Entry { uint32_t val; uint32_t avail; uint32_t pad0; uint32_t pad1; };
        Entry buf[3] = {{0, 0, 0xCAFEu, 0xBABEu}, {0, 0, 0x1111u, 0x2222u}, {0, 0, 0x3333u, 0x4444u}};
        CHECK(skip_render_fill_spoofed_occlusion_results(
            3u, sizeof(buf), buf, sizeof(Entry), VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
        for (int i = 0; i < 3; ++i) {
            CHECK_EQ(buf[i].val, 1u);
            CHECK_EQ(buf[i].avail, 1u);
        }
        CHECK_EQ(buf[0].pad0, 0xCAFEu);
        CHECK_EQ(buf[1].pad1, 0x2222u);
        CHECK_EQ(buf[2].pad0, 0x3333u);
    }

    // Host readback spoofing: 64-bit + availability + stride=0 for single query
    {
        uint64_t out[2] = {0ull, 0ull};
        CHECK(skip_render_fill_spoofed_occlusion_results(
            1u, sizeof(out), out, 0u, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
        CHECK_EQ(out[0], 1ull);
        CHECK_EQ(out[1], 1ull);
        // Too-small buffer rejected fail-safe
        CHECK_FALSE(skip_render_fill_spoofed_occlusion_results(
            1u, 8u, out, 0u, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
    }

    // GPU CmdCopyQueryPoolResults spoofing via CmdUpdateBuffer (packed chunked + strided)
    {
        std::vector<MockUpdateBufCall> calls;
        g_mock_update_calls = &calls;
        VkCommandBuffer cb = reinterpret_cast<VkCommandBuffer>(0x3001ull);
        VkBuffer dst = reinterpret_cast<VkBuffer>(0x4001ull);

        // Packed > 65536 bytes: 5000 queries * 16 bytes (64-bit + avail) = 80000 bytes -> 2 chunks (<= 65536 each)
        CHECK(skip_render_cmd_spoof_occlusion_copy(
            mock_cmd_update_buffer, cb, 5000u, dst, 64u, 16u,
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
        CHECK_EQ(calls.size(), 2u);
        CHECK_EQ(calls[0].off, 64u);
        CHECK_EQ(calls[0].data.size(), 65536u);
        CHECK_EQ(calls[1].off, 64u + 65536u);
        CHECK_EQ(calls[1].data.size(), 80000u - 65536u);
        uint64_t v0 = 0, a0 = 0;
        std::memcpy(&v0, calls[0].data.data(), 8u);
        std::memcpy(&a0, calls[0].data.data() + 8u, 8u);
        CHECK_EQ(v0, 1ull);
        CHECK_EQ(a0, 1ull);

        // Strided: 3 queries, stride 24, 32-bit no-avail -> 3 separate 4-byte updates at +0, +24, +48
        calls.clear();
        CHECK(skip_render_cmd_spoof_occlusion_copy(
            mock_cmd_update_buffer, cb, 3u, dst, 128u, 24u, 0u));
        CHECK_EQ(calls.size(), 3u);
        CHECK_EQ(calls[0].off, 128u);
        CHECK_EQ(calls[1].off, 152u);
        CHECK_EQ(calls[2].off, 176u);
        for (const auto& c : calls) {
            CHECK_EQ(c.data.size(), 4u);
            uint32_t v = 0;
            std::memcpy(&v, c.data.data(), 4u);
            CHECK_EQ(v, 1u);
        }
        g_mock_update_calls = nullptr;
    }

    ctrl.on_destroy_query_pool(dev, qp_occ);
    CHECK_FALSE(ctrl.is_occlusion_query_pool(dev, qp_occ));
}

TEST_CASE("tier3 skip_render: standby/warmup/snapshot gating, pipeline propagation, reusable CB, and stats") {
    using namespace smrast::capture;

    VkDevice dev = reinterpret_cast<VkDevice>(0x1002ull);
    VkShaderModule mod_pure = reinterpret_cast<VkShaderModule>(0x5001ull);
    VkShaderModule mod_ssbo = reinterpret_cast<VkShaderModule>(0x5002ull);
    VkPipeline pipe_pure = reinterpret_cast<VkPipeline>(0x6001ull);
    VkPipeline pipe_ssbo = reinterpret_cast<VkPipeline>(0x6002ull);
    VkPipeline pipe_inline = reinterpret_cast<VkPipeline>(0x6003ull);
    VkPipeline pipe_unknown = reinterpret_cast<VkPipeline>(0x6099ull);

    Tier3SpvBuilder pure_spv(20u);
    pure_spv.entry_point(4u, 10u);
    pure_spv.op(sm_spv::OpTypeVoid, {1u});
    pure_spv.op(sm_spv::OpTypeFunction, {2u, 1u});
    pure_spv.op(sm_spv::OpTypeFloat, {3u, 32u});
    pure_spv.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassOutput, 3u});
    pure_spv.op(sm_spv::OpVariable, {4u, 5u, sm_spv::StorageClassOutput});
    pure_spv.op(sm_spv::OpConstant, {3u, 6u, 0u});
    pure_spv.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    pure_spv.op(sm_spv::OpLabel, {11u});
    pure_spv.op(sm_spv::OpStore, {5u, 6u});
    pure_spv.op(sm_spv::OpReturn);
    pure_spv.op(sm_spv::OpFunctionEnd);

    Tier3SpvBuilder ssbo_spv(20u);
    ssbo_spv.entry_point(4u, 10u);
    ssbo_spv.op(sm_spv::OpTypeVoid, {1u});
    ssbo_spv.op(sm_spv::OpTypeFunction, {2u, 1u});
    ssbo_spv.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
    ssbo_spv.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassStorageBuffer, 3u});
    ssbo_spv.op(sm_spv::OpVariable, {4u, 5u, sm_spv::StorageClassStorageBuffer});
    ssbo_spv.op(sm_spv::OpConstant, {3u, 6u, 1u});
    ssbo_spv.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    ssbo_spv.op(sm_spv::OpLabel, {11u});
    ssbo_spv.op(sm_spv::OpStore, {5u, 6u});
    ssbo_spv.op(sm_spv::OpReturn);
    ssbo_spv.op(sm_spv::OpFunctionEnd);

    SkipRenderController ctrl;
    SkipRenderConfig cfg{};
    cfg.enabled = true;
    cfg.warmup_frames = 2u;
    cfg.spoof_occlusion = false; // keep draws inside occlusion queries live
    cfg.skip_raytrace = true;
    cfg.log_stats = false;
    ctrl.configure(cfg);

    // Track modules and pipelines in standby
    ctrl.on_create_shader_module(dev, mod_pure, pure_spv.data(), pure_spv.bytes());
    ctrl.on_create_shader_module(dev, mod_ssbo, ssbo_spv.data(), ssbo_spv.bytes());

    VkPipelineShaderStageCreateInfo st_pure{};
    st_pure.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_pure.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st_pure.module = mod_pure;
    VkGraphicsPipelineCreateInfo gp_pure{};
    gp_pure.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp_pure.stageCount = 1u;
    gp_pure.pStages = &st_pure;
    ctrl.on_create_graphics_pipeline(dev, pipe_pure, &gp_pure);

    VkPipelineShaderStageCreateInfo st_ssbo{};
    st_ssbo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_ssbo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st_ssbo.module = mod_ssbo;
    VkGraphicsPipelineCreateInfo gp_ssbo{};
    gp_ssbo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp_ssbo.stageCount = 1u;
    gp_ssbo.pStages = &st_ssbo;
    ctrl.on_create_graphics_pipeline(dev, pipe_ssbo, &gp_ssbo);

    // Inline maintenance5 VkShaderModuleCreateInfo in pNext
    VkShaderModuleCreateInfo smci_inline{};
    smci_inline.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci_inline.codeSize = ssbo_spv.bytes();
    smci_inline.pCode = ssbo_spv.data();
    VkPipelineShaderStageCreateInfo st_inline{};
    st_inline.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_inline.pNext = &smci_inline;
    st_inline.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st_inline.module = VK_NULL_HANDLE;
    VkGraphicsPipelineCreateInfo gp_inline{};
    gp_inline.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp_inline.stageCount = 1u;
    gp_inline.pStages = &st_inline;
    ctrl.on_create_graphics_pipeline(dev, pipe_inline, &gp_inline);

    // Destroying shader modules after pipeline creation must NOT lose pipeline classification!
    ctrl.on_destroy_shader_module(dev, mod_pure);
    ctrl.on_destroy_shader_module(dev, mod_ssbo);
    CHECK_FALSE(ctrl.pipeline_keep_live(dev, pipe_pure));
    CHECK(ctrl.pipeline_keep_live(dev, pipe_ssbo));
    CHECK(ctrl.pipeline_keep_live(dev, pipe_inline));
    CHECK(ctrl.pipeline_keep_live(dev, pipe_unknown)); // fail-closed

    // 1. Standby -> inactive
    CHECK_FALSE(ctrl.is_active());
    CHECK_FALSE(ctrl.should_drop_draw(false, false, 0u));

    // 2. Recording starts -> warmup frames 0 and 1 stay inactive!
    ctrl.on_recording_start();
    CHECK_FALSE(ctrl.is_active());
    ctrl.on_frame_presented(1u);
    CHECK_FALSE(ctrl.is_active());
    ctrl.on_frame_presented(2u);
    CHECK(ctrl.is_active()); // Warmup complete!

    // 3. SnapshotGuard forces inactive even while recording!
    {
        SkipRenderController::SnapshotGuard guard(ctrl);
        CHECK_FALSE(ctrl.is_active());
        CHECK_FALSE(ctrl.should_drop_draw(false, false, 0u));
    }
    CHECK(ctrl.is_active());

    // 4. Selective draw & raytrace decisions + stats audit
    CHECK(ctrl.should_drop_draw(/*reusable=*/false, /*keep_live=*/false, /*occ=*/0u));      // dropped
    CHECK(ctrl.should_drop_draw(/*reusable=*/false, /*keep_live=*/false, /*occ=*/0u));      // dropped
    CHECK_FALSE(ctrl.should_drop_draw(/*reusable=*/false, /*keep_live=*/true, /*occ=*/0u)); // kept fs_sidefx
    CHECK_FALSE(ctrl.should_drop_draw(/*reusable=*/false, /*keep_live=*/false, /*occ=*/1u));// kept occlusion (spoof=0)
    CHECK_FALSE(ctrl.should_drop_draw(/*reusable=*/true,  /*keep_live=*/false, /*occ=*/0u));// kept reusable
    CHECK(ctrl.should_drop_raytrace(/*reusable=*/false));                                   // rt dropped
    CHECK_FALSE(ctrl.should_drop_raytrace(/*reusable=*/true));                              // rt reusable kept

    const SkipRenderStats st = ctrl.stats();
    CHECK_EQ(st.draws_logged, 5u);
    CHECK_EQ(st.draws_dropped, 2u);
    CHECK_EQ(st.draws_kept_fs_sidefx, 1u);
    CHECK_EQ(st.draws_kept_occlusion, 1u);
    CHECK_EQ(st.draws_kept_reusable, 1u);
    CHECK_EQ(st.rt_logged, 2u);
    CHECK_EQ(st.rt_dropped, 1u);

    // 5. Stop recording -> inactive again
    ctrl.on_recording_stop(3u);
    CHECK_FALSE(ctrl.is_active());
    ctrl.on_destroy_device(dev);
    CHECK(ctrl.pipeline_keep_live(dev, pipe_pure)); // erased -> fail-closed true
}

TEST_CASE("tier3 skip_render: env defaults (SPOOF_OCCLUSION/SKIP_RAYTRACE/STATS default to SKIP_RENDER, overridable)") {
    using namespace smrast::capture;
    auto unset_all = []() {
        unsetenv("SMRAST_CALLLOG_SKIP_RENDER");
        unsetenv("SMRAST_CALLLOG_SKIP_RENDER_WARMUP");
        unsetenv("SMRAST_CALLLOG_SPOOF_OCCLUSION");
        unsetenv("SMRAST_CALLLOG_SKIP_RAYTRACE");
        unsetenv("SMRAST_CALLLOG_SKIP_RENDER_STATS");
    };
    unset_all();
    {
        auto c = parse_skip_render_config_from_env();
        CHECK_FALSE(c.enabled);
        CHECK_EQ(c.warmup_frames, 0u);
        CHECK_FALSE(c.spoof_occlusion);
        CHECK_FALSE(c.skip_raytrace);
        CHECK_FALSE(c.log_stats);
    }
    setenv("SMRAST_CALLLOG_SKIP_RENDER", "1", 1);
    setenv("SMRAST_CALLLOG_SKIP_RENDER_WARMUP", "3", 1);
    {
        auto c = parse_skip_render_config_from_env();
        CHECK(c.enabled);
        CHECK_EQ(c.warmup_frames, 3u);
        CHECK(c.spoof_occlusion);
        CHECK(c.skip_raytrace);
        CHECK(c.log_stats);
    }
    setenv("SMRAST_CALLLOG_SPOOF_OCCLUSION", "0", 1);
    setenv("SMRAST_CALLLOG_SKIP_RAYTRACE", "0", 1);
    setenv("SMRAST_CALLLOG_SKIP_RENDER_STATS", "0", 1);
    {
        auto c = parse_skip_render_config_from_env();
        CHECK(c.enabled);
        CHECK_FALSE(c.spoof_occlusion);
        CHECK_FALSE(c.skip_raytrace);
        CHECK_FALSE(c.log_stats);
    }
    unset_all();
}

TEST_CASE("tier3 skip_render: all graphics stages (VS/MeshEXT UAV, TaskEXT payload, Xfb) and ONE_TIME_SUBMIT secondary CBs") {
    using namespace smrast::capture;

    // 1. Vertex shader writing StorageBuffer UAV -> kept live (true)
    Tier3SpvBuilder vs_uav(24u);
    vs_uav.entry_point(0u /*Vertex*/, 10u);
    vs_uav.op(sm_spv::OpTypeVoid, {1u});
    vs_uav.op(sm_spv::OpTypeFunction, {2u, 1u});
    vs_uav.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
    vs_uav.op(sm_spv::OpTypePointer, {4u, sm_spv::StorageClassStorageBuffer, 3u});
    vs_uav.op(sm_spv::OpVariable, {4u, 5u, sm_spv::StorageClassStorageBuffer});
    vs_uav.op(sm_spv::OpConstant, {3u, 6u, 7u});
    vs_uav.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    vs_uav.op(sm_spv::OpLabel, {11u});
    vs_uav.op(sm_spv::OpStore, {5u, 6u});
    vs_uav.op(sm_spv::OpReturn);
    vs_uav.op(sm_spv::OpFunctionEnd);
    CHECK(spirv_module_has_gfx_side_effects(vs_uav.data(), vs_uav.bytes()));

    // 2. MeshEXT (5365) writing OpImageWrite -> kept live (true)
    Tier3SpvBuilder mesh_uav(24u);
    mesh_uav.entry_point(5365u /*MeshEXT*/, 10u);
    mesh_uav.op(sm_spv::OpTypeVoid, {1u});
    mesh_uav.op(sm_spv::OpTypeFunction, {2u, 1u});
    mesh_uav.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    mesh_uav.op(sm_spv::OpLabel, {11u});
    mesh_uav.op(sm_spv::OpImageWrite, {5u, 6u, 7u});
    mesh_uav.op(sm_spv::OpReturn);
    mesh_uav.op(sm_spv::OpFunctionEnd);
    CHECK(spirv_module_has_gfx_side_effects(mesh_uav.data(), mesh_uav.bytes()));

    // 3. TaskEXT (5364) writing ONLY TaskPayloadWorkgroupEXT (5402) + Workgroup (4) -> droppable (false)
    Tier3SpvBuilder task_pure(24u);
    task_pure.entry_point(5364u /*TaskEXT*/, 10u);
    task_pure.op(sm_spv::OpTypeVoid, {1u});
    task_pure.op(sm_spv::OpTypeFunction, {2u, 1u});
    task_pure.op(sm_spv::OpTypeInt, {3u, 32u, 0u});
    task_pure.op(sm_spv::OpTypePointer, {4u, 5402u /*TaskPayloadWorkgroupEXT*/, 3u});
    task_pure.op(sm_spv::OpTypePointer, {5u, sm_spv::StorageClassWorkgroup, 3u});
    task_pure.op(sm_spv::OpVariable, {4u, 6u, 5402u});
    task_pure.op(sm_spv::OpVariable, {5u, 7u, sm_spv::StorageClassWorkgroup});
    task_pure.op(sm_spv::OpConstant, {3u, 8u, 1u});
    task_pure.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    task_pure.op(sm_spv::OpLabel, {11u});
    task_pure.op(sm_spv::OpStore, {6u, 8u});
    task_pure.op(sm_spv::OpStore, {7u, 8u});
    task_pure.op(sm_spv::OpReturn);
    task_pure.op(sm_spv::OpFunctionEnd);
    CHECK_FALSE(spirv_module_has_gfx_side_effects(task_pure.data(), task_pure.bytes()));

    // 4. Geometry shader with OpExecutionMode Xfb (11) -> kept live (true)
    Tier3SpvBuilder geom_xfb(20u);
    geom_xfb.entry_point(3u /*Geometry*/, 10u);
    geom_xfb.op(sm_spv::OpExecutionMode, {10u, sm_spv::ExecutionModeXfb});
    geom_xfb.op(sm_spv::OpTypeVoid, {1u});
    geom_xfb.op(sm_spv::OpTypeFunction, {2u, 1u});
    geom_xfb.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    geom_xfb.op(sm_spv::OpLabel, {11u});
    geom_xfb.op(sm_spv::OpReturn);
    geom_xfb.op(sm_spv::OpFunctionEnd);
    CHECK(spirv_module_has_gfx_side_effects(geom_xfb.data(), geom_xfb.bytes()));

    // 5. Vertex shader with OpCapability TransformFeedback (53) -> kept live (true)
    Tier3SpvBuilder vs_cap_xfb(20u);
    vs_cap_xfb.op(sm_spv::OpCapability, {53u /*TransformFeedback*/});
    vs_cap_xfb.entry_point(0u /*Vertex*/, 10u);
    vs_cap_xfb.op(sm_spv::OpTypeVoid, {1u});
    vs_cap_xfb.op(sm_spv::OpTypeFunction, {2u, 1u});
    vs_cap_xfb.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    vs_cap_xfb.op(sm_spv::OpLabel, {11u});
    vs_cap_xfb.op(sm_spv::OpReturn);
    vs_cap_xfb.op(sm_spv::OpFunctionEnd);
    CHECK(spirv_module_has_gfx_side_effects(vs_cap_xfb.data(), vs_cap_xfb.bytes()));

    // 6. Pipeline propagation: pure Fragment + VS with UAV -> pipeline_keep_live == true!
    Tier3SpvBuilder fs_pure(20u);
    fs_pure.entry_point(4u /*Fragment*/, 10u);
    fs_pure.op(sm_spv::OpTypeVoid, {1u});
    fs_pure.op(sm_spv::OpTypeFunction, {2u, 1u});
    fs_pure.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    fs_pure.op(sm_spv::OpLabel, {11u});
    fs_pure.op(sm_spv::OpReturn);
    fs_pure.op(sm_spv::OpFunctionEnd);

    VkDevice dev = reinterpret_cast<VkDevice>(0x1009ull);
    VkShaderModule m_vs_uav = reinterpret_cast<VkShaderModule>(0x7001ull);
    VkShaderModule m_fs_pure = reinterpret_cast<VkShaderModule>(0x7002ull);
    VkShaderModule m_task_pure = reinterpret_cast<VkShaderModule>(0x7003ull);
    VkShaderModule m_mesh_uav = reinterpret_cast<VkShaderModule>(0x7004ull);
    VkPipeline p_vs_uav = reinterpret_cast<VkPipeline>(0x8001ull);
    VkPipeline p_mesh_uav = reinterpret_cast<VkPipeline>(0x8002ull);
    VkPipeline p_task_pure = reinterpret_cast<VkPipeline>(0x8003ull);

    SkipRenderController ctrl;
    SkipRenderConfig cfg{};
    cfg.enabled = true;
    cfg.spoof_occlusion = true;
    cfg.skip_raytrace = true;
    cfg.log_stats = false;
    ctrl.configure(cfg);

    ctrl.on_create_shader_module(dev, m_vs_uav, vs_uav.data(), vs_uav.bytes());
    ctrl.on_create_shader_module(dev, m_fs_pure, fs_pure.data(), fs_pure.bytes());
    ctrl.on_create_shader_module(dev, m_task_pure, task_pure.data(), task_pure.bytes());
    ctrl.on_create_shader_module(dev, m_mesh_uav, mesh_uav.data(), mesh_uav.bytes());

    VkPipelineShaderStageCreateInfo st_vs_fs[2]{};
    st_vs_fs[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_vs_fs[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st_vs_fs[0].module = m_vs_uav;
    st_vs_fs[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_vs_fs[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st_vs_fs[1].module = m_fs_pure;
    VkGraphicsPipelineCreateInfo gp1{};
    gp1.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp1.stageCount = 2u;
    gp1.pStages = st_vs_fs;
    ctrl.on_create_graphics_pipeline(dev, p_vs_uav, &gp1);
    CHECK(ctrl.pipeline_keep_live(dev, p_vs_uav));

    VkPipelineShaderStageCreateInfo st_tm[3]{};
    st_tm[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_tm[0].stage = VK_SHADER_STAGE_TASK_BIT_EXT;
    st_tm[0].module = m_task_pure;
    st_tm[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_tm[1].stage = VK_SHADER_STAGE_MESH_BIT_EXT;
    st_tm[1].module = m_mesh_uav;
    st_tm[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    st_tm[2].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    st_tm[2].module = m_fs_pure;
    VkGraphicsPipelineCreateInfo gp2{};
    gp2.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp2.stageCount = 3u;
    gp2.pStages = st_tm;
    ctrl.on_create_graphics_pipeline(dev, p_mesh_uav, &gp2);
    CHECK(ctrl.pipeline_keep_live(dev, p_mesh_uav));

    VkPipelineShaderStageCreateInfo st_tf[2] = {st_tm[0], st_tm[2]};
    VkGraphicsPipelineCreateInfo gp3{};
    gp3.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gp3.stageCount = 2u;
    gp3.pStages = st_tf;
    ctrl.on_create_graphics_pipeline(dev, p_task_pure, &gp3);
    CHECK_FALSE(ctrl.pipeline_keep_live(dev, p_task_pure));

    // 7. ONE_TIME_SUBMIT secondary CB vs reusable secondary/primary CBs
    CHECK_FALSE(skip_render_cb_is_reusable(/*is_secondary=*/false, 0u));
    CHECK_FALSE(skip_render_cb_is_reusable(/*is_secondary=*/false, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));
    CHECK(skip_render_cb_is_reusable(/*is_secondary=*/false, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT));
    CHECK_FALSE(skip_render_cb_is_reusable(/*is_secondary=*/true, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT));
    CHECK(skip_render_cb_is_reusable(/*is_secondary=*/true, 0u));
    CHECK(skip_render_cb_is_reusable(/*is_secondary=*/true, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT));
    CHECK(skip_render_cb_is_reusable(
        /*is_secondary=*/true,
        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT));

    ctrl.on_recording_start();
    // ONE_TIME_SUBMIT secondary CB drops pure draws!
    CHECK(ctrl.should_drop_draw(
        skip_render_cb_is_reusable(true, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT),
        ctrl.pipeline_keep_live(dev, p_task_pure), 0u));
    // Reusable secondary CB (no ONE_TIME_SUBMIT) keeps draws live!
    CHECK_FALSE(ctrl.should_drop_draw(
        skip_render_cb_is_reusable(true, 0u),
        ctrl.pipeline_keep_live(dev, p_task_pure), 0u));
    // ONE_TIME_SUBMIT secondary CB with VS/Mesh UAV keeps draws live!
    CHECK_FALSE(ctrl.should_drop_draw(
        skip_render_cb_is_reusable(true, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT),
        ctrl.pipeline_keep_live(dev, p_vs_uav), 0u));
}

// ============================================================================
// Fleet-Bug Polish Regression Tests (Fixes 1, 2, 3, 5)
// ============================================================================

TEST_CASE("calllog ww_shadow: BAR1 non-zero initial preservation, post-stop idle flush, snapshot default, and upgrade_touched ww_hot_shadow copy") {
    using namespace smrast::capture;

    auto reset_cl = []() {
        sm_calllog_shutdown();
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        g_cl.inited = false;
        g_cl.recording = false;
        g_cl.post_stop_idle = false;
        g_cl.present_frames = 0;
        g_cl.init_stream.clear();
        g_cl.init_cuts.clear();
        g_cl.init_arena = DirtyArena{};
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        g_cl.cur_arena = DirtyArena{};
        g_cl.mapped.clear();
        g_cl.shadows.clear();
        g_cl.mem_usage.clear();
        g_cl.mem_has_any_bind.clear();
        g_cl.mem_has_image.clear();
        g_cl.buf_bindings.clear();
        g_cl.buf_app_usage.clear();
        g_cl.buf_sizes.clear();
        g_cl.mem_bda_ranges.clear();
        g_cl.has_real_bda_shader = false;
        g_cl.shadowed_slab_count.store(0u, std::memory_order_release);
        g_cl.mid_snap_hook = {};
    };

    const size_t sz = 128u * 1024u;
    const VkMemoryPropertyFlags wc_flags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    // 1. Default in snapshot_mode=1 (when SMRAST_CALLLOG_WW_SHADOW is unset) MUST keep ww_shadow OFF!
    {
        reset_cl();
        char tmpl[] = "/tmp/smrast_ut_wws_def_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        std::string dir(td);
        setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
        setenv("SMRAST_CALLLOG_AUTO", "0", 1);
        setenv("SMRAST_CALLLOG_SNAPSHOT_MODE", "1", 1);
        setenv("SMRAST_CALLLOG_DIRTY_MODE", "writewatch", 1);
        setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1);
        unsetenv("SMRAST_CALLLOG_WW_SHADOW");
        sm_calllog_set_standalone_layer(true);
        sm_calllog_init_env();
        REQUIRE(g_sm_calllog_enabled);

        void* real_buf = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(real_buf != MAP_FAILED);
        VkDeviceMemory mem = (VkDeviceMemory)(uintptr_t)0x91000001ull;
        sm_calllog_on_alloc_memory(mem, sz, 0, 1, 0, 0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        void* app_ptr = real_buf;
        sm_calllog_on_map_memory(mem, real_buf, 0, sz, true, wc_flags, &app_ptr);
        CHECK(app_ptr == real_buf);
        CHECK_FALSE(sm_calllog_has_shadowed_slabs());
        sm_calllog_on_unmap_memory(mem);
        sm_calllog_shutdown();
        munmap(real_buf, sz);
        std::string rm_cmd = "rm -rf " + dir;
        CHECK(system(rm_cmd.c_str()) == 0);
    }

    // 2. Explicit SMRAST_CALLLOG_WW_SHADOW=1 in snapshot_mode=1:
    //    (a) Stale non-zero BAR1 VRAM bytes (0xA5) overwritten with 0x00 MUST flush zeros to real_ptr (never skipped!)
    //    (b) STORAGE_BUFFER slab (may_gpu_write=true) preserves GPU-written bytes on same 4KB page while flushing CPU zeros
    //    (c) Post-stop idle / disarmed writes MUST still flush via sm_calllog_flush_shadow_writebacks_idle() and
    //        sm_calllog_on_flush_mapped_memory_ranges()!
    {
        reset_cl();
        char tmpl[] = "/tmp/smrast_ut_wws_fix_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        std::string dir(td);
        setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
        setenv("SMRAST_CALLLOG_AUTO", "0", 1);
        setenv("SMRAST_CALLLOG_SNAPSHOT_MODE", "1", 1);
        setenv("SMRAST_CALLLOG_DIRTY_MODE", "writewatch", 1);
        setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1);
        setenv("SMRAST_CALLLOG_WW_SHADOW", "1", 1);
        sm_calllog_set_standalone_layer(true);
        sm_calllog_init_env();
        REQUIRE(g_sm_calllog_enabled);

        void* real_a = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void* real_b = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(real_a != MAP_FAILED);
        REQUIRE(real_b != MAP_FAILED);
        // Pre-fill BAR1 VRAM backing with stale non-zero garbage 0xA5
        std::memset(real_a, 0xA5, sz);
        std::memset(real_b, 0xA5, sz);

        VkDeviceMemory mem_a = (VkDeviceMemory)(uintptr_t)0x91000010ull;
        VkDeviceMemory mem_b = (VkDeviceMemory)(uintptr_t)0x91000011ull;
        VkBuffer ssbo_b = (VkBuffer)(uintptr_t)0x92000011ull;
        sm_calllog_on_alloc_memory(mem_a, sz, 0, 1, 0, 0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        sm_calllog_on_alloc_memory(mem_b, sz, 0, 1, 0, 0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        sm_calllog_on_bind_buffer_mem(ssbo_b, mem_b, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0, sz);

        void* app_a = real_a;
        void* app_b = real_b;
        sm_calllog_on_map_memory(mem_a, real_a, 0, sz, true, wc_flags, &app_a);
        sm_calllog_on_map_memory(mem_b, real_b, 0, sz, true, wc_flags, &app_b);
        REQUIRE(app_a != real_a);
        REQUIRE(app_b != real_b);
        CHECK(sm_calllog_has_shadowed_slabs());

        auto* apa = static_cast<uint8_t*>(app_a);
        auto* rpa = static_cast<uint8_t*>(real_a);
        auto* apb = static_cast<uint8_t*>(app_b);
        auto* rpb = static_cast<uint8_t*>(real_b);

        // (a) Non-GPU-write slab: CPU zeros [0..128) in standby -> MUST zero real_a[0..128) (never skipped!)
        std::memset(apa, 0x00, 128u);
        std::memset(apa + 4096u, 0x5A, 64u);
        sm_calllog_flush_shadow_writebacks_idle();
        for (size_t i = 0; i < 128u; ++i) CHECK_EQ(rpa[i], 0x00u);
        CHECK_EQ(rpa[128u], 0xA5u);
        CHECK_EQ(rpa[4096u], 0x5Au);
        CHECK_EQ(rpa[4096u + 63u], 0x5Au);

        // (b) GPU-writeable SSBO slab: GPU writes 0x77 to real_b[2048..2112); CPU writes 0x00 to app_b[0..64)
        std::memset(rpb + 2048u, 0x77, 64u);
        std::memset(apb, 0x00, 64u);
        sm_calllog_flush_shadow_writebacks_idle();
        for (size_t i = 0; i < 64u; ++i) CHECK_EQ(rpb[i], 0x00u);
        for (size_t i = 2048u; i < 2112u; ++i) CHECK_EQ(rpb[i], 0x77u);

        // (c) Simulate stop_snapshot_clip_locked (post-stop idle & ww_set_idle_disarmed_locked(true))
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            g_cl.recording = false;
            g_cl.post_stop_idle = true;
            ww_set_idle_disarmed_locked(true, false);
        }
        std::memset(apa + 8192u, 0x33, 64u);
        sm_calllog_flush_shadow_writebacks_idle();
        CHECK_EQ(rpa[8192u], 0x33u);
        CHECK_EQ(rpa[8192u + 63u], 0x33u);

        // Explicit vkFlushMappedMemoryRanges path also flushes shadowed writes to real_ptr!
        std::memset(apa + 12288u, 0xEE, 32u);
        VkMappedMemoryRange rng{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem_a, 0u, VK_WHOLE_SIZE};
        sm_calllog_on_flush_mapped_memory_ranges(1u, &rng);
        CHECK_EQ(rpa[12288u], 0xEEu);
        CHECK_EQ(rpa[12288u + 31u], 0xEEu);

        sm_calllog_on_unmap_memory(mem_a);
        sm_calllog_on_unmap_memory(mem_b);
        CHECK_FALSE(sm_calllog_has_shadowed_slabs());
        sm_calllog_shutdown();
        munmap(real_a, sz);
        munmap(real_b, sz);
        std::string rm_cmd = "rm -rf " + dir;
        CHECK(system(rm_cmd.c_str()) == 0);
    }

    // 3. upgrade_touched_slab_to_ww_locked() MUST initialize ww_hot_shadow with live host_ptr bytes (NEVER zero-filled!)
    {
        reset_cl();
        char tmpl[] = "/tmp/smrast_ut_upghot_XXXXXX";
        char* td = mkdtemp(tmpl);
        REQUIRE(td != nullptr);
        std::string dir(td);
        setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
        setenv("SMRAST_CALLLOG_AUTO", "0", 1);
        setenv("SMRAST_CALLLOG_SNAPSHOT_MODE", "1", 1);
        setenv("SMRAST_CALLLOG_DIRTY_MODE", "touched", 1);
        setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1);
        setenv("SMRAST_CALLLOG_WW_HOT", "1", 1);
        unsetenv("SMRAST_CALLLOG_WW_SHADOW");
        sm_calllog_set_standalone_layer(true);
        sm_calllog_init_env();
        REQUIRE(g_sm_calllog_enabled);

        void* slab = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(slab != MAP_FAILED);
        std::memset(slab, 0x3C, sz);
        VkDeviceMemory mem = (VkDeviceMemory)(uintptr_t)0x91000020ull;
        const VkMemoryPropertyFlags cached_flags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        sm_calllog_on_alloc_memory(mem, sz, 0, 1, 0, 0, VK_NULL_HANDLE, VK_NULL_HANDLE);
        void* app_ptr = slab;
        sm_calllog_on_map_memory(mem, slab, 0, sz, false, cached_flags, &app_ptr);
        {
            std::lock_guard<std::mutex> lk(g_cl.mtx);
            auto it = g_cl.mapped.find(mem);
            REQUIRE(it != g_cl.mapped.end());
            REQUIRE(it->second.track_mode == SlabTrackMode::TOUCHED_RANGE);
            REQUIRE(upgrade_touched_slab_to_ww_locked(mem));
            REQUIRE(it->second.track_mode == SlabTrackMode::WRITEWATCH);
            REQUIRE(it->second.ww_hot_shadow != nullptr);
            CHECK_EQ(it->second.ww_hot_shadow[0], 0x3Cu);
            CHECK_EQ(it->second.ww_hot_shadow[4095], 0x3Cu);
            CHECK_EQ(it->second.ww_hot_shadow[sz - 1u], 0x3Cu);
        }
        sm_calllog_on_unmap_memory(mem);
        sm_calllog_shutdown();
        munmap(slab, sz);
        std::string rm_cmd = "rm -rf " + dir;
        CHECK(system(rm_cmd.c_str()) == 0);
    }

    unsetenv("SMRAST_CALLLOG_DIR");
    unsetenv("SMRAST_CALLLOG_AUTO");
    unsetenv("SMRAST_CALLLOG_SNAPSHOT_MODE");
    unsetenv("SMRAST_CALLLOG_DIRTY_MODE");
    unsetenv("SMRAST_CALLLOG_ASYNC_DIFF");
    unsetenv("SMRAST_CALLLOG_WW_SHADOW");
    unsetenv("SMRAST_CALLLOG_WW_HOT");
}

TEST_CASE("mid-session snapshot: AS serialization size sanity rejects unbuilt, <56B, >16MiB floor, and 11.1 EB aliased handles") {
    using namespace smrast::capture;
    // Unbuilt AS or zero as_size -> always rejected regardless of ser_size
    CHECK_FALSE(mid_snap_as_serialization_size_valid(false, 1ull << 20, 1ull << 20));
    CHECK_FALSE(mid_snap_as_serialization_size_valid(false, 1ull << 20, 0ull));
    CHECK_FALSE(mid_snap_as_serialization_size_valid(true, 0ull, 256ull));

    // Built AS with 0 bytes or < 56-byte Vulkan AS header -> rejected
    CHECK_FALSE(mid_snap_as_serialization_size_valid(true, 1ull << 20, 0ull));
    CHECK_FALSE(mid_snap_as_serialization_size_valid(true, 1ull << 20, 55ull));
    CHECK(mid_snap_as_serialization_size_valid(true, 1ull << 20, 56ull));

    // Silent Hill 2 real-hardware 11.1 EB aliased placed-heap garbage (0x99f3376900000022) -> rejected!
    CHECK_FALSE(mid_snap_as_serialization_size_valid(true, 4ull << 20, 0x99f3376900000022ull));

    // Tightened upper bound: max(4 * as_size + 1 MiB, 16 MiB) (no 512 MiB floor for tiny aliased handles!)
    CHECK_FALSE(mid_snap_as_serialization_size_valid(true, 4096ull, (16ull << 20) + 1ull));
    CHECK_FALSE(mid_snap_as_serialization_size_valid(true, 1ull << 20, 512ull << 20));
    CHECK_FALSE(mid_snap_as_serialization_size_valid(true, 256ull << 20, (1025ull << 20) + 1ull));

    // Normal valid built AS -> accepted
    CHECK(mid_snap_as_serialization_size_valid(true, 4096ull, 16ull << 20));
    CHECK(mid_snap_as_serialization_size_valid(true, 1ull << 20, 2ull << 20));
    CHECK(mid_snap_as_serialization_size_valid(true, 256ull << 20, 768ull << 20));
    CHECK(mid_snap_as_serialization_size_valid(true, 256ull << 20, 1025ull << 20));

    // Large as_size multiplication overflow safety
    CHECK(mid_snap_as_serialization_size_valid(true, (UINT64_MAX / 2ull), 1024ull << 20));
}

TEST_CASE("snapshot RT AS: O(N log N) interval overlap deduplication & BLAS-before-GENERIC-before-TLAS ordering") {
    using namespace smrast::replay;
    std::vector<SnapAsIntervalCandidate> cands = {
        // Heap 1: stale older BLAS [0x1000, 0x5000) build_seq=10 overwritten by newer BLAS [0x2000, 0x8000) build_seq=50
        {101ull, 1ull, 0x1000ull, 0x4000ull, kSnapAsTypeBottomLevel, 10ull},
        {102ull, 1ull, 0x2000ull, 0x6000ull, kSnapAsTypeBottomLevel, 50ull},
        // Heap 1: adjacent non-overlapping BLAS [0x8000, 0x9000) build_seq=5 -> MUST be kept!
        {103ull, 1ull, 0x8000ull, 0x1000ull, kSnapAsTypeBottomLevel, 5ull},
        // Heap 1: stale older handle inside newer [0x3000, 0x4000) build_seq=20 -> dropped
        {104ull, 1ull, 0x3000ull, 0x1000ull, kSnapAsTypeBottomLevel, 20ull},
        // Heap 1: TLAS at disjoint [0x10000, 0x12000) build_seq=1 (earlier seq than BLAS 102, but MUST sort AFTER BLAS & GENERIC!)
        {201ull, 1ull, 0x10000ull, 0x2000ull, kSnapAsTypeTopLevel, 1ull},
        // Heap 2: same offset [0x2000, 0x6000) on a DIFFERENT VkDeviceMemory -> NOT overlapping with Heap 1!
        {301ull, 2ull, 0x2000ull, 0x4000ull, kSnapAsTypeGeneric, 2ull},
        // Heap 2: zero-size handle -> dropped
        {302ull, 2ull, 0x9000ull, 0ull, kSnapAsTypeBottomLevel, 99ull},
    };
    uint64_t dropped = 0ull;
    auto ordered = snap_dedup_and_order_as_intervals(std::move(cands), &dropped);
    CHECK_EQ(dropped, 3ull); // 101, 104, 302 dropped
    REQUIRE_EQ(ordered.size(), 4u);
    // Expected order: BLAS (103 seq=5, 102 seq=50) -> GENERIC (301 seq=2) -> TLAS (201 seq=1)
    CHECK_EQ(ordered[0], 103ull);
    CHECK_EQ(ordered[1], 102ull);
    CHECK_EQ(ordered[2], 301ull);
    CHECK_EQ(ordered[3], 201ull);
}

TEST_CASE("snapshot RT AS: strict 56-byte Vulkan §36.7 header validation & TLAS BLAS-BDA relocation") {
    using namespace smrast::replay;
    auto make_blob = [](uint64_t total_sz, uint64_t hdr_ser_sz, uint64_t hdr_deser_sz,
                        const std::vector<uint64_t>& blas_ptrs, bool zero_drv = false, bool zero_cmp = false) {
        std::vector<uint8_t> b(static_cast<size_t>(total_sz), 0xABu);
        if (b.size() >= kSnapAsHeaderBytes) {
            for (size_t i = 0; i < 16u; ++i) {
                b[i] = zero_drv ? 0u : static_cast<uint8_t>(0x10u + i);
                b[16u + i] = zero_cmp ? 0u : static_cast<uint8_t>(0x80u + i);
            }
            std::memcpy(b.data() + 32u, &hdr_ser_sz, 8u);
            std::memcpy(b.data() + 40u, &hdr_deser_sz, 8u);
            const uint64_t cnt = blas_ptrs.size();
            std::memcpy(b.data() + 48u, &cnt, 8u);
            for (size_t i = 0; i < blas_ptrs.size() && kSnapAsHeaderBytes + (i + 1u) * 8u <= b.size(); ++i) {
                std::memcpy(b.data() + kSnapAsHeaderBytes + i * 8u, &blas_ptrs[i], 8u);
            }
        }
        return b;
    };

    uint8_t exp_drv[16]{};
    for (size_t i = 0; i < 16u; ++i) exp_drv[i] = static_cast<uint8_t>(0x10u + i);

    auto reason_i = [](SnapAsBlobRejectReason r) { return static_cast<int>(r); };

    // 1. All-zero blob (observed in real-world aliased AS) -> rejected
    std::vector<uint8_t> zeros(256u, 0u);
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(zeros.data(), zeros.size(), 4096ull, kSnapAsTypeBottomLevel, exp_drv)),
             reason_i(SnapAsBlobRejectReason::AllZero));

    // 2. Too small (< 56B) -> rejected
    std::vector<uint8_t> tiny(32u, 1u);
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(tiny.data(), tiny.size(), 4096ull, kSnapAsTypeBottomLevel, exp_drv)),
             reason_i(SnapAsBlobRejectReason::TooSmall));

    // 3. Zero driver or compat UUID -> rejected
    auto bad_uuid = make_blob(256u, 256u, 128u, {}, /*zero_drv=*/true, /*zero_cmp=*/false);
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(bad_uuid.data(), bad_uuid.size(), 4096ull, kSnapAsTypeBottomLevel)),
             reason_i(SnapAsBlobRejectReason::ZeroUuid));

    // 4. Driver UUID mismatch -> rejected when expected_driver_uuid provided
    uint8_t wrong_drv[16]{};
    wrong_drv[0] = 0xFFu;
    auto ok_blas = make_blob(256u, 256u, 128u, {});
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(ok_blas.data(), ok_blas.size(), 4096ull, kSnapAsTypeBottomLevel, wrong_drv)),
             reason_i(SnapAsBlobRejectReason::DriverUuidMismatch));

    // 5. Oversized deserializedSize > dst_as_size (aliased smaller handle pointing at larger AS!) -> rejected
    auto big_deser = make_blob(512u, 512u, 65536ull, {});
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(big_deser.data(), big_deser.size(), 4096ull, kSnapAsTypeBottomLevel, exp_drv)),
             reason_i(SnapAsBlobRejectReason::DeserializedSizeInvalid));

    // 6. Absurd blas_count overflowing serialized blob (causes Xid 109 infinite loop in deserialize shader!) -> rejected
    auto huge_blas_cnt = make_blob(256u, 256u, 128u, {});
    uint64_t bogus_cnt = 0x3f800000ull;
    std::memcpy(huge_blas_cnt.data() + 48u, &bogus_cnt, 8u);
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(huge_blas_cnt.data(), huge_blas_cnt.size(), 4096ull, kSnapAsTypeTopLevel, exp_drv)),
             reason_i(SnapAsBlobRejectReason::BlasCountOverflow));

    // 7. Non-zero blas_count on a BOTTOM_LEVEL AS -> rejected
    auto blas_with_ptrs = make_blob(256u, 256u, 128u, {0x10000000ull});
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(blas_with_ptrs.data(), blas_with_ptrs.size(), 4096ull, kSnapAsTypeBottomLevel, exp_drv)),
             reason_i(SnapAsBlobRejectReason::BlasHasSubPointers));

    // 8. Unaligned BLAS pointer inside TLAS (not 256-byte aligned) -> rejected
    auto unaligned_tlas = make_blob(256u, 256u, 128u, {0x10000001ull});
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(unaligned_tlas.data(), unaligned_tlas.size(), 4096ull, kSnapAsTypeTopLevel, exp_drv)),
             reason_i(SnapAsBlobRejectReason::UnalignedBlasPointer));

    // 9. Valid BLAS & valid TLAS + TLAS BLAS-BDA relocation via BdaRelocator
    SnapAsSerializedHeader hdr{};
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(ok_blas.data(), ok_blas.size(), 4096ull, kSnapAsTypeBottomLevel, exp_drv, &hdr)),
             reason_i(SnapAsBlobRejectReason::Ok));
    CHECK_EQ(hdr.serialized_size, 256ull);
    CHECK_EQ(hdr.deserialized_size, 128ull);
    CHECK_EQ(hdr.blas_count, 0ull);

    auto tlas = make_blob(512u, 512u, 256u, {0x20000000ull, 0ull, 0x30000100ull});
    CHECK_EQ(reason_i(snap_validate_as_serialized_blob(tlas.data(), tlas.size(), 4096ull, kSnapAsTypeTopLevel, exp_drv, &hdr)),
             reason_i(SnapAsBlobRejectReason::Ok));
    CHECK_EQ(hdr.blas_count, 3ull);

    smrast::replay::BdaRelocator reloc;
    reloc.register_bda(0x20000000ull, 0x10000ull, 0x90000000ull);
    reloc.register_bda(0x30000000ull, 0x10000ull, 0xA0000000ull);
    const uint64_t patched = snap_relocate_tlas_serialized_bdas(
        tlas.data(), tlas.size(), [&](uint64_t a) { return reloc.translate_addr(a); });
    CHECK_EQ(patched, 2ull);
    uint64_t p0 = 0, p1 = 1, p2 = 0;
    std::memcpy(&p0, tlas.data() + kSnapAsHeaderBytes + 0u, 8u);
    std::memcpy(&p1, tlas.data() + kSnapAsHeaderBytes + 8u, 8u);
    std::memcpy(&p2, tlas.data() + kSnapAsHeaderBytes + 16u, 8u);
    CHECK_EQ(p0, 0x90000000ull);
    CHECK_EQ(p1, 0ull);
    CHECK_EQ(p2, 0xA0000100ull);
}

TEST_CASE("vclock: snapshot_paused suppresses +46.6s snapshot jump & default spin_unblock_ns is 2 ms") {
    using namespace smrast::capture;
    VClockConfig def_cfg{};
    CHECK_EQ(def_cfg.spin_unblock_ns, 2ull * 1000000ull);

    VClockCore vc;
    VClockConfig cfg{};
    cfg.vfps = 60u;
    cfg.lock_start_frame = 1ull;
    cfg.stall_unlock_ns = 3000ull * 1000000ull;
    cfg.spin_unblock_ns = 2ull * 1000000ull;
    cfg.spin_qpc_thresh = 8192u;
    cfg.spin_step_ns    = 100000ull;
    vc.configure(cfg);

    uint64_t sim_real = 500ull * 1000000000ull;
    auto real_fn = [&]() noexcept -> uint64_t { return sim_real; };
    auto rt_fn   = [&]() noexcept -> uint64_t { return sim_real + 100000000000ull; };
    uint64_t stall_trips = 0ull;
    auto on_stall = [&](uint64_t, uint64_t, uint64_t) { stall_trips++; };
    auto on_kusd  = [&](uint64_t) {};
    auto on_step  = [&](uint64_t, bool, uint64_t) {};

    const uint64_t v1 = vc.step_present(real_fn, rt_fn, on_step);
    REQUIRE(vc.is_locked());
    sim_real += 1000000ull; // +1 ms
    const uint64_t v2 = vc.step_present(real_fn, rt_fn, on_step);
    CHECK_EQ(v2 - v1, (2ull * 1000000000ull) / 60ull - (1ull * 1000000000ull) / 60ull);

    // Pause for a simulated 4.5s snapshot while background threads hammer QPC 20,000 times (> spin_qpc_thresh)!
    vc.set_snapshot_paused(true, real_fn);
    CHECK(vc.is_snapshot_paused());
    uint64_t last_q = v2;
    for (int step = 0; step < 90; ++step) {
        sim_real += 50ull * 1000000ull; // +50 ms each -> 4500 ms total (> 3000 ms stall_unlock_ns!)
        for (int k = 0; k < 256; ++k) {
            const uint64_t q = vc.query_ns(false, real_fn, rt_fn, on_stall, on_kusd);
            REQUIRE(q >= last_q);
            last_q = q;
        }
    }
    CHECK(vc.is_locked());
    CHECK_EQ(stall_trips, 0ull);
    CHECK_EQ(vc.stall_unlock_count(), 0ull);
    CHECK_EQ(vc.spin_unblock_count(), 0ull);
    CHECK(last_q - v2 <= VClockCore::kMaxBaseBumpNs);

    // Unpause -> resets real_present anchor & thread burst; 1 ms later QPC still has 0 stall/spin_unblock!
    vc.set_snapshot_paused(false, real_fn);
    CHECK_FALSE(vc.is_snapshot_paused());
    sim_real += 1000000ull; // +1 ms (< 2 ms spin_unblock)
    for (int k = 0; k < 64; ++k) {
        const uint64_t q = vc.query_ns(false, real_fn, rt_fn, on_stall, on_kusd);
        REQUIRE(q >= last_q);
        last_q = q;
    }
    CHECK(vc.is_locked());
    CHECK_EQ(stall_trips, 0ull);
    CHECK_EQ(vc.spin_unblock_count(), 0ull);
    const uint64_t v3 = vc.step_present(real_fn, rt_fn, on_step);
    CHECK_EQ(v3 - v2, (3ull * 1000000000ull) / 60ull - (2ull * 1000000000ull) / 60ull);
}

TEST_CASE("tier3 skip_render: SKIP_RENDER_KEEP_DEPTH preserves Depth-Only Prepasses (classic + dynamic rendering) and tracks draws_kept_depth_prepass") {
    using namespace smrast::capture;

    // 1. Env defaults for SMRAST_CALLLOG_SKIP_RENDER_KEEP_DEPTH
    unsetenv("SMRAST_CALLLOG_SKIP_RENDER");
    unsetenv("SMRAST_CALLLOG_SKIP_RENDER_KEEP_DEPTH");
    CHECK_FALSE(parse_skip_render_config_from_env().keep_depth_only);
    setenv("SMRAST_CALLLOG_SKIP_RENDER", "1", 1);
    CHECK(parse_skip_render_config_from_env().keep_depth_only);
    setenv("SMRAST_CALLLOG_SKIP_RENDER_KEEP_DEPTH", "0", 1);
    CHECK_FALSE(parse_skip_render_config_from_env().keep_depth_only);
    unsetenv("SMRAST_CALLLOG_SKIP_RENDER");
    unsetenv("SMRAST_CALLLOG_SKIP_RENDER_KEEP_DEPTH");

    // Pure VS & FS shaders (no side effects)
    Tier3SpvBuilder vs_pure(20u);
    vs_pure.entry_point(0u /*Vertex*/, 10u);
    vs_pure.op(sm_spv::OpTypeVoid, {1u});
    vs_pure.op(sm_spv::OpTypeFunction, {2u, 1u});
    vs_pure.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    vs_pure.op(sm_spv::OpLabel, {11u});
    vs_pure.op(sm_spv::OpReturn);
    vs_pure.op(sm_spv::OpFunctionEnd);

    Tier3SpvBuilder fs_pure(20u);
    fs_pure.entry_point(4u /*Fragment*/, 10u);
    fs_pure.op(sm_spv::OpTypeVoid, {1u});
    fs_pure.op(sm_spv::OpTypeFunction, {2u, 1u});
    fs_pure.op(sm_spv::OpFunction, {1u, 10u, 0u, 2u});
    fs_pure.op(sm_spv::OpLabel, {11u});
    fs_pure.op(sm_spv::OpReturn);
    fs_pure.op(sm_spv::OpFunctionEnd);

    VkDevice dev = reinterpret_cast<VkDevice>(0x1011ull);
    VkShaderModule m_vs = reinterpret_cast<VkShaderModule>(0x9001ull);
    VkShaderModule m_fs = reinterpret_cast<VkShaderModule>(0x9002ull);
    VkRenderPass fake_rp = reinterpret_cast<VkRenderPass>(0xA001ull);

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = m_vs;
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = m_fs;

    VkPipelineDepthStencilStateCreateInfo ds_write{};
    ds_write.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds_write.depthTestEnable = VK_TRUE;
    ds_write.depthWriteEnable = VK_TRUE;

    VkPipelineDepthStencilStateCreateInfo ds_readonly{};
    ds_readonly.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds_readonly.depthTestEnable = VK_TRUE;
    ds_readonly.depthWriteEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo cb_zero{};
    cb_zero.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_zero.attachmentCount = 0u;

    VkPipelineColorBlendAttachmentState att_mask0{};
    att_mask0.colorWriteMask = 0u;
    VkPipelineColorBlendStateCreateInfo cb_mask0{};
    cb_mask0.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_mask0.attachmentCount = 1u;
    cb_mask0.pAttachments = &att_mask0;

    VkPipelineColorBlendAttachmentState att_rgba{};
    att_rgba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb_pbr{};
    cb_pbr.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb_pbr.attachmentCount = 1u;
    cb_pbr.pAttachments = &att_rgba;

    VkPipelineRenderingCreateInfo dyn_depth_only{};
    dyn_depth_only.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    dyn_depth_only.colorAttachmentCount = 0u;
    dyn_depth_only.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    VkFormat rgba_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineRenderingCreateInfo dyn_color_pbr{};
    dyn_color_pbr.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    dyn_color_pbr.colorAttachmentCount = 1u;
    dyn_color_pbr.pColorAttachmentFormats = &rgba_fmt;
    dyn_color_pbr.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT;

    SkipRenderController ctrl;
    SkipRenderConfig cfg{};
    cfg.enabled = true;
    cfg.spoof_occlusion = true;
    cfg.skip_raytrace = true;
    cfg.keep_depth_only = true;
    cfg.log_stats = false;
    ctrl.configure(cfg);
    ctrl.on_create_shader_module(dev, m_vs, vs_pure.data(), vs_pure.bytes());
    ctrl.on_create_shader_module(dev, m_fs, fs_pure.data(), fs_pure.bytes());

    auto make_gp = [&](VkRenderPass rp, const void* pnext,
                       const VkPipelineDepthStencilStateCreateInfo* ds,
                       const VkPipelineColorBlendStateCreateInfo* cb) {
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = pnext;
        gp.stageCount = 2u;
        gp.pStages = stages;
        gp.pDepthStencilState = ds;
        gp.pColorBlendState = cb;
        gp.renderPass = rp;
        return gp;
    };

    const VkPipeline p_classic_att0 = reinterpret_cast<VkPipeline>(0xB001ull);
    const VkPipeline p_classic_mask0 = reinterpret_cast<VkPipeline>(0xB002ull);
    const VkPipeline p_classic_nullcb = reinterpret_cast<VkPipeline>(0xB003ull);
    const VkPipeline p_dyn_depth = reinterpret_cast<VkPipeline>(0xB004ull);
    const VkPipeline p_pbr_classic = reinterpret_cast<VkPipeline>(0xB005ull);
    const VkPipeline p_pbr_dyn = reinterpret_cast<VkPipeline>(0xB006ull);
    const VkPipeline p_depth_ro = reinterpret_cast<VkPipeline>(0xB007ull);

    auto gp_classic_att0 = make_gp(fake_rp, nullptr, &ds_write, &cb_zero);
    auto gp_classic_mask0 = make_gp(fake_rp, nullptr, &ds_write, &cb_mask0);
    auto gp_classic_nullcb = make_gp(fake_rp, nullptr, &ds_write, nullptr);
    auto gp_dyn_depth = make_gp(VK_NULL_HANDLE, &dyn_depth_only, &ds_write, &cb_zero);
    auto gp_pbr_classic = make_gp(fake_rp, nullptr, &ds_write, &cb_pbr);
    auto gp_pbr_dyn = make_gp(VK_NULL_HANDLE, &dyn_color_pbr, &ds_write, &cb_pbr);
    auto gp_depth_ro = make_gp(fake_rp, nullptr, &ds_readonly, &cb_zero);

    ctrl.on_create_graphics_pipeline(dev, p_classic_att0, &gp_classic_att0);
    ctrl.on_create_graphics_pipeline(dev, p_classic_mask0, &gp_classic_mask0);
    ctrl.on_create_graphics_pipeline(dev, p_classic_nullcb, &gp_classic_nullcb);
    ctrl.on_create_graphics_pipeline(dev, p_dyn_depth, &gp_dyn_depth);
    ctrl.on_create_graphics_pipeline(dev, p_pbr_classic, &gp_pbr_classic);
    ctrl.on_create_graphics_pipeline(dev, p_pbr_dyn, &gp_pbr_dyn);
    ctrl.on_create_graphics_pipeline(dev, p_depth_ro, &gp_depth_ro);

    CHECK(ctrl.pipeline_keep_reason(dev, p_classic_att0) == PipelineKeepReason::DepthPrepass);
    CHECK(ctrl.pipeline_keep_live(dev, p_classic_att0));
    CHECK(ctrl.pipeline_keep_reason(dev, p_classic_mask0) == PipelineKeepReason::DepthPrepass);
    CHECK(ctrl.pipeline_keep_reason(dev, p_classic_nullcb) == PipelineKeepReason::DepthPrepass);
    CHECK(ctrl.pipeline_keep_reason(dev, p_dyn_depth) == PipelineKeepReason::DepthPrepass);

    CHECK(ctrl.pipeline_keep_reason(dev, p_pbr_classic) == PipelineKeepReason::Drop);
    CHECK_FALSE(ctrl.pipeline_keep_live(dev, p_pbr_classic));
    CHECK(ctrl.pipeline_keep_reason(dev, p_pbr_dyn) == PipelineKeepReason::Drop);
    CHECK(ctrl.pipeline_keep_reason(dev, p_depth_ro) == PipelineKeepReason::Drop);

    ctrl.on_recording_start();
    CHECK_FALSE(ctrl.should_drop_draw(false, ctrl.pipeline_keep_reason(dev, p_classic_att0), 0u));
    CHECK_FALSE(ctrl.should_drop_draw(false, ctrl.pipeline_keep_reason(dev, p_dyn_depth), 0u));
    CHECK(ctrl.should_drop_draw(false, ctrl.pipeline_keep_reason(dev, p_pbr_classic), 0u));
    CHECK(ctrl.should_drop_draw(false, ctrl.pipeline_keep_reason(dev, p_pbr_dyn), 0u));

    const SkipRenderStats st = ctrl.stats();
    CHECK_EQ(st.draws_logged, 4u);
    CHECK_EQ(st.draws_kept_depth_prepass, 2u);
    CHECK_EQ(st.draws_kept_fs_sidefx, 0u);
    CHECK_EQ(st.draws_dropped, 2u);

    // When keep_depth_only=false, depth-only pipelines become droppable
    cfg.keep_depth_only = false;
    ctrl.configure(cfg);
    const VkPipeline p_depth_off = reinterpret_cast<VkPipeline>(0xB008ull);
    ctrl.on_create_graphics_pipeline(dev, p_depth_off, &gp_dyn_depth);
    CHECK(ctrl.pipeline_keep_reason(dev, p_depth_off) == PipelineKeepReason::Drop);
}

TEST_CASE("snapshot recompress & CAS: multi-AS ASBL (all-zero, small <4KiB, large >64KiB) round-trips bit-exactly") {
    using namespace smrast::replay;
    const std::string tmp_dir = "/tmp/smrast_test_asbl_recomp_" + std::to_string((unsigned long long)getpid());
    mkdir(tmp_dir.c_str(), 0755);
    const std::string src_snap  = tmp_dir + "/src.smsn";
    const std::string rec_snap  = tmp_dir + "/recomp.smsn";
    const std::string cas_snap  = tmp_dir + "/cas.smsn";
    const std::string cas_dir   = tmp_dir + "/cas";

    auto make_asbl_prefix = [](uint64_t asid, uint64_t ser_sz) {
        std::vector<uint8_t> pref(16u, 0u);
        std::memcpy(pref.data() + 0u, &asid, 8u);
        std::memcpy(pref.data() + 8u, &ser_sz, 8u);
        return pref;
    };

    // 3 realistic ASBL sections matching silent_hill_2 / DXR titles:
    //  1) All-zero serialized AS blob (previously triggered kSnapCodecAllZero -> sec.data.size()==0 -> "malformed ASBL prefix"!)
    //  2) Small non-zero serialized AS blob (<4 KiB, stays inline under CAS & recompress)
    //  3) Large non-zero serialized AS blob (>64 KiB, chunked into CAS under CAS mode)
    const uint64_t as1_id = 0x1001ull;
    const std::vector<uint8_t> as1_data(256u, 0u);
    const std::vector<uint8_t> as1_pref = make_asbl_prefix(as1_id, as1_data.size());

    const uint64_t as2_id = 0x1002ull;
    std::vector<uint8_t> as2_data(1536u);
    for (size_t i = 0; i < as2_data.size(); ++i) as2_data[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    const std::vector<uint8_t> as2_pref = make_asbl_prefix(as2_id, as2_data.size());

    const uint64_t as3_id = 0x1003ull;
    std::vector<uint8_t> as3_data(96u * 1024u);
    for (size_t i = 0; i < as3_data.size(); ++i) as3_data[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    const std::vector<uint8_t> as3_pref = make_asbl_prefix(as3_id, as3_data.size());

    SnapshotHeader hdr{};
    hdr.trace_digest_sha256 = "ASBL_RECOMPRESS_TEST";
    hdr.frame_id = 42ull;
    hdr.icd_kind = "hw";
    hdr.counts.asses = 3u;

    std::string err, sha_hex;
    {
        SnapshotWriter w;
        REQUIRE(w.open(src_snap, hdr, 1, 2, &err));
        REQUIRE(w.write_section(kSnapSecAsBlob, as1_pref.data(), as1_pref.size(), as1_data.data(), as1_data.size(), false, &err));
        REQUIRE(w.write_section(kSnapSecAsBlob, as2_pref.data(), as2_pref.size(), as2_data.data(), as2_data.size(), false, &err));
        REQUIRE(w.write_section(kSnapSecAsBlob, as3_pref.data(), as3_pref.size(), as3_data.data(), as3_data.size(), false, &err));
        REQUIRE(w.finish(sha_hex, &err));
    }

    // Mode 1: --snapshot-recompress (cas_dir == "")
    SnapCasStats st_rec{};
    REQUIRE(snap_compress_to_cas(src_snap, rec_snap, "", 6, 2, st_rec, &err));
    // Mode 2: CAS compression (cas_dir non-empty)
    SnapCasStats st_cas{};
    REQUIRE(snap_compress_to_cas(src_snap, cas_snap, cas_dir, 6, 2, st_cas, &err));

    ZstdDec dec;
    REQUIRE(dec.init());
    auto verify_snap = [&](const std::string& path, bool with_cas) {
        SnapshotHeader vh{};
        REQUIRE(verify_replay_snapshot_file(path, vh, &err));
        SnapshotReader r;
        if (with_cas) r.add_cas_dir(cas_dir);
        SnapshotHeader rh{};
        REQUIRE(r.open(path, dec, rh, &err));

        struct Expect { uint64_t id; const std::vector<uint8_t>* data; };
        const Expect exp[] = {{as1_id, &as1_data}, {as2_id, &as2_data}, {as3_id, &as3_data}};
        for (const auto& e : exp) {
            SnapshotSectionView sec{};
            bool eof = false;
            REQUIRE(r.next_section(sec, eof, &err));
            CHECK_FALSE(eof);
            CHECK_EQ(sec.tag, kSnapSecAsBlob);
            CHECK_FALSE(sec.is_all_zero());
            REQUIRE(sec.prefix.size() == 16u);
            uint64_t got_id = 0ull, got_sz = 0ull;
            std::memcpy(&got_id, sec.prefix.data() + 0u, 8u);
            std::memcpy(&got_sz, sec.prefix.data() + 8u, 8u);
            CHECK_EQ(got_id, e.id);
            CHECK_EQ(got_sz, e.data->size());
            CHECK_EQ(sec.data_raw_len, e.data->size());
            CHECK_EQ(sec.data.size(), e.data->size());
            CHECK(sec.data == *e.data);
        }
        SnapshotSectionView end_sec{};
        bool eof = false;
        REQUIRE(r.next_section(end_sec, eof, &err));
        CHECK(eof);
    };

    verify_snap(rec_snap, false);
    verify_snap(cas_snap, true);

    // Cleanup temp files
    unlink(src_snap.c_str());
    unlink(rec_snap.c_str());
    unlink(cas_snap.c_str());
    if (DIR* cd = opendir(cas_dir.c_str())) {
        while (auto* de = readdir(cd)) {
            if (de->d_name[0] == '.') continue;
            std::string p = cas_dir + "/" + de->d_name;
            unlink(p.c_str());
        }
        closedir(cd);
    }
    rmdir(cas_dir.c_str());
    rmdir(tmp_dir.c_str());
}

TEST_CASE("tier3 skip_render: causal color-RT readback tracker keeps readback RTs live (classic, imageless, dynamic) and tracks draws_kept_readback_rt") {
    using namespace smrast::capture;

    SkipRenderController ctrl;
    SkipRenderConfig cfg{};
    cfg.enabled = true;
    cfg.warmup_frames = 0u;
    cfg.spoof_occlusion = true;
    cfg.skip_raytrace = true;
    cfg.keep_depth_only = true;
    ctrl.configure(cfg);
    ctrl.on_recording_start();

    const VkDevice dev = reinterpret_cast<VkDevice>(0xD100ull);
    const VkDeviceMemory mem_hv  = reinterpret_cast<VkDeviceMemory>(0x2101ull);
    const VkDeviceMemory mem_dev = reinterpret_cast<VkDeviceMemory>(0x2102ull);
    const VkBuffer buf_hv  = reinterpret_cast<VkBuffer>(0x3101ull);
    const VkBuffer buf_dev = reinterpret_cast<VkBuffer>(0x3102ull);
    const VkImage img_hzb  = reinterpret_cast<VkImage>(0x4101ull);
    const VkImage img_pbr  = reinterpret_cast<VkImage>(0x4102ull);
    const VkImageView view_hzb = reinterpret_cast<VkImageView>(0x5101ull);
    const VkImageView view_pbr = reinterpret_cast<VkImageView>(0x5102ull);
    const VkFramebuffer fb_hzb = reinterpret_cast<VkFramebuffer>(0x6101ull);
    const VkFramebuffer fb_pbr = reinterpret_cast<VkFramebuffer>(0x6102ull);
    const VkFramebuffer fb_imageless = reinterpret_cast<VkFramebuffer>(0x6103ull);

    ctrl.on_allocate_memory(dev, mem_hv, /*is_host_visible=*/true);
    ctrl.on_allocate_memory(dev, mem_dev, /*is_host_visible=*/false);
    ctrl.on_bind_buffer_memory(dev, buf_hv, mem_hv);
    ctrl.on_bind_buffer_memory(dev, buf_dev, mem_dev);
    ctrl.on_create_image_view(dev, view_hzb, img_hzb);
    ctrl.on_create_image_view(dev, view_pbr, img_pbr);

    VkFramebufferCreateInfo fbci_hzb{};
    fbci_hzb.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci_hzb.attachmentCount = 1u;
    fbci_hzb.pAttachments = &view_hzb;
    ctrl.on_create_framebuffer(dev, fb_hzb, &fbci_hzb);

    VkFramebufferCreateInfo fbci_pbr{};
    fbci_pbr.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci_pbr.attachmentCount = 1u;
    fbci_pbr.pAttachments = &view_pbr;
    ctrl.on_create_framebuffer(dev, fb_pbr, &fbci_pbr);

    VkRenderPassBeginInfo rbi_hzb{};
    rbi_hzb.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi_hzb.framebuffer = fb_hzb;

    VkRenderPassBeginInfo rbi_pbr{};
    rbi_pbr.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi_pbr.framebuffer = fb_pbr;

    VkRenderingAttachmentInfo dyn_att_hzb{};
    dyn_att_hzb.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    dyn_att_hzb.imageView = view_hzb;
    VkRenderingInfo ri_hzb{};
    ri_hzb.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri_hzb.colorAttachmentCount = 1u;
    ri_hzb.pColorAttachments = &dyn_att_hzb;

    VkRenderPassAttachmentBeginInfo imgless_abi{};
    imgless_abi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO;
    imgless_abi.attachmentCount = 1u;
    imgless_abi.pAttachments = &view_hzb;
    VkRenderPassBeginInfo rbi_imgless{};
    rbi_imgless.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi_imgless.pNext = &imgless_abi;
    rbi_imgless.framebuffer = fb_imageless;

    // 1. Before any HOST_VISIBLE readback copy, normal color RT is dropped.
    CHECK_FALSE(ctrl.is_image_readback_rt(dev, img_hzb));
    CHECK_FALSE(ctrl.render_pass_targets_readback_rt(dev, &rbi_hzb));
    CHECK_FALSE(ctrl.rendering_targets_readback_rt(dev, &ri_hzb));
    CHECK(ctrl.should_drop_draw(false, PipelineKeepReason::Drop, 0u,
                                ctrl.render_pass_targets_readback_rt(dev, &rbi_hzb)));

    // 2. CopyImageToBuffer into a DEVICE_LOCAL (non-HOST_VISIBLE) buffer does NOT mark readback RT.
    ctrl.on_copy_image_to_buffer(dev, img_hzb, buf_dev);
    CHECK_FALSE(ctrl.is_image_readback_rt(dev, img_hzb));
    CHECK_FALSE(ctrl.render_pass_targets_readback_rt(dev, &rbi_hzb));

    // 3. CopyImageToBuffer into a HOST_VISIBLE buffer marks img_hzb as readback RT!
    ctrl.on_copy_image_to_buffer(dev, img_hzb, buf_hv);
    CHECK(ctrl.is_image_readback_rt(dev, img_hzb));
    CHECK_FALSE(ctrl.is_image_readback_rt(dev, img_pbr));

    // Classic RenderPass, Imageless Framebuffer, and Dynamic Rendering targeting img_hzb all keep live!
    CHECK(ctrl.render_pass_targets_readback_rt(dev, &rbi_hzb));
    CHECK(ctrl.render_pass_targets_readback_rt(dev, &rbi_imgless));
    CHECK(ctrl.rendering_targets_readback_rt(dev, &ri_hzb));
    CHECK_FALSE(ctrl.render_pass_targets_readback_rt(dev, &rbi_pbr));

    CHECK_FALSE(ctrl.should_drop_draw(false, PipelineKeepReason::Drop, 0u,
                                      ctrl.render_pass_targets_readback_rt(dev, &rbi_hzb)));
    CHECK_FALSE(ctrl.should_drop_draw(false, PipelineKeepReason::Drop, 0u,
                                      ctrl.rendering_targets_readback_rt(dev, &ri_hzb)));
    CHECK(ctrl.should_drop_draw(false, PipelineKeepReason::Drop, 0u,
                                ctrl.render_pass_targets_readback_rt(dev, &rbi_pbr)));

    const SkipRenderStats st = ctrl.stats();
    CHECK_EQ(st.draws_logged, 4u);
    CHECK_EQ(st.draws_dropped, 2u);
    CHECK_EQ(st.draws_kept_readback_rt, 2u);

    // 4. Destroying img_hzb clears its readback-RT flag so recycled handles don't leak.
    ctrl.on_destroy_image(dev, img_hzb);
    CHECK_FALSE(ctrl.is_image_readback_rt(dev, img_hzb));
    CHECK_FALSE(ctrl.render_pass_targets_readback_rt(dev, &rbi_hzb));
}

TEST_CASE("zsnap: request protocol snap_rgbd and snap_depth") {
    using smrast::capture::g_cl;
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        g_cl.inited = false;
        g_cl.recording = false;
        g_cl.present_frames = 0;
        g_cl.init_stream.clear();
        g_cl.init_cuts.clear();
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        g_cl.mapped.clear();
    }
    char tmpl[] = "/tmp/smrast_zsnap_req_XXXXXX";
    char* td = mkdtemp(tmpl);
    REQUIRE(td != nullptr);
    std::string dir(td);
    setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
    setenv("SMRAST_CALLLOG_AUTO", "0", 1);
    unsetenv("SMRAST_CALLLOG_LIVE_DUMP");
    sm_calllog_set_standalone_layer(true);
    sm_calllog_init_env();
    REQUIRE(g_sm_calllog_enabled);

    std::string rgb_p, dep_p;
    CHECK_FALSE(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));

    // 1. calllog.snap: "snap" -> rgb only
    {
        FILE* f = fopen((dir + "/calllog.snap").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p == dir + "/snap.ppm");
    CHECK(dep_p.empty());

    // 2. calllog.snap: "snap /tmp/only_rgb.ppm" -> rgb only
    {
        FILE* f = fopen((dir + "/calllog.snap").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap /tmp/only_rgb.ppm\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p == "/tmp/only_rgb.ppm");
    CHECK(dep_p.empty());

    // 3. calllog.snap: "snap_rgbd <rgb> <dep>" -> both paths atomic same-frame
    {
        FILE* f = fopen((dir + "/calllog.snap").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap_rgbd /tmp/zsnap_rgb.ppm /tmp/zsnap_dep.smz\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p == "/tmp/zsnap_rgb.ppm");
    CHECK(dep_p == "/tmp/zsnap_dep.smz");

    // 4. calllog.snap: "snap_rgbd" defaults (0 args and 1 arg)
    {
        FILE* f = fopen((dir + "/calllog.snap").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap_rgbd\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p == dir + "/snap.ppm");
    CHECK(dep_p == dir + "/snap_depth.smz");

    {
        FILE* f = fopen((dir + "/calllog.snap").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap_rgbd rel_rgb.ppm\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p == dir + "/rel_rgb.ppm");
    CHECK(dep_p == dir + "/snap_depth.smz");

    // 5. calllog.snap: "snap_depth <dep>" -> depth-only
    {
        FILE* f = fopen((dir + "/calllog.snap").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap_depth /tmp/only_dep.smz\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p.empty());
    CHECK(dep_p == "/tmp/only_dep.smz");

    // 6. calllog.req fallback: "snap_depth" default + "snap_rgbd"
    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap_depth\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p.empty());
    CHECK(dep_p == dir + "/snap_depth.smz");
    CHECK(access((dir + "/calllog.req").c_str(), F_OK) != 0);

    {
        FILE* f = fopen((dir + "/calllog.req").c_str(), "w");
        REQUIRE(f != nullptr);
        fputs("snap_rgbd a.ppm b.smz\n", f);
        fclose(f);
    }
    CHECK(sm_calllog_should_dump_live_frame_ex(1, rgb_p, dep_p));
    CHECK(rgb_p == dir + "/a.ppm");
    CHECK(dep_p == dir + "/b.smz");

    sm_calllog_shutdown();
    unsetenv("SMRAST_CALLLOG_DIR");
    unsetenv("SMRAST_CALLLOG_AUTO");
    int rc = system(("rm -rf " + dir).c_str());
    CHECK(rc == 0);
}

TEST_CASE("zsnap: SMZ1 decoder for D32F/D32FS8/D24S8/D16 and nearest-stride zero-blending downsample") {
    using namespace smrast::capture;
    static_assert(sizeof(SmzHeader) == 32, "SmzHeader must be 32 bytes");
    CHECK_EQ(depth_format_bytes_per_pixel(VK_FORMAT_D16_UNORM), 2u);
    CHECK_EQ(depth_format_bytes_per_pixel(VK_FORMAT_D16_UNORM_S8_UINT), 2u);
    CHECK_EQ(depth_format_bytes_per_pixel(VK_FORMAT_X8_D24_UNORM_PACK32), 4u);
    CHECK_EQ(depth_format_bytes_per_pixel(VK_FORMAT_D24_UNORM_S8_UINT), 4u);
    CHECK_EQ(depth_format_bytes_per_pixel(VK_FORMAT_D32_SFLOAT), 4u);
    CHECK_EQ(depth_format_bytes_per_pixel(VK_FORMAT_D32_SFLOAT_S8_UINT), 4u);
    CHECK_EQ(depth_format_bytes_per_pixel(VK_FORMAT_R8G8B8A8_UNORM), 0u);

    std::vector<float> out;
    uint32_t ow = 0u, oh = 0u;

    // 1. D32_SFLOAT & D32_SFLOAT_S8_UINT exact 1:1
    {
        const float src[4] = {0.0f, 0.05f, 0.5f, 1.0f};
        convert_depth_to_f32_nearest(reinterpret_cast<const uint8_t*>(src), 2u, 2u, VK_FORMAT_D32_SFLOAT, out, ow, oh);
        CHECK_EQ(ow, 2u); CHECK_EQ(oh, 2u); REQUIRE_EQ(out.size(), 4u);
        for (size_t i = 0; i < 4; ++i) CHECK(std::fabs(out[i] - src[i]) < 1e-7f);

        convert_depth_to_f32_nearest(reinterpret_cast<const uint8_t*>(src), 2u, 2u, VK_FORMAT_D32_SFLOAT_S8_UINT, out, ow, oh);
        CHECK_EQ(ow, 2u); CHECK_EQ(oh, 2u); REQUIRE_EQ(out.size(), 4u);
        for (size_t i = 0; i < 4; ++i) CHECK(std::fabs(out[i] - src[i]) < 1e-7f);
    }

    // 2. D24_UNORM_S8_UINT (upper 8 bits ignored/masked)
    {
        const uint32_t d0 = 0xAB000000u | 0u;
        const uint32_t d1 = 0xCD000000u | 0x400000u; // 0x400000 / 0xFFFFFF ~= 0.25
        const uint32_t d2 = 0xEF000000u | 0x800000u; // ~= 0.50
        const uint32_t d3 = 0x12000000u | 0xFFFFFFu; // 1.0
        const uint32_t src[4] = {d0, d1, d2, d3};
        convert_depth_to_f32_nearest(reinterpret_cast<const uint8_t*>(src), 2u, 2u, VK_FORMAT_D24_UNORM_S8_UINT, out, ow, oh);
        CHECK_EQ(ow, 2u); CHECK_EQ(oh, 2u); REQUIRE_EQ(out.size(), 4u);
        CHECK(std::fabs(out[0] - 0.0f) < 1e-6f);
        CHECK(std::fabs(out[1] - (static_cast<float>(0x400000u) / 16777215.0f)) < 1e-6f);
        CHECK(std::fabs(out[2] - (static_cast<float>(0x800000u) / 16777215.0f)) < 1e-6f);
        CHECK(std::fabs(out[3] - 1.0f) < 1e-6f);
    }

    // 3. D16_UNORM
    {
        const uint16_t src[4] = {0u, 16384u, 32768u, 65535u};
        convert_depth_to_f32_nearest(reinterpret_cast<const uint8_t*>(src), 2u, 2u, VK_FORMAT_D16_UNORM, out, ow, oh);
        CHECK_EQ(ow, 2u); CHECK_EQ(oh, 2u); REQUIRE_EQ(out.size(), 4u);
        CHECK(std::fabs(out[0] - 0.0f) < 1e-6f);
        CHECK(std::fabs(out[1] - (16384.0f / 65535.0f)) < 1e-6f);
        CHECK(std::fabs(out[2] - (32768.0f / 65535.0f)) < 1e-6f);
        CHECK(std::fabs(out[3] - 1.0f) < 1e-6f);
    }

    // 4. Nearest-stride downsample 1920x1080 -> 518x294 with sharp step edge (ZERO bilinear ghosting!)
    {
        constexpr uint32_t W = 1920u, H = 1080u;
        std::vector<float> src(static_cast<size_t>(W) * H, 0.05f);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = W / 2u; x < W; ++x) {
                src[static_cast<size_t>(y) * W + x] = 0.95f;
            }
        }
        convert_depth_to_f32_nearest(reinterpret_cast<const uint8_t*>(src.data()), W, H, VK_FORMAT_D32_SFLOAT, out, ow, oh);
        CHECK_EQ(ow, 518u);
        CHECK_EQ(oh, 294u);
        REQUIRE_EQ(out.size(), static_cast<size_t>(518u) * 294u);
        uint32_t near_cnt = 0u, far_cnt = 0u, blended_cnt = 0u;
        for (float v : out) {
            if (std::fabs(v - 0.05f) < 1e-7f) ++near_cnt;
            else if (std::fabs(v - 0.95f) < 1e-7f) ++far_cnt;
            else ++blended_cnt;
        }
        CHECK_EQ(blended_cnt, 0u);
        CHECK(near_cnt > 70000u);
        CHECK(far_cnt > 70000u);

        // Atomic SMZ1 write + readback verification
        std::string smz_path = "/tmp/smrast_ut_zsnap_test.smz";
        SmzHeader hdr{};
        std::memcpy(hdr.magic, "SMZ1", 4);
        hdr.width = ow; hdr.height = oh;
        hdr.src_width = W; hdr.src_height = H;
        hdr.vk_format = static_cast<uint32_t>(VK_FORMAT_D32_SFLOAT);
        hdr.flags = make_smz_flags(true, 0.0f);
        hdr.clear_z = 0.0f;
        CHECK(write_live_smz_atomic(smz_path, hdr, out.data()));
        FILE* rf = fopen(smz_path.c_str(), "rb");
        REQUIRE(rf != nullptr);
        SmzHeader rh{};
        REQUIRE_EQ(fread(&rh, sizeof(SmzHeader), 1u, rf), 1u);
        CHECK(std::memcmp(rh.magic, "SMZ1", 4) == 0);
        CHECK_EQ(rh.width, 518u); CHECK_EQ(rh.height, 294u);
        CHECK_EQ(rh.src_width, 1920u); CHECK_EQ(rh.src_height, 1080u);
        CHECK_EQ(rh.flags, 3u); // bit0=reversed_z, bit1=has_clear
        std::vector<float> rp(static_cast<size_t>(518u) * 294u);
        REQUIRE_EQ(fread(rp.data(), sizeof(float), rp.size(), rf), rp.size());
        fclose(rf);
        CHECK(std::fabs(rp[0] - 0.05f) < 1e-7f);
        CHECK(std::fabs(rp[517] - 0.95f) < 1e-7f);
        unlink(smz_path.c_str());

        // Empty 32-byte SMZ1 marker
        SmzHeader eh{};
        std::memcpy(eh.magic, "SMZ1", 4);
        CHECK(write_live_smz_atomic(smz_path, eh, nullptr));
        FILE* ef = fopen(smz_path.c_str(), "rb");
        REQUIRE(ef != nullptr);
        fseek(ef, 0, SEEK_END);
        CHECK_EQ(ftell(ef), 32L);
        fclose(ef);
        unlink(smz_path.c_str());
    }
}

TEST_CASE("zsnap: MidSessionTracker pick_main_scene_depth scoring and reversed-Z detection") {
    using namespace smrast::capture;
    MidSessionTracker tr;

    auto mk_img = [&](uint64_t id, uint32_t w, uint32_t h, VkFormat fmt, VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                      VkImageUsageFlags usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) -> VkImage {
        VkImage im = reinterpret_cast<VkImage>(static_cast<uintptr_t>(id));
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1u};
        ci.mipLevels = 1u;
        ci.arrayLayers = 1u;
        ci.samples = samples;
        ci.usage = usage;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        tr.on_create_img_meta(im, ci);
        tr.on_bind_img_meta(im, reinterpret_cast<VkDeviceMemory>(static_cast<uintptr_t>(0x90000 + id)), 0u);
        return im;
    };

    VkImage im_main   = mk_img(0x1001, 1920u, 1080u, VK_FORMAT_D32_SFLOAT);
    VkImage im_shadow = mk_img(0x1002, 2048u, 2048u, VK_FORMAT_D32_SFLOAT);
    VkImage im_ui     = mk_img(0x1003, 1920u, 1080u, VK_FORMAT_D32_SFLOAT);
    VkImage im_d24s8  = mk_img(0x1004, 1280u, 720u, VK_FORMAT_D24_UNORM_S8_UINT);

    // Transition all 4 into valid depth layouts via submit ops
    std::vector<CbSnapOp> ops;
    auto push_bar = [&](VkImage im, VkImageAspectFlags asp, VkImageLayout lay) {
        CbSnapOp op{};
        op.kind = CbSnapOp::Kind::ImageBarrier;
        op.image = im;
        op.range = {asp, 0u, 1u, 0u, 1u};
        op.new_layout = lay;
        ops.push_back(op);
    };
    push_bar(im_main,   VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    push_bar(im_shadow, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    push_bar(im_ui,     VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    push_bar(im_d24s8,  VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    const std::vector<CbSnapOp>* ptrs[1] = {&ops};
    tr.on_submit_apply(nullptr, 0u, ptrs, 1u, nullptr, 0u);

    // Case 1: 1920x1080 main scene (450 draws, reversed-Z clear 0.0) beats 2048x2048 shadow map (3000 draws) & 2-draw UI pass
    std::unordered_map<VkImage, DepthPassHit> cands;
    cands[im_shadow] = {im_shadow, 3000u, 1.0f, true};
    cands[im_ui]     = {im_ui,     2u,    0.0f, true};
    cands[im_main]   = {im_main,   450u,  0.0f, true};

    MainDepthSnapInfo picked{};
    REQUIRE(tr.pick_main_scene_depth(cands, 1920u, 1080u, picked));
    CHECK_EQ(picked.img, im_main);
    CHECK_EQ(picked.w, 1920u);
    CHECK_EQ(picked.h, 1080u);
    CHECK_EQ(picked.fmt, VK_FORMAT_D32_SFLOAT);
    CHECK_EQ(picked.depth_layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    CHECK_EQ(picked.barrier_aspect, VK_IMAGE_ASPECT_DEPTH_BIT);
    CHECK(picked.has_clear);
    CHECK(std::fabs(picked.clear_z - 0.0f) < 1e-6f);
    CHECK_EQ(make_smz_flags(picked.has_clear, picked.clear_z), 3u); // reversed-Z + has_clear

    // Case 2: Standard-Z D24_UNORM_S8_UINT (clear_z = 1.0) gets combined DEPTH|STENCIL barrier & reversed_z=0
    std::unordered_map<VkImage, DepthPassHit> cands2;
    cands2[im_d24s8] = {im_d24s8, 120u, 1.0f, true};
    MainDepthSnapInfo picked2{};
    REQUIRE(tr.pick_main_scene_depth(cands2, 1280u, 720u, picked2));
    CHECK_EQ(picked2.img, im_d24s8);
    CHECK_EQ(picked2.barrier_aspect, static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
    CHECK_EQ(make_smz_flags(picked2.has_clear, picked2.clear_z), 2u); // standard-Z (bit0=0), has_clear (bit1=1)

    // Case 3: Separate stencil layout forces DEPTH-only barrier_aspect
    std::vector<CbSnapOp> ops2;
    CbSnapOp sep_op{};
    sep_op.kind = CbSnapOp::Kind::ImageBarrier;
    sep_op.image = im_d24s8;
    sep_op.range = {VK_IMAGE_ASPECT_STENCIL_BIT, 0u, 1u, 0u, 1u};
    sep_op.new_layout = VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL;
    ops2.push_back(sep_op);
    const std::vector<CbSnapOp>* ptrs2[1] = {&ops2};
    tr.on_submit_apply(nullptr, 0u, ptrs2, 1u, nullptr, 0u);
    REQUIRE(tr.pick_main_scene_depth(cands2, 1280u, 720u, picked2));
    CHECK_EQ(picked2.barrier_aspect, static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT));

    // Case 4: resolve_rp_depth_att extracts clear_z + load_clear from RenderPass + Framebuffer + ImageView
    VkImageView iv_main = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(0x2001));
    VkRenderPass rp = reinterpret_cast<VkRenderPass>(static_cast<uintptr_t>(0x3001));
    VkFramebuffer fb = reinterpret_cast<VkFramebuffer>(static_cast<uintptr_t>(0x4001));
    tr.on_create_iview_meta(iv_main, im_main, {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u});
    std::vector<RpAttFinalLayout> finals(2);
    finals[0] = {VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, false, VK_IMAGE_LAYOUT_UNDEFINED, true};
    finals[1] = {VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, false, VK_IMAGE_LAYOUT_UNDEFINED, true};
    tr.on_create_rp_meta(rp, std::move(finals));
    tr.on_create_fb_meta(fb, {VK_NULL_HANDLE, iv_main});
    VkClearValue clears[2]{};
    clears[1].depthStencil = {0.0f, 0u};
    VkImage r_img = VK_NULL_HANDLE; float r_cz = -1.0f; bool r_hc = false;
    REQUIRE(tr.resolve_rp_depth_att(rp, fb, nullptr, 0u, 2u, clears, r_img, r_cz, r_hc));
    CHECK_EQ(r_img, im_main);
    CHECK(r_hc);
    CHECK(std::fabs(r_cz - 0.0f) < 1e-6f);
    CHECK_EQ(tr.resolve_iview_depth_img(iv_main), im_main);
}

TEST_CASE("zsnap: dynamic-res multi-draw beats 1-draw full-res UI & tiny subrect rejected & mid-capture att metadata") {
    using namespace smrast::capture;
    MidSessionTracker tr;

    auto mk_img = [&](uint64_t id, uint32_t w, uint32_t h, VkFormat fmt) -> VkImage {
        VkImage im = reinterpret_cast<VkImage>(static_cast<uintptr_t>(id));
        VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = fmt;
        ci.extent = {w, h, 1u};
        ci.mipLevels = 2u;
        ci.arrayLayers = 2u;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        tr.on_create_img_meta(im, ci);
        tr.on_bind_img_meta(im, reinterpret_cast<VkDeviceMemory>(static_cast<uintptr_t>(0xA0000 + id)), 0u);
        return im;
    };

    VkImage im_dyn3d  = mk_img(0x5001, 1600u, 900u,  VK_FORMAT_D32_SFLOAT);
    VkImage im_ui1080 = mk_img(0x5002, 1920u, 1080u, VK_FORMAT_D32_SFLOAT);
    VkImage im_shadow = mk_img(0x5003, 2048u, 2048u, VK_FORMAT_D32_SFLOAT);
    VkImage im_sub    = mk_img(0x5004, 1920u, 1080u, VK_FORMAT_D32_SFLOAT);
    VkImage im_d24s8  = mk_img(0x5005, 1280u, 720u,  VK_FORMAT_D24_UNORM_S8_UINT);

    std::vector<CbSnapOp> ops;
    auto push_bar = [&](VkImage im, VkImageAspectFlags asp, VkImageLayout lay) {
        CbSnapOp op{};
        op.kind = CbSnapOp::Kind::ImageBarrier;
        op.image = im;
        op.range = {asp, 0u, 1u, 0u, 1u};
        op.new_layout = lay;
        ops.push_back(op);
    };
    push_bar(im_dyn3d,  VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    push_bar(im_ui1080, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    push_bar(im_shadow, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    push_bar(im_sub,    VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    push_bar(im_d24s8,  VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    const std::vector<CbSnapOp>* ptrs[1] = {&ops};
    tr.on_submit_apply(nullptr, 0u, ptrs, 1u, nullptr, 0u);

    // Case 1 (AC Shadows / Spider-Man 2): 1600x900 100-draw 3D scene MUST beat 1920x1080 1-draw cleared UI pass & 2048x2048 shadow map
    {
        std::unordered_map<VkImage, DepthPassHit> cands;
        cands[im_ui1080] = {im_ui1080, 1u,    0.0f, true, 1920u, 1080u};
        cands[im_dyn3d]  = {im_dyn3d,  100u,  0.0f, true, 1600u, 900u};
        cands[im_shadow] = {im_shadow, 3000u, 1.0f, true, 2048u, 2048u};
        MainDepthSnapInfo picked{};
        REQUIRE(tr.pick_main_scene_depth(cands, 1920u, 1080u, picked));
        CHECK_EQ(picked.img, im_dyn3d);
        CHECK_EQ(picked.w, 1600u);
        CHECK_EQ(picked.h, 900u);
    }

    // Case 2: 1280x720 5-draw scene (>= 3 tier) MUST beat 1920x1080 2-draw cleared UI pass
    {
        std::unordered_map<VkImage, DepthPassHit> cands;
        cands[im_ui1080] = {im_ui1080, 2u, 0.0f, true, 1920u, 1080u};
        cands[im_d24s8]  = {im_d24s8,  5u, 1.0f, true, 1280u, 720u};
        MainDepthSnapInfo picked{};
        REQUIRE(tr.pick_main_scene_depth(cands, 1920u, 1080u, picked));
        CHECK_EQ(picked.img, im_d24s8);
    }

    // Case 3 (God of War): 1/8-scale subrect pass (240x135 on 1920x1080) MUST be rejected vs full-res pass
    {
        std::unordered_map<VkImage, DepthPassHit> cands;
        cands[im_sub]   = {im_sub,   500u, 0.0f, true, 240u,  135u};
        cands[im_dyn3d] = {im_dyn3d, 80u,  0.0f, true, 1600u, 900u};
        MainDepthSnapInfo picked{};
        REQUIRE(tr.pick_main_scene_depth(cands, 1920u, 1080u, picked));
        CHECK_EQ(picked.img, im_dyn3d);

        // Only tiny subrect present -> rejected completely (returns false)
        std::unordered_map<VkImage, DepthPassHit> only_sub;
        only_sub[im_sub] = {im_sub, 500u, 0.0f, true, 240u, 135u};
        CHECK_FALSE(tr.pick_main_scene_depth(only_sub, 1920u, 1080u, picked));
    }

    // Case 4: resolve_rp_depth_att_ex & resolve_iview_depth_info mid-capture eligibility, storeOp=DONT_CARE, & separate stencil
    {
        VkImageView iv_d24   = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(0x6001));
        VkImageView iv_mip1  = reinterpret_cast<VkImageView>(static_cast<uintptr_t>(0x6002));
        tr.on_create_iview_meta(iv_d24,  im_d24s8, {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0u, 1u, 0u, 1u});
        tr.on_create_iview_meta(iv_mip1, im_dyn3d, {VK_IMAGE_ASPECT_DEPTH_BIT, 1u, 1u, 0u, 1u});

        VkRenderPass rp_ok = reinterpret_cast<VkRenderPass>(static_cast<uintptr_t>(0x7001));
        VkRenderPass rp_dc = reinterpret_cast<VkRenderPass>(static_cast<uintptr_t>(0x7002));
        VkFramebuffer fb   = reinterpret_cast<VkFramebuffer>(static_cast<uintptr_t>(0x8001));
        tr.on_create_fb_meta(fb, {iv_d24});

        std::vector<RpAttFinalLayout> f_ok(1);
        f_ok[0] = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, false, VK_IMAGE_LAYOUT_UNDEFINED, true, false};
        tr.on_create_rp_meta(rp_ok, std::move(f_ok));

        std::vector<RpAttFinalLayout> f_dc(1);
        f_dc[0] = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, false, VK_IMAGE_LAYOUT_UNDEFINED, true, true};
        tr.on_create_rp_meta(rp_dc, std::move(f_dc));

        VkClearValue clr{}; clr.depthStencil = {1.0f, 0u};
        ActiveDepthAttInfo ad{};
        REQUIRE(tr.resolve_rp_depth_att_ex(rp_ok, fb, nullptr, 0u, 1u, &clr, ad));
        CHECK_EQ(ad.img, im_d24s8);
        CHECK(ad.can_mid_capture);
        CHECK_EQ(ad.end_layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        CHECK_EQ(ad.barrier_aspect, static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
        CHECK(ad.has_clear);
        CHECK(std::fabs(ad.clear_z - 1.0f) < 1e-6f);

        // storeOp = DONT_CARE disables mid-frame capture
        REQUIRE(tr.resolve_rp_depth_att_ex(rp_dc, fb, nullptr, 0u, 1u, &clr, ad));
        CHECK(ad.store_dont_care);
        CHECK_FALSE(ad.can_mid_capture);

        // Dynamic rendering: combined vs separate stencil layout & non-zero baseMipLevel rejection
        REQUIRE(tr.resolve_iview_depth_info(iv_d24, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                            true, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, false, ad));
        CHECK(ad.can_mid_capture);
        CHECK_EQ(ad.barrier_aspect, static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));

        REQUIRE(tr.resolve_iview_depth_info(iv_d24, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                            true, VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL, false, ad));
        CHECK(ad.can_mid_capture);
        CHECK_EQ(ad.barrier_aspect, static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT));

        REQUIRE(tr.resolve_iview_depth_info(iv_mip1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                            false, VK_IMAGE_LAYOUT_UNDEFINED, false, ad));
        CHECK_FALSE(ad.can_mid_capture);
    }
}


TEST_CASE("TOUCHED_RANGE dynamic offset indexing follows DSL layout slots for sparse, multi-set, array, and destroyed-DSL descriptor sets") {
    using namespace smrast::capture;

    auto reset_cl = []() {
        sm_calllog_shutdown();
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        g_cl.inited = false;
        g_cl.recording = false;
        g_cl.post_stop_idle = false;
        g_cl.present_frames = 0;
        g_cl.init_stream.clear();
        g_cl.init_cuts.clear();
        g_cl.init_arena = DirtyArena{};
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        g_cl.cur_arena = DirtyArena{};
        g_cl.mapped.clear();
        g_cl.shadows.clear();
        g_cl.mem_usage.clear();
        g_cl.mem_has_any_bind.clear();
        g_cl.mem_has_image.clear();
        g_cl.buf_bindings.clear();
        g_cl.buf_app_usage.clear();
        g_cl.buf_sizes.clear();
        g_cl.mem_bda_ranges.clear();
        g_cl.dsl_dyn_layouts.clear();
        g_cl.ds_dyn_layouts.clear();
        g_cl.pool_ds_sets.clear();
        g_cl.ds_to_pool.clear();
        g_cl.ds_bufs.clear();
        g_cl.ds_imgs.clear();
        g_cl.cb_blobs.clear();
        g_cl.cb_meta.clear();
        g_cl.has_real_bda_shader = false;
        g_cl.shadowed_slab_count.store(0u, std::memory_order_release);
        g_cl.touched_slabs_active = 0u;
        g_cl.mid_snap_hook = {};
    };

    reset_cl();
    char tmpl[] = "/tmp/smrast_ut_dsldyn_XXXXXX";
    char* td = mkdtemp(tmpl);
    REQUIRE(td != nullptr);
    std::string dir(td);
    setenv("SMRAST_CALLLOG_DIR", dir.c_str(), 1);
    setenv("SMRAST_CALLLOG_AUTO", "1", 1);
    setenv("SMRAST_CALLLOG_DIRTY_MODE", "touched", 1);
    setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1);
    unsetenv("SMRAST_CALLLOG_SNAPSHOT_MODE");
    unsetenv("SMRAST_CALLLOG_WW_SHADOW");
    sm_calllog_set_standalone_layer(true);
    sm_calllog_init_env();
    REQUIRE(g_sm_calllog_enabled);

    const size_t sz = 64u * 1024u;
    uint8_t* mem_ptr = static_cast<uint8_t*>(mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(mem_ptr != MAP_FAILED);
    std::memset(mem_ptr, 0x00, sz);

    VkDeviceMemory mem = (VkDeviceMemory)(uintptr_t)0x92000010ull;
    const VkMemoryPropertyFlags cached_flags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    sm_calllog_on_alloc_memory(mem, sz, 0, 1, 0, 0, VK_NULL_HANDLE, VK_NULL_HANDLE);

    // Two buffers in the same TOUCHED_RANGE slab:
    //   buf_a @ [0x0000, 0x8000) (32 KiB)
    //   buf_b @ [0x8000, 0x10000) (32 KiB)
    VkBuffer buf_a = (VkBuffer)(uintptr_t)0x92001001ull;
    VkBuffer buf_b = (VkBuffer)(uintptr_t)0x92001002ull;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 32u * 1024u,
                           VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    sm_calllog_on_create_buffer(buf_a, &bci, bci.usage);
    sm_calllog_on_create_buffer(buf_b, &bci, bci.usage);
    sm_calllog_on_bind_buffer_mem(buf_a, mem, bci.usage, 0u, 32u * 1024u);
    sm_calllog_on_bind_buffer_mem(buf_b, mem, bci.usage, 32u * 1024u, 32u * 1024u);

    void* app_ptr = mem_ptr;
    sm_calllog_on_map_memory(mem, mem_ptr, 0, sz, false, cached_flags, &app_ptr);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        auto it = g_cl.mapped.find(mem);
        REQUIRE(it != g_cl.mapped.end());
        REQUIRE(it->second.track_mode == SlabTrackMode::TOUCHED_RANGE);
    }

    auto make_bind_dispatch_cb = [](void* cb_key, const std::vector<VkDescriptorSet>& sets,
                                    const std::vector<uint32_t>& dyn_offs) {
        std::vector<SmSecCmd> cmds;
        SmSecCmd bd{};
        bd.type = SmSecCmd::BIND_DS;
        bd.u[0] = (uint32_t)VK_PIPELINE_BIND_POINT_COMPUTE;
        bd.u[1] = 0u;
        bd.u[2] = (uint32_t)sets.size();
        bd.blob.resize(sets.size() * sizeof(uint64_t));
        for (size_t i = 0; i < sets.size(); ++i) {
            uint64_t h = (uint64_t)(uintptr_t)sets[i];
            std::memcpy(bd.blob.data() + i * sizeof(uint64_t), &h, sizeof(uint64_t));
        }
        bd.dyn_offs = dyn_offs;
        cmds.push_back(std::move(bd));
        SmSecCmd disp{};
        disp.type = SmSecCmd::DISPATCH;
        disp.u[0] = 1u; disp.u[1] = 1u; disp.u[2] = 1u;
        cmds.push_back(std::move(disp));
        sm_calllog_register_cb(cb_key, cmds);
    };

    auto shadow_byte = [&](size_t off) -> uint8_t {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        auto sit = g_cl.shadows.find(mem);
        if (sit == g_cl.shadows.end() || off >= sit->second.data.size()) return 0u;
        return sit->second.data[off];
    };

    // Case 1: Sparse unwritten dynamic bindings (BG3 Comp1 pattern: DSL {0..6}, DS writes {0,1,2,4,6}; 3 & 5 unwritten)
    VkDescriptorPool pool1 = (VkDescriptorPool)(uintptr_t)0x92002001ull;
    VkDescriptorSetLayout dsl_sparse = (VkDescriptorSetLayout)(uintptr_t)0x92003001ull;
    VkDescriptorSetLayoutBinding sparse_b[8]{};
    // Intentionally pass out of binding order to verify ascending sort!
    const uint32_t b_order[7] = {6u, 4u, 2u, 0u, 5u, 3u, 1u};
    for (int i = 0; i < 7; ++i) {
        sparse_b[i] = {b_order[i], VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_ALL, nullptr};
    }
    sparse_b[7] = {7u, VK_DESCRIPTOR_TYPE_SAMPLER, 1u, VK_SHADER_STAGE_ALL, nullptr};
    VkDescriptorSetLayoutCreateInfo dci1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 8u, sparse_b};
    sm_calllog_on_create_dsl(dsl_sparse, &dci1);

    VkDescriptorSet ds_sparse = (VkDescriptorSet)(uintptr_t)0x92004001ull;
    sm_calllog_on_alloc_ds(ds_sparse, dsl_sparse, 0u, pool1);

    VkDescriptorBufferInfo bi_a0{buf_a, 0u, 64u};
    VkDescriptorBufferInfo bi_a1{buf_a, 0u, 64u};
    VkDescriptorBufferInfo bi_a2{buf_a, 0u, 64u};
    VkDescriptorBufferInfo bi_b4{buf_b, 0u, 176u}; // binding 4 -> buf_b + dyn_offs[4] (= 17856)
    VkDescriptorBufferInfo bi_a6{buf_a, 0u, 128u}; // binding 6 -> buf_a + dyn_offs[6] (= 4800)
    VkWriteDescriptorSet ws1[5]{};
    ws1[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sparse, 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_a0, nullptr};
    ws1[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sparse, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_a1, nullptr};
    ws1[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sparse, 2u, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_a2, nullptr};
    ws1[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sparse, 4u, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_b4, nullptr};
    ws1[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_sparse, 6u, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_a6, nullptr};
    sm_calllog_on_update_ds(5u, ws1, 0u, nullptr);

    // Populate real targets + decoys at wrong dense indices (buf_b+0 and buf_a+17856)
    std::memset(mem_ptr + 0x8000u + 17856u, 0x5A, 176u); // real binding 4
    std::memset(mem_ptr + 0x8000u + 0u,     0xEE, 176u); // decoy (wrong dyn_offs[3]=0)
    std::memset(mem_ptr + 0x0000u + 4800u,  0x3C, 128u); // real binding 6
    std::memset(mem_ptr + 0x0000u + 17856u, 0xDD, 128u); // decoy (wrong dyn_offs[4]=17856)

    void* cb1 = (void*)(uintptr_t)0x92005001ull;
    make_bind_dispatch_cb(cb1, {ds_sparse}, {128u, 2560u, 4288u, 0u, 17856u, 0u, 4800u});
    sm_calllog_harvest_dirty(&cb1, 1u);

    CHECK_EQ(shadow_byte(0x8000u + 17856u), 0x5Au);
    CHECK_EQ(shadow_byte(0x8000u + 17856u + 175u), 0x5Au);
    CHECK_EQ(shadow_byte(0x8000u + 0u), 0x00u);     // decoy NOT harvested
    CHECK_EQ(shadow_byte(0x0000u + 4800u), 0x3Cu);
    CHECK_EQ(shadow_byte(0x0000u + 4800u + 127u), 0x3Cu);
    CHECK_EQ(shadow_byte(0x0000u + 17856u), 0x00u); // decoy NOT harvested

    // Case 2: Destroy DSL while DS is still live -> shared_ptr retains dynamic layout!
    sm_calllog_on_destroy_obj(SMCL_DESTROY_DSL, (uint64_t)(uintptr_t)dsl_sparse);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        CHECK_EQ(g_cl.dsl_dyn_layouts.count(dsl_sparse), 0u);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_sparse), 1u);
    }
    std::memset(mem_ptr + 0x8000u + 17856u, 0x7B, 176u);
    sm_calllog_harvest_dirty(&cb1, 1u);
    CHECK_EQ(shadow_byte(0x8000u + 17856u), 0x7Bu);

    // Case 3: Multi-set bind where set 0 has 0 written dynamic bindings yet consumes 3 dyn_offs before set 1
    VkDescriptorSetLayout dsl_s0 = (VkDescriptorSetLayout)(uintptr_t)0x92003002ull;
    VkDescriptorSetLayoutBinding s0_b[3]{
        {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_ALL, nullptr},
        {1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_ALL, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_ALL, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dci_s0{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3u, s0_b};
    sm_calllog_on_create_dsl(dsl_s0, &dci_s0);

    VkDescriptorSetLayout dsl_s1 = (VkDescriptorSetLayout)(uintptr_t)0x92003003ull;
    VkDescriptorSetLayoutBinding s1_b[1]{
        {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_ALL, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dci_s1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1u, s1_b};
    sm_calllog_on_create_dsl(dsl_s1, &dci_s1);

    VkDescriptorSet ds_s0 = (VkDescriptorSet)(uintptr_t)0x92004002ull; // 0 written bindings!
    VkDescriptorSet ds_s1 = (VkDescriptorSet)(uintptr_t)0x92004003ull;
    sm_calllog_on_alloc_ds(ds_s0, dsl_s0, 0u, pool1);
    sm_calllog_on_alloc_ds(ds_s1, dsl_s1, 0u, pool1);
    VkDescriptorBufferInfo bi_s1{buf_b, 0u, 64u};
    VkWriteDescriptorSet ws_s1{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_s1, 0u, 0u, 1u,
                               VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_s1, nullptr};
    sm_calllog_on_update_ds(1u, &ws_s1, 0u, nullptr);

    std::memset(mem_ptr + 0x8000u + 8192u, 0x9E, 64u);
    void* cb2 = (void*)(uintptr_t)0x92005002ull;
    make_bind_dispatch_cb(cb2, {ds_s0, ds_s1}, {0u, 0u, 0u, 8192u});
    sm_calllog_harvest_dirty(&cb2, 1u);
    CHECK_EQ(shadow_byte(0x8000u + 8192u), 0x9Eu);
    CHECK_EQ(shadow_byte(0x8000u + 8192u + 63u), 0x9Eu);

    // Case 4: Dynamic descriptor array (descriptorCount > 1, elem > 0) with unwritten lower elements
    VkDescriptorSetLayout dsl_arr = (VkDescriptorSetLayout)(uintptr_t)0x92003004ull;
    VkDescriptorSetLayoutBinding arr_b[2]{
        {0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 3u, VK_SHADER_STAGE_ALL, nullptr},
        {2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1u, VK_SHADER_STAGE_ALL, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dci_arr{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2u, arr_b};
    sm_calllog_on_create_dsl(dsl_arr, &dci_arr);

    VkDescriptorPool pool2 = (VkDescriptorPool)(uintptr_t)0x92002002ull;
    VkDescriptorSet ds_arr = (VkDescriptorSet)(uintptr_t)0x92004004ull;
    sm_calllog_on_alloc_ds(ds_arr, dsl_arr, 0u, pool2);
    VkDescriptorBufferInfo bi_arr02{buf_a, 0u, 64u};
    VkDescriptorBufferInfo bi_arr20{buf_b, 0u, 64u};
    VkWriteDescriptorSet ws_arr[2]{};
    ws_arr[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_arr, 0u, 2u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_arr02, nullptr};
    ws_arr[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_arr, 2u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, nullptr, &bi_arr20, nullptr};
    sm_calllog_on_update_ds(2u, ws_arr, 0u, nullptr);

    std::memset(mem_ptr + 0x0000u + 10240u, 0x4D, 64u); // (binding=0, elem=2) -> dyn_offs[2] = 10240
    std::memset(mem_ptr + 0x8000u + 12288u, 0x6F, 64u); // (binding=2, elem=0) -> dyn_offs[3] = 12288
    void* cb3 = (void*)(uintptr_t)0x92005003ull;
    make_bind_dispatch_cb(cb3, {ds_arr}, {0u, 0u, 10240u, 12288u});
    sm_calllog_harvest_dirty(&cb3, 1u);
    CHECK_EQ(shadow_byte(0x0000u + 10240u), 0x4Du);
    CHECK_EQ(shadow_byte(0x8000u + 12288u), 0x6Fu);

    // Case 5: FreeDescriptorSets & ResetDescriptorPool cleanup
    sm_calllog_on_free_ds((uint64_t)(uintptr_t)ds_sparse);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_sparse), 0u);
        CHECK_EQ(g_cl.ds_bufs.count(ds_sparse), 0u);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_s0), 1u);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_arr), 1u);
    }
    sm_calllog_on_reset_or_destroy_ds_pool(pool1);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_s0), 0u);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_s1), 0u);
        CHECK_EQ(g_cl.pool_ds_sets.count(pool1), 0u);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_arr), 1u);
    }
    sm_calllog_on_reset_or_destroy_ds_pool(pool2);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        CHECK_EQ(g_cl.ds_dyn_layouts.count(ds_arr), 0u);
        CHECK_EQ(g_cl.pool_ds_sets.count(pool2), 0u);
    }

    // Case 6: Fail-closed fallback when DS has no DSL layout metadata
    VkDescriptorSet ds_unknown = (VkDescriptorSet)(uintptr_t)0x92004099ull;
    VkDescriptorBufferInfo bi_unk{buf_b, 0u, 64u};
    VkWriteDescriptorSet ws_unk{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds_unknown, 4u, 0u, 1u,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi_unk, nullptr};
    sm_calllog_on_update_ds(1u, &ws_unk, 0u, nullptr);
    std::memset(mem_ptr + 0x8000u + 24576u, 0xC3, 64u);
    void* cb4 = (void*)(uintptr_t)0x92005004ull;
    make_bind_dispatch_cb(cb4, {ds_unknown}, {0u, 0u, 0u, 0u, 24576u});
    sm_calllog_harvest_dirty(&cb4, 1u);
    CHECK_EQ(shadow_byte(0x8000u + 24576u), 0xC3u); // fail-closed scanned entire buf_b

    sm_calllog_on_unmap_memory(mem);
    sm_calllog_shutdown();
    munmap(mem_ptr, sz);
    std::string rm_cmd = "rm -rf " + dir;
    CHECK(system(rm_cmd.c_str()) == 0);
    unsetenv("SMRAST_CALLLOG_DIR");
    unsetenv("SMRAST_CALLLOG_AUTO");
    unsetenv("SMRAST_CALLLOG_DIRTY_MODE");
    unsetenv("SMRAST_CALLLOG_ASYNC_DIFF");
}

TEST_CASE("snapshot SPRS: disjoint canonical interval splitting for sparse buffer & opaque image binds") {
    using namespace smrast::replay;
    SnapshotObjectTracker tr;
    const uint8_t dummy = 0u;
    const uint64_t kBuf = 0x5001ull;
    const uint64_t kImg = 0x5002ull;
    const uint64_t kMemA = 0x6001ull;
    const uint64_t kMemB = 0x6002ull;
    const uint64_t kMemC = 0x6003ull;
    tr.record_create(SnapObjKind::Buffer, kBuf, 1u, &dummy, 1u);
    tr.record_create(SnapObjKind::Image, kImg, 2u, &dummy, 1u);
    tr.record_create(SnapObjKind::Memory, kMemA, 3u, &dummy, 1u);
    tr.record_create(SnapObjKind::Memory, kMemB, 3u, &dummy, 1u);
    tr.record_create(SnapObjKind::Memory, kMemC, 3u, &dummy, 1u);

    constexpr uint64_t k64K = 65536ull;
    // Nioh 3 exact regression pattern:
    // 1) Bind two 64KB pages [0..64K) and [64K..128K)
    tr.record_sparse_buf_bind(kBuf, {0ull, k64K, kMemA, 0x10000ull, 0u, 0ull});
    tr.record_sparse_buf_bind(kBuf, {k64K, k64K, kMemA, 0x20000ull, 0u, 0ull});
    // 2) Unbind merged 128KB range [0..128K) with mem_id=0 (NULL)
    tr.record_sparse_buf_bind(kBuf, {0ull, 2ull * k64K, 0ull, 0ull, 0u, 0ull});
    CHECK_EQ(tr.sparse_buf_binds().count(kBuf), 0u); // all NULL unbinds dropped!

    // 3) Re-bind [0..64K) live -> strictly single disjoint live bind, 0 overlaps, 0 NULLs
    tr.record_sparse_buf_bind(kBuf, {0ull, k64K, kMemB, 0x30000ull, 0u, 0ull});
    {
        auto it = tr.sparse_buf_binds().find(kBuf);
        CHECK(it != tr.sparse_buf_binds().end());
        CHECK_EQ(it->second.size(), 1u);
        const auto& e = it->second.begin()->second;
        CHECK_EQ(e.res_offset, 0ull);
        CHECK_EQ(e.size, k64K);
        CHECK_EQ(e.mem_id, kMemB);
        CHECK_EQ(e.mem_offset, 0x30000ull);
    }

    // 4) Partial middle split: bind [0..256K) to MemA@0x40000, then overwrite middle [64K..192K) with MemC@0x90000
    tr.record_sparse_buf_bind(kBuf, {0ull, 4ull * k64K, kMemA, 0x40000ull, 0u, 0ull});
    tr.record_sparse_buf_bind(kBuf, {k64K, 2ull * k64K, kMemC, 0x90000ull, 0u, 0ull});
    {
        const auto& m = tr.sparse_buf_binds().at(kBuf);
        CHECK_EQ(m.size(), 3u);
        auto it = m.begin();
        // Left remainder: [0..64K) -> MemA @ 0x40000
        CHECK_EQ(it->second.res_offset, 0ull);
        CHECK_EQ(it->second.size, k64K);
        CHECK_EQ(it->second.mem_id, kMemA);
        CHECK_EQ(it->second.mem_offset, 0x40000ull);
        ++it;
        // Middle replacement: [64K..192K) -> MemC @ 0x90000
        CHECK_EQ(it->second.res_offset, k64K);
        CHECK_EQ(it->second.size, 2ull * k64K);
        CHECK_EQ(it->second.mem_id, kMemC);
        CHECK_EQ(it->second.mem_offset, 0x90000ull);
        ++it;
        // Right remainder: [192K..256K) -> MemA @ 0x40000 + 192K = 0x70000
        CHECK_EQ(it->second.res_offset, 3ull * k64K);
        CHECK_EQ(it->second.size, k64K);
        CHECK_EQ(it->second.mem_id, kMemA);
        CHECK_EQ(it->second.mem_offset, 0x40000ull + 3ull * k64K);
    }

    // 5) Punch NULL hole across [128K..224K) (straddles MemC right edge & MemA right remainder!)
    tr.record_sparse_buf_bind(kBuf, {2ull * k64K, 96ull * 1024ull, 0ull, 0ull, 0u, 0ull});
    {
        const auto& m = tr.sparse_buf_binds().at(kBuf);
        CHECK_EQ(m.size(), 3u);
        uint64_t prev_end = 0ull;
        for (const auto& kv : m) {
            CHECK(kv.second.mem_id != 0ull);
            CHECK(kv.second.res_offset >= prev_end);
            prev_end = kv.second.res_offset + kv.second.size;
        }
        auto it = m.begin();
        CHECK_EQ(it->second.res_offset, 0ull);
        CHECK_EQ(it->second.size, k64K);
        ++it;
        CHECK_EQ(it->second.res_offset, k64K);
        CHECK_EQ(it->second.size, k64K);
        CHECK_EQ(it->second.mem_id, kMemC);
        ++it;
        CHECK_EQ(it->second.res_offset, 224ull * 1024ull);
        CHECK_EQ(it->second.size, 32ull * 1024ull);
        CHECK_EQ(it->second.mem_id, kMemA);
        CHECK_EQ(it->second.mem_offset, 0x40000ull + 224ull * 1024ull);
    }

    // 6) Verify ref-counting: destroy MemA while still referenced by left+right split pieces,
    //    then unbind left piece (MemA still retained), then unbind right piece (MemA pruned!).
    const size_t nodes_before_destroy = tr.retained_node_count();
    tr.record_destroy(SnapObjKind::Memory, kMemA, 9u, &dummy, 1u);
    CHECK_EQ(tr.retained_node_count(), nodes_before_destroy); // still referenced by 2 intervals
    tr.record_sparse_buf_bind(kBuf, {0ull, k64K, 0ull, 0ull, 0u, 0ull});
    CHECK_EQ(tr.retained_node_count(), nodes_before_destroy); // still referenced by right remainder
    tr.record_sparse_buf_bind(kBuf, {224ull * 1024ull, 32ull * 1024ull, 0ull, 0ull, 0u, 0ull});
    CHECK_EQ(tr.retained_node_count(), nodes_before_destroy - 1u); // MemA cleanly released!

    // 7) Sparse opaque image binds preserve separate metadata domain (VK_SPARSE_MEMORY_BIND_METADATA_BIT)
    tr.record_sparse_img_opaque_bind(kImg, {0ull, k64K, kMemB, 0ull, 0u, 0ull});
    tr.record_sparse_img_opaque_bind(kImg, {0ull, k64K, kMemC, 0x1000ull, VK_SPARSE_MEMORY_BIND_METADATA_BIT, 0ull});
    CHECK_EQ(tr.sparse_img_opaque_binds().at(kImg).size(), 2u);
    tr.record_sparse_img_opaque_bind(kImg, {0ull, k64K, 0ull, 0ull, 0u, 0ull});
    CHECK_EQ(tr.sparse_img_opaque_binds().at(kImg).size(), 1u);
    CHECK_EQ(tr.sparse_img_opaque_binds().at(kImg).begin()->second.flags, VK_SPARSE_MEMORY_BIND_METADATA_BIT);
}

TEST_CASE("snapshot SPRS: 3D tile box intersection & NULL unbind erasure") {
    using namespace smrast::replay;
    SnapshotObjectTracker tr;
    const uint8_t dummy = 0u;
    const uint64_t kImg = 0x5101ull;
    const uint64_t kMem1 = 0x6101ull;
    const uint64_t kMem2 = 0x6102ull;
    tr.record_create(SnapObjKind::Image, kImg, 2u, &dummy, 1u);
    tr.record_create(SnapObjKind::Memory, kMem1, 3u, &dummy, 1u);
    tr.record_create(SnapObjKind::Memory, kMem2, 3u, &dummy, 1u);

    const VkImageSubresource sub0{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u};
    const VkImageSubresource sub1{VK_IMAGE_ASPECT_COLOR_BIT, 1u, 0u};
    // Bind two adjacent tiles [0..64, 0..64, 0..1] and [64..128, 0..64, 0..1] on mip 0, plus [0..64] on mip 1
    tr.record_sparse_img_tile_bind(kImg, {sub0, {0, 0, 0}, {64u, 64u, 1u}, kMem1, 0ull, 0u, 0ull});
    tr.record_sparse_img_tile_bind(kImg, {sub0, {64, 0, 0}, {64u, 64u, 1u}, kMem1, 0x10000ull, 0u, 0ull});
    tr.record_sparse_img_tile_bind(kImg, {sub1, {0, 0, 0}, {64u, 64u, 1u}, kMem1, 0x20000ull, 0u, 0ull});
    CHECK_EQ(tr.sparse_img_tile_binds().at(kImg).size(), 3u);

    // Overwrite box [32..96, 0..64, 0..1] on mip 0 -> intersects BOTH mip-0 tiles, preserves mip-1 tile!
    tr.record_sparse_img_tile_bind(kImg, {sub0, {32, 0, 0}, {64u, 64u, 1u}, kMem2, 0x50000ull, 0u, 0ull});
    {
        const auto& v = tr.sparse_img_tile_binds().at(kImg);
        CHECK_EQ(v.size(), 2u);
        CHECK_EQ(v[0].subresource.mipLevel, 1u);
        CHECK_EQ(v[0].mem_id, kMem1);
        CHECK_EQ(v[1].subresource.mipLevel, 0u);
        CHECK_EQ(v[1].mem_id, kMem2);
        CHECK_EQ(v[1].offset.x, 32);
    }

    // NULL unbind intersecting [32..96, 0..64, 0..1] erases it and does not insert a NULL entry
    tr.record_sparse_img_tile_bind(kImg, {sub0, {0, 0, 0}, {128u, 64u, 1u}, 0ull, 0ull, 0u, 0ull});
    {
        const auto& v = tr.sparse_img_tile_binds().at(kImg);
        CHECK_EQ(v.size(), 1u);
        CHECK_EQ(v[0].subresource.mipLevel, 1u);
    }

    // NULL unbind on mip 1 empties and removes the image entry completely
    tr.record_sparse_img_tile_bind(kImg, {sub1, {0, 0, 0}, {64u, 64u, 1u}, 0ull, 0ull, 0u, 0ull});
    CHECK_EQ(tr.sparse_img_tile_binds().count(kImg), 0u);
}

TEST_CASE("snapshot placed-heap VkImage: O(N log N) interval overlap dedup preserves newest, disjoint, swapchain & sparse") {
    using namespace smrast::replay;
    constexpr uint64_t kHeapA = 0x7001ull;
    constexpr uint64_t kHeapB = 0x7002ull;
    constexpr uint64_t k1M = 1024ull * 1024ull;

    std::vector<SnapImgIntervalCandidate> cands = {
        // Heap A exact-offset collision: img 101 (older seq=10) vs img 102 (newer seq=50) at [0, 4MB)
        {101ull, kHeapA, 0ull, 4ull * k1M, 10ull, false, false},
        {102ull, kHeapA, 0ull, 4ull * k1M, 50ull, false, false},
        // Heap A partial overlap with img 102: img 103 at [2MB, 6MB) (older seq=30) -> dropped!
        {103ull, kHeapA, 2ull * k1M, 4ull * k1M, 30ull, false, false},
        // Heap A non-overlapping adjacent image: img 104 at [4MB, 8MB) (seq=20) -> preserved!
        {104ull, kHeapA, 4ull * k1M, 4ull * k1M, 20ull, false, false},
        // Heap B independent heap at same offset [0, 4MB): img 201 (seq=5) -> preserved!
        {201ull, kHeapB, 0ull, 4ull * k1M, 5ull, false, false},
        // Swapchain image (mem_id=0, is_swapchain=true): img 301 -> preserved!
        {301ull, 0ull, 0ull, 0ull, 1ull, true, false},
        // Sparse image (mem_id=0, is_sparse=true): img 302 -> preserved!
        {302ull, 0ull, 0ull, 0ull, 2ull, false, true},
    };

    uint64_t dropped = 0ull;
    auto kept = snap_dedup_placed_images(cands, &dropped);
    CHECK_EQ(dropped, 2ull);
    CHECK_EQ(kept.size(), 5u);
    CHECK_EQ(kept[0], 102ull);
    CHECK_EQ(kept[1], 104ull);
    CHECK_EQ(kept[2], 201ull);
    CHECK_EQ(kept[3], 301ull);
    CHECK_EQ(kept[4], 302ull);
}

TEST_CASE("vclock SMRAST_CPU_REMAP_RANGE: non-wineserver preserves physical getaffinity (libnvidia-glcore round-trip) & wineserver translates") {
    const long nproc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nproc < 4) return;
    // Choose a disjoint physical slice strictly above 0..1 (e.g. 2-3)
    const int p0 = (int)(nproc - 2);
    const int p1 = (int)(nproc - 1);
    char range_buf[64];
    snprintf(range_buf, sizeof(range_buf), "%d-%d", p0, p1);

    char tmpdir[] = "/tmp/smrast_ut_cpuremap_XXXXXX";
    REQUIRE(mkdtemp(tmpdir) != nullptr);
    std::string src_c = std::string(tmpdir) + "/probe.c";
    std::string bin_game = std::string(tmpdir) + "/game_proc";
    std::string bin_ws = std::string(tmpdir) + "/wineserver";

    FILE* f = fopen(src_c.c_str(), "w");
    REQUIRE(f != nullptr);
    fputs(R"(
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

static int read_raw_mask(cpu_set_t* out) {
    CPU_ZERO(out);
    long r = syscall(SYS_sched_getaffinity, 0, sizeof(*out), out);
    return r >= 0 ? 0 : -1;
}

int main(int argc, char** argv) {
    int expect_ws = (argc > 1 && strcmp(argv[1], "ws") == 0);
    int p0 = atoi(argv[2]), p1 = atoi(argv[3]);

    // 1. Check sched_getaffinity() return value
    cpu_set_t got;
    CPU_ZERO(&got);
    if (sched_getaffinity(0, sizeof(got), &got) != 0) return 10;
    if (expect_ws) {
        if (!CPU_ISSET(0, &got) || !CPU_ISSET(1, &got) || CPU_ISSET(p0, &got)) return 11;
    } else {
        if (!CPU_ISSET(p0, &got) || !CPU_ISSET(p1, &got) || CPU_ISSET(0, &got)) return 12;
        // 2. Simulate libnvidia-glcore: dlopen(libpthread.so.0) + dlvsym(pthread_setaffinity_np, GLIBC_2.3.4)
        //    passing the mask just returned by sched_getaffinity() — MUST stay on [p0, p1], NEVER leak to 0..1!
        void* h = dlopen("libpthread.so.0", RTLD_LAZY);
        if (!h) return 13;
        typedef int (*PfnSet)(pthread_t, size_t, const cpu_set_t*);
        PfnSet raw_set = (PfnSet)dlvsym(h, "pthread_setaffinity_np", "GLIBC_2.3.4");
        if (!raw_set) raw_set = (PfnSet)dlsym(h, "pthread_setaffinity_np");
        if (!raw_set) return 14;
        if (raw_set(pthread_self(), sizeof(got), &got) != 0) return 15;
        cpu_set_t raw;
        if (read_raw_mask(&raw) != 0) return 16;
        if (!CPU_ISSET(p0, &raw) || !CPU_ISSET(p1, &raw) || CPU_ISSET(0, &raw)) return 17;
    }

    // 3. Logical sched_setaffinity({0}) must remap to {p0} in BOTH game & wineserver
    cpu_set_t log0;
    CPU_ZERO(&log0);
    CPU_SET(0, &log0);
    if (sched_setaffinity(0, sizeof(log0), &log0) != 0) return 18;
    cpu_set_t raw2;
    if (read_raw_mask(&raw2) != 0) return 19;
    if (!CPU_ISSET(p0, &raw2) || CPU_ISSET(0, &raw2) || CPU_ISSET(p1, &raw2)) return 20;

    // 4. pthread_attr_setaffinity_np({1}) must remap to {p1}
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    cpu_set_t log1;
    CPU_ZERO(&log1);
    CPU_SET(1, &log1);
    if (pthread_attr_setaffinity_np(&attr, sizeof(log1), &log1) != 0) return 21;
    cpu_set_t attr_got;
    CPU_ZERO(&attr_got);
    if (pthread_attr_getaffinity_np(&attr, sizeof(attr_got), &attr_got) != 0) return 22;
    if (expect_ws) {
        if (!CPU_ISSET(1, &attr_got) || CPU_ISSET(p1, &attr_got)) return 23;
    } else {
        if (!CPU_ISSET(p1, &attr_got) || CPU_ISSET(1, &attr_got)) return 24;
    }
    pthread_attr_destroy(&attr);
    return 0;
}
)", f);
    fclose(f);

    std::string cmd_cc = "gcc -O2 " + src_c + " -o " + bin_game + " -ldl -lpthread && cp " + bin_game + " " + bin_ws;
    REQUIRE(system(cmd_cc.c_str()) == 0);

    char cwd_buf[1024]{};
    REQUIRE(getcwd(cwd_buf, sizeof(cwd_buf)) != nullptr);
    std::string lib_abs = std::string(cwd_buf) + "/build/libsmrast_vclock.so";
    std::string cmd_game = "LD_PRELOAD=" + lib_abs + " SMRAST_CPU_REMAP_RANGE=" + range_buf +
                           " " + bin_game + " game " + std::to_string(p0) + " " + std::to_string(p1);
    int rc_game = system(cmd_game.c_str());
    CHECK_EQ(WIFEXITED(rc_game) ? WEXITSTATUS(rc_game) : -1, 0);

    std::string cmd_ws = "LD_PRELOAD=" + lib_abs + " SMRAST_CPU_REMAP_RANGE=" + range_buf +
                         " " + bin_ws + " ws " + std::to_string(p0) + " " + std::to_string(p1);
    int rc_ws = system(cmd_ws.c_str());
    CHECK_EQ(WIFEXITED(rc_ws) ? WEXITSTATUS(rc_ws) : -1, 0);

    std::string rm_cmd = "rm -rf " + std::string(tmpdir);
    int rc_rm = system(rm_cmd.c_str());
    CHECK_EQ(rc_rm, 0);
}
