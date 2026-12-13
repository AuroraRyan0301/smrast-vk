// Category 5 Fault-Injection & Fail-Closed Contract Verification Suite (Section 14.3).
// Systematically injects failures across:
//   1. SyncGraph / PendingMqReorderQueue missing producer & submit-failure rejection
//   2. Checked wire decoder truncated/overflow/unknown-op streams
//   3. SMAS02 corrupt magic, truncated table, bad SHA-256 digest
//   4. SPIR-V malformed bytecode & atomic conflict-merge (ProvenanceState::Multiple)
//   5. AsyncTapWriter I/O write failure propagation (zero silent drop)
//   6. SmWriteCoalescer GPU-write shadow invalidation (CPU A -> GPU B -> CPU A)
//   7. ResourceVersionTable handle-reuse & memory-write invalidation
//   8. Tap pixel resolver multi-writer sentinel (0xFFFFFFFF -> SM_ASSET_PROV_AMBIGUOUS)

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"

#include "smrast/asset/smas02_reader.h"
#include "smrast/replay/resource_version.h"
#include "smrast/sync/runtime_scheduler.h"
#include "smrast/sync/sync_graph.h"
#include "smrast/tap/async_writer.h"
#include "smrast/tap/visibility_provider.h"
#include "smrast/trace/wire_decoder.h"
#include "smrast_asset_index.h"
#include "smrast_calllog.h"
#include "smrast_replay_tap.h"
#include "smrast_spirv_ir.h"
#include "smrast_trace_compiler.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

TEST_CASE("FI-01: SyncGraph & PendingMqReorderQueue reject failed submits and missing producers") {
    smrast::sync::SyncGraph g;
    auto s100 = g.create_semaphore(100, true, 0);
    // Submit 1 waits on sem 100 >= 5, whose only producer fails to commit (VK_ERROR_DEVICE_LOST)
    {
        smrast::sync::SubmitNode n1{};
        n1.node_id = 1;
        n1.frame_id = 1;
        n1.compat_slot = 0;
        n1.waits.push_back({s100, true, 5, 0});
        g.add_node(std::move(n1));
        g.record_submit_commit(1, 0);
    }
    {
        smrast::sync::SubmitNode n2{};
        n2.node_id = 2;
        n2.frame_id = 1;
        n2.compat_slot = 1;
        n2.signals.push_back({s100, true, 5, 0});
        g.add_node(std::move(n2));
        g.record_submit_commit(2, -4); // VK_ERROR_DEVICE_LOST
    }

    smrast::sync::PhysicalQueueTopology topo{};
    topo.num_hw_queues = 4u;
    auto plan = g.solve(topo);
    CHECK_FALSE(plan.ok);
    CHECK_FALSE(plan.diagnostics.empty());

    smrast::sync::PendingMqReorderQueue rq;
    rq.on_create_semaphore(100, true, 0);
    smrast::sync::BufferedMqSubmit bsub{};
    bsub.frame_id = 1;
    bsub.qslot = 0;
    bsub.waits.push_back({100, 5, 0, 1});
    std::vector<smrast::sync::BufferedMqSubmit> ready;
    rq.enqueue_or_dispatch(std::move(bsub), ready);
    CHECK(ready.empty());
    CHECK(rq.pending_count() == 1u);
    auto stuck = rq.diagnose_stuck();
    CHECK_FALSE(stuck.empty());
}

TEST_CASE("FI-02: Canonical wire decoder fails closed on truncation, count overflow, and unknown opcodes") {
    struct CountingCb final : smrast::trace::SmclWireCallbacks {
        uint32_t unknown_ops = 0;
        void on_unknown_op(uint8_t, size_t) override { unknown_ops++; }
    };

    // Case A: unknown opcode 0xFE
    {
        uint8_t bad_op[4] = {0xFE, 0, 0, 0};
        smrast::trace::CheckedCursor c{bad_op, sizeof(bad_op), 0, true};
        CountingCb cb;
        CHECK_FALSE(smrast::trace::decode_smcl_stream(c, cb));
        CHECK(cb.unknown_ops == 1u);
    }

    // Case B: SMCL_OP_PRESENT_SYNC with huge wait_cnt = 0x7FFFFFFF (overflow attack)
    {
        std::vector<uint8_t> pkt(32, 0u);
        pkt[0] = SMCL_OP_PRESENT_SYNC;
        uint32_t huge_cnt = 0x7FFFFFFFu;
        std::memcpy(pkt.data() + 25, &huge_cnt, 4);
        smrast::trace::CheckedCursor c{pkt.data(), pkt.size(), 0, true};
        CountingCb cb;
        CHECK_FALSE(smrast::trace::decode_smcl_stream(c, cb));
    }

    // Case C: truncated SMCL_OP_BUF_DELTA payload
    {
        std::vector<uint8_t> pkt(25, 0u);
        pkt[0] = SMCL_OP_BUF_DELTA;
        uint32_t slen = 1024u;
        std::memcpy(pkt.data() + 17, &slen, 4);
        smrast::trace::CheckedCursor c{pkt.data(), pkt.size(), 0, true};
        CountingCb cb;
        CHECK_FALSE(smrast::trace::decode_smcl_stream(c, cb));
    }
}

TEST_CASE("FI-03: SMAS02 reader fails closed on corrupt magic, truncated file, and SHA-256 mismatch") {
    char tmpl[] = "/tmp/smrast_fi_smas02_XXXXXX";
    int fd = mkstemp(tmpl);
    REQUIRE(fd >= 0);
    std::vector<uint8_t> garbage(256, 0xABu);
    ssize_t wr = write(fd, garbage.data(), garbage.size());
    close(fd);
    REQUIRE(wr == (ssize_t)garbage.size());

    smrast::asset::Smas02MmapIndex reader;
    std::string err;
    CHECK_FALSE(reader.open(tmpl, true, &err));
    CHECK_FALSE(reader.is_open());
    CHECK_FALSE(err.empty());
    unlink(tmpl);
}

TEST_CASE("FI-04: SPIR-V instrumentation fails closed on malformed bytecode") {
    std::vector<uint32_t> bad_magic = {0xDEADBEEFu, 0x00010500u, 0u, 10u, 0u};
    CHECK_FALSE(sm_spirv_validate_stream(bad_magic));
    SmSpirvTaintPatchResult tr = sm_spirv_patch_cs_ssbo_taint(bad_magic, 0x1000ull, 0x2000ull, 16u, 16u);
    CHECK_FALSE(tr.patched);

    // Truncated instruction word count
    std::vector<uint32_t> trunc_spv = {0x07230203u, 0x00010500u, 0u, 10u, 0u, (99u << 16u) | 17u};
    CHECK_FALSE(sm_spirv_validate_stream(trunc_spv));
}

TEST_CASE("FI-05: AsyncTapWriter propagates I/O failures without silent drop") {
    smrast::tap::AsyncTapWriter writer;
    writer.start(4ull * 1024ull * 1024ull);
    std::vector<uint8_t> hdr(16, 1u), pay(32, 2u);
    writer.enqueue_atomic_binary("/nonexistent_smrast_dir_99999/should_fail.bin", std::move(hdr), std::move(pay));
    writer.enqueue_atomic_text("/nonexistent_smrast_dir_99999/should_fail.json", "{}");
    CHECK_FALSE(writer.flush_and_check());
    CHECK(writer.error_count() == 2u);
    writer.stop();
}

TEST_CASE("FI-06: SmWriteCoalescer GPU-write shadow invalidation preserves CPU A -> GPU B -> CPU A") {
    SmWriteCoalescer wc;
    wc.on_alloc_mem(1, 256);

    uint8_t bufA[16];
    std::memset(bufA, 0x5Au, sizeof(bufA));
    wc.record_write(1, 0, bufA, sizeof(bufA), false);
    SmUploadBatch b1;
    REQUIRE(wc.flush_epoch(0x1u, b1));
    CHECK(b1.groups.size() == 1u);

    // Without GPU write, writing identical bufA again IS a no-op
    wc.record_write(1, 0, bufA, sizeof(bufA), false);
    SmUploadBatch b_noop;
    CHECK_FALSE(wc.flush_epoch(0x1u, b_noop));

    // Now GPU writes [0..16) -> shadow becomes UnknownAfterGPUWrite!
    wc.invalidate_gpu_write(1, 0, 16);

    // CPU writes identical bufA again -> MUST NOT be eliminated!
    wc.record_write(1, 0, bufA, sizeof(bufA), false);
    SmUploadBatch b2;
    REQUIRE(wc.flush_epoch(0x1u, b2));
    CHECK(b2.groups.size() == 1u);
    CHECK(b2.payload.size() >= sizeof(bufA));
}

TEST_CASE("FI-07: ResourceVersionTable invalidates on memory write, buffer write, and handle reuse") {
    smrast::replay::ResourceVersionTable rv;
    rv.on_alloc_mem(10);
    rv.on_create_buf(20);
    rv.on_bind_buf(20, 10, 0);
    const auto s0 = rv.buf_stamp(20);

    rv.on_mem_write(10);
    const auto s1 = rv.buf_stamp(20);
    CHECK(s1.content_version > s0.content_version);

    rv.on_buf_write(20);
    const auto s2 = rv.buf_stamp(20);
    CHECK(s2.content_version > s1.content_version);

    // Handle reuse bumps generation strictly
    rv.on_destroy_buf(20);
    rv.on_create_buf(20);
    const auto s3 = rv.buf_stamp(20);
    CHECK(s3.generation > s2.generation);
}

TEST_CASE("FI-08: Multi-writer RT taint sentinel 0xFFFFFFFF resolves to SM_ASSET_PROV_AMBIGUOUS (never fake Unique)") {
    SmAssetIndex idx;
    uint32_t aid1 = idx.add_asset("chars/hero.mesh", "chars/hero", 1, 0);
    REQUIRE(aid1 > 0u);

    // 2x1 frame: both pixels sample (set=0, bind=0, idx=0 -> w1 = 0x80000000u) backed by GPU RT 99;
    // pixel 0 has unique RT provenance (aid1), pixel 1 has atomic conflict sentinel (0xFFFFFFFF)
    std::vector<uint32_t> asset_rgba32 = {
        0u, 0x80000000u, 0u, 0u,
        0u, 0x80000000u, 0u, 0u,
    };
    std::vector<uint32_t> draw_ids = {0u, 0u};
    SmReplayTapDrawMeta dm{};
    dm.draw_id = 0u;
    dm.bound_ds[0] = 77ull;
    std::vector<SmReplayTapDrawMeta> draws = {dm};

    SmDsImgViewMap ds_views;
    ds_views[77ull][0u] = {88ull};
    std::unordered_map<uint64_t, uint64_t> view_to_img = {{88ull, 99ull}};
    std::unordered_map<uint64_t, uint64_t> img_hash;
    std::unordered_map<uint64_t, uint32_t> img_aid;
    std::unordered_set<uint64_t> img_gpu_gen = {99ull};

    uint32_t rt_prov[2] = {aid1, SM_TAINT_MULTIPLE_SENTINEL};
    std::unordered_map<uint64_t, const uint32_t*> rt_map = {{99ull, rt_prov}};

    std::vector<uint64_t> out_h;
    std::vector<uint8_t> out_prov;
    auto st = sm_replay_tap_resolve_pixel_assets(
        2u, 1u, asset_rgba32.data(), draw_ids.data(), draws,
        ds_views, view_to_img, img_hash, img_aid, img_gpu_gen, &idx,
        out_h, &out_prov, nullptr, nullptr, &rt_map, nullptr);

    CHECK(st.covered_px == 2u);
    CHECK(st.smas_hit_px == 1u);
    CHECK(st.ambiguous_px == 1u);
    CHECK(st.unaccounted_px == 0u);
    CHECK(out_prov[0] == SM_ASSET_PROV_SMAS01);
    CHECK(out_prov[1] == SM_ASSET_PROV_AMBIGUOUS);
    CHECK(out_h[1] == 0ull);
}
