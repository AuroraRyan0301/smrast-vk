// smrast_trace_graph — Read-Only Canonical Multi-Queue Sync IR Diagnostic CLI (P0-05).
// Inspects raw or compiled .smcl traces before GPU submission to expose exact cross-frame
// async-compute dependencies, missing producers, cycles, physical-queue alias hazards, and
// minimal target-frame backward closures.

#include "smrast/sync/sync_graph.h"
#include "smrast/trace/trace_scanner.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <trace_dir> [--hw-queues 1..4] [--target-frame N] [--check-single-queue]\n", argv[0]);
        return 1;
    }
    const std::string trace_dir = argv[1];
    uint32_t hw_queues = 4u;
    uint64_t target_frame = 0ull;
    bool check_sq = false;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--hw-queues") == 0 && i + 1 < argc) {
            hw_queues = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--target-frame") == 0 && i + 1 < argc) {
            target_frame = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--check-single-queue") == 0) {
            check_sq = true;
        }
    }

    smrast::sync::SyncGraph graph;
    smrast::trace::TraceScanSummary sum{};
    if (!smrast::trace::scan_trace_dir_to_sync_graph(trace_dir, graph, sum)) {
        std::fprintf(stderr, "[smrast_trace_graph] SCAN FAILED: %s (decode_errors=%llu)\n",
                     sum.error_detail.c_str(), (unsigned long long)sum.decode_errors);
        return 2;
    }

    smrast::sync::PhysicalQueueTopology topo{};
    topo.num_hw_queues = hw_queues;
    auto plan = graph.solve(topo);

    std::printf("[smrast_trace_graph] Trace: %s\n", trace_dir.c_str());
    std::printf("  Scanned: frames=%llu (init=%llu gops=%llu raw_frames=%llu) records=%llu\n",
                (unsigned long long)sum.frames_scanned, (unsigned long long)sum.init_files,
                (unsigned long long)sum.gop_files, (unsigned long long)sum.frame_files,
                (unsigned long long)sum.total_records);
    std::printf("  Nodes: total=%zu (mq=%llu mq_v2=%llu sq=%llu sparse=%llu host_sig=%llu) sems=%llu queues=%llu\n",
                graph.nodes().size(),
                (unsigned long long)sum.mq_submits, (unsigned long long)sum.mq_v2_submits,
                (unsigned long long)sum.sq_submits, (unsigned long long)sum.sparse_mq_submits,
                (unsigned long long)sum.host_signals, (unsigned long long)sum.semaphores_created,
                (unsigned long long)sum.queues_registered);
    std::printf("  Sync Plan (hw_queues=%u): ok=%d scheduled=%zu/%zu cross_frame_future_waits=%llu max_future_frame_delta=%llu tl_ops=%llu bin_ops=%llu\n",
                hw_queues, (int)plan.ok, plan.schedule.size(), graph.nodes().size(),
                (unsigned long long)plan.cross_frame_future_waits,
                (unsigned long long)plan.max_future_frame_delta,
                (unsigned long long)plan.timeline_ops_seen, (unsigned long long)plan.binary_ops_seen);

    if (!plan.diagnostics.empty()) {
        std::printf("  Diagnostics (%zu):\n", plan.diagnostics.size());
        size_t lim = std::min<size_t>(plan.diagnostics.size(), 25u);
        for (size_t i = 0; i < lim; ++i) {
            const auto& d = plan.diagnostics[i];
            std::printf("    [%zu] kind=%u frame=%llu node=%llu lq=0x%llx pq=%u: %s\n",
                        i, (unsigned)d.kind, (unsigned long long)d.frame_id,
                        (unsigned long long)d.node_id, (unsigned long long)d.logical_queue_id,
                        d.physical_queue, d.detail.c_str());
        }
    }

    if (check_sq) {
        auto sq = graph.plan_single_queue();
        size_t barriers = 0;
        for (const auto& s : sq.schedule) if (s.need_memory_barrier_before) barriers++;
        std::printf("  Single-Queue Flattening Proof: ok=%d scheduled=%zu barriers_required=%zu diags=%zu\n",
                    (int)sq.ok, sq.schedule.size(), barriers, sq.diagnostics.size());
    }

    auto cap_deadlocks = graph.check_capture_order_deadlocks(topo);
    std::printf("  Capture-Order Physical Alias Deadlocks (hw_queues=%u): %zu\n",
                hw_queues, cap_deadlocks.size());
    for (size_t i = 0; i < std::min<size_t>(cap_deadlocks.size(), 10u); ++i) {
        std::printf("    [alias %zu] %s\n", i, cap_deadlocks[i].detail.c_str());
    }

    if (target_frame > 0ull) {
        auto cl = graph.closure_for_target_frame(target_frame);
        uint64_t max_pulled_frame = 0;
        for (uint64_t nid : cl) {
            if (nid > 0 && nid <= graph.nodes().size()) {
                // Find exact max frame in closure
            }
        }
        std::unordered_map<uint64_t, uint64_t> nid_to_fid;
        for (const auto& n : graph.nodes()) nid_to_fid[n.node_id] = n.frame_id;
        for (uint64_t nid : cl) {
            auto it = nid_to_fid.find(nid);
            if (it != nid_to_fid.end() && it->second > max_pulled_frame) max_pulled_frame = it->second;
        }
        std::printf("  Backward Closure(target_frame=%llu): nodes=%zu max_required_frame=%llu (future_extension=%llu frames)\n",
                    (unsigned long long)target_frame, cl.size(), (unsigned long long)max_pulled_frame,
                    (unsigned long long)(max_pulled_frame > target_frame ? (max_pulled_frame - target_frame) : 0ull));
    }

    return plan.ok ? 0 : 3;
}
