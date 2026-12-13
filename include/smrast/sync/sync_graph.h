#pragma once
// Canonical Synchronization IR, Physical Queue Topology Solver & Diagnostic Engine (P0-05 / P0-06).
// Zero Vulkan runtime dependency: shared verbatim by smrast_replay, smrast_trace_compile,
// smrast_trace_graph, and GPU-free synthetic MQ01-MQ14 unit tests.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace smrast::sync {

struct ObjectKey {
    uint64_t handle = 0;
    uint32_t generation = 0;
    bool operator==(const ObjectKey& o) const noexcept {
        return handle == o.handle && generation == o.generation;
    }
    bool operator!=(const ObjectKey& o) const noexcept { return !(*this == o); }
};

struct ObjectKeyHash {
    size_t operator()(const ObjectKey& k) const noexcept {
        return static_cast<size_t>(k.handle ^ (static_cast<uint64_t>(k.generation) * 0x9E3779B97F4A7C15ull));
    }
};

struct QueueKey {
    uint64_t queue_id = 0;
    uint32_t family = 0;
    uint32_t index = 0;
    uint32_t create_flags = 0;
    uint32_t qfam_flags = 0;
    uint8_t  compat_slot = 0;
};

struct SemaphoreOp {
    ObjectKey sem{};
    bool      is_timeline = true;
    uint64_t  value = 0;
    uint64_t  stage_mask = 0;
};

enum class NodeKind : uint8_t {
    ApplicationSubmit = 0,
    BindSparse        = 1,
    HostSignal        = 2,
    Upload            = 3,
    TapCapture        = 4,
    TapReadback       = 5,
    ResourceRetire    = 6,
    AcquireImage      = 7,
    Present           = 8,
};

struct SubmitNode {
    uint64_t node_id = 0;
    uint64_t frame_id = 0;
    uint64_t capture_seq = 0;
    uint64_t logical_queue_id = 0;
    uint64_t queue_seq = 0;
    uint8_t  compat_slot = 0;
    NodeKind kind = NodeKind::ApplicationSubmit;
    int32_t  commit_result = 0; // 0 = VK_SUCCESS (or legacy committed), non-zero = failed driver submit
    bool     has_explicit_commit = false;
    std::vector<SemaphoreOp> waits;
    std::vector<SemaphoreOp> signals;
};

struct PhysicalQueueTopology {
    uint32_t num_hw_queues = 4u;
    bool     dedicated_upload_queue = true;
    std::unordered_map<uint64_t, uint32_t> logical_to_physical;
    // Map logical queue (queue_id, compat_slot, kind) -> physical queue index [0, num_hw_queues).
    uint32_t map_physical(uint64_t logical_queue_id, uint8_t compat_slot, NodeKind kind) const noexcept;
};

enum class DiagnosticKind : uint8_t {
    None                 = 0,
    MissingProducer      = 1,
    Cycle                = 2,
    PhysicalAliasDeadlock = 3,
    BinaryDoubleConsume  = 4,
    FailedDriverSubmit   = 5,
};

struct SyncDiagnostic {
    DiagnosticKind kind = DiagnosticKind::None;
    uint64_t node_id = 0;
    uint64_t frame_id = 0;
    uint64_t logical_queue_id = 0;
    uint32_t physical_queue = 0;
    ObjectKey sem{};
    uint64_t wait_value = 0;
    uint64_t max_known_signal = 0;
    std::string detail;
};

struct ScheduledStep {
    uint64_t node_id = 0;
    uint32_t physical_queue = 0;
    bool     need_memory_barrier_before = false; // true when collapsed cross-queue semaphore edge requires barrier
};

struct SyncPlanResult {
    bool ok = false;
    std::vector<ScheduledStep> schedule; // deterministic topologically valid submission order
    std::vector<SyncDiagnostic> diagnostics;
    uint64_t cross_frame_future_waits = 0;
    uint64_t max_future_frame_delta = 0;
    uint64_t skipped_failed_submits = 0;
    uint64_t binary_ops_seen = 0;
    uint64_t timeline_ops_seen = 0;
};

// Per-physical-queue completion frontier (replaces ad-hoc lane_resolved_val for lifetime retirement).
struct QueueTicket {
    uint32_t physical_queue = 0;
    uint64_t sequence = 0;
};

struct CompletionFrontier {
    std::vector<QueueTicket> reqs;
    void add(uint32_t pq, uint64_t seq);
    bool is_satisfied(const std::vector<uint64_t>& completed_per_pq) const noexcept;
};

class SyncGraph {
public:
    void register_queue(const QueueKey& qk);
    ObjectKey create_semaphore(uint64_t handle, bool is_timeline, uint64_t initial_value);
    void destroy_semaphore(uint64_t handle);
    ObjectKey current_semaphore(uint64_t handle, bool fallback_is_timeline = true);

    uint64_t add_node(SubmitNode node);
    void record_submit_commit(uint64_t submit_id, int32_t vk_result);

    const std::vector<SubmitNode>& nodes() const noexcept { return nodes_; }
    const std::unordered_map<uint64_t, QueueKey>& queues() const noexcept { return queues_; }

    // Solve deterministic execution plan under given physical queue topology in O((V + E) log N).
    // Detects missing producers, cycles, binary semaphore double-consume, and physical queue alias deadlocks.
    SyncPlanResult solve(const PhysicalQueueTopology& topo) const;

    // Compute exact backward dependency closure for all submits up to `max_target_frame`
    // (automatically pulls in future-frame producers needed to satisfy wait-before-signal dependencies!).
    std::vector<uint64_t> closure_for_target_frame(uint64_t max_target_frame) const;

    // Verify if the entire graph can be safely flattened to a single physical queue (with exact barriers).
    SyncPlanResult plan_single_queue() const;

    // Detect if naive capture-order submission onto `topo` would suffer a physical-queue alias deadlock
    // (two distinct logical queues mapped onto the same physical queue in inverted dependency order).
    std::vector<SyncDiagnostic> check_capture_order_deadlocks(const PhysicalQueueTopology& topo) const;

private:
    struct SemMeta {
        uint32_t generation = 0;
        bool     is_timeline = true;
        uint64_t initial_value = 0;
        bool     alive = false;
    };

    std::unordered_map<uint64_t, QueueKey> queues_;
    std::unordered_map<uint64_t, SemMeta> sem_meta_;
    std::unordered_map<ObjectKey, uint64_t, ObjectKeyHash> sem_initial_values_;
    std::unordered_map<ObjectKey, bool, ObjectKeyHash> sem_is_timeline_by_key_;
    std::unordered_map<uint64_t, uint64_t> queue_next_seq_;
    std::unordered_map<uint64_t, size_t> submit_id_to_idx_;
    std::vector<SubmitNode> nodes_;
    uint64_t next_capture_seq_ = 1ull;
};

} // namespace smrast::sync
