#pragma once
// Bounded-memory background CPU writer thread for Tap outputs (P0-07 / P2-03).
// Decouples filesystem I/O (PPM, binary planes, JSONL legends, manifests) from the GPU replay loop,
// writes atomically (.tmp -> rename), and propagates every I/O failure fail-closed via error_count().

#include "smrast/tap/exr_writer.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace smrast::tap {

class AsyncTapWriter {
public:
    AsyncTapWriter() = default;
    ~AsyncTapWriter();

    AsyncTapWriter(const AsyncTapWriter&) = delete;
    AsyncTapWriter& operator=(const AsyncTapWriter&) = delete;

    // Start background worker thread pool (idempotent).
    // num_workers: 1 = single worker (default for backwards compatibility), 0 = auto (2..24), >1 = explicit count.
    void start(size_t max_queued_bytes = (256ull << 20), uint32_t num_workers = 1u);

    // Wait for all queued jobs to complete; returns true iff zero write errors occurred.
    bool flush_and_check();

    // Flush remaining jobs and join worker thread (idempotent).
    void stop();

    // Enqueue atomic binary file write (prefix header + payload).
    void enqueue_atomic_binary(std::string path, std::vector<uint8_t> header, std::vector<uint8_t> payload);

    // Enqueue atomic text/JSON file write.
    void enqueue_atomic_text(std::string path, std::string text);

    // Enqueue raw pixel buffer -> RGB8 P6 PPM conversion + atomic write (vk_format numeric value).
    void enqueue_ppm_from_rgba(std::string path, uint32_t w, uint32_t h, uint32_t vk_format,
                               std::vector<uint8_t> raw_pixels);

    // Enqueue 64-bit entity/asset hash buffer -> false-color PPM conversion + atomic write.
    void enqueue_entity_ppm(std::string path, uint32_t w, uint32_t h, std::vector<uint64_t> hashes);

    // Enqueue 8-bit provenance tag buffer -> false-color PPM conversion + atomic write.
    void enqueue_prov_ppm(std::string path, uint32_t w, uint32_t h, std::vector<uint8_t> prov);

    // Enqueue a bounded custom file-writing callback serialized per target path.
    void enqueue_custom(std::string path, size_t accounted_bytes,
                        std::function<bool(std::string& err_out, uint64_t& bytes_out)> fn);

    // Enqueue a bounded multi-file custom task serialized per target path; receives current recommended EXR threads.
    void enqueue_custom_task(std::string path, size_t accounted_bytes,
                             std::function<bool(uint32_t exr_threads, std::string& err_out,
                                                uint64_t& files_out, uint64_t& bytes_out)> fn);

    // Frame-level atomic transaction (N14): all data_jobs execute & rename BEFORE commit_job (manifest.json).
    // If ANY data_job fails, every plane already published by this transaction is rolled back (unlinked)
    // and commit_job is NOT executed, guaranteeing no dangling/incomplete manifest.json is ever published.
    enum class JobKind : uint8_t {
        AtomicBinary     = 0,
        AtomicText       = 1,
        RgbaToPpm        = 2,
        EntityToPpm      = 3,
        ProvToPpm        = 4,
        FrameTransaction = 5,
        EncodeExr        = 6,
        Custom           = 7,
        CustomTask       = 8,
    };

    struct Job {
        JobKind kind = JobKind::AtomicBinary;
        std::string path;
        std::vector<uint8_t> header;
        std::vector<uint8_t> payload;
        std::vector<uint64_t> hashes;
        std::string text;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t vk_format = 0;
        size_t accounted_bytes = 0;
        // Populated only when kind == JobKind::EncodeExr
        std::vector<ExrPart> exr_parts;
        // Populated only when kind == JobKind::FrameTransaction
        std::vector<Job> tx_planes;
        std::vector<Job> tx_commit; // 0 or 1 commit file (e.g. manifest.json)
        // Populated only when kind == JobKind::Custom
        std::function<bool(std::string& err_out, uint64_t& bytes_out)> custom_fn;
        // Populated only when kind == JobKind::CustomTask
        std::function<bool(uint32_t exr_threads, std::string& err_out,
                           uint64_t& files_out, uint64_t& bytes_out)> custom_task_fn;
    };

    static Job make_atomic_binary_job(std::string path, std::vector<uint8_t> header, std::vector<uint8_t> payload);
    static Job make_atomic_text_job(std::string path, std::string text);
    static Job make_entity_ppm_job(std::string path, uint32_t w, uint32_t h, std::vector<uint64_t> hashes);
    static Job make_prov_ppm_job(std::string path, uint32_t w, uint32_t h, std::vector<uint8_t> prov);
    static Job make_encode_exr_job(std::string path, std::vector<ExrPart> parts);
    void enqueue_frame_transaction(std::vector<Job> data_jobs, Job commit_job);

    // Execute a two-phase atomic FrameTransaction inline on the caller thread (deadlock-free inside worker tasks).
    // Does not acquire mtx_ or update AsyncTapWriter aggregate counters (files/bytes/error_count).
    bool run_frame_transaction_inline(std::vector<Job> data_jobs, Job commit_job,
                                      uint32_t exr_threads, std::string& err_out,
                                      uint64_t& files_out, uint64_t& bytes_out);

    // Allocate a unique monotonically increasing sequence number for atomic temp filenames.
    uint64_t next_seq() noexcept { return alloc_seq(); }

    // Recommended per-EXR scanline thread count based on live worker pool concurrency (0 = single-worker/stopped auto).
    uint32_t recommended_exr_threads() const noexcept;

    uint64_t files_written() const noexcept { return files_written_.load(std::memory_order_acquire); }
    uint64_t bytes_written() const noexcept { return bytes_written_.load(std::memory_order_acquire); }
    uint64_t error_count() const noexcept { return error_count_.load(std::memory_order_acquire); }
    uint64_t peak_queued_bytes() const noexcept { return peak_queued_bytes_.load(std::memory_order_acquire); }
    uint64_t throttle_waits() const noexcept { return throttle_waits_.load(std::memory_order_acquire); }
    uint64_t throttle_wait_ns() const noexcept { return throttle_wait_ns_.load(std::memory_order_acquire); }
    size_t max_queued_bytes() const noexcept { return max_queued_bytes_atomic_.load(std::memory_order_acquire); }
    uint32_t worker_count() const noexcept { return worker_count_atomic_.load(std::memory_order_acquire); }
    size_t queued_bytes() const noexcept;
    std::string last_error() const;

private:
    struct LeafBatch {
        size_t num_chunks = 0u;
        uint32_t max_workers = 0u;
        size_t next_chunk = 0u;
        uint32_t active_workers = 0u;
        size_t done_chunks = 0u;
        bool finished = false;
        ExrLeafTaskFn task_fn = nullptr;
        void* task_ctx = nullptr;
        std::condition_variable done_cv;
    };
    void enqueue_job(Job&& job);
    void worker_loop();
    void run_leaf_batch(size_t num_chunks, uint32_t max_workers, ExrLeafTaskFn task_fn, void* task_ctx);
    static void leaf_batch_runner_thunk(void* ctx, size_t num_chunks, uint32_t max_workers,
                                        ExrLeafTaskFn task_fn, void* task_ctx);
    bool claim_leaf_chunk_locked(LeafBatch* preferred, LeafBatch*& out_b, size_t& out_ci);
    void finish_leaf_chunk_locked(LeafBatch* b);
    uint64_t alloc_seq() noexcept { return next_seq_.fetch_add(1u, std::memory_order_relaxed) + 1u; }
    size_t find_ready_job_locked() const;
    bool execute_job(const Job& job, const std::string& target_path, bool direct_stage,
                     uint32_t exr_threads, std::string& err_out, uint64_t& files_out, uint64_t& bytes_out);

    mutable std::mutex mtx_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_space_;
    std::condition_variable cv_drained_;
    std::deque<Job> queue_;
    std::deque<LeafBatch*> leaf_queue_;
    std::unordered_set<std::string> active_paths_;
    size_t queued_bytes_ = 0;
    size_t in_flight_bytes_ = 0;
    size_t max_queued_bytes_ = (256ull << 20);
    size_t in_flight_ = 0;
    bool running_ = false;
    bool stop_requested_ = false;
    std::vector<std::thread> workers_;

    std::atomic<uint64_t> next_seq_{0};
    std::atomic<uint64_t> files_written_{0};
    std::atomic<uint64_t> bytes_written_{0};
    std::atomic<uint64_t> error_count_{0};
    std::atomic<uint64_t> peak_queued_bytes_{0};
    std::atomic<uint64_t> throttle_waits_{0};
    std::atomic<uint64_t> throttle_wait_ns_{0};
    std::atomic<size_t> max_queued_bytes_atomic_{256ull << 20};
    std::atomic<uint32_t> worker_count_atomic_{0};
    std::atomic<uint32_t> pending_and_inflight_atomic_{0};
    mutable std::mutex err_mtx_;
    std::string last_error_;
};

// Atomic file write helper (.tmp.<pid>.<seq> -> rename) used by AsyncTapWriter and direct callers.
bool write_file_atomic(const std::string& path,
                       const uint8_t* p0, size_t n0,
                       const uint8_t* p1, size_t n1,
                       uint64_t seq,
                       std::string& err_out);

// Convert raw RGBA/BGRA/A2B10G10R10/A2R10G10B10/RGBA16F pixels to P6 RGB8 PPM and write atomically (zero caller copy).
bool write_rgba_ppm_atomic(const std::string& path,
                           uint32_t w, uint32_t h, uint32_t vk_format,
                           const uint8_t* raw_pixels, size_t raw_bytes,
                           uint64_t seq,
                           uint64_t& bytes_out,
                           std::string& err_out);

} // namespace smrast::tap
