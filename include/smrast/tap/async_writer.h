#pragma once
// Bounded-memory background CPU writer thread for Tap outputs (P0-07 / P2-03).
// Decouples filesystem I/O (PPM, binary planes, JSONL legends, manifests) from the GPU replay loop,
// writes atomically (.tmp -> rename), and propagates every I/O failure fail-closed via error_count().

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace smrast::tap {

class AsyncTapWriter {
public:
    AsyncTapWriter() = default;
    ~AsyncTapWriter();

    AsyncTapWriter(const AsyncTapWriter&) = delete;
    AsyncTapWriter& operator=(const AsyncTapWriter&) = delete;

    // Start background worker thread (idempotent).
    void start(size_t max_queued_bytes = (256ull << 20));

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

    uint64_t files_written() const noexcept { return files_written_.load(std::memory_order_acquire); }
    uint64_t bytes_written() const noexcept { return bytes_written_.load(std::memory_order_acquire); }
    uint64_t error_count() const noexcept { return error_count_.load(std::memory_order_acquire); }
    std::string last_error() const;

private:
    enum class JobKind : uint8_t {
        AtomicBinary = 0,
        AtomicText   = 1,
        RgbaToPpm    = 2,
        EntityToPpm  = 3,
        ProvToPpm    = 4,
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
    };

    void enqueue_job(Job&& job);
    void worker_loop();
    bool execute_job(const Job& job, uint64_t seq, std::string& err_out, uint64_t& bytes_out);

    mutable std::mutex mtx_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_space_;
    std::condition_variable cv_drained_;
    std::deque<Job> queue_;
    size_t queued_bytes_ = 0;
    size_t max_queued_bytes_ = (256ull << 20);
    size_t in_flight_ = 0;
    bool running_ = false;
    bool stop_requested_ = false;
    std::thread worker_;

    std::atomic<uint64_t> files_written_{0};
    std::atomic<uint64_t> bytes_written_{0};
    std::atomic<uint64_t> error_count_{0};
    mutable std::mutex err_mtx_;
    std::string last_error_;
};

// Atomic file write helper (.tmp.<pid>.<seq> -> rename) used by AsyncTapWriter and direct callers.
bool write_file_atomic(const std::string& path,
                       const uint8_t* p0, size_t n0,
                       const uint8_t* p1, size_t n1,
                       uint64_t seq,
                       std::string& err_out);

} // namespace smrast::tap
