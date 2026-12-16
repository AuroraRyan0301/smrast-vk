#include "smrast/tap/async_writer.h"
#include "smrast/common/host_quota.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

namespace smrast::tap {

namespace {

static inline float half_to_float(uint16_t h) noexcept {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= ~0x400u;
            f = s | ((e + 113u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint8_t float_to_srgb8(float v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    float s = (v <= 0.0031308f) ? (v * 12.92f) : (1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f);
    int iv = (int)(s * 255.0f + 0.5f);
    return (uint8_t)(iv < 0 ? 0 : (iv > 255 ? 255 : iv));
}

static inline void hash_to_rgb(uint64_t h, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    if (h == 0ull) { r = g = b = 0u; return; }
    uint64_t x = h * 0x9E3779B97F4A7C15ull;
    x ^= (x >> 30); x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27); x *= 0x94D049BB133111EBull;
    x ^= (x >> 31);
    r = (uint8_t)(48u + ((x >>  0) & 0xBFu));
    g = (uint8_t)(48u + ((x >>  8) & 0xBFu));
    b = (uint8_t)(48u + ((x >> 16) & 0xBFu));
}

static inline void prov_to_rgb(uint8_t p, uint8_t& r, uint8_t& g, uint8_t& b) noexcept {
    switch (p) {
        case 1: r = 36;  g = 210; b = 80;  break; // SMAS hit (green)
        case 2: r = 240; g = 210; b = 40;  break; // Static hash (yellow)
        case 3: r = 60;  g = 150; b = 250; break; // GPU RT (blue)
        case 4: r = 240; g = 45;  b = 45;  break; // Unaccounted (red)
        default: r = 0;  g = 0;   b = 0;   break;
    }
}

} // namespace

namespace {

bool write_file_direct(const std::string& dst,
                       const uint8_t* p0, size_t n0,
                       const uint8_t* p1, size_t n1,
                       std::string& err_out) {
    FILE* f = std::fopen(dst.c_str(), "wb");
    if (!f) {
        err_out = "fopen(" + dst + ") failed: " + std::strerror(errno);
        return false;
    }
    bool ok = true;
    if (n0 > 0u && p0) {
        if (std::fwrite(p0, 1, n0, f) != n0) {
            ok = false;
            err_out = "fwrite(part0, " + dst + ") short write: " + std::strerror(errno);
        }
    }
    if (ok && n1 > 0u && p1) {
        if (std::fwrite(p1, 1, n1, f) != n1) {
            ok = false;
            err_out = "fwrite(part1, " + dst + ") short write: " + std::strerror(errno);
        }
    }
    if (ok && std::fflush(f) != 0) {
        ok = false;
        err_out = "fflush(" + dst + ") failed: " + std::strerror(errno);
    }
    if (std::fclose(f) != 0 && ok) {
        ok = false;
        err_out = "fclose(" + dst + ") failed: " + std::strerror(errno);
    }
    if (!ok) {
        std::remove(dst.c_str());
        return false;
    }
    return true;
}

template <typename Fn>
void visit_job_paths(const AsyncTapWriter::Job& j, Fn&& fn) {
    if (j.kind == AsyncTapWriter::JobKind::FrameTransaction) {
        for (const auto& pj : j.tx_planes) {
            if (!pj.path.empty()) fn(pj.path);
        }
        for (const auto& cj : j.tx_commit) {
            if (!cj.path.empty()) fn(cj.path);
        }
    } else if (!j.path.empty()) {
        fn(j.path);
    }
}

} // namespace

bool write_file_atomic(const std::string& path,
                       const uint8_t* p0, size_t n0,
                       const uint8_t* p1, size_t n1,
                       uint64_t seq,
                       std::string& err_out) {
    char suffix[64];
    std::snprintf(suffix, sizeof(suffix), ".tmp.%d.%llu", (int)getpid(), (unsigned long long)seq);
    const std::string tmp = path + suffix;
    if (!write_file_direct(tmp, p0, n0, p1, n1, err_out)) {
        return false;
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        err_out = "rename(" + tmp + " -> " + path + ") failed: " + std::strerror(errno);
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

AsyncTapWriter::~AsyncTapWriter() {
    stop();
}

void AsyncTapWriter::start(size_t max_queued_bytes, uint32_t num_workers) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (running_) return;
    max_queued_bytes_ = std::max<size_t>(max_queued_bytes, 64ull << 10); // allow small quotas in tests (min 64 KiB)
    max_queued_bytes_atomic_.store(max_queued_bytes_, std::memory_order_release);
    uint32_t n = num_workers;
    if (n == 0u) {
        const uint32_t eff = smrast::common::cached_host_quota().effective_cpus;
        n = std::clamp(eff > 1u ? (eff / 2u) : 1u, 1u, 16u);
    }
    stop_requested_ = false;
    running_ = true;
    worker_count_atomic_.store(n, std::memory_order_release);
    workers_.clear();
    workers_.reserve(n);
    for (uint32_t i = 0u; i < n; ++i) {
        workers_.emplace_back(&AsyncTapWriter::worker_loop, this);
    }
}

size_t AsyncTapWriter::queued_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mtx_);
    return queued_bytes_ + in_flight_bytes_;
}

void AsyncTapWriter::stop() {
    std::vector<std::thread> to_join;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!running_) return;
        stop_requested_ = true;
        to_join.swap(workers_);
    }
    cv_not_empty_.notify_all();
    cv_space_.notify_all();
    for (auto& th : to_join) {
        if (th.joinable()) th.join();
    }
    {
        std::lock_guard<std::mutex> lk(mtx_);
        running_ = false;
        stop_requested_ = false;
        worker_count_atomic_.store(0u, std::memory_order_release);
    }
}

bool AsyncTapWriter::flush_and_check() {
    std::unique_lock<std::mutex> lk(mtx_);
    if (running_) {
        cv_drained_.wait(lk, [&]() { return queue_.empty() && in_flight_ == 0u; });
    }
    return error_count_.load(std::memory_order_acquire) == 0u;
}

std::string AsyncTapWriter::last_error() const {
    std::lock_guard<std::mutex> lk(err_mtx_);
    return last_error_;
}

void AsyncTapWriter::enqueue_job(Job&& job) {
    std::unique_lock<std::mutex> lk(mtx_);
    if (!running_) {
        // Fallback synchronous execution if caller did not explicitly call start()
        lk.unlock();
        std::string err;
        uint64_t fw = 0, bw = 0;
        if (execute_job(job, job.path, /*direct_stage=*/false, /*exr_threads=*/0u, err, fw, bw)) {
            files_written_.fetch_add(fw, std::memory_order_release);
            bytes_written_.fetch_add(bw, std::memory_order_release);
        } else {
            error_count_.fetch_add(1u, std::memory_order_release);
            std::lock_guard<std::mutex> elk(err_mtx_);
            last_error_ = err;
            std::fprintf(stderr, "[AsyncTapWriter] ERROR: %s\n", err.c_str());
        }
        return;
    }
    const size_t sz = job.accounted_bytes;
    auto total_resident = [&]() noexcept { return queued_bytes_ + in_flight_bytes_; };
    if (!stop_requested_ && total_resident() > 0u && (total_resident() + sz > max_queued_bytes_)) {
        throttle_waits_.fetch_add(1u, std::memory_order_relaxed);
        const auto tw0 = std::chrono::steady_clock::now();
        cv_space_.wait(lk, [&]() {
            return stop_requested_ || total_resident() == 0u || (total_resident() + sz <= max_queued_bytes_);
        });
        const auto tw_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - tw0).count();
        if (tw_ns > 0) throttle_wait_ns_.fetch_add(static_cast<uint64_t>(tw_ns), std::memory_order_relaxed);
    }
    if (stop_requested_) return;
    queued_bytes_ += sz;
    const uint64_t resident_now = static_cast<uint64_t>(queued_bytes_ + in_flight_bytes_);
    uint64_t cur_peak = peak_queued_bytes_.load(std::memory_order_relaxed);
    while (resident_now > cur_peak &&
           !peak_queued_bytes_.compare_exchange_weak(cur_peak, resident_now, std::memory_order_relaxed)) {
    }
    pending_and_inflight_atomic_.fetch_add(1u, std::memory_order_relaxed);
    queue_.push_back(std::move(job));
    lk.unlock();
    cv_not_empty_.notify_one();
}

AsyncTapWriter::Job AsyncTapWriter::make_atomic_binary_job(std::string path, std::vector<uint8_t> header, std::vector<uint8_t> payload) {
    Job j{};
    j.kind = JobKind::AtomicBinary;
    j.path = std::move(path);
    j.accounted_bytes = header.size() + payload.size() + 64u;
    j.header = std::move(header);
    j.payload = std::move(payload);
    return j;
}

AsyncTapWriter::Job AsyncTapWriter::make_atomic_text_job(std::string path, std::string text) {
    Job j{};
    j.kind = JobKind::AtomicText;
    j.path = std::move(path);
    j.accounted_bytes = text.size() + 64u;
    j.text = std::move(text);
    return j;
}

AsyncTapWriter::Job AsyncTapWriter::make_entity_ppm_job(std::string path, uint32_t w, uint32_t h, std::vector<uint64_t> hashes) {
    Job j{};
    j.kind = JobKind::EntityToPpm;
    j.path = std::move(path);
    j.w = w;
    j.h = h;
    j.accounted_bytes = hashes.size() * sizeof(uint64_t) + 64u;
    j.hashes = std::move(hashes);
    return j;
}

AsyncTapWriter::Job AsyncTapWriter::make_prov_ppm_job(std::string path, uint32_t w, uint32_t h, std::vector<uint8_t> prov) {
    Job j{};
    j.kind = JobKind::ProvToPpm;
    j.path = std::move(path);
    j.w = w;
    j.h = h;
    j.accounted_bytes = prov.size() + 64u;
    j.payload = std::move(prov);
    return j;
}

AsyncTapWriter::Job AsyncTapWriter::make_encode_exr_job(std::string path, std::vector<ExrPart> parts) {
    Job j{};
    j.kind = JobKind::EncodeExr;
    j.path = std::move(path);
    size_t total = 256u;
    for (const auto& p : parts) {
        for (const auto& c : p.channels) total += c.data.size();
        for (const auto& kv : p.string_attrs) total += kv.first.size() + kv.second.size();
    }
    j.accounted_bytes = total;
    j.exr_parts = std::move(parts);
    return j;
}

void AsyncTapWriter::enqueue_frame_transaction(std::vector<Job> data_jobs, Job commit_job) {
    Job tx{};
    tx.kind = JobKind::FrameTransaction;
    tx.path = commit_job.path;
    size_t total_b = commit_job.accounted_bytes + 64u;
    for (const auto& dj : data_jobs) total_b += dj.accounted_bytes;
    tx.accounted_bytes = total_b;
    tx.tx_planes = std::move(data_jobs);
    tx.tx_commit.push_back(std::move(commit_job));
    enqueue_job(std::move(tx));
}

void AsyncTapWriter::enqueue_atomic_binary(std::string path, std::vector<uint8_t> header, std::vector<uint8_t> payload) {
    enqueue_job(make_atomic_binary_job(std::move(path), std::move(header), std::move(payload)));
}

void AsyncTapWriter::enqueue_atomic_text(std::string path, std::string text) {
    enqueue_job(make_atomic_text_job(std::move(path), std::move(text)));
}

void AsyncTapWriter::enqueue_ppm_from_rgba(std::string path, uint32_t w, uint32_t h, uint32_t vk_format,
                                           std::vector<uint8_t> raw_pixels) {
    Job j{};
    j.kind = JobKind::RgbaToPpm;
    j.path = std::move(path);
    j.w = w;
    j.h = h;
    j.vk_format = vk_format;
    j.accounted_bytes = raw_pixels.size() + 64u;
    j.payload = std::move(raw_pixels);
    enqueue_job(std::move(j));
}

void AsyncTapWriter::enqueue_entity_ppm(std::string path, uint32_t w, uint32_t h, std::vector<uint64_t> hashes) {
    enqueue_job(make_entity_ppm_job(std::move(path), w, h, std::move(hashes)));
}

void AsyncTapWriter::enqueue_prov_ppm(std::string path, uint32_t w, uint32_t h, std::vector<uint8_t> prov) {
    enqueue_job(make_prov_ppm_job(std::move(path), w, h, std::move(prov)));
}

void AsyncTapWriter::enqueue_custom(std::string path, size_t accounted_bytes,
                                    std::function<bool(std::string& err_out, uint64_t& bytes_out)> fn) {
    Job j{};
    j.kind = JobKind::Custom;
    j.path = std::move(path);
    j.accounted_bytes = accounted_bytes + 64u;
    j.custom_fn = std::move(fn);
    enqueue_job(std::move(j));
}

void AsyncTapWriter::enqueue_custom_task(
    std::string path, size_t accounted_bytes,
    std::function<bool(uint32_t exr_threads, std::string& err_out,
                       uint64_t& files_out, uint64_t& bytes_out)> fn) {
    Job j{};
    j.kind = JobKind::CustomTask;
    j.path = std::move(path);
    j.accounted_bytes = accounted_bytes + 64u;
    j.custom_task_fn = std::move(fn);
    enqueue_job(std::move(j));
}

uint32_t AsyncTapWriter::recommended_exr_threads() const noexcept {
    const uint32_t nw = worker_count_atomic_.load(std::memory_order_relaxed);
    if (nw <= 1u) return 0u;
    const uint32_t active = std::max<uint32_t>(1u, pending_and_inflight_atomic_.load(std::memory_order_relaxed));
    return std::clamp<uint32_t>(nw / active, 1u, 8u);
}

bool AsyncTapWriter::run_frame_transaction_inline(std::vector<Job> data_jobs, Job commit_job,
                                                  uint32_t exr_threads, std::string& err_out,
                                                  uint64_t& files_out, uint64_t& bytes_out) {
    Job tx{};
    tx.kind = JobKind::FrameTransaction;
    tx.path = commit_job.path;
    tx.tx_planes = std::move(data_jobs);
    tx.tx_commit.push_back(std::move(commit_job));
    return execute_job(tx, tx.path, /*direct_stage=*/false, exr_threads, err_out, files_out, bytes_out);
}

size_t AsyncTapWriter::find_ready_job_locked() const {
    if (queue_.empty()) return 0u;
    if (active_paths_.empty()) return 0u;
    // Preserve strict per-path FIFO ordering across both single-file jobs and multi-file FrameTransactions.
    std::unordered_set<std::string> blocked;
    for (size_t i = 0u; i < queue_.size(); ++i) {
        bool conflict = false;
        visit_job_paths(queue_[i], [&](const std::string& p) {
            if (!conflict && (active_paths_.count(p) != 0u || blocked.count(p) != 0u)) {
                conflict = true;
            }
        });
        if (!conflict) return i;
        visit_job_paths(queue_[i], [&](const std::string& p) { blocked.insert(p); });
    }
    return queue_.size();
}

bool AsyncTapWriter::execute_job(const Job& job, const std::string& target_path, bool direct_stage,
                                 uint32_t exr_threads, std::string& err_out, uint64_t& files_out, uint64_t& bytes_out) {
    files_out = 0u;
    bytes_out = 0u;
    auto write_out = [&](const uint8_t* p0, size_t n0, const uint8_t* p1, size_t n1) -> bool {
        if (direct_stage) {
            return write_file_direct(target_path, p0, n0, p1, n1, err_out);
        }
        return write_file_atomic(target_path, p0, n0, p1, n1, alloc_seq(), err_out);
    };
    switch (job.kind) {
        case JobKind::AtomicBinary: {
            if (!write_out(job.header.empty() ? nullptr : job.header.data(), job.header.size(),
                           job.payload.empty() ? nullptr : job.payload.data(), job.payload.size())) {
                return false;
            }
            files_out = 1u;
            bytes_out = job.header.size() + job.payload.size();
            return true;
        }
        case JobKind::AtomicText: {
            if (!write_out(reinterpret_cast<const uint8_t*>(job.text.data()), job.text.size(),
                           nullptr, 0u)) {
                return false;
            }
            files_out = 1u;
            bytes_out = job.text.size();
            return true;
        }
        case JobKind::RgbaToPpm: {
            const size_t px = (size_t)job.w * (size_t)job.h;
            char hdr[64];
            int hlen = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", job.w, job.h);
            std::vector<uint8_t> rgb;
            const VkFormat fmt = static_cast<VkFormat>(job.vk_format);
            const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
            const bool is_rgba16f = (fmt == VK_FORMAT_R16G16B16A16_SFLOAT);
            const bool is_a2b10 = (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
            const bool is_a2r10 = (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
            if (is_rgba16f && job.payload.size() >= px * 8u) {
                rgb.resize(px * 3u);
                const uint16_t* s = reinterpret_cast<const uint16_t*>(job.payload.data());
                for (size_t i = 0; i < px; ++i) {
                    rgb[i * 3u + 0u] = float_to_srgb8(half_to_float(s[i * 4u + 0u]));
                    rgb[i * 3u + 1u] = float_to_srgb8(half_to_float(s[i * 4u + 1u]));
                    rgb[i * 3u + 2u] = float_to_srgb8(half_to_float(s[i * 4u + 2u]));
                }
            } else if ((is_a2b10 || is_a2r10) && job.payload.size() >= px * 4u) {
                rgb.resize(px * 3u);
                const uint32_t* s = reinterpret_cast<const uint32_t*>(job.payload.data());
                for (size_t i = 0; i < px; ++i) {
                    uint32_t v = s[i];
                    uint32_t c0 = (v >> 0) & 0x3FFu;
                    uint32_t c1 = (v >> 10) & 0x3FFu;
                    uint32_t c2 = (v >> 20) & 0x3FFu;
                    rgb[i * 3u + 0u] = (uint8_t)((is_a2r10 ? c2 : c0) >> 2);
                    rgb[i * 3u + 1u] = (uint8_t)(c1 >> 2);
                    rgb[i * 3u + 2u] = (uint8_t)((is_a2r10 ? c0 : c2) >> 2);
                }
            } else if (job.payload.size() >= px * 4u) {
                rgb.resize(px * 3u);
                const uint8_t* s = job.payload.data();
                for (size_t i = 0; i < px; ++i) {
                    rgb[i * 3u + 0u] = is_bgra ? s[i * 4u + 2u] : s[i * 4u + 0u];
                    rgb[i * 3u + 1u] = s[i * 4u + 1u];
                    rgb[i * 3u + 2u] = is_bgra ? s[i * 4u + 0u] : s[i * 4u + 2u];
                }
            } else {
                rgb.assign(px * 3u, 0u);
            }
            if (!write_out(reinterpret_cast<const uint8_t*>(hdr), (size_t)hlen,
                           rgb.data(), rgb.size())) {
                return false;
            }
            files_out = 1u;
            bytes_out = (size_t)hlen + rgb.size();
            return true;
        }
        case JobKind::EntityToPpm: {
            const size_t px = (size_t)job.w * (size_t)job.h;
            char hdr[64];
            int hlen = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", job.w, job.h);
            std::vector<uint8_t> rgb(px * 3u, 0u);
            const size_t n = std::min(px, job.hashes.size());
            for (size_t i = 0; i < n; ++i) {
                hash_to_rgb(job.hashes[i], rgb[i * 3u + 0u], rgb[i * 3u + 1u], rgb[i * 3u + 2u]);
            }
            if (!write_out(reinterpret_cast<const uint8_t*>(hdr), (size_t)hlen,
                           rgb.data(), rgb.size())) {
                return false;
            }
            files_out = 1u;
            bytes_out = (size_t)hlen + rgb.size();
            return true;
        }
        case JobKind::ProvToPpm: {
            const size_t px = (size_t)job.w * (size_t)job.h;
            char hdr[64];
            int hlen = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", job.w, job.h);
            std::vector<uint8_t> rgb(px * 3u, 0u);
            const size_t n = std::min(px, job.payload.size());
            for (size_t i = 0; i < n; ++i) {
                prov_to_rgb(job.payload[i], rgb[i * 3u + 0u], rgb[i * 3u + 1u], rgb[i * 3u + 2u]);
            }
            if (!write_out(reinterpret_cast<const uint8_t*>(hdr), (size_t)hlen,
                           rgb.data(), rgb.size())) {
                return false;
            }
            files_out = 1u;
            bytes_out = (size_t)hlen + rgb.size();
            return true;
        }
        case JobKind::EncodeExr: {
            thread_local std::vector<uint8_t> exr_bytes;
            exr_bytes.clear();
            if (!encode_exr_multipart(job.exr_parts, exr_bytes, &err_out, exr_threads)) {
                if (exr_bytes.capacity() > (8ull << 20)) { exr_bytes.clear(); exr_bytes.shrink_to_fit(); }
                return false;
            }
            const bool wok = write_out(exr_bytes.data(), exr_bytes.size(), nullptr, 0u);
            const size_t nbytes = exr_bytes.size();
            if (exr_bytes.capacity() > (8ull << 20)) { exr_bytes.clear(); exr_bytes.shrink_to_fit(); }
            if (!wok) return false;
            files_out = 1u;
            bytes_out = nbytes;
            return true;
        }
        case JobKind::Custom: {
            if (!job.custom_fn) {
                err_out = "Custom job missing callback (" + target_path + ")";
                return false;
            }
            uint64_t cb_bytes = 0u;
            if (!job.custom_fn(err_out, cb_bytes)) {
                if (err_out.empty()) err_out = "Custom job failed (" + target_path + ")";
                return false;
            }
            files_out = 1u;
            bytes_out = cb_bytes;
            return true;
        }
        case JobKind::CustomTask: {
            if (!job.custom_task_fn) {
                err_out = "CustomTask job missing callback (" + target_path + ")";
                return false;
            }
            if (!job.custom_task_fn(exr_threads, err_out, files_out, bytes_out)) {
                if (err_out.empty()) err_out = "CustomTask job failed (" + target_path + ")";
                return false;
            }
            return true;
        }
        case JobKind::FrameTransaction: {
            // R3-09: Non-destructive two-phase commit:
            // Phase 1: Stage EVERY plane & commit file into unique .tmp files first (ZERO mutation of existing files!).
            // Phase 2: Back up any pre-existing target file to .bak before renaming staged .tmp -> final path.
            // On ANY failure in Phase 1 or Phase 2, restore every .bak back to its original path and unlink ONLY
            // newly created targets/temps — guaranteeing previously committed frames are NEVER corrupted or deleted!
            struct StagedItem {
                std::string tmp_path;
                std::string final_path;
                std::string bak_path;
                bool had_existing = false;
                bool renamed_to_final = false;
                uint64_t bytes = 0u;
            };
            std::vector<StagedItem> staged;
            staged.reserve(job.tx_planes.size() + job.tx_commit.size());

            auto cleanup_phase1 = [&]() {
                for (const auto& st : staged) {
                    if (!st.tmp_path.empty()) std::remove(st.tmp_path.c_str());
                }
            };

            auto stage_one = [&](const Job& sub) -> bool {
                char suffix[64];
                std::snprintf(suffix, sizeof(suffix), ".txstage.%d.%llu",
                              (int)getpid(), (unsigned long long)alloc_seq());
                std::string stage_path = sub.path + suffix;
                uint64_t pf = 0u, pb = 0u;
                // Stage directly into unique .txstage path without deep-copying sub's buffers or double-renaming.
                if (!execute_job(sub, stage_path, /*direct_stage=*/true, exr_threads, err_out, pf, pb)) {
                    std::remove(stage_path.c_str());
                    return false;
                }
                StagedItem it{};
                it.tmp_path = std::move(stage_path);
                it.final_path = sub.path;
                it.bytes = pb;
                staged.push_back(std::move(it));
                return true;
            };

            for (const auto& pj : job.tx_planes) {
                if (!stage_one(pj)) {
                    cleanup_phase1();
                    err_out = "FrameTransaction stage failed (prior committed files untouched, manifest withheld): " + err_out;
                    return false;
                }
            }
            for (const auto& cj : job.tx_commit) {
                if (!stage_one(cj)) {
                    cleanup_phase1();
                    err_out = "FrameTransaction commit-stage failed (prior committed files untouched): " + err_out;
                    return false;
                }
            }

            // Phase 2: Atomic swap with full rollback backup for pre-existing regular files
            uint64_t total_f = 0u, total_b = 0u;
            bool phase2_ok = true;
            for (auto& st : staged) {
                struct stat sb{};
                if (lstat(st.final_path.c_str(), &sb) == 0) {
                    if (S_ISDIR(sb.st_mode)) {
                        err_out = "commit target is a directory (" + st.final_path + "): Is a directory";
                        phase2_ok = false;
                        break;
                    }
                    char bsuf[64];
                    std::snprintf(bsuf, sizeof(bsuf), ".txbak.%d.%llu", (int)getpid(), (unsigned long long)alloc_seq());
                    st.bak_path = st.final_path + bsuf;
                    if (std::rename(st.final_path.c_str(), st.bak_path.c_str()) == 0) {
                        st.had_existing = true;
                    } else {
                        err_out = "backup rename(" + st.final_path + " -> " + st.bak_path + ") failed: " + std::strerror(errno);
                        phase2_ok = false;
                        break;
                    }
                }
                if (std::rename(st.tmp_path.c_str(), st.final_path.c_str()) != 0) {
                    err_out = "commit rename(" + st.tmp_path + " -> " + st.final_path + ") failed: " + std::strerror(errno);
                    phase2_ok = false;
                    break;
                }
                st.renamed_to_final = true;
                total_f++;
                total_b += st.bytes;
            }

            if (!phase2_ok) {
                // Rollback: undo any new files and restore ALL backed-up prior files intact!
                for (auto it = staged.rbegin(); it != staged.rend(); ++it) {
                    if (it->renamed_to_final) std::remove(it->final_path.c_str());
                    if (it->had_existing && !it->bak_path.empty()) {
                        (void)std::rename(it->bak_path.c_str(), it->final_path.c_str());
                    }
                    if (!it->renamed_to_final && !it->tmp_path.empty()) {
                        std::remove(it->tmp_path.c_str());
                    }
                }
                err_out = "FrameTransaction aborted (prior generation restored, manifest withheld): " + err_out;
                return false;
            }

            // Phase 2 succeeded: unlink backup copies of previous generation
            for (const auto& st : staged) {
                if (st.had_existing && !st.bak_path.empty()) std::remove(st.bak_path.c_str());
            }
            files_out = total_f;
            bytes_out = total_b;
            return true;
        }
    }
    return false;
}

bool AsyncTapWriter::claim_leaf_chunk_locked(LeafBatch* preferred, LeafBatch*& out_b, size_t& out_ci) {
    if (preferred && preferred->next_chunk < preferred->num_chunks &&
        (preferred->max_workers == 0u || preferred->active_workers < preferred->max_workers)) {
        out_b = preferred;
        out_ci = preferred->next_chunk++;
        preferred->active_workers++;
        if (preferred->next_chunk >= preferred->num_chunks) {
            auto it = std::find(leaf_queue_.begin(), leaf_queue_.end(), preferred);
            if (it != leaf_queue_.end()) leaf_queue_.erase(it);
        }
        return true;
    }
    for (auto it = leaf_queue_.begin(); it != leaf_queue_.end();) {
        LeafBatch* b = *it;
        if (!b || b->next_chunk >= b->num_chunks) {
            it = leaf_queue_.erase(it);
            continue;
        }
        if (b->max_workers == 0u || b->active_workers < b->max_workers) {
            out_b = b;
            out_ci = b->next_chunk++;
            b->active_workers++;
            if (b->next_chunk >= b->num_chunks) leaf_queue_.erase(it);
            return true;
        }
        ++it;
    }
    return false;
}

void AsyncTapWriter::finish_leaf_chunk_locked(LeafBatch* b) {
    if (b->active_workers > 0u) --b->active_workers;
    if (b->max_workers > 0u && b->next_chunk < b->num_chunks) { cv_not_empty_.notify_one(); b->done_cv.notify_one(); }
    if (++b->done_chunks == b->num_chunks) {
        b->finished = true;
        b->done_cv.notify_all();
    }
}

void AsyncTapWriter::run_leaf_batch(size_t num_chunks, uint32_t max_workers, ExrLeafTaskFn task_fn, void* task_ctx) {
    if (num_chunks == 0u || !task_fn) return;
    if (worker_count_atomic_.load(std::memory_order_relaxed) <= 1u || max_workers == 1u || num_chunks == 1u) {
        for (size_t ci = 0u; ci < num_chunks; ++ci) task_fn(task_ctx, ci);
        return;
    }
    LeafBatch batch{};
    batch.num_chunks = num_chunks;
    batch.max_workers = max_workers;
    batch.task_fn = task_fn;
    batch.task_ctx = task_ctx;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        leaf_queue_.push_back(&batch);
    }
    cv_not_empty_.notify_all();

    // Caller-helps loop: drain our own batch first, and help peer leaf batches while waiting so
    // even when all N workers are running concurrent EXR jobs, zero deadlock is possible.
    std::unique_lock<std::mutex> lk(mtx_);
    while (!batch.finished) {
        LeafBatch* b = nullptr;
        size_t ci = 0u;
        if (claim_leaf_chunk_locked(&batch, b, ci)) {
            lk.unlock();
            b->task_fn(b->task_ctx, ci);
            lk.lock();
            finish_leaf_chunk_locked(b);
            continue;
        }
        batch.done_cv.wait(lk, [&]() { return batch.finished || (batch.next_chunk < batch.num_chunks && (batch.max_workers == 0u || batch.active_workers < batch.max_workers)); });
    }
}

void AsyncTapWriter::leaf_batch_runner_thunk(void* ctx, size_t num_chunks, uint32_t max_workers,
                                             ExrLeafTaskFn task_fn, void* task_ctx) {
    static_cast<AsyncTapWriter*>(ctx)->run_leaf_batch(num_chunks, max_workers, task_fn, task_ctx);
}

void AsyncTapWriter::worker_loop() {
    ScopedExrLeafBatchRunner exr_scope(&AsyncTapWriter::leaf_batch_runner_thunk, this);
    for (;;) {
        LeafBatch* leaf_b = nullptr;
        size_t leaf_ci = 0u;
        Job job{};
        uint32_t exr_threads = 1u;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            size_t pick = queue_.size();
            cv_not_empty_.wait(lk, [&]() {
                if (claim_leaf_chunk_locked(nullptr, leaf_b, leaf_ci)) return true;
                if (queue_.empty()) return stop_requested_ && in_flight_ == 0u;
                pick = find_ready_job_locked();
                return pick < queue_.size();
            });
            if (leaf_b != nullptr) {
                lk.unlock();
                leaf_b->task_fn(leaf_b->task_ctx, leaf_ci);
                lk.lock();
                finish_leaf_chunk_locked(leaf_b);
                continue;
            }
            if (queue_.empty()) {
                if (stop_requested_ && in_flight_ == 0u) break;
                continue;
            }
            job = std::move(queue_[pick]);
            queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(pick));
            visit_job_paths(job, [&](const std::string& p) { active_paths_.insert(p); });
            if (queued_bytes_ >= job.accounted_bytes) queued_bytes_ -= job.accounted_bytes;
            else queued_bytes_ = 0u;
            in_flight_bytes_ += job.accounted_bytes;
            in_flight_++;
            // 0u routes EXR ZIPS encoding to the shared FIFO work-stealing pool in exr_writer.cpp,
            // preventing last-frame tail stragglers from getting stranded on a single thread.
            exr_threads = 0u;
        }

        std::string err;
        uint64_t fw = 0, bw = 0;
        bool ok = execute_job(job, job.path, /*direct_stage=*/false, exr_threads, err, fw, bw);
        if (ok) {
            files_written_.fetch_add(fw, std::memory_order_release);
            bytes_written_.fetch_add(bw, std::memory_order_release);
        } else {
            error_count_.fetch_add(1u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> elk(err_mtx_);
                last_error_ = err;
            }
            std::fprintf(stderr, "[AsyncTapWriter] ERROR: %s\n", err.c_str());
        }

        bool wake_peers = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            visit_job_paths(job, [&](const std::string& p) { active_paths_.erase(p); });
            if (in_flight_bytes_ >= job.accounted_bytes) in_flight_bytes_ -= job.accounted_bytes;
            else in_flight_bytes_ = 0u;
            in_flight_--;
            pending_and_inflight_atomic_.fetch_sub(1u, std::memory_order_relaxed);
            wake_peers = !queue_.empty() || (stop_requested_ && queue_.empty());
            if (queue_.empty() && in_flight_ == 0u) {
                cv_drained_.notify_all();
            }
        }
        cv_space_.notify_one();
        if (wake_peers) cv_not_empty_.notify_all();
    }
}

bool write_rgba_ppm_atomic(const std::string& path,
                           uint32_t w, uint32_t h, uint32_t vk_format,
                           const uint8_t* raw_pixels, size_t raw_bytes,
                           uint64_t seq,
                           uint64_t& bytes_out,
                           std::string& err_out) {
    bytes_out = 0u;
    const size_t px = static_cast<size_t>(w) * static_cast<size_t>(h);
    char hdr[64];
    const int hlen = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", w, h);
    std::vector<uint8_t> rgb;
    const VkFormat fmt = static_cast<VkFormat>(vk_format);
    const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    const bool is_rgba16f = (fmt == VK_FORMAT_R16G16B16A16_SFLOAT);
    const bool is_a2b10 = (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
    const bool is_a2r10 = (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    if (raw_pixels && is_rgba16f && raw_bytes >= px * 8u) {
        rgb.resize(px * 3u);
        const uint16_t* s = reinterpret_cast<const uint16_t*>(raw_pixels);
        uint8_t* d = rgb.data();
        for (size_t i = 0; i < px; ++i) {
            d[i * 3u + 0u] = float_to_srgb8(half_to_float(s[i * 4u + 0u]));
            d[i * 3u + 1u] = float_to_srgb8(half_to_float(s[i * 4u + 1u]));
            d[i * 3u + 2u] = float_to_srgb8(half_to_float(s[i * 4u + 2u]));
        }
    } else if (raw_pixels && (is_a2b10 || is_a2r10) && raw_bytes >= px * 4u) {
        rgb.resize(px * 3u);
        const uint32_t* s = reinterpret_cast<const uint32_t*>(raw_pixels);
        uint8_t* d = rgb.data();
        for (size_t i = 0; i < px; ++i) {
            const uint32_t v = s[i];
            const uint32_t c0 = (v >> 0) & 0x3FFu;
            const uint32_t c1 = (v >> 10) & 0x3FFu;
            const uint32_t c2 = (v >> 20) & 0x3FFu;
            d[i * 3u + 0u] = static_cast<uint8_t>((is_a2r10 ? c2 : c0) >> 2);
            d[i * 3u + 1u] = static_cast<uint8_t>(c1 >> 2);
            d[i * 3u + 2u] = static_cast<uint8_t>((is_a2r10 ? c0 : c2) >> 2);
        }
    } else if (raw_pixels && raw_bytes >= px * 4u) {
        rgb.resize(px * 3u);
        const uint8_t* s = raw_pixels;
        uint8_t* d = rgb.data();
        if (is_bgra) {
            for (size_t i = 0; i < px; ++i) {
                d[i * 3u + 0u] = s[i * 4u + 2u];
                d[i * 3u + 1u] = s[i * 4u + 1u];
                d[i * 3u + 2u] = s[i * 4u + 0u];
            }
        } else {
            for (size_t i = 0; i < px; ++i) {
                d[i * 3u + 0u] = s[i * 4u + 0u];
                d[i * 3u + 1u] = s[i * 4u + 1u];
                d[i * 3u + 2u] = s[i * 4u + 2u];
            }
        }
    } else {
        rgb.assign(px * 3u, 0u);
    }
    if (!write_file_atomic(path, reinterpret_cast<const uint8_t*>(hdr), static_cast<size_t>(hlen),
                           rgb.data(), rgb.size(), seq, err_out)) {
        return false;
    }
    bytes_out = static_cast<size_t>(hlen) + rgb.size();
    return true;
}

} // namespace smrast::tap
