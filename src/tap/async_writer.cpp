#include "smrast/tap/async_writer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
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

bool write_file_atomic(const std::string& path,
                       const uint8_t* p0, size_t n0,
                       const uint8_t* p1, size_t n1,
                       uint64_t seq,
                       std::string& err_out) {
    char suffix[64];
    std::snprintf(suffix, sizeof(suffix), ".tmp.%d.%llu", (int)getpid(), (unsigned long long)seq);
    const std::string tmp = path + suffix;
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        err_out = "fopen(" + tmp + ") failed: " + std::strerror(errno);
        return false;
    }
    bool ok = true;
    if (n0 > 0u && p0) {
        if (std::fwrite(p0, 1, n0, f) != n0) {
            ok = false;
            err_out = "fwrite(part0, " + tmp + ") short write: " + std::strerror(errno);
        }
    }
    if (ok && n1 > 0u && p1) {
        if (std::fwrite(p1, 1, n1, f) != n1) {
            ok = false;
            err_out = "fwrite(part1, " + tmp + ") short write: " + std::strerror(errno);
        }
    }
    if (ok && std::fflush(f) != 0) {
        ok = false;
        err_out = "fflush(" + tmp + ") failed: " + std::strerror(errno);
    }
    if (std::fclose(f) != 0 && ok) {
        ok = false;
        err_out = "fclose(" + tmp + ") failed: " + std::strerror(errno);
    }
    if (!ok) {
        std::remove(tmp.c_str());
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

void AsyncTapWriter::start(size_t max_queued_bytes) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (running_) return;
    max_queued_bytes_ = std::max<size_t>(max_queued_bytes, 64ull << 10); // allow small quotas in tests (min 64 KiB)
    max_queued_bytes_atomic_.store(max_queued_bytes_, std::memory_order_release);
    stop_requested_ = false;
    running_ = true;
    worker_ = std::thread(&AsyncTapWriter::worker_loop, this);
}

size_t AsyncTapWriter::queued_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mtx_);
    return queued_bytes_;
}

void AsyncTapWriter::stop() {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!running_) return;
        stop_requested_ = true;
    }
    cv_not_empty_.notify_all();
    cv_space_.notify_all();
    if (worker_.joinable()) worker_.join();
    {
        std::lock_guard<std::mutex> lk(mtx_);
        running_ = false;
        stop_requested_ = false;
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
        uint64_t seq = files_written_.load(std::memory_order_relaxed) + 1u;
        if (execute_job(job, seq, err, fw, bw)) {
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
    if (!stop_requested_ && !queue_.empty() && (queued_bytes_ + sz > max_queued_bytes_)) {
        throttle_waits_.fetch_add(1u, std::memory_order_relaxed);
    }
    cv_space_.wait(lk, [&]() {
        return stop_requested_ || queue_.empty() || (queued_bytes_ + sz <= max_queued_bytes_);
    });
    if (stop_requested_) return;
    queued_bytes_ += sz;
    uint64_t cur_peak = peak_queued_bytes_.load(std::memory_order_relaxed);
    while (queued_bytes_ > cur_peak &&
           !peak_queued_bytes_.compare_exchange_weak(cur_peak, queued_bytes_, std::memory_order_relaxed)) {
    }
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

bool AsyncTapWriter::execute_job(const Job& job, uint64_t& seq, std::string& err_out, uint64_t& files_out, uint64_t& bytes_out) {
    files_out = 0u;
    bytes_out = 0u;
    switch (job.kind) {
        case JobKind::AtomicBinary: {
            if (!write_file_atomic(job.path,
                                   job.header.empty() ? nullptr : job.header.data(), job.header.size(),
                                   job.payload.empty() ? nullptr : job.payload.data(), job.payload.size(),
                                   ++seq, err_out)) {
                return false;
            }
            files_out = 1u;
            bytes_out = job.header.size() + job.payload.size();
            return true;
        }
        case JobKind::AtomicText: {
            if (!write_file_atomic(job.path,
                                   reinterpret_cast<const uint8_t*>(job.text.data()), job.text.size(),
                                   nullptr, 0u, ++seq, err_out)) {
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
            std::vector<uint8_t> rgb(px * 3u, 0u);
            const VkFormat fmt = static_cast<VkFormat>(job.vk_format);
            const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
            const bool is_rgba16f = (fmt == VK_FORMAT_R16G16B16A16_SFLOAT);
            const bool is_a2b10 = (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
            const bool is_a2r10 = (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
            if (is_rgba16f && job.payload.size() >= px * 8u) {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(job.payload.data());
                for (size_t i = 0; i < px; ++i) {
                    rgb[i * 3u + 0u] = float_to_srgb8(half_to_float(s[i * 4u + 0u]));
                    rgb[i * 3u + 1u] = float_to_srgb8(half_to_float(s[i * 4u + 1u]));
                    rgb[i * 3u + 2u] = float_to_srgb8(half_to_float(s[i * 4u + 2u]));
                }
            } else if ((is_a2b10 || is_a2r10) && job.payload.size() >= px * 4u) {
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
                const uint8_t* s = job.payload.data();
                for (size_t i = 0; i < px; ++i) {
                    rgb[i * 3u + 0u] = is_bgra ? s[i * 4u + 2u] : s[i * 4u + 0u];
                    rgb[i * 3u + 1u] = s[i * 4u + 1u];
                    rgb[i * 3u + 2u] = is_bgra ? s[i * 4u + 0u] : s[i * 4u + 2u];
                }
            }
            if (!write_file_atomic(job.path,
                                   reinterpret_cast<const uint8_t*>(hdr), (size_t)hlen,
                                   rgb.data(), rgb.size(), ++seq, err_out)) {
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
            if (!write_file_atomic(job.path,
                                   reinterpret_cast<const uint8_t*>(hdr), (size_t)hlen,
                                   rgb.data(), rgb.size(), ++seq, err_out)) {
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
            if (!write_file_atomic(job.path,
                                   reinterpret_cast<const uint8_t*>(hdr), (size_t)hlen,
                                   rgb.data(), rgb.size(), ++seq, err_out)) {
                return false;
            }
            files_out = 1u;
            bytes_out = (size_t)hlen + rgb.size();
            return true;
        }
        case JobKind::FrameTransaction: {
            // Two-phase frame commit: write/rename all data planes first; on ANY failure,
            // unlink every plane written by this transaction and NEVER publish manifest.json.
            std::vector<std::string> committed_paths;
            committed_paths.reserve(job.tx_planes.size());
            uint64_t total_f = 0u, total_b = 0u;
            for (const auto& pj : job.tx_planes) {
                uint64_t pf = 0u, pb = 0u;
                if (!execute_job(pj, seq, err_out, pf, pb)) {
                    for (const auto& cp : committed_paths) std::remove(cp.c_str());
                    err_out = "FrameTransaction aborted (rolled back " + std::to_string(committed_paths.size()) +
                              " planes, manifest withheld): " + err_out;
                    return false;
                }
                committed_paths.push_back(pj.path);
                total_f += pf;
                total_b += pb;
            }
            for (const auto& cj : job.tx_commit) {
                uint64_t cf = 0u, cb = 0u;
                if (!execute_job(cj, seq, err_out, cf, cb)) {
                    for (const auto& cp : committed_paths) std::remove(cp.c_str());
                    err_out = "FrameTransaction commit failed (rolled back " + std::to_string(committed_paths.size()) +
                              " planes): " + err_out;
                    return false;
                }
                total_f += cf;
                total_b += cb;
            }
            files_out = total_f;
            bytes_out = total_b;
            return true;
        }
    }
    return false;
}

void AsyncTapWriter::worker_loop() {
    uint64_t seq = 0;
    for (;;) {
        Job job{};
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_not_empty_.wait(lk, [&]() { return stop_requested_ || !queue_.empty(); });
            if (queue_.empty()) {
                if (stop_requested_) break;
                continue;
            }
            job = std::move(queue_.front());
            queue_.pop_front();
            if (queued_bytes_ >= job.accounted_bytes) queued_bytes_ -= job.accounted_bytes;
            else queued_bytes_ = 0u;
            in_flight_++;
        }
        cv_space_.notify_one();

        std::string err;
        uint64_t fw = 0, bw = 0;
        bool ok = execute_job(job, seq, err, fw, bw);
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

        {
            std::lock_guard<std::mutex> lk(mtx_);
            in_flight_--;
            if (queue_.empty() && in_flight_ == 0u) {
                cv_drained_.notify_all();
            }
        }
    }
}

} // namespace smrast::tap
