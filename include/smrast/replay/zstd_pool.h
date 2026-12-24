#pragma once
// Shared Zstd decompression, content-addressed pool cache, and async frame/GOP prefetchers (P1-01/P1-02).

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace smrast::replay {

using PfnZstdDecompress    = size_t(*)(void*, size_t, const void*, size_t);
using PfnZstdCreateDCtx    = void*(*)();
using PfnZstdFreeDCtx      = size_t(*)(void*);
using PfnZstdDCtxSetParam  = size_t(*)(void*, int, int);
struct ZstdInBuf  { const void* src; size_t size; size_t pos; };
struct ZstdOutBuf { void* dst; size_t size; size_t pos; };
using PfnZstdDecompressCtx = size_t(*)(void*, void*, size_t, const void*, size_t);
using PfnZstdDecompressStr = size_t(*)(void*, ZstdOutBuf*, ZstdInBuf*);
using PfnZstdContentSize   = unsigned long long(*)(const void*, size_t);
using PfnZstdIsErr         = unsigned(*)(size_t);

struct ZstdDec {
    static constexpr int kDWindowLogMax = 100; // ZSTD_d_windowLogMax
    void* lib = nullptr;
    PfnZstdDecompress decompress = nullptr;
    PfnZstdCreateDCtx create_dctx = nullptr;
    PfnZstdFreeDCtx free_dctx = nullptr;
    PfnZstdDCtxSetParam dctx_set_param = nullptr;
    PfnZstdDecompressCtx decompress_dctx = nullptr;
    PfnZstdDecompressStr decompress_stream = nullptr;
    PfnZstdContentSize content_size = nullptr;
    PfnZstdIsErr is_err = nullptr;

    bool init();
    bool read_file(const std::string& path, std::vector<uint8_t>& out) const;
    bool decompress_buffer(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out,
                           size_t max_bytes = 4096ull * 1024ull * 1024ull) const;
};

using PfnZstdCompress      = size_t(*)(void*, size_t, const void*, size_t, int);
using PfnZstdCompressBound = size_t(*)(size_t);
using PfnZstdCreateCCtx    = void*(*)();
using PfnZstdFreeCCtx      = size_t(*)(void*);
using PfnZstdCCtxSetParam  = size_t(*)(void*, int, int);
using PfnZstdCompress2     = size_t(*)(void*, void*, size_t, const void*, size_t);

struct ZstdEnc {
    static constexpr int kCCompressionLevel = 100; // ZSTD_c_compressionLevel
    static constexpr int kCNbWorkers        = 400; // ZSTD_c_nbWorkers
    void* lib = nullptr;
    void* cctx = nullptr;
    PfnZstdCompress compress = nullptr;
    PfnZstdCompressBound compress_bound = nullptr;
    PfnZstdCreateCCtx create_cctx = nullptr;
    PfnZstdFreeCCtx free_cctx = nullptr;
    PfnZstdCCtxSetParam cctx_set_param = nullptr;
    PfnZstdCompress2 compress2 = nullptr;
    PfnZstdIsErr is_err = nullptr;
    int level = 1;
    int workers = 4;

    ~ZstdEnc();
    bool init(int comp_level = 1, int nb_workers = 4);
    bool compress_buffer(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out) const;
};

std::string find_pool_file_exact(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext);
std::string find_pool_file(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext);
void invalidate_pool_dir_index(const std::string& pool_dir);

inline uint64_t pool_cache_key(uint64_t h0, uint64_t h1) noexcept {
    return h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
}

struct SharedBlobCache {
    size_t max_bytes = 512ull * 1024ull * 1024ull;
    mutable std::mutex mtx;
    std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint8_t>>> map;
    std::deque<uint64_t> order;
    size_t cur_bytes = 0;

    std::shared_ptr<const std::vector<uint8_t>> get(uint64_t key) const;
    void insert_prebuilt(uint64_t h0, uint64_t h1, std::shared_ptr<const std::vector<uint8_t>> blob);
    std::shared_ptr<const std::vector<uint8_t>> get_or_load(const std::string& pool_dir, const ZstdDec& zstd,
                                                            uint64_t h0, uint64_t h1, const char* ext);
};

struct PrefetchRef {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    const char* ext = "";
};

void scan_stream_pool_refs(const uint8_t* data, size_t len, size_t start_off, std::vector<PrefetchRef>& out,
                           size_t* out_last_submit_off = nullptr);
void scan_frame_pool_refs(const uint8_t* data, size_t len, std::vector<PrefetchRef>& out,
                          size_t* out_last_submit_off = nullptr);
size_t scan_stream_last_submit_off(const uint8_t* data, size_t len, size_t start_off);
void scan_cb_blob_bind_pipes(const uint8_t* data, size_t len, std::vector<uint64_t>& out);
// Advance offset past the payload of one SMCL opcode (after the opcode byte has been read).
bool skip_smcl_op_payload(uint8_t op, const uint8_t* data, size_t len, size_t& off);

struct PrefetchedFrame {
    std::vector<uint8_t> pkt;
    std::shared_ptr<const std::vector<uint8_t>> shared_buf;
    size_t pkt_off = 0;
    size_t pkt_len = 0;
    std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint8_t>>> blobs;
    std::vector<uint64_t> bind_pipe_ids;
    size_t last_submit_off = 0;
    bool valid = false;

    const uint8_t* data() const noexcept { return shared_buf ? (shared_buf->data() + pkt_off) : pkt.data(); }
    size_t size() const noexcept { return shared_buf ? pkt_len : pkt.size(); }
};

struct FramePrefetcher {
    static constexpr size_t WINDOW = 16;
    const std::string& dir;
    const std::string& pool_dir;
    const ZstdDec& zstd;
    const std::vector<std::string>& files;
    SharedBlobCache& cb_cache;
    SharedBlobCache& chunk_cache;

    std::mutex mtx;
    std::condition_variable cv_work, cv_ready;
    std::unordered_map<size_t, std::shared_ptr<PrefetchedFrame>> ready;
    size_t next_assign = 0;
    size_t consumed = 0;
    bool stop = false;
    std::vector<std::thread> workers;

    FramePrefetcher(const std::string& d, const std::string& pd, const ZstdDec& z,
                    const std::vector<std::string>& f, SharedBlobCache& cbc, SharedBlobCache& chc, size_t n_threads = 4);
    ~FramePrefetcher();
    void worker_loop();
    std::shared_ptr<PrefetchedFrame> take(size_t idx);
};

struct GopPrefetcher {
    static constexpr size_t WINDOW_GOPS = 2;
    const std::string& dir;
    const std::string& pool_dir;
    const ZstdDec& zstd;
    const std::vector<std::string>& gop_files;
    SharedBlobCache& cb_cache;
    SharedBlobCache& chunk_cache;

    std::mutex mtx;
    std::condition_variable cv_work, cv_ready;
    std::unordered_map<size_t, std::vector<std::shared_ptr<PrefetchedFrame>>> ready;
    size_t next_assign = 0;
    size_t consumed_gops = 0;
    bool stop = false;
    std::vector<std::thread> workers;

    std::vector<std::shared_ptr<PrefetchedFrame>> cur_gop;
    size_t cur_gop_pos = 0;

    GopPrefetcher(const std::string& d, const std::string& pd, const ZstdDec& z,
                  const std::vector<std::string>& gf, SharedBlobCache& cbc, SharedBlobCache& chc, size_t n_threads = 2);
    ~GopPrefetcher();
    void worker_loop();
    std::shared_ptr<PrefetchedFrame> take_next();
};

} // namespace smrast::replay
