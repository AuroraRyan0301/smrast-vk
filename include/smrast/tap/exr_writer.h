#pragma once
// Zero-External-Dependency OpenEXR 2.0+ Multi-Part + Cryptomatte 1.2 Writer & Verifier (Section 5.1).
// Supports independent-resolution parts in a single standard .exr container with NONE or ZIPS compression:
//   - "beauty"       : RGBA (FLOAT32)
//   - "geometry"     : Z (FLOAT32)
//   - "identity"     : UINT32 x4..6 (draw_id, asset_lo, asset_hi, group_ref, ...)
//   - "evidence"     : UINT32 x6 (asset_evidence, group_evidence, candidate_count, provenance, confidence, valid_mask)
//   - "crypto_asset" : Cryptomatte 1.2 rank-0/rank-1 FLOAT32 ID+coverage + MurmurHash3_32 manifest

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace smrast::tap {

enum class ExrPixelType : uint32_t {
    UINT  = 0u,
    HALF  = 1u,
    FLOAT = 2u,
};

enum class ExrCompression : uint8_t {
    NONE = 0u,
    ZIPS = 2u, // 1 scanline per chunk, OpenEXR ImfZip byte-interleave + delta predictor + zlib deflate
};

struct ExrChannel {
    std::string name;
    ExrPixelType type = ExrPixelType::FLOAT;
    // Raw tightly packed scanline buffer: width * height * sizeof(pixel_type), little-endian.
    std::vector<uint8_t> data;
};

struct ExrPart {
    std::string name;          // e.g., "beauty", "geometry", "identity", "evidence", "crypto_asset"
    uint32_t width = 0u;
    uint32_t height = 0u;
    ExrCompression compression = ExrCompression::NONE;
    std::vector<ExrChannel> channels;
    std::map<std::string, std::string> string_attrs; // arbitrary EXR "string" attributes (incl. cryptomatte/*)
};

// Returns true if runtime libz is available for ZIPS compression/decompression.
bool exr_zips_available() noexcept;

// Cryptomatte 1.2 specification (Psyop / Disney): MurmurHash3-32 -> IEEE-754 float32 ID
// avoiding NaN, Inf, and subnormal exponents (exact reference algorithm).
uint32_t cryptomatte_murmurhash3_32(const void* data, size_t len, uint32_t seed = 0u) noexcept;
float cryptomatte_hash_to_float(uint32_t hash) noexcept;
std::string cryptomatte_hash_hex7(const std::string& layer_name);

// Build a standard Cryptomatte 1.2 part ("crypto_asset") from per-pixel canonical asset labels.
// `pixel_asset_id` has size width * height; `id_to_name` maps non-zero IDs to canonical asset strings.
ExrPart build_cryptomatte_part(const std::string& layer_name,
                               uint32_t width,
                               uint32_t height,
                               const uint64_t* pixel_asset_id,
                               const std::map<uint64_t, std::string>& id_to_name);

// Serialize a Multi-Part OpenEXR 2.0+ binary image (NONE or ZIPS scanline compression, bit-exact).
// max_threads: 0 = auto (up to 8 threads for >=128 ZIPS scanlines), 1 = caller thread only, >1 = explicit cap.
// Output bytes are strictly deterministic and identical regardless of max_threads.
// Optional leaf-subtask parallel executor hook installed on AsyncTapWriter worker threads so
// EXR ZIPS scanline chunks reuse AsyncTapWriter's single pool instead of spawning a second pool.
// Implementations MUST execute caller-helps so even N=1 pools never deadlock.
using ExrLeafTaskFn = void (*)(void* task_ctx, size_t chunk_idx);
using ExrLeafBatchRunner = void (*)(void* runner_ctx, size_t num_chunks, uint32_t max_workers,
                                    ExrLeafTaskFn task_fn, void* task_ctx);
struct ScopedExrLeafBatchRunner {
    ExrLeafBatchRunner prev_runner = nullptr;
    void* prev_ctx = nullptr;
    ScopedExrLeafBatchRunner(ExrLeafBatchRunner runner, void* ctx) noexcept;
    ~ScopedExrLeafBatchRunner() noexcept;
    ScopedExrLeafBatchRunner(const ScopedExrLeafBatchRunner&) = delete;
    ScopedExrLeafBatchRunner& operator=(const ScopedExrLeafBatchRunner&) = delete;
};
// Diagnostic counter: returns true iff the standalone fallback ExrZipsPool was ever constructed.
bool exr_fallback_pool_created() noexcept;

bool encode_exr_multipart(const std::vector<ExrPart>& parts,
                          std::vector<uint8_t>& out_bytes,
                          std::string* err_out = nullptr,
                          uint32_t max_threads = 0u);

struct ExrVerifyInfo {
    bool valid = false;
    uint32_t version = 0u;
    bool is_multipart = false;
    std::vector<std::string> part_names;
    std::vector<uint32_t> part_widths;
    std::vector<uint32_t> part_heights;
    std::vector<uint32_t> part_channel_counts;
    std::vector<uint8_t> part_compressions;
    std::map<std::string, std::string> all_string_attrs;
    std::string error_message;
};

// Parse and structurally verify a Multi-Part OpenEXR 2.0+ byte buffer (headers, chunk tables,
// scanline bounds, and ZIPS decompression integrity when ZIPS is used).
bool verify_exr_multipart(const uint8_t* data, size_t len, ExrVerifyInfo& out);

// Decode a specific part's named channel from a verified Multi-Part EXR buffer (supports NONE & ZIPS).
bool decode_exr_part_channel(const uint8_t* data,
                             size_t len,
                             const std::string& part_name,
                             const std::string& channel_name,
                             std::vector<uint8_t>& out_channel_bytes,
                             std::string* err_out = nullptr);

} // namespace smrast::tap
