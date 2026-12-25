#pragma once
// Bit-Exact GPU & Vulkan-Object Init-Prefix Snapshot System ("SMSN01").
// Captures the complete live Vulkan object graph (with dependency closure & handle-reuse safety),
// compacted live descriptor set bindings, sparse memory bindings, GPU memory & image contents
// (streamed in <=32 MiB Zstd/all-zero chunks), per-subresource image layouts, timeline/binary
// semaphore states, BDA verification table, and serialized ray-tracing acceleration structures.
// Sealed atomically (.tmp -> rename) with a streaming FIPS 180-4 SHA-256 integrity digest.

#include "smrast/common/checked_math.h"
#include "smrast/replay/zstd_pool.h"

#include <vulkan/vulkan.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <thread>
#include <mutex>
#include <deque>
#include <condition_variable>

namespace smrast::replay {

inline constexpr uint64_t kSnapshotMagic   = 0x0031304E534D53ull; // "SMSN01\0\0"
inline constexpr uint32_t kSnapshotVersion = 1u;

inline constexpr uint32_t kSnapSecObjStream   = 0x4F424A53u; // "OBJS"
inline constexpr uint32_t kSnapSecSyncState   = 0x53594E43u; // "SYNC"
inline constexpr uint32_t kSnapSecSparseBinds = 0x53505253u; // "SPRS"
inline constexpr uint32_t kSnapSecBdaVerify   = 0x42444156u; // "BDAV"
inline constexpr uint32_t kSnapSecDsStream    = 0x44534353u; // "DSCS"
inline constexpr uint32_t kSnapSecMemChunk    = 0x4D454D43u; // "MEMC"
inline constexpr uint32_t kSnapSecImgLayouts  = 0x494D4C59u; // "IMLY"
inline constexpr uint32_t kSnapSecImgSubres   = 0x494D5352u; // "IMSR"
inline constexpr uint32_t kSnapSecImgBatch    = 0x494D5342u; // "IMSB" (batched subresources, single Zstd frame)
inline constexpr uint32_t kSnapSecAsBlob      = 0x4153424Cu; // "ASBL"
inline constexpr uint32_t kSnapSecQueryState  = 0x51555259u; // "QURY"
inline constexpr uint32_t kSnapSecEnd         = 0x454E4421u; // "END!"

inline constexpr uint8_t kSnapCodecRaw       = 0u;
inline constexpr uint8_t kSnapCodecZstd      = 1u;
inline constexpr uint8_t kSnapCodecAllZero   = 2u;
inline constexpr uint8_t kSnapCodecCasChunks = 3u; // Content-defined chunk refs into shared snap_cas/

inline constexpr uint8_t kSnapMemTargetWholeMem     = 0u;
inline constexpr uint8_t kSnapMemTargetBufSlice     = 1u;
inline constexpr uint8_t kSnapMemTargetShadowOnly   = 2u;

inline constexpr uint32_t kSnapMemFlagHostVisible     = 1u << 0u;
inline constexpr uint32_t kSnapMemFlagShadowMatches   = 1u << 1u;

enum class SnapObjKind : uint8_t {
    Queue = 0,
    Semaphore = 1,
    Buffer = 2,
    Image = 3,
    Memory = 4,
    Sampler = 5,
    ImageView = 6,
    BufferView = 7,
    ShaderModule = 8,
    Dsl = 9,
    PipeLayout = 10,
    RenderPass = 11,
    Framebuffer = 12,
    Pipeline = 13,
    QueryPool = 14,
    AccelStruct = 15,
    Micromap = 16,
    DescriptorSet = 17,
    Count = 18
};

struct SnapObjRef {
    SnapObjKind kind = SnapObjKind::Buffer;
    uint64_t id = 0ull;
};

struct SnapDsSlot {
    uint8_t kind = 0u;        // 1=buf, 2=img/samp, 3=bview, 4=as
    uint32_t desc_type = 0u;  // VkDescriptorType
    uint64_t id0 = 0ull;      // buf_id / samp_id / bview_id / as_id
    uint64_t id1 = 0ull;      // offset / view_id
    uint64_t id2 = 0ull;      // range / layout
};

struct SnapSparseMemBind {
    uint64_t res_offset = 0ull;
    uint64_t size = 0ull;
    uint64_t mem_id = 0ull;
    uint64_t mem_offset = 0ull;
    uint32_t flags = 0u;
    uint64_t mem_node_id = 0ull; // internal ref-counted node ID (not serialized)
};

struct SnapSparseImgBind {
    VkImageSubresource subresource{};
    VkOffset3D offset{};
    VkExtent3D extent{};
    uint64_t mem_id = 0ull;
    uint64_t mem_offset = 0ull;
    uint32_t flags = 0u;
    uint64_t mem_node_id = 0ull; // internal ref-counted node ID (not serialized)
};

struct SnapBdaVerifyEntry {
    uint8_t is_as = 0u; // 0 = VkBuffer, 1 = VkAccelerationStructureKHR
    uint64_t obj_id = 0ull;
    uint64_t rec_bda = 0ull;
    uint64_t live_bda = 0ull;
    uint64_t size = 0ull;
};

struct SnapSemEntry {
    uint64_t sem_id = 0ull;
    uint8_t is_timeline = 0u;
    uint8_t binary_signaled = 0u;
    uint64_t timeline_value = 0ull;
};

struct SnapImgLayoutEntry {
    uint64_t img_id = 0ull;
    uint32_t aspect_mask = 0u; // VK_IMAGE_ASPECT_*
    uint32_t mip = 0u;         // UINT32_MAX = whole image for this aspect
    uint32_t layer = 0u;       // UINT32_MAX = all layers
    uint32_t vk_layout = 0u;
};

struct SnapshotLiveCounts {
    uint32_t mems = 0u, bufs = 0u, imgs = 0u, views = 0u, bviews = 0u;
    uint32_t samps = 0u, mods = 0u, dsls = 0u, pls = 0u, rps = 0u, fbs = 0u;
    uint32_t pipes = 0u, dss = 0u, qpools = 0u, sems = 0u, asses = 0u, micromaps = 0u;
};

struct SnapshotHeader {
    uint32_t version = kSnapshotVersion;
    uint32_t flags = 0u;
    uint64_t frame_id = 0ull;
    uint32_t init_chunk_count = 0u;
    uint8_t seen_mq = 0u;
    uint8_t seen_compiled_hint = 0u;
    uint16_t cur_frame_safe_depth = 1u;
    std::string trace_digest_sha256;
    std::string device_uuid_hex;
    std::string driver_version_str;
    uint32_t driver_version = 0u;
    std::string icd_kind;
    std::string gpu_name;
    SnapshotLiveCounts counts{};
    std::string snapshot_sha256_hex;
};

// Exhaustive Vulkan 1.3 format -> aspect & texel/block byte size table (fail-closed on unsupported).
struct SnapFormatAspectInfo {
    uint32_t aspect_count = 0u;
    VkImageAspectFlags aspects[2]{};
    uint32_t block_w[2]{};
    uint32_t block_h[2]{};
    uint32_t block_bytes[2]{};
    bool is_depth_stencil = false;
    bool is_compressed = false;
};

enum class SnapMsaaClass : uint8_t {
    Unsupported = 0,
    ColorFloat = 1,
    ColorUint = 2,
    ColorSint = 3,
    DepthOnly = 4,
    StencilOnly = 5,
    DepthStencil = 6
};

bool snap_vk_format_aspect_info(VkFormat fmt, SnapFormatAspectInfo& out) noexcept;
VkFormat snap_vk_format_srgb_to_unorm(VkFormat fmt) noexcept;
SnapMsaaClass snap_vk_format_msaa_class(VkFormat fmt) noexcept;
bool snap_calc_subres_bytes(uint32_t w, uint32_t h, uint32_t d,
                            uint32_t bw, uint32_t bh, uint32_t bbytes,
                            uint64_t& out_bytes) noexcept;
bool snap_is_all_zero(const uint8_t* data, size_t len) noexcept;

// Exact Vulkan query pool slot width & bit-exact result serializer (fail-closed on unsupported query types).
bool snap_vk_query_values_per_slot(VkQueryType qtype, VkQueryPipelineStatisticFlags pstats, uint32_t& out_vals) noexcept;
void snap_format_query_result(const uint64_t* vals, uint32_t vals_per_slot,
                              VkQueryResultFlags flags, std::vector<uint8_t>& out_bytes);

// Live Vulkan object dependency tracker with immediate dead-node pruning (O(live) memory).
// Preserves exact chronological causality across handle-ID reuse and destroyed-but-referenced
// dependencies (e.g. VkShaderModule / VkDescriptorSetLayout / VkPipelineLayout / VkRenderPass
// destroyed after lazy pipeline creation).
class SnapshotObjectTracker {
public:
    void clear();

    void record_create(SnapObjKind kind, uint64_t obj_id, uint8_t op,
                       const uint8_t* payload, size_t len,
                       const std::vector<SnapObjRef>& deps = {});

    void record_attach(SnapObjKind kind, uint64_t obj_id, uint8_t op,
                       const uint8_t* payload, size_t len,
                       const std::vector<SnapObjRef>& extra_deps = {});

    void record_destroy(SnapObjKind kind, uint64_t obj_id, uint8_t destroy_op,
                        const uint8_t* destroy_payload, size_t destroy_len);

    void record_sparse_buf_bind(uint64_t buf_id, const SnapSparseMemBind& bind);
    void record_sparse_img_opaque_bind(uint64_t img_id, const SnapSparseMemBind& bind);
    void record_sparse_img_tile_bind(uint64_t img_id, const SnapSparseImgBind& bind);

    void clear_ds(uint64_t ds_id);
    void record_ds_write(uint64_t ds_id, uint32_t binding, uint32_t elem, const SnapDsSlot& slot);
    void record_ds_write_batch(uint64_t ds_id, uint32_t binding, uint32_t start_elem, const SnapDsSlot* slots, uint32_t count);
    void record_ds_update_vk_batch(uint32_t write_cnt, const VkWriteDescriptorSet* writes,
                                   uint32_t copy_cnt, const VkCopyDescriptorSet* copies);
    void record_ds_copy(uint64_t src_ds, uint32_t sb, uint32_t sae,
                        uint64_t dst_ds, uint32_t db, uint32_t dae, uint32_t count);

    void build_compacted_object_stream(std::vector<uint8_t>& out_stream,
                                       uint64_t* out_node_count = nullptr) const;

    void build_compacted_ds_stream(std::vector<uint8_t>& out_stream,
                                   const std::unordered_set<uint64_t>& live_bufs,
                                   const std::unordered_set<uint64_t>& live_views,
                                   const std::unordered_set<uint64_t>& live_samps,
                                   const std::unordered_set<uint64_t>& live_bviews,
                                   const std::unordered_set<uint64_t>& live_asses,
                                   uint64_t* out_live_slots = nullptr,
                                   uint64_t* out_pruned_dead_slots = nullptr) const;

    const std::unordered_map<uint64_t, std::vector<SnapSparseMemBind>>& sparse_buf_binds() const noexcept { return sparse_buf_binds_; }
    const std::unordered_map<uint64_t, std::vector<SnapSparseMemBind>>& sparse_img_opaque_binds() const noexcept { return sparse_img_opaque_binds_; }
    const std::unordered_map<uint64_t, std::vector<SnapSparseImgBind>>& sparse_img_tile_binds() const noexcept { return sparse_img_tile_binds_; }

    size_t retained_node_count() const noexcept { return nodes_.size(); }
    size_t live_count(SnapObjKind kind) const noexcept { return live_[static_cast<size_t>(kind)].size(); }

private:
    struct AttachedOp {
        uint64_t seq = 0ull;
        uint8_t op = 0u;
        std::vector<uint8_t> payload;
    };
    struct Node {
        uint64_t node_id = 0ull; // also creation seq
        SnapObjKind kind = SnapObjKind::Buffer;
        uint64_t obj_id = 0ull;
        uint8_t op = 0u;
        std::vector<uint8_t> payload;
        std::vector<AttachedOp> attaches;
        std::vector<uint64_t> dep_node_ids;
        bool is_live = true;
        bool has_explicit_destroy = false;
        uint64_t destroy_seq = 0ull;
        uint8_t destroy_op = 0u;
        std::vector<uint8_t> destroy_payload;
        uint32_t ref_count = 1u;
    };

    uint64_t lookup_live_node(SnapObjKind kind, uint64_t obj_id) const noexcept;
    void add_ref(uint64_t nid);
    void release_ref(uint64_t nid);
    void release_sparse_for_buf(uint64_t buf_id);
    void release_sparse_for_img(uint64_t img_id);

    uint64_t next_seq_ = 1ull;
    std::unordered_map<uint64_t, Node> nodes_;
    std::array<std::unordered_map<uint64_t, uint64_t>, static_cast<size_t>(SnapObjKind::Count)> live_;

    std::unordered_map<uint64_t, std::vector<SnapSparseMemBind>> sparse_buf_binds_;
    std::unordered_map<uint64_t, std::vector<SnapSparseMemBind>> sparse_img_opaque_binds_;
    std::unordered_map<uint64_t, std::vector<SnapSparseImgBind>> sparse_img_tile_binds_;
    struct DsBindingSlots {
        static constexpr uint32_t kDenseLimit = 4u << 20;
        SnapDsSlot slot0{}; // inline elem 0 -> zero heap allocation for single-descriptor bindings
        std::vector<SnapDsSlot> dense; // when non-empty, dense[0] is authoritative
        std::unordered_map<uint32_t, SnapDsSlot> sparse;

        void ensure_dense(size_t need) {
            if (dense.empty()) {
                const size_t init_sz = (need <= 8u) ? need : std::min<size_t>(kDenseLimit, need);
                dense.resize(init_sz);
                if (slot0.kind != 0u && !dense.empty()) dense[0] = slot0;
                slot0 = SnapDsSlot{};
            } else if (dense.size() < need) {
                const size_t dbl = dense.size() * 2u;
                const size_t grow = std::max<size_t>(need, std::min<size_t>(kDenseLimit, dbl));
                dense.resize(grow);
            }
        }
        SnapDsSlot read_elem(uint32_t elem) const noexcept {
            if (dense.empty()) {
                if (elem == 0u) return slot0;
                if (!sparse.empty()) {
                    auto it = sparse.find(elem);
                    if (it != sparse.end()) return it->second;
                }
                return SnapDsSlot{};
            }
            if (elem < dense.size()) return dense[elem];
            if (!sparse.empty()) {
                auto it = sparse.find(elem);
                if (it != sparse.end()) return it->second;
            }
            return SnapDsSlot{};
        }
    };
    struct DsSetSlots {
        static constexpr uint32_t kDirectBindings = 64u;
        std::vector<DsBindingSlots> direct; // O(1) indexed for binding < 64
        std::unordered_map<uint32_t, DsBindingSlots> extra;

        DsBindingSlots& get_or_add(uint32_t binding) {
            if (binding < kDirectBindings) {
                if (direct.size() <= binding) direct.resize(static_cast<size_t>(binding) + 1u);
                return direct[binding];
            }
            return extra[binding];
        }
        const DsBindingSlots* find(uint32_t binding) const noexcept {
            if (binding < kDirectBindings) {
                return (binding < direct.size()) ? &direct[binding] : nullptr;
            }
            auto it = extra.find(binding);
            return (it != extra.end()) ? &it->second : nullptr;
        }
    };
    // ds_id -> flat DsSetSlots (eliminates nested unordered_map & per-binding heap churn)
    std::unordered_map<uint64_t, DsSetSlots> ds_slots_;
};

// Streaming atomic writer for SMSN01 snapshots (constant RAM overhead regardless of VRAM size).
class SnapshotWriter {
public:
    SnapshotWriter() = default;
    ~SnapshotWriter();
    SnapshotWriter(const SnapshotWriter&) = delete;
    SnapshotWriter& operator=(const SnapshotWriter&) = delete;

    bool open(const std::string& path, const SnapshotHeader& hdr,
              int zstd_level = 1, int zstd_workers = 4, std::string* err_out = nullptr);

    // Writes a section whose payload is optionally prefixed with uncompressed metadata `prefix`,
    // followed by bulk bytes `data` compressed with Zstd (or encoded as ALL_ZERO if all-zero).
    bool write_section(uint32_t tag,
                       const uint8_t* prefix, size_t prefix_len,
                       const uint8_t* data, size_t data_len,
                       bool allow_zero_opt,
                       std::string* err_out = nullptr,
                       bool* out_was_zero = nullptr);

    // Write a section with an explicit codec and pre-encoded payload (e.g. kSnapCodecCasChunks).
    bool write_preencoded_section(uint32_t tag, uint8_t codec,
                                  const uint8_t* prefix, size_t prefix_len,
                                  uint64_t data_raw_len,
                                  const uint8_t* comp_data, size_t comp_len,
                                  std::string* err_out = nullptr);

    bool finish(std::string& out_sha256_hex, std::string* err_out = nullptr);
    void abort();

    uint64_t total_raw_bytes() const noexcept { return total_raw_bytes_; }
    uint64_t total_disk_bytes() const noexcept { return total_written_bytes_; }

private:
    bool enqueue_io_buf(std::vector<uint8_t>&& buf, std::string* err_out);
    std::vector<uint8_t> acquire_io_buf(size_t reserve_bytes);
    void io_worker_loop();
    bool stop_and_join_io(bool drain, std::string* err_out);
    bool write_raw_sync(const uint8_t* p, size_t n, std::string* err_out);

    FILE* fp_ = nullptr;
    std::vector<uint8_t> io_buf_;
    std::string final_path_;
    std::string tmp_path_;
    smrast::common::Sha256Stream sha_;
    ZstdEnc zstd_enc_;
    bool has_zstd_ = false;
    std::vector<uint8_t> comp_scratch_;
    uint64_t total_raw_bytes_ = 0ull;
    uint64_t total_comp_bytes_ = 0ull;
    uint64_t total_written_bytes_ = 0ull;
    bool finished_ = false;

    // Pipelined async IO + hardware SHA-256 worker (overlaps fwrite+SHA256 with Zstd & GPU DMA!)
    std::thread io_thread_;
    std::mutex io_mtx_;
    std::condition_variable io_cv_;
    std::condition_variable io_drain_cv_;
    std::deque<std::vector<uint8_t>> io_queue_;
    std::deque<std::vector<uint8_t>> io_free_;
    bool io_stop_ = false;
    bool io_abort_ = false;
    bool io_failed_ = false;
    std::string io_err_;
};

struct SnapshotSectionView {
    uint32_t tag = 0u;
    uint8_t codec = 0u;
    uint32_t prefix_len = 0u;
    uint64_t data_raw_len = 0ull;
    std::vector<uint8_t> prefix;
    std::vector<uint8_t> data; // empty when codec == kSnapCodecAllZero!
    bool is_all_zero() const noexcept { return codec == kSnapCodecAllZero; }
};

// Streaming verifier & reader for SMSN01 snapshots.
class SnapshotReader {
public:
    SnapshotReader() = default;
    ~SnapshotReader();
    SnapshotReader(const SnapshotReader&) = delete;
    SnapshotReader& operator=(const SnapshotReader&) = delete;

    void add_cas_dir(const std::string& dir);

    bool open(const std::string& path, const ZstdDec& zstd, SnapshotHeader& out_hdr,
              std::string* err_out = nullptr);

    // Reads the next section. Returns true with out_eof=true after verifying SEC_END + SHA-256 seal!
    // Returns false on any I/O, decompression, format, or integrity error (fail-closed).
    bool next_section(SnapshotSectionView& out_sec, bool& out_eof, std::string* err_out = nullptr);

    void close();

private:
    bool read_raw_hashed(uint8_t* dst, size_t n, std::string* err_out);
    bool read_raw_unhashed(uint8_t* dst, size_t n, std::string* err_out);

    FILE* fp_ = nullptr;
    std::vector<uint8_t> io_buf_;
    const ZstdDec* zstd_ = nullptr;
    smrast::common::Sha256Stream sha_;
    std::vector<uint8_t> comp_scratch_;
    std::vector<std::string> cas_dirs_;
    uint64_t file_size_ = 0ull;
    uint64_t bytes_read_ = 0ull;
    bool eof_verified_ = false;
};

struct SnapCasStats {
    uint64_t src_file_bytes = 0ull;
    uint64_t dst_file_bytes = 0ull;
    uint64_t raw_bulk_bytes = 0ull;
    uint64_t zero_chunk_bytes = 0ull;
    uint64_t cas_chunks_total = 0ull;
    uint64_t cas_chunks_new = 0ull;
    uint64_t cas_chunks_reused = 0ull;
    uint64_t cas_new_disk_bytes = 0ull;
    uint64_t cas_reused_raw_bytes = 0ull;
};

// Recompress an SMSN01 snapshot with FastCDC content-addressed deduplication into cas_dir.
// If cas_dir is empty, performs single-file archival Zstd recompression without external CAS.
bool snap_compress_to_cas(const std::string& src_path, const std::string& dst_path,
                          const std::string& cas_dir, int zstd_level, int zstd_workers,
                          SnapCasStats& out_stats, std::string* err_out = nullptr);

// Fast (<1 ms) header-only inspection (checks magic, version, file size >= header+32B, parses metadata).
bool inspect_replay_snapshot_header(const std::string& path, SnapshotHeader& out_hdr,
                                    std::string* err_out = nullptr);

// Full streaming SHA-256 integrity verification (constant RAM, fail-closed on corruption/truncation).
bool verify_replay_snapshot_file(const std::string& path, SnapshotHeader& out_hdr,
                                 std::string* err_out = nullptr);

// Detect whether `path` starts with SMSN01 snapshot magic (vs legacy SMCK01 checkpoint magic).
bool is_replay_snapshot_file(const std::string& path);

} // namespace smrast::replay
