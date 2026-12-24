#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <unordered_set>
#include <utility>

// Offline DX12 -> DX11-style Trace Compiler (.smcl v4.1 -> v4.2 compiled fast-path)
// Pure-logic optimization passes (SmWriteCoalescer, SmDescStateTracker, SmCrossFrameHazardTracker)
// have zero Vulkan/zstd runtime dependency and are directly unit-tested under ASan/UBSan.

static constexpr uint8_t SMCL_OP_UPLOAD_BATCH_CODE        = 0x6Fu;
static constexpr uint8_t SMCL_OP_FRAME_PIPELINE_HINT_CODE = 0x70u;

static constexpr uint8_t SMCL_UPLOAD_FLAG_DISJOINT_ALIGNED = 1u << 0;
static constexpr uint8_t SMCL_UPLOAD_FLAG_WAR_FREE         = 1u << 1;
static constexpr uint8_t SMCL_UPLOAD_FLAG_XOR              = 1u << 2; // payload is XOR'd against previous committed GPU shadow
static constexpr uint8_t SMCL_UPLOAD_FLAG_SHUFFLE4         = 1u << 3; // payload is 4-byte plane-shuffled (IEEE-754 float32 transpose)

// Multi-frame GOP Pack container (.smgp.zst) for cross-frame Zstd Long-Distance Matching (--long)
static constexpr uint64_t SM_GOP_PACK_MAGIC     = 0x00313050474D53ull; // "SMGP01\0\0"
static constexpr uint32_t SM_GOP_PACK_VERSION   = 1u;
static constexpr uint32_t SM_GOP_PACK_VERSION_2 = 2u; // v2 embeds GOP-local .cb pool blobs in the same Zstd --long stream

struct SmGopFrameEntry {
    uint64_t frame_id = 0;
    uint32_t raw_off = 0;
    uint32_t raw_len = 0;
};
static_assert(sizeof(SmGopFrameEntry) == 16u, "SmGopFrameEntry must be 16 bytes");

struct SmGopBlobEntry {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    uint64_t raw_off = 0;
    uint32_t raw_len = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(SmGopBlobEntry) == 32u, "SmGopBlobEntry must be 32 bytes");

struct SmGopBlobInput {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    std::vector<uint8_t> data;
};

static constexpr uint8_t SMCL_PIPE_HINT_DS_HAZARD_PREV1    = 1u << 0;
static constexpr uint8_t SMCL_PIPE_HINT_LIFECYCLE_OP       = 1u << 1;
static constexpr uint8_t SMCL_PIPE_HINT_WAR_FREE_MEM       = 1u << 2;

struct SmUploadSpan {
    uint64_t dst_off = 0;
    uint32_t len = 0;
};

struct SmUploadMemGroup {
    uint64_t mem_id = 0;
    std::vector<SmUploadSpan> spans;
};

struct SmUploadBatch {
    uint8_t flags = SMCL_UPLOAD_FLAG_DISJOINT_ALIGNED;
    uint8_t war_lane_mask = 0x7u;
    std::vector<SmUploadMemGroup> groups;
    std::vector<uint8_t> payload; // contiguous bytes in exact (group, span) order
};

// Pass 1: Exact Shadow-Memory Write Coalescer, XOR Folder, and Dead/No-Op Byte Eliminator.
// Tracks exact committed GPU-visible host memory per mem_id and emits minimal sorted,
// strictly disjoint, 4-byte-aligned spans at each GPU consumption boundary (epoch).
class SmWriteCoalescer {
public:
    explicit SmWriteCoalescer(uint32_t coalesce_gap_bytes = 256u)
        : coalesce_gap_(coalesce_gap_bytes) {}

    void set_coalesce_gap(uint32_t gap_bytes) { coalesce_gap_ = gap_bytes; }
    uint32_t coalesce_gap() const { return coalesce_gap_; }
    void set_adaptive_xor(bool enable) { adaptive_xor_ = enable; }
    bool adaptive_xor() const { return adaptive_xor_; }
    void set_byte_shuffle(bool enable) { byte_shuffle_ = enable; }
    bool byte_shuffle() const { return byte_shuffle_; }

    // Register allocation / free of a host-visible memory object.
    void on_alloc_mem(uint64_t mem_id, uint64_t size_bytes);
    void on_free_mem(uint64_t mem_id);

    // Record a raw or XOR write within the current epoch.
    void record_write(uint64_t mem_id, uint64_t off, const uint8_t* data, size_t len, bool is_xor);

    // Update committed+staging shadow directly for a large pass-through pool write (caller must flush_epoch first).
    void apply_external_committed_write(uint64_t mem_id, uint64_t off, const uint8_t* data, size_t len);

    // Invalidate committed CPU shadow after a GPU write or memory alias so subsequent CPU writes
    // restoring an earlier byte value are NEVER eliminated as false no-ops (P0-09).
    void invalidate_gpu_write(uint64_t mem_id, uint64_t off, uint64_t len);
    void invalidate_all_gpu_writes(uint64_t mem_id);
    // Mark memory as modified outside the coalescer (e.g. init pass-through) so future
    // shadow growth initializes known_valid=0 (unknown) and never suppresses a restoring write.
    void mark_untracked_external(uint64_t mem_id);
    bool is_untracked_external(uint64_t mem_id) const;
    // Mid-session snapshot clips start with pre-existing non-zero memory shadows outside init.smcl*;
    // treat any memory not allocated within this clip as untracked_external!
    void set_default_untracked_external(bool v) { default_untracked_external_ = v; }
    void mark_gpu_writable(uint64_t mem_id);
    void invalidate_all_gpu_writable();

    bool has_pending() const { return !dirty_mems_.empty(); }

    // Flush all pending writes for the current epoch into a compact, sorted, disjoint batch.
    // Returns false if all writes cancelled out (100% dead / no-op bytes).
    bool flush_epoch(uint8_t war_lane_mask, SmUploadBatch& out_batch);

    // Statistics
    uint64_t stat_input_writes = 0;
    uint64_t stat_input_xor_writes = 0;
    uint64_t stat_input_bytes = 0;
    uint64_t stat_output_batches = 0;
    uint64_t stat_output_xor_batches = 0;
    uint64_t stat_output_shuffle_batches = 0;
    uint64_t stat_output_spans = 0;
    uint64_t stat_output_bytes = 0;
    uint64_t stat_noop_epochs = 0;

private:
    struct MemShadow {
        uint64_t alloc_size = 0;
        std::vector<uint8_t> committed;
        std::vector<uint8_t> staging;
        std::vector<uint8_t> known_valid; // == valid_tag: KnownCPUBytes; != valid_tag (incl. 0): UnknownAfterGPUWrite/Alias
        uint8_t valid_tag = 1u;           // generation tag in [1..255], bumped O(1) on invalidate_all_gpu_writes
        bool has_valid_since_inv = false; // true iff any byte in known_valid currently holds valid_tag
        bool in_valid_gpu_list = false;
        bool untracked_external = false;  // true iff init/external writes bypassed shadow (future growth -> unknown)
        std::vector<std::pair<uint64_t, uint64_t>> dirty_ivs;
        bool is_dirty = false;
    };

    void mark_has_valid(uint64_t mem_id, MemShadow& sh);

    uint32_t coalesce_gap_ = 256u;
    bool adaptive_xor_ = true;
    bool byte_shuffle_ = false;
    std::unordered_map<uint64_t, MemShadow> mems_;
    std::vector<uint64_t> dirty_mems_;
    bool default_untracked_external_ = false;
    std::unordered_set<uint64_t> gpu_writable_mems_;
    std::vector<uint64_t> valid_gpu_mems_;
};

struct SmCopyDsEntry {
    uint64_t src_set = 0;
    uint32_t src_binding = 0;
    uint32_t src_elem = 0;
    uint64_t dst_set = 0;
    uint32_t dst_binding = 0;
    uint32_t dst_elem = 0;
    uint32_t count = 0;
};

// Pass 2: Exact Handle-Generation-Aware Descriptor State Machine.
// Eliminates provably redundant/no-op VkCopyDescriptorSet & VkWriteDescriptorSet writes,
// preserves exact intra-epoch RAW/WAR ordering via sub-batch flushing, and coalesces
// contiguous descriptor copies into maximal runs per epoch.
class SmDescStateTracker {
public:
    // Handle lifecycle tracking (prevents ABA handle-reuse false no-op matches).
    void on_handle_event(uint8_t kind, uint64_t handle_id);
    uint64_t handle_gen(uint8_t kind, uint64_t handle_id) const;

    void on_alloc_ds(uint64_t ds_id);
    void on_destroy_ds(uint64_t ds_id);

    // Record a single descriptor slot write (canonical payload bytes ALREADY include handle_gens).
    // Returns true if the slot actually changed (write must be kept); false if 100% no-op.
    // Caller MUST flush pending copies before calling record_write_slot if ordering matters.
    bool record_write_slot(uint64_t ds_id, uint32_t binding, uint32_t elem,
                           const uint8_t* canon_payload, size_t canon_len);

    // Queue a CopyDescriptorSet operation into the current epoch's pending sub-batch.
    // Automatically flushes into out_flushed_batches if an intra-epoch RAW/WAR hazard occurs.
    void record_copy(const SmCopyDsEntry& entry,
                     std::vector<std::vector<SmCopyDsEntry>>& out_flushed_batches);

    // Flush any pending copies at an epoch / submit / UPDATE_DS / lifecycle boundary.
    void flush_copies(std::vector<std::vector<SmCopyDsEntry>>& out_flushed_batches);

    bool has_pending_copies() const { return !pending_dsts_.empty(); }

    // Per-frame mutated descriptor tracking for Pass 3 (Cross-Frame Hazard Tracker).
    void begin_frame();
    const std::unordered_set<uint64_t>& frame_mutated_slots() const { return frame_mutated_; }
    const std::unordered_set<uint64_t>& frame_touched_slots() const { return frame_touched_; }

    // Statistics
    uint64_t stat_copy_ops_in = 0;
    uint64_t stat_copy_entries_in = 0;
    uint64_t stat_copy_slots_in = 0;
    uint64_t stat_copy_slots_overwritten = 0;
    uint64_t stat_copy_slots_noop = 0;
    uint64_t stat_copy_batches_out = 0;
    uint64_t stat_copy_entries_out = 0;
    uint64_t stat_copy_slots_out = 0;
    uint64_t stat_write_slots_in = 0;
    uint64_t stat_write_slots_noop = 0;

private:
    static inline uint64_t pack_be(uint32_t binding, uint32_t elem) {
        return (static_cast<uint64_t>(binding) << 32) | static_cast<uint64_t>(elem);
    }
    static inline uint64_t slot_fingerprint(uint64_t ds_id, uint32_t binding, uint32_t elem) {
        uint64_t h = ds_id * 0x9E3779B97F4A7C15ull;
        h ^= (static_cast<uint64_t>(binding) << 32) | static_cast<uint64_t>(elem);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ull;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBull;
        return h ^ (h >> 31);
    }

    struct PendingCopy {
        uint64_t src_set = 0;
        uint32_t src_binding = 0;
        uint32_t src_elem = 0;
        uint64_t dst_set = 0;
        uint32_t dst_binding = 0;
        uint32_t dst_elem = 0;
        uint64_t src_val_id = 0;
    };

    uint64_t get_or_init_committed(uint64_t ds_id, uint64_t be);
    uint64_t intern_write_payload(const uint8_t* data, size_t len);

    uint64_t next_val_id_ = 1;
    // (kind << 56) ^ handle_id -> monotonic generation
    std::unordered_map<uint64_t, uint64_t> handle_gens_;
    // ds_id -> (pack_be(binding, elem) -> val_id)
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, uint64_t>> committed_;
    // Canonical write payload bytes -> val_id
    std::unordered_map<std::string, uint64_t> payload_intern_;

    // Pending intra-epoch COPY_DS sub-batch:
    // dst_ds -> (dst_be -> index into pending_list_)
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, size_t>> pending_dsts_;
    // src_ds -> set of src_be read in current pending sub-batch
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> pending_srcs_;
    std::vector<PendingCopy> pending_list_;

    // Per-frame slot fingerprints (mutated = actually changed, touched = written/copied)
    std::unordered_set<uint64_t> frame_mutated_;
    std::unordered_set<uint64_t> frame_touched_;
};

// Pass 3: Cross-Frame Pipeline Depth & Hazard Analyzer.
// Computes exact safe_depth (1 or 2+) for each frame based on whether the current frame
// mutates any descriptor slot touched by frame F-1 / F-2 or performs lifecycle ops.
struct SmFramePipelineHint {
    uint8_t flags = 0;
    uint16_t safe_depth = 1;
};

class SmCrossFrameHazardTracker {
public:
    explicit SmCrossFrameHazardTracker(uint16_t max_depth = 2u) : max_depth_(max_depth) {}

    SmFramePipelineHint finish_frame(const std::unordered_set<uint64_t>& mutated_slots,
                                     const std::unordered_set<uint64_t>& touched_slots,
                                     bool has_lifecycle_op);

private:
    uint16_t max_depth_ = 2u;
    // Ring of recent frames' touched slot sets: history_[0] = F-1, history_[1] = F-2, ...
    std::vector<std::unordered_set<uint64_t>> history_;
};

// Serialization helpers for SMCL_OP_UPLOAD_BATCH (0x6F) & SMCL_OP_FRAME_PIPELINE_HINT (0x70)
void sm_encode_upload_batch(const SmUploadBatch& batch, std::vector<uint8_t>& out);
void sm_encode_pipeline_hint(const SmFramePipelineHint& hint, std::vector<uint8_t>& out);

// Multi-frame GOP pack encode/decode helpers (.smgp / .smgp.zst)
void sm_shuffle4(const uint8_t* src, uint8_t* dst, size_t len) noexcept;
void sm_unshuffle4(const uint8_t* src, uint8_t* dst, size_t len) noexcept;
void sm_encode_gop_pack(const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& frames,
                        std::vector<uint8_t>& out_pack);
void sm_encode_gop_pack_v2(const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& frames,
                           const std::vector<SmGopBlobInput>& blobs,
                           std::vector<uint8_t>& out_pack);
bool sm_decode_gop_pack_index(const uint8_t* pack_data, size_t pack_len,
                              std::vector<SmGopFrameEntry>& out_entries,
                              std::vector<SmGopBlobEntry>* out_blobs = nullptr);

// Pass 5 helper: Exact 2-Bank Ping-Pong Descriptor Set Renamer (DX11 MAP_WRITE_DISCARD for Bindless Heaps).
// Guarantees Bank[cur_bank] holds 100% bit-exact logical state before every submit while
// NEVER mutating Bank[1 - cur_bank] (which remains read-only for in-flight frame F-1 on GPU).
class SmDescPingPongBank {
public:
    void register_pingpong_set(uint64_t orig_ds_id, uint64_t clone_ds_id);
    bool is_pingpong_set(uint64_t orig_ds_id) const;
    uint64_t bank_ds_id(uint64_t orig_ds_id, uint8_t bank) const;

    // Begin a frame targeting cur_bank (0 or 1).
    void begin_frame(uint8_t cur_bank);
    uint8_t current_bank() const { return cur_bank_; }

    // Record that slot (binding, elem) of orig_ds_id was mutated on cur_bank_ (marks other bank stale).
    void mark_mutated(uint64_t orig_ds_id, uint32_t binding, uint32_t elem);

    // Clear all stale state for orig_ds_id (on ALLOC_DS / re-allocation).
    void on_alloc_ds(uint64_t orig_ds_id);

    // Emit catch-up CopyDS entries from Bank[1 - cur_bank_] -> Bank[cur_bank_] for any stale slot
    // NOT in skip_slots_by_orig_ds (slots already being overwritten in this epoch), then clear cur_bank_'s stale set.
    void emit_catchup_copies(
        const std::unordered_map<uint64_t, std::unordered_set<uint64_t>>& skip_slots_by_orig_ds,
        std::vector<SmCopyDsEntry>& out_copies);

    uint64_t stat_catchup_slots = 0;
    uint64_t stat_catchup_entries = 0;

private:
    static inline uint64_t pack_be(uint32_t b, uint32_t e) {
        return (static_cast<uint64_t>(b) << 32) | static_cast<uint64_t>(e);
    }

    uint8_t cur_bank_ = 0u;
    std::unordered_map<uint64_t, uint64_t> orig_to_clone_;
    // stale_[bank][orig_ds_id] = set of packed (binding<<32 | elem) outdated in `bank`
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> stale_[2];
};

// Pure-logic SmSecCmd binary CB scanner/rewriter for Pass 4 (Dead Pruning) and Pass 5 (BIND_DS Ping-Pong Renaming).
// Scans all commands in a raw .cb blob, records bound pipe_ids & ds_ids, and optionally rewrites
// BIND_DS handles via ds_remap into out_rewritten (returns true if any byte was modified).
bool sm_scan_and_rewrite_cb_blob(
    const uint8_t* cb_data, size_t cb_len,
    std::unordered_set<uint64_t>* out_bound_pipes,
    std::unordered_set<uint64_t>* out_bound_ds,
    const std::unordered_map<uint64_t, uint64_t>* ds_remap,
    std::vector<uint8_t>* out_rewritten);

enum class SmPoolClosureMode : uint8_t {
    Hardlink = 0u, // Hermetic hardlink closure (automatic copy fallback on EXDEV)
    Copy     = 1u, // Full standalone byte copy closure
    Symlink  = 2u, // Legacy symlink (non-hermetic, opt-in only)
};

// Full offline directory compiler options & stats
struct SmTraceCompileOptions {
    std::string src_dir;
    std::string dst_dir;
    uint32_t coalesce_gap = 0u;
    uint32_t keep_large_pool_kb = 1u;   // Keep POOL_BLOB_REF/CHUNKS_REF >= N KB in pool/ to avoid duplicating pooled assets (0 = inline all)
    bool optimize_mem = true;
    bool adaptive_xor = true;           // Adaptive frame-to-frame XOR on UPLOAD_BATCH (only when strictly more sparse)
    bool byte_shuffle = false;          // Adaptive 4-byte IEEE-754 plane shuffle on aligned UPLOAD_BATCH payloads
    bool pack_gop_cbs = false;          // Embed GOP-local .cb pool blobs into SMGP01 v2 packs (Zstd --long cross-frame CB compression)
    bool optimize_copy_ds = true;
    bool prune_dead_objects = true;     // Pass 4: prune never-bound pipelines & dead shader modules
    bool rename_ds_pingpong = true;     // Pass 5: 2-bank ping-pong renaming for dynamic bindless descriptor sets
    bool flatten_single_queue = false;  // Pass 3: deterministic single-queue DAG flattening
    uint64_t trim_start_frame = 0;      // Pass 6: fold frames < N into chunked init_pNNN.smcl.zst (0 = disabled)
    uint32_t gop_size = 32u;            // Pack N compiled frames per .smgp.zst for cross-frame zstd --long (0 = legacy per-frame)
    int zstd_long_log = 27;             // Zstd LDM windowLog (27 = 128 MB, 28 = 256 MB, 0 = disable LDM)
    int zstd_level = 3;
    uint64_t max_frames = 0; // 0 = all frames
    SmPoolClosureMode pool_closure = SmPoolClosureMode::Hardlink;
};

struct SmTraceCompileStats {
    uint64_t frames_compiled = 0;
    uint64_t frames_folded_init = 0;
    uint64_t init_chunks_written = 0;
    uint64_t gop_packs_written = 0;
    uint64_t src_raw_bytes = 0;
    uint64_t dst_raw_bytes = 0;
    uint64_t src_disk_bytes = 0;
    uint64_t dst_disk_bytes = 0;
    uint64_t mem_writes_in = 0;
    uint64_t mem_xor_in = 0;
    uint64_t mem_bytes_in = 0;
    uint64_t upload_batches_out = 0;
    uint64_t upload_xor_batches_out = 0;
    uint64_t upload_shuffle_batches_out = 0;
    uint64_t gop_cbs_packed = 0;
    uint64_t gop_cb_raw_bytes = 0;
    uint64_t upload_spans_out = 0;
    uint64_t upload_bytes_out = 0;
    uint64_t copy_ds_ops_in = 0;
    uint64_t copy_ds_entries_in = 0;
    uint64_t copy_ds_batches_out = 0;
    uint64_t copy_ds_entries_out = 0;
    uint64_t copy_ds_slots_noop = 0;
    uint64_t pipes_total = 0;
    uint64_t pipes_pruned = 0;
    uint64_t mods_total = 0;
    uint64_t mods_pruned = 0;
    uint64_t pingpong_ds_cloned = 0;
    uint64_t pingpong_catchup_slots = 0;
    uint64_t cbs_rewritten = 0;
    uint64_t submits_in = 0;
    uint64_t submits_flattened = 0;
    uint64_t frames_depth1 = 0;
    uint64_t frames_depth2 = 0;
    double elapsed_sec = 0.0;
};

bool sm_compile_trace_dir(const SmTraceCompileOptions& opts, SmTraceCompileStats& out_stats);
