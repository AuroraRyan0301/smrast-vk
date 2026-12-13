#pragma once
// GOP-Boundary Replay Checkpoint Serializer & Integrity Verifier (Section 5.5).
// Binary format "SMCK01\0\0" sealed with a trailing 32-byte SHA-256 digest:
//   - Frame ID, active queue/timeline semaphore values
//   - Active host-visible memory shadows (mem_id, size, full byte payload)
//   - Active BDA relocation mappings (rec_bda, size, live_bda)
//   - Active image subresource layouts (img_id, mip, layer, vk_layout)
// Enables deterministic random-access farm shard resumption at GOP boundaries.

#include <cstdint>
#include <string>
#include <vector>

namespace smrast::replay {

inline constexpr uint64_t kCheckpointMagic   = 0x0031304B434D53ull; // "SMCK01\0\0"
inline constexpr uint32_t kCheckpointVersion = 2u;
inline constexpr uint32_t kCheckpointFlagHasPostInitDynamicObjects = 1u << 0u;

struct CheckpointMemEntry {
    uint64_t mem_id = 0u;
    uint32_t mem_type_idx = 0u;
    uint32_t flags = 0u;
    std::vector<uint8_t> bytes;
};

struct CheckpointBdaEntry {
    uint64_t rec_bda = 0u;
    uint64_t size = 0u;
    uint64_t live_bda = 0u;
};

struct CheckpointLayoutEntry {
    uint64_t img_id = 0u;
    uint32_t mip = 0u;
    uint32_t layer = 0u;
    uint32_t vk_layout = 0u;
};

struct CheckpointSemEntry {
    uint64_t sem_id = 0u;
    uint64_t timeline_value = 0u;
};

struct ReplayCheckpoint {
    uint64_t frame_id = 0u;
    uint64_t generation = 0u;
    uint32_t version = kCheckpointVersion;
    bool has_post_init_dynamic_objects = false;
    uint64_t post_init_object_count = 0u;
    std::string trace_digest_sha256;
    std::string backend_fingerprint;
    std::vector<CheckpointMemEntry> memories;
    std::vector<CheckpointBdaEntry> bda_relocs;
    std::vector<CheckpointLayoutEntry> image_layouts;
    std::vector<CheckpointSemEntry> timeline_sems;
    std::string checkpoint_sha256_hex; // populated on save/load
};

// Serialize checkpoint atomically (.tmp -> rename) with trailing SHA-256 seal.
bool save_replay_checkpoint(const std::string& path,
                            ReplayCheckpoint& ckpt,
                            std::string* err_out = nullptr);

// Load and verify trailing SHA-256 integrity seal (fail-closed on truncation or bit-flip!).
bool load_replay_checkpoint(const std::string& path,
                            ReplayCheckpoint& out_ckpt,
                            std::string* err_out = nullptr);

} // namespace smrast::replay
