#pragma once
// Zero-Network, Read-Only Mmap SMAS02 Snapshot Reader (P1-07).
// Worst-case O(1) static open-addressed lookup with compile-time bounded `max_probe`,
// lossless multi-candidate spans, 64-bit string offsets, verified CanonicalGroupId,
// EvidenceClass reporting, and built-in SHA-256 payload verification.

#include "smrast/common/checked_math.h"
#include "smrast_asset_index.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace smrast::asset {

inline constexpr uint64_t kSmas02Magic          = 0x0000323053414D53ull; // "SMAS02\0\0"
inline constexpr uint32_t kSmas02Version        = 2u;
inline constexpr uint32_t kSmas02HeaderBytes    = 160u;
inline constexpr uint32_t kSmas02FlagFullHeaderSha = 1u;

struct Smas02HeaderInfo {
    uint64_t database_revision = 0;
    uint32_t flags = 0;
    std::string game_id;
    std::string build_id;
    std::string sha256_hex;
    uint32_t asset_count = 0;
    uint32_t group_count = 0;
    uint32_t bucket_count = 0;
    uint32_t max_probe = 0;
    uint32_t candidate_count = 0;
};

struct Smas02AssetView {
    uint32_t asset_id = 0;
    uint32_t group_id = 0;
    uint32_t asset_kind = 0;
    uint32_t flags = 0;
    std::string_view logical_id;
    std::string_view path;
    smrast::common::EvidenceClass evidence = smrast::common::EvidenceClass::Unsupported;
};

struct Smas02GroupView {
    uint32_t group_id = 0;
    smrast::common::EvidenceClass evidence = smrast::common::EvidenceClass::Unsupported;
    uint64_t canonical_hash = 0;
    std::string_view name;
    uint32_t member_count = 0;
};

struct Smas02CandidateView {
    uint32_t asset_id = 0;
    uint32_t group_id = 0;
    uint8_t  representation_kind = 0;
    smrast::common::EvidenceClass evidence = smrast::common::EvidenceClass::Unsupported;
    uint32_t meta = 0;
};

struct Smas02LookupResult {
    bool found = false;
    smrast::common::EvidenceClass evidence = smrast::common::EvidenceClass::Unsupported;       // asset-level evidence (compat alias)
    smrast::common::EvidenceClass asset_evidence = smrast::common::EvidenceClass::Unsupported; // exact asset-level evidence
    smrast::common::EvidenceClass group_evidence = smrast::common::EvidenceClass::Unsupported; // exact canonical-group evidence
    uint32_t cand_start = 0;
    uint32_t cand_count = 0;
    uint32_t canonical_group_id = 0;
    uint64_t canonical_group_hash = 0;
    uint32_t unique_asset_id = 0; // non-zero ONLY when cand_count == 1
    uint32_t first_asset_id = 0;  // first candidate asset_id (inspection only; never promoted when cand_count > 1)
    uint32_t meta = 0;
};

class Smas02MmapIndex {
public:
    Smas02MmapIndex() = default;
    ~Smas02MmapIndex();
    Smas02MmapIndex(const Smas02MmapIndex&) = delete;
    Smas02MmapIndex& operator=(const Smas02MmapIndex&) = delete;

    // Open and mmap read-only SMAS02 file, validating all section bounds and SHA-256 digest.
    bool open(const std::string& path, bool verify_sha256 = true, std::string* err_out = nullptr);
    void close();

    bool is_open() const noexcept { return base_ != nullptr; }
    const Smas02HeaderInfo& info() const noexcept { return info_; }

    // Worst-case O(1) lookup bounded by header.max_probe (zero allocations, zero network I/O).
    Smas02LookupResult lookup(uint64_t key_hash, SmAssetFingerprintKind kind) const noexcept;

    bool get_asset(uint32_t asset_id, Smas02AssetView& out) const noexcept;
    bool get_group(uint32_t group_id, Smas02GroupView& out) const noexcept;
    bool get_candidate(uint32_t cand_index, Smas02CandidateView& out) const noexcept;

    // Helper: check if a file starts with SMAS02 magic.
    static bool is_smas02_file(const std::string& path);

private:
    std::string_view slice_string(uint64_t off, uint32_t len) const noexcept;

    const uint8_t* base_ = nullptr;
    size_t mapped_len_ = 0;
    int fd_ = -1;
    uint64_t assets_off_ = 0;
    uint64_t groups_off_ = 0;
    uint64_t buckets_off_ = 0;
    uint64_t cands_off_ = 0;
    uint64_t strings_off_ = 0;
    uint64_t strings_len_ = 0;
    Smas02HeaderInfo info_{};
};

} // namespace smrast::asset
