#pragma once
// USD ArResolver-Style Frozen Asset Resolver Context & Weta Manuka Batch Resolver (Section 5.2).
// Guarantees:
//   - Job startup freezes logical paths -> immutable CAS URIs (cas://sha256/<digest>) + snapshot_digest.
//   - Rejects floating "latest" references during replay/resolve.
//   - Strictly separates asset_revision, instance_lineage, and draw_occurrence.
//   - Resolves unique (binding_key, content_version) tuples ONCE per TapEpoch, then scatters O(1) to pixels.

#include "smrast/asset/smas02_reader.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace smrast::asset {

struct ResolverContext {
    std::string game_id;
    std::string build_id;
    uint64_t database_revision = 0u;
    std::string snapshot_digest_sha256; // 64-hex SHA-256 of pinned SMAS02 snapshot
    std::string cas_uri;                // "cas://sha256/<64-hex>"
    bool frozen = false;

    // Bind logical snapshot path -> immutable CAS context from an already-verified Smas02MmapIndex.
    // Fails closed if `logical_ref` contains floating tags ("latest", "head", "current") or index is not open.
    bool freeze_from_smas02(const std::string& logical_ref,
                            const Smas02MmapIndex& index,
                            std::string* err_out = nullptr);

    // Validate that an external asset URI is pinned (rejects floating "latest" during render).
    static bool is_pinned_uri(const std::string& uri) noexcept;
};

struct BindingResolveKey {
    uint64_t binding_handle = 0u;
    uint64_t content_version = 0u;
    uint64_t content_hash = 0u;
    uint8_t  fingerprint_kind = 0u;

    bool operator==(const BindingResolveKey& o) const noexcept {
        return binding_handle == o.binding_handle &&
               content_version == o.content_version &&
               content_hash == o.content_hash &&
               fingerprint_kind == o.fingerprint_kind;
    }
};

struct BindingResolveKeyHash {
    size_t operator()(const BindingResolveKey& k) const noexcept {
        uint64_t h = k.binding_handle * 0x9E3779B97F4A7C15ull;
        h ^= k.content_version * 0xBF58476D1CE4E5B9ull;
        h ^= k.content_hash * 0x94D049BB133111EBull;
        h ^= static_cast<uint64_t>(k.fingerprint_kind) * 0x517CC1B727220A95ull;
        return static_cast<size_t>(h ^ (h >> 30u));
    }
};

struct ResolvedEntityRecord {
    bool found = false;
    uint32_t asset_revision_id = 0u;    // unique asset_id ONLY when cand_count == 1 (never promoted on ambiguity!)
    uint32_t canonical_group_id = 0u;   // verified same-entity canonical group (LOD/part)
    uint64_t canonical_group_hash = 0u;
    uint32_t candidate_count = 0u;
    smrast::common::EvidenceClass asset_evidence = smrast::common::EvidenceClass::Unsupported;
    smrast::common::EvidenceClass group_evidence = smrast::common::EvidenceClass::Unsupported;
};

// Manuka-style batch resolve-then-scatter for a single TapEpoch:
// Deduplicates repeated binding lookups across millions of pixels into unique (binding, version) batch queries.
class BatchAssetResolver {
public:
    void begin_epoch(const ResolverContext& ctx);

    // Register a unique (binding_handle, content_version, content_hash, kind) and return its compact slot index.
    uint32_t intern_binding(const BindingResolveKey& key);

    // Resolve all interned bindings ONCE against the frozen SMAS02 mmap index.
    // Returns false if context is not frozen or snapshot_digest mismatches the index.
    bool resolve_all(const Smas02MmapIndex& index, std::string* err_out = nullptr);

    // O(1) scatter lookup during pixel materialization.
    const ResolvedEntityRecord& resolved(uint32_t slot_index) const noexcept;

    size_t unique_binding_count() const noexcept { return keys_.size(); }
    uint64_t total_intern_requests() const noexcept { return total_requests_; }

private:
    ResolverContext ctx_{};
    std::unordered_map<BindingResolveKey, uint32_t, BindingResolveKeyHash> key_to_slot_;
    std::vector<BindingResolveKey> keys_;
    std::vector<ResolvedEntityRecord> results_;
    uint64_t total_requests_ = 0u;
};

} // namespace smrast::asset
