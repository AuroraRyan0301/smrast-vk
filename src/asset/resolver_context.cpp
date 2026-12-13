#include "smrast/asset/resolver_context.h"

#include <algorithm>
#include <cctype>

namespace smrast::asset {

namespace {

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

} // namespace

bool ResolverContext::is_pinned_uri(const std::string& uri) noexcept {
    if (uri.empty()) return false;
    const std::string lo = to_lower_copy(uri);
    if (lo.find(":latest") != std::string::npos ||
        lo.find("/latest") != std::string::npos ||
        lo.find("@latest") != std::string::npos ||
        lo == "latest" ||
        lo.find("@head") != std::string::npos ||
        lo.find("/current") != std::string::npos) {
        return false;
    }
    return true;
}

bool ResolverContext::freeze_from_smas02(const std::string& logical_ref,
                                         const Smas02MmapIndex& index,
                                         std::string* err_out) {
    frozen = false;
    if (!index.is_open()) {
        if (err_out) *err_out = "ResolverContext: SMAS02 index is not open";
        return false;
    }
    if (!is_pinned_uri(logical_ref)) {
        if (err_out) *err_out = "ResolverContext: floating/unpinned reference forbidden during render: " + logical_ref;
        return false;
    }
    const auto& info = index.info();
    if (info.sha256_hex.size() != 64u) {
        if (err_out) *err_out = "ResolverContext: SMAS02 snapshot missing 64-hex SHA-256 digest";
        return false;
    }
    game_id = info.game_id;
    build_id = info.build_id;
    database_revision = info.database_revision;
    snapshot_digest_sha256 = info.sha256_hex;
    cas_uri = "cas://sha256/" + info.sha256_hex;
    frozen = true;
    return true;
}

void BatchAssetResolver::begin_epoch(const ResolverContext& ctx) {
    ctx_ = ctx;
    key_to_slot_.clear();
    keys_.clear();
    results_.clear();
    total_requests_ = 0u;
}

uint32_t BatchAssetResolver::intern_binding(const BindingResolveKey& key) {
    total_requests_++;
    auto it = key_to_slot_.find(key);
    if (it != key_to_slot_.end()) return it->second;
    const uint32_t slot = static_cast<uint32_t>(keys_.size());
    keys_.push_back(key);
    key_to_slot_.emplace(key, slot);
    return slot;
}

bool BatchAssetResolver::resolve_all(const Smas02MmapIndex& index, std::string* err_out) {
    if (!ctx_.frozen) {
        if (err_out) *err_out = "BatchAssetResolver: ResolverContext is not frozen";
        return false;
    }
    if (!index.is_open()) {
        if (err_out) *err_out = "BatchAssetResolver: SMAS02 index is not open";
        return false;
    }
    if (index.info().sha256_hex != ctx_.snapshot_digest_sha256) {
        if (err_out) *err_out = "BatchAssetResolver: SMAS02 snapshot digest mismatch against frozen ResolverContext";
        return false;
    }
    results_.assign(keys_.size(), ResolvedEntityRecord{});
    for (size_t i = 0; i < keys_.size(); ++i) {
        const auto& k = keys_[i];
        const auto r = index.lookup(k.content_hash, static_cast<SmAssetFingerprintKind>(k.fingerprint_kind));
        ResolvedEntityRecord rec{};
        rec.found = r.found;
        rec.asset_revision_id = r.unique_asset_id; // strictly 0 if cand_count != 1
        rec.canonical_group_id = r.canonical_group_id;
        rec.canonical_group_hash = r.canonical_group_hash;
        rec.candidate_count = r.cand_count;
        rec.asset_evidence = r.asset_evidence;
        rec.group_evidence = r.group_evidence;
        results_[i] = rec;
    }
    return true;
}

const ResolvedEntityRecord& BatchAssetResolver::resolved(uint32_t slot_index) const noexcept {
    static const ResolvedEntityRecord kEmpty{};
    return (slot_index < results_.size()) ? results_[slot_index] : kEmpty;
}

} // namespace smrast::asset
