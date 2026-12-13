#pragma once
// Shared checked arithmetic, explicit little-endian readers, JSON escaping & EvidenceClass enum (P1-01 / P1-04).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace smrast::common {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline uint16_t load_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(load_le32(p)) | (static_cast<uint64_t>(load_le32(p + 4)) << 32u);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    store_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    store_le32(p + 4, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFull));
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

// Strict provenance evidence classification (P1-04 / P1-07):
// Never conflates sampled fingerprint matches with full-content digests or verified native references.
enum class EvidenceClass : uint8_t {
    Unsupported                 = 0,
    SampledFingerprint          = 1, // e.g. IB head+tail or raw-buf 4KB+1KB fingerprint
    UniqueFingerprintInSnapshot = 2, // sampled fingerprint with exactly 1 candidate in pinned game snapshot
    FullContentDigest           = 3, // full mip / full-payload content digest
    VerifiedNativeReference     = 4, // native engine reference / verified Part->LOD closure
    Ambiguous                   = 5, // >1 candidate assets share this key; never silently collapse!
};

inline const char* evidence_class_name(EvidenceClass ec) noexcept {
    switch (ec) {
        case EvidenceClass::Unsupported:                 return "unsupported";
        case EvidenceClass::SampledFingerprint:          return "sampled_fingerprint";
        case EvidenceClass::UniqueFingerprintInSnapshot: return "unique_fingerprint_in_snapshot";
        case EvidenceClass::FullContentDigest:           return "full_content_digest";
        case EvidenceClass::VerifiedNativeReference:     return "verified_native_reference";
        case EvidenceClass::Ambiguous:                   return "ambiguous";
    }
    return "unsupported";
}

} // namespace smrast::common
