#pragma once
// Shared checked arithmetic, explicit little-endian readers, JSON escaping & EvidenceClass enum (P1-01 / P1-04).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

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

// Self-contained streaming FIPS 180-4 SHA-256 (zero external OpenSSL dependency)
struct Sha256Stream {
    uint32_t s[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    size_t buf_len = 0u;
    uint64_t total_bytes = 0ull;

    void reset() noexcept {
        s[0] = 0x6a09e667u; s[1] = 0xbb67ae85u; s[2] = 0x3c6ef372u; s[3] = 0xa54ff53au;
        s[4] = 0x510e527fu; s[5] = 0x9b05688cu; s[6] = 0x1f83d9abu; s[7] = 0x5be0cd19u;
        buf_len = 0u;
        total_bytes = 0ull;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24u) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        s[0] += a; s[1] += b; s[2] += c; s[3] += d;
        s[4] += e; s[5] += f; s[6] += g; s[7] += h;
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("sha,sse4.1,ssse3")))
    static void compress_blocks_shani(uint32_t state[8], const uint8_t* data, size_t nblocks) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        const __m128i shuf = _mm_set_epi64x(0x0c0d0e0f08090a0bull, 0x0405060700010203ull);
        __m128i abef = _mm_set_epi32(static_cast<int>(state[0]), static_cast<int>(state[1]),
                                     static_cast<int>(state[4]), static_cast<int>(state[5]));
        __m128i cdgh = _mm_set_epi32(static_cast<int>(state[2]), static_cast<int>(state[3]),
                                     static_cast<int>(state[6]), static_cast<int>(state[7]));
        for (size_t b = 0u; b < nblocks; ++b, data += 64u) {
            const __m128i abef_save = abef;
            const __m128i cdgh_save = cdgh;

            __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0u)), shuf);
            __m128i msg = _mm_add_epi32(msg0, _mm_loadu_si128(reinterpret_cast<const __m128i*>(K + 0u)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, msg);

            __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16u)), shuf);
            msg = _mm_add_epi32(msg1, _mm_loadu_si128(reinterpret_cast<const __m128i*>(K + 4u)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, msg);
            msg0 = _mm_sha256msg1_epu32(msg0, msg1);

            __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32u)), shuf);
            msg = _mm_add_epi32(msg2, _mm_loadu_si128(reinterpret_cast<const __m128i*>(K + 8u)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, msg);
            msg1 = _mm_sha256msg1_epu32(msg1, msg2);

            __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48u)), shuf);
            msg = _mm_add_epi32(msg3, _mm_loadu_si128(reinterpret_cast<const __m128i*>(K + 12u)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
            __m128i tmp = _mm_alignr_epi8(msg3, msg2, 4);
            msg0 = _mm_add_epi32(msg0, tmp);
            msg0 = _mm_sha256msg2_epu32(msg0, msg3);
            msg = _mm_shuffle_epi32(msg, 0x0E);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, msg);
            msg2 = _mm_sha256msg1_epu32(msg2, msg3);

#define SM_SHANI_STEP4(m_cur, m_next, m_prev1, kp, do_sched) do { \
                __m128i mk = _mm_add_epi32((m_cur), _mm_loadu_si128(reinterpret_cast<const __m128i*>(kp))); \
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, mk); \
                if (do_sched) { \
                    __m128i t = _mm_alignr_epi8((m_cur), (m_prev1), 4); \
                    (m_next) = _mm_add_epi32((m_next), t); \
                    (m_next) = _mm_sha256msg2_epu32((m_next), (m_cur)); \
                } \
                mk = _mm_shuffle_epi32(mk, 0x0E); \
                abef = _mm_sha256rnds2_epu32(abef, cdgh, mk); \
            } while (0)

            SM_SHANI_STEP4(msg0, msg1, msg3, K + 16u, true);  msg3 = _mm_sha256msg1_epu32(msg3, msg0);
            SM_SHANI_STEP4(msg1, msg2, msg0, K + 20u, true);  msg0 = _mm_sha256msg1_epu32(msg0, msg1);
            SM_SHANI_STEP4(msg2, msg3, msg1, K + 24u, true);  msg1 = _mm_sha256msg1_epu32(msg1, msg2);
            SM_SHANI_STEP4(msg3, msg0, msg2, K + 28u, true);  msg2 = _mm_sha256msg1_epu32(msg2, msg3);

            SM_SHANI_STEP4(msg0, msg1, msg3, K + 32u, true);  msg3 = _mm_sha256msg1_epu32(msg3, msg0);
            SM_SHANI_STEP4(msg1, msg2, msg0, K + 36u, true);  msg0 = _mm_sha256msg1_epu32(msg0, msg1);
            SM_SHANI_STEP4(msg2, msg3, msg1, K + 40u, true);  msg1 = _mm_sha256msg1_epu32(msg1, msg2);
            SM_SHANI_STEP4(msg3, msg0, msg2, K + 44u, true);  msg2 = _mm_sha256msg1_epu32(msg2, msg3);

            SM_SHANI_STEP4(msg0, msg1, msg3, K + 48u, true);  msg3 = _mm_sha256msg1_epu32(msg3, msg0);
            SM_SHANI_STEP4(msg1, msg2, msg0, K + 52u, true);
            SM_SHANI_STEP4(msg2, msg3, msg1, K + 56u, true);
            SM_SHANI_STEP4(msg3, msg0, msg2, K + 60u, false);
#undef SM_SHANI_STEP4

            abef = _mm_add_epi32(abef, abef_save);
            cdgh = _mm_add_epi32(cdgh, cdgh_save);
        }
        alignas(16) uint32_t o0[4], o1[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(o0), abef);
        _mm_store_si128(reinterpret_cast<__m128i*>(o1), cdgh);
        state[0] = o0[3]; state[1] = o0[2]; state[2] = o1[3]; state[3] = o1[2];
        state[4] = o0[1]; state[5] = o0[0]; state[6] = o1[1]; state[7] = o1[0];
    }
    static bool cpu_has_shani() noexcept {
        static const bool ok = (__builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("ssse3"));
        return ok;
    }
#endif

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        total_bytes += static_cast<uint64_t>(len);
        size_t off = 0u;
        if (buf_len > 0u) {
            const size_t take = std::min<size_t>(64u - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64u) {
                compress(buf);
                buf_len = 0u;
            }
        }
        const size_t nblocks = (len - off) >> 6u;
        if (nblocks > 0u) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (cpu_has_shani()) {
                compress_blocks_shani(s, data + off, nblocks);
                off += nblocks << 6u;
            } else
#endif
            {
                for (size_t b = 0u; b < nblocks; ++b, off += 64u) compress(data + off);
            }
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    std::array<uint8_t, 32> final() noexcept {
        uint8_t tail[128]{};
        if (buf_len > 0u) std::memcpy(tail, buf, buf_len);
        tail[buf_len] = 0x80u;
        const size_t pad_len = (buf_len < 56u) ? 64u : 128u;
        const uint64_t bit_len = total_bytes * 8ull;
        for (int b = 0; b < 8; ++b) {
            tail[pad_len - 1u - static_cast<size_t>(b)] = static_cast<uint8_t>((bit_len >> (b * 8)) & 0xFFu);
        }
        compress(tail);
        if (pad_len == 128u) compress(tail + 64u);
        std::array<uint8_t, 32> out{};
        for (int j = 0; j < 8; ++j) {
            out[j * 4 + 0] = static_cast<uint8_t>((s[j] >> 24u) & 0xFFu);
            out[j * 4 + 1] = static_cast<uint8_t>((s[j] >> 16u) & 0xFFu);
            out[j * 4 + 2] = static_cast<uint8_t>((s[j] >> 8u) & 0xFFu);
            out[j * 4 + 3] = static_cast<uint8_t>(s[j] & 0xFFu);
        }
        return out;
    }
};

// Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency)
inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t s[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24u) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        s[0] += a; s[1] += b; s[2] += c; s[3] += d;
        s[4] += e; s[5] += f; s[6] += g; s[7] += h;
    };

    size_t i = 0u;
    while (i + 64u <= len) { compress(data + i); i += 64u; }
    uint8_t tail[128]{};
    const size_t rem = len - i;
    if (rem > 0u && data) std::memcpy(tail, data + i, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (int b = 0; b < 8; ++b) {
        tail[pad_len - 1u - static_cast<size_t>(b)] = static_cast<uint8_t>((bit_len >> (b * 8)) & 0xFFu);
    }
    compress(tail);
    if (pad_len == 128u) compress(tail + 64u);

    std::array<uint8_t, 32> out{};
    for (int j = 0; j < 8; ++j) {
        out[j * 4 + 0] = static_cast<uint8_t>((s[j] >> 24u) & 0xFFu);
        out[j * 4 + 1] = static_cast<uint8_t>((s[j] >> 16u) & 0xFFu);
        out[j * 4 + 2] = static_cast<uint8_t>((s[j] >> 8u) & 0xFFu);
        out[j * 4 + 3] = static_cast<uint8_t>(s[j] & 0xFFu);
    }
    return out;
}

inline std::string sha256_hex(const std::array<uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
        out[i * 2u]      = kHex[(d[i] >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[d[i] & 0xFu];
    }
    return out;
}

} // namespace smrast::common
