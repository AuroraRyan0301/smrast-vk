#include "smrast/asset/smas02_reader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace smrast::asset {

namespace {

using smrast::common::checked_add_u64;
using smrast::common::checked_mul_u64;
using smrast::common::load_le32;
using smrast::common::load_le64;

inline uint64_t mix64_smas02(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

inline uint64_t bucket_slot(uint64_t key_hash, uint8_t key_kind, uint64_t mask) noexcept {
    return mix64_smas02(key_hash ^ (static_cast<uint64_t>(key_kind) * 0x9E3779B97F4A7C15ull)) & mask;
}

// Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency)
struct Sha256Ctx {
    uint32_t s[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total = 0;
    uint8_t buf[64]{};
    size_t fill = 0;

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
    }

    void update(const uint8_t* p, size_t n) noexcept {
        total += n;
        size_t i = 0;
        if (fill > 0) {
            size_t take = (64u - fill < n) ? (64u - fill) : n;
            std::memcpy(buf + fill, p, take);
            fill += take;
            i += take;
            if (fill == 64u) { compress(buf); fill = 0; }
        }
        while (i + 64u <= n) { compress(p + i); i += 64u; }
        if (i < n) {
            fill = n - i;
            std::memcpy(buf, p + i, fill);
        }
    }

    void finish(uint8_t out[32]) noexcept {
        const uint64_t bits = total * 8ull;
        buf[fill++] = 0x80u;
        if (fill > 56u) {
            std::memset(buf + fill, 0, 64u - fill);
            compress(buf);
            fill = 0;
        }
        std::memset(buf + fill, 0, 56u - fill);
        for (int i = 0; i < 8; ++i) buf[56 + i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((s[i] >> 24u) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((s[i] >> 16u) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((s[i] >> 8u) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(s[i] & 0xFFu);
        }
    }
};

constexpr size_t kAssetStride  = 48u;
constexpr size_t kGroupStride  = 32u;
constexpr size_t kBucketStride = 32u;
constexpr size_t kCandStride   = 16u;

} // namespace

Smas02MmapIndex::~Smas02MmapIndex() { close(); }

void Smas02MmapIndex::close() {
    if (base_ && mapped_len_ > 0) {
        munmap(const_cast<uint8_t*>(base_), mapped_len_);
    }
    base_ = nullptr;
    mapped_len_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    info_ = {};
}

bool Smas02MmapIndex::is_smas02_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t hdr[8]{};
    const size_t nr = std::fread(hdr, 1, 8, f);
    std::fclose(f);
    return (nr == 8u && load_le64(hdr) == kSmas02Magic);
}

std::string_view Smas02MmapIndex::slice_string(uint64_t off, uint32_t len) const noexcept {
    if (!base_ || len == 0u) return {};
    uint64_t end = 0;
    if (!checked_add_u64(off, len, end) || end > strings_len_) return {};
    return std::string_view(reinterpret_cast<const char*>(base_ + strings_off_ + off), len);
}

bool Smas02MmapIndex::open(const std::string& path, bool verify_sha256, std::string* err_out) {
    close();
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        close();
        return false;
    };

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return fail("Cannot open SMAS02 file: " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(kSmas02HeaderBytes)) {
        return fail("SMAS02 file truncated (< 160 bytes)");
    }
    mapped_len_ = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, mapped_len_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) return fail("mmap failed for SMAS02 file");
    base_ = static_cast<const uint8_t*>(p);

    const uint64_t magic = load_le64(base_ + 0);
    const uint32_t ver   = load_le32(base_ + 8);
    const uint32_t hsz   = load_le32(base_ + 12);
    if (magic != kSmas02Magic || ver != kSmas02Version || hsz != kSmas02HeaderBytes) {
        return fail("Invalid SMAS02 header magic/version/size");
    }

    info_.database_revision = load_le64(base_ + 16);
    info_.flags             = load_le32(base_ + 24);
    const uint32_t hdr_pad0 = load_le32(base_ + 28);
    const uint64_t gid_off  = load_le64(base_ + 32);
    const uint32_t gid_len  = load_le32(base_ + 40);
    const uint32_t bid_len  = load_le32(base_ + 44);
    const uint64_t bid_off  = load_le64(base_ + 48);
    info_.asset_count       = load_le32(base_ + 56);
    info_.group_count       = load_le32(base_ + 60);
    info_.bucket_count      = load_le32(base_ + 64);
    info_.max_probe         = load_le32(base_ + 68);
    info_.candidate_count   = load_le32(base_ + 72);
    const uint32_t hdr_pad1 = load_le32(base_ + 76);
    assets_off_             = load_le64(base_ + 80);
    groups_off_             = load_le64(base_ + 88);
    buckets_off_            = load_le64(base_ + 96);
    cands_off_              = load_le64(base_ + 104);
    strings_off_            = load_le64(base_ + 112);
    strings_len_            = load_le64(base_ + 120);

    if ((info_.flags & ~kSmas02FlagFullHeaderSha) != 0u || hdr_pad0 != 0u || hdr_pad1 != 0u) {
        return fail("SMAS02 unsupported header flags or non-zero reserved field");
    }
    if (info_.bucket_count == 0u || (info_.bucket_count & (info_.bucket_count - 1u)) != 0u) {
        return fail("SMAS02 bucket_count is not a power of two");
    }
    if (info_.max_probe >= info_.bucket_count) {
        return fail("SMAS02 max_probe exceeds bucket_count");
    }

    // Strict contiguous, non-overlapping section layout verification covering exact file size
    uint64_t assets_bytes = 0, groups_bytes = 0, buckets_bytes = 0, cands_bytes = 0;
    uint64_t exp_groups = 0, exp_buckets = 0, exp_cands = 0, exp_strings = 0, exp_end = 0;
    if (!checked_mul_u64(info_.asset_count, kAssetStride, assets_bytes) ||
        !checked_mul_u64(info_.group_count, kGroupStride, groups_bytes) ||
        !checked_mul_u64(info_.bucket_count, kBucketStride, buckets_bytes) ||
        !checked_mul_u64(info_.candidate_count, kCandStride, cands_bytes) ||
        assets_off_ != kSmas02HeaderBytes ||
        !checked_add_u64(assets_off_, assets_bytes, exp_groups) || groups_off_ != exp_groups ||
        !checked_add_u64(groups_off_, groups_bytes, exp_buckets) || buckets_off_ != exp_buckets ||
        !checked_add_u64(buckets_off_, buckets_bytes, exp_cands) || cands_off_ != exp_cands ||
        !checked_add_u64(cands_off_, cands_bytes, exp_strings) || strings_off_ != exp_strings ||
        !checked_add_u64(strings_off_, strings_len_, exp_end) || exp_end != static_cast<uint64_t>(mapped_len_)) {
        return fail("SMAS02 section layout non-contiguous, overlapping, or size mismatch");
    }

    auto valid_str_span = [&](uint64_t off, uint32_t len) -> bool {
        uint64_t end = 0;
        return checked_add_u64(off, len, end) && end <= strings_len_;
    };
    if (!valid_str_span(gid_off, gid_len) || !valid_str_span(bid_off, bid_len)) {
        return fail("SMAS02 header game_id/build_id string span out of bounds");
    }

    const uint8_t* expected_sha = base_ + 128;
    if (verify_sha256) {
        Sha256Ctx sha;
        if ((info_.flags & kSmas02FlagFullHeaderSha) != 0u) {
            sha.update(base_, 128u);
        }
        sha.update(base_ + kSmas02HeaderBytes, mapped_len_ - kSmas02HeaderBytes);
        uint8_t actual_sha[32]{};
        sha.finish(actual_sha);
        if (std::memcmp(actual_sha, expected_sha, 32u) != 0) {
            return fail("SMAS02 SHA-256 verification failed (corrupt or tampered snapshot)");
        }
    }

    // Structural FK, string-span, evidence-range, derived group-intersection & probe-chain verification (R3-05)
    std::vector<uint32_t> declared_group_members(static_cast<size_t>(info_.group_count) + 1u, 0u);
    std::vector<uint32_t> actual_group_members(static_cast<size_t>(info_.group_count) + 1u, 0u);
    std::vector<uint32_t> asset_group_ids(static_cast<size_t>(info_.asset_count) + 1u, 0u);
    for (uint32_t i = 0; i < info_.group_count; ++i) {
        const uint8_t* p = base_ + groups_off_ + static_cast<uint64_t>(i) * kGroupStride;
        const uint32_t gid = load_le32(p + 0);
        const uint8_t  gev = p[4];
        const uint64_t noff = load_le64(p + 16);
        const uint32_t nlen = load_le32(p + 24);
        const uint32_t mcnt = load_le32(p + 28);
        if (gid != i + 1u || gev > 5u || !valid_str_span(noff, nlen) || mcnt > info_.asset_count) {
            return fail("SMAS02 corrupt group record at index " + std::to_string(i));
        }
        declared_group_members[gid] = mcnt;
    }
    for (uint32_t i = 0; i < info_.asset_count; ++i) {
        const uint8_t* p = base_ + assets_off_ + static_cast<uint64_t>(i) * kAssetStride;
        const uint32_t aid = load_le32(p + 0);
        const uint32_t gid = load_le32(p + 4);
        const uint64_t loff = load_le64(p + 16);
        const uint32_t llen = load_le32(p + 24);
        const uint32_t plen = load_le32(p + 28);
        const uint64_t poff = load_le64(p + 32);
        const uint8_t  aev = p[40];
        if (aid != i + 1u || gid > info_.group_count || aev > 5u ||
            !valid_str_span(loff, llen) || !valid_str_span(poff, plen)) {
            return fail("SMAS02 corrupt asset record at index " + std::to_string(i));
        }
        asset_group_ids[aid] = gid;
        if (gid > 0u) actual_group_members[gid]++;
    }
    for (uint32_t gid = 1u; gid <= info_.group_count; ++gid) {
        if (actual_group_members[gid] != declared_group_members[gid]) {
            return fail("SMAS02 group member_count mismatch at group " + std::to_string(gid) +
                        " (declared=" + std::to_string(declared_group_members[gid]) +
                        " actual=" + std::to_string(actual_group_members[gid]) + ")");
        }
    }
    for (uint32_t i = 0; i < info_.candidate_count; ++i) {
        const uint8_t* p = base_ + cands_off_ + static_cast<uint64_t>(i) * kCandStride;
        const uint32_t aid = load_le32(p + 0);
        const uint32_t gid = load_le32(p + 4);
        const uint8_t  cev = p[9];
        if (aid == 0u || aid > info_.asset_count || gid > info_.group_count || cev > 5u) {
            return fail("SMAS02 corrupt candidate record at index " + std::to_string(i));
        }
        if (gid != asset_group_ids[aid]) {
            return fail("SMAS02 candidate[" + std::to_string(i) + "] group_id=" + std::to_string(gid) +
                        " disagrees with asset[" + std::to_string(aid) + "].group_id=" +
                        std::to_string(asset_group_ids[aid]));
        }
    }
    const uint64_t mask = static_cast<uint64_t>(info_.bucket_count - 1u);
    std::vector<uint32_t> bucket_aids;
    for (uint32_t slot = 0; slot < info_.bucket_count; ++slot) {
        const uint8_t* p = base_ + buckets_off_ + static_cast<uint64_t>(slot) * kBucketStride;
        const uint64_t bh = load_le64(p + 0);
        if (bh == 0ull) continue;
        const uint32_t cstart = load_le32(p + 8);
        const uint32_t ccnt   = load_le32(p + 12);
        const uint8_t  kk     = p[16];
        const uint8_t  aev    = p[17];
        const uint8_t  gev    = p[18];
        const uint32_t cgid   = load_le32(p + 24);
        uint64_t cend = 0;
        if (ccnt == 0u || !checked_add_u64(cstart, ccnt, cend) || cend > info_.candidate_count ||
            cgid > info_.group_count || aev > 5u || gev > 5u) {
            return fail("SMAS02 corrupt bucket metadata at slot " + std::to_string(slot));
        }
        // R3-05: Recompute exact canonical_group_id & uniqueness from candidate -> asset rows!
        bucket_aids.clear();
        bucket_aids.reserve(ccnt);
        uint32_t common_gid = 0u;
        bool all_same_nonzero_gid = true;
        for (uint32_t ci = 0u; ci < ccnt; ++ci) {
            const uint8_t* cp = base_ + cands_off_ + static_cast<uint64_t>(cstart + ci) * kCandStride;
            const uint32_t caid = load_le32(cp + 0);
            const uint32_t agid = asset_group_ids[caid];
            bucket_aids.push_back(caid);
            if (agid == 0u) {
                all_same_nonzero_gid = false;
            } else if (ci == 0u) {
                common_gid = agid;
            } else if (agid != common_gid) {
                all_same_nonzero_gid = false;
            }
        }
        if (ccnt > 1u) {
            std::sort(bucket_aids.begin(), bucket_aids.end());
            for (size_t k = 1u; k < bucket_aids.size(); ++k) {
                if (bucket_aids[k] == bucket_aids[k - 1u]) {
                    return fail("SMAS02 duplicate candidate asset_id in bucket slot " + std::to_string(slot));
                }
            }
            // Multi-candidate bucket may NEVER claim UniqueFingerprintInSnapshot(2), FullContentDigest(3), or VerifiedNativeReference(4)!
            if (aev == 2u || aev == 3u || aev == 4u) {
                return fail("SMAS02 multi-candidate bucket claims verified/unique asset evidence at slot " + std::to_string(slot));
            }
        }
        const uint32_t expected_cgid = all_same_nonzero_gid ? common_gid : 0u;
        if (cgid != expected_cgid) {
            return fail("SMAS02 bucket[" + std::to_string(slot) + "] canonical_group_id=" + std::to_string(cgid) +
                        " disagrees with recomputed candidate group intersection=" + std::to_string(expected_cgid));
        }
        if (expected_cgid == 0u && (gev == 2u || gev == 3u || gev == 4u)) {
            return fail("SMAS02 bucket[" + std::to_string(slot) + "] claims verified group evidence with canonical_group_id=0");
        }
        const uint64_t home = bucket_slot(bh, kk, mask);
        const uint64_t dist = (static_cast<uint64_t>(slot) - home) & mask;
        if (dist > static_cast<uint64_t>(info_.max_probe)) {
            return fail("SMAS02 bucket exceeds declared max_probe at slot " + std::to_string(slot));
        }
        for (uint64_t step = 0; step < dist; ++step) {
            const uint64_t cur = (home + step) & mask;
            const uint8_t* cp = base_ + buckets_off_ + cur * kBucketStride;
            if (load_le64(cp + 0) == 0ull) {
                return fail("SMAS02 broken probe chain before slot " + std::to_string(slot));
            }
        }
    }

    char hex[65]{};
    for (int i = 0; i < 32; ++i) std::snprintf(hex + i * 2, 3, "%02x", expected_sha[i]);
    info_.sha256_hex = hex;
    info_.game_id = std::string(slice_string(gid_off, gid_len));
    info_.build_id = std::string(slice_string(bid_off, bid_len));
    return true;
}

bool Smas02MmapIndex::get_group(uint32_t group_id, Smas02GroupView& out) const noexcept {
    if (!base_ || group_id == 0u || group_id > info_.group_count) return false;
    const uint8_t* p = base_ + groups_off_ + static_cast<uint64_t>(group_id - 1u) * kGroupStride;
    out.group_id       = load_le32(p + 0);
    out.evidence       = static_cast<smrast::common::EvidenceClass>(p[4]);
    out.canonical_hash = load_le64(p + 8);
    const uint64_t noff = load_le64(p + 16);
    const uint32_t nlen = load_le32(p + 24);
    out.member_count   = load_le32(p + 28);
    out.name           = slice_string(noff, nlen);
    return true;
}

bool Smas02MmapIndex::get_asset(uint32_t asset_id, Smas02AssetView& out) const noexcept {
    if (!base_ || asset_id == 0u || asset_id > info_.asset_count) return false;
    const uint8_t* p = base_ + assets_off_ + static_cast<uint64_t>(asset_id - 1u) * kAssetStride;
    out.asset_id    = load_le32(p + 0);
    out.group_id    = load_le32(p + 4);
    out.asset_kind  = load_le32(p + 8);
    out.flags       = load_le32(p + 12);
    const uint64_t loff = load_le64(p + 16);
    const uint32_t llen = load_le32(p + 24);
    const uint32_t plen = load_le32(p + 28);
    const uint64_t poff = load_le64(p + 32);
    out.evidence    = static_cast<smrast::common::EvidenceClass>(p[40]);
    out.logical_id  = slice_string(loff, llen);
    out.path        = slice_string(poff, plen);
    return true;
}

bool Smas02MmapIndex::get_candidate(uint32_t cand_index, Smas02CandidateView& out) const noexcept {
    if (!base_ || cand_index >= info_.candidate_count) return false;
    const uint8_t* p = base_ + cands_off_ + static_cast<uint64_t>(cand_index) * kCandStride;
    out.asset_id            = load_le32(p + 0);
    out.group_id            = load_le32(p + 4);
    out.representation_kind = p[8];
    out.evidence            = static_cast<smrast::common::EvidenceClass>(p[9]);
    out.meta                = load_le32(p + 12);
    return true;
}

Smas02LookupResult Smas02MmapIndex::lookup(uint64_t key_hash, SmAssetFingerprintKind kind) const noexcept {
    Smas02LookupResult res{};
    if (!base_ || key_hash == 0ull || info_.bucket_count == 0u) return res;
    const uint8_t kk = static_cast<uint8_t>(kind);
    const uint64_t mask = static_cast<uint64_t>(info_.bucket_count - 1u);
    uint64_t slot = bucket_slot(key_hash, kk, mask);
    const uint32_t max_steps = info_.max_probe + 1u;

    for (uint32_t step = 0u; step < max_steps; ++step) {
        const uint8_t* p = base_ + buckets_off_ + slot * kBucketStride;
        const uint64_t bh = load_le64(p + 0);
        if (bh == 0ull) return res; // empty slot -> guaranteed miss
        if (bh == key_hash && p[16] == kk) {
            res.found              = true;
            res.cand_start         = load_le32(p + 8);
            res.cand_count         = load_le32(p + 12);
            res.meta               = load_le32(p + 20);
            res.canonical_group_id = load_le32(p + 24);
            const auto raw_aev     = static_cast<smrast::common::EvidenceClass>(p[17]);
            const auto raw_gev     = static_cast<smrast::common::EvidenceClass>(p[18]);
            if ((info_.flags & kSmas02FlagFullHeaderSha) != 0u) {
                res.asset_evidence = (res.cand_count > 1u)
                    ? smrast::common::EvidenceClass::Ambiguous
                    : raw_aev;
                res.group_evidence = raw_gev;
            } else {
                // Legacy SMAS02 (flags==0): byte 18 was unused padding; never promote multi-candidate to unique asset!
                if (res.cand_count > 1u) {
                    res.asset_evidence = smrast::common::EvidenceClass::Ambiguous;
                    res.group_evidence = (res.canonical_group_id > 0u)
                        ? raw_aev
                        : smrast::common::EvidenceClass::Ambiguous;
                } else {
                    res.asset_evidence = raw_aev;
                    res.group_evidence = (res.canonical_group_id > 0u)
                        ? raw_aev
                        : smrast::common::EvidenceClass::Unsupported;
                }
            }
            res.evidence = res.asset_evidence;
            if (res.canonical_group_id > 0u) {
                Smas02GroupView gv{};
                if (get_group(res.canonical_group_id, gv)) res.canonical_group_hash = gv.canonical_hash;
            }
            if (res.cand_count > 0u) {
                Smas02CandidateView cv{};
                if (get_candidate(res.cand_start, cv)) {
                    res.first_asset_id = cv.asset_id;
                    if (res.cand_count == 1u) res.unique_asset_id = cv.asset_id;
                }
            }
            return res;
        }
        slot = (slot + 1ull) & mask;
    }
    return res;
}

} // namespace smrast::asset
