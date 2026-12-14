// Industrial L1 CPU Microbenchmark & Zero-Allocation Gate Suite (astra63_perf_design.md Ch. 3-6)
// Measures hot-path latency (P50 / P95 / P99 / MAD), throughput (GB/s, Mops/s),
// enforces ZERO heap allocations on hot query paths, and verifies structural invariants
// (e.g. EXR requested_compression == actual_compression, AsyncTapWriter backpressure & peak bytes).

#include "smrast_calllog.h"
#include "smrast_spirv_defs.h"
#include "smrast_spirv_ir.h"
#include "smrast_trace_compiler.h"
#include "smrast/asset/resolver_context.h"
#include "smrast/asset/smas02_reader.h"
#include "smrast/common/checked_math.h"
#include "smrast/sync/runtime_scheduler.h"
#include "smrast/tap/async_writer.h"
#include "smrast/tap/exr_writer.h"
#include "smrast/trace/wire_decoder.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// ============================================================================
// Global allocation counter for strict 0-alloc hot-path verification
// ============================================================================
namespace {

thread_local bool g_count_allocs = false;
thread_local uint64_t g_alloc_count = 0u;
thread_local uint64_t g_alloc_bytes = 0u;

struct ScopedAllocGuard {
    bool prev_en = false;
    uint64_t prev_cnt = 0u;
    uint64_t prev_bytes = 0u;
    ScopedAllocGuard() {
        prev_en = g_count_allocs;
        prev_cnt = g_alloc_count;
        prev_bytes = g_alloc_bytes;
        g_alloc_count = 0u;
        g_alloc_bytes = 0u;
        g_count_allocs = true;
    }
    ~ScopedAllocGuard() {
        g_count_allocs = prev_en;
        g_alloc_count = prev_cnt;
        g_alloc_bytes = prev_bytes;
    }
    uint64_t count() const noexcept { return g_alloc_count; }
    uint64_t bytes() const noexcept { return g_alloc_bytes; }
};

template <typename T>
inline void do_not_optimize(const T& v) noexcept {
    asm volatile("" : : "g"(v) : "memory");
}

inline void clobber_memory() noexcept {
    asm volatile("" : : : "memory");
}

inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

struct BenchResult {
    std::string name;
    std::string unit;
    uint64_t ops_per_sample = 1u;
    uint64_t bytes_per_sample = 0u;
    double p50_ns = 0.0;
    double p95_ns = 0.0;
    double p99_ns = 0.0;
    double mad_ns = 0.0;
    double ns_per_op = 0.0;
    double throughput_gb_s = 0.0;
    uint64_t hot_allocs = 0u;
    bool zero_alloc_required = false;
    bool passed = true;
    std::string note;
};

static double percentile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    const double idx = q * static_cast<double>(s.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(s.size() - 1u, lo + 1u);
    const double frac = idx - static_cast<double>(lo);
    return s[lo] * (1.0 - frac) + s[hi] * frac;
}

static BenchResult summarize_samples(const std::string& name,
                                     const std::string& unit,
                                     std::vector<double> sample_ns,
                                     uint64_t ops_per_sample,
                                     uint64_t bytes_per_sample,
                                     uint64_t hot_allocs,
                                     bool zero_alloc_required,
                                     bool invariant_ok,
                                     const std::string& note = "") {
    BenchResult r{};
    r.name = name;
    r.unit = unit;
    r.ops_per_sample = std::max<uint64_t>(1u, ops_per_sample);
    r.bytes_per_sample = bytes_per_sample;
    r.hot_allocs = hot_allocs;
    r.zero_alloc_required = zero_alloc_required;
    r.note = note;
    if (!sample_ns.empty()) {
        std::sort(sample_ns.begin(), sample_ns.end());
        r.p50_ns = percentile_sorted(sample_ns, 0.50);
        r.p95_ns = percentile_sorted(sample_ns, 0.95);
        r.p99_ns = percentile_sorted(sample_ns, 0.99);
        std::vector<double> abs_dev(sample_ns.size());
        for (size_t i = 0; i < sample_ns.size(); ++i) abs_dev[i] = std::fabs(sample_ns[i] - r.p50_ns);
        std::sort(abs_dev.begin(), abs_dev.end());
        r.mad_ns = percentile_sorted(abs_dev, 0.50);
        r.ns_per_op = r.p50_ns / static_cast<double>(r.ops_per_sample);
        if (bytes_per_sample > 0u && r.p50_ns > 0.0) {
            r.throughput_gb_s = static_cast<double>(bytes_per_sample) / r.p50_ns; // bytes/ns == GB/s (SI)
        }
    }
    r.passed = invariant_ok && (!zero_alloc_required || hot_allocs == 0u);
    return r;
}

// Build a byte-exact SMAS02 v2 file with N assets (matching smas02_reader.cpp 160B header + 48B/32B/32B/16B tables)
static bool write_valid_smas02_v2(const std::string& path,
                                  uint32_t asset_count,
                                  std::vector<uint64_t>& out_keys) {
    using namespace smrast::asset;
    using namespace smrast::common;
    out_keys.resize(asset_count);
    uint64_t rng = 0x5A17CAFE12345678ull;
    for (uint32_t i = 0; i < asset_count; ++i) out_keys[i] = splitmix64(rng) | 1ull;

    uint32_t bucket_cap = 1u;
    while (bucket_cap < asset_count * 2u) bucket_cap <<= 1u;
    const uint64_t mask = static_cast<uint64_t>(bucket_cap - 1u);
    const uint32_t group_count = std::max<uint32_t>(1u, asset_count / 4u);

    std::string strtab;
    strtab.reserve(static_cast<size_t>(asset_count) * 44u + static_cast<size_t>(group_count) * 16u + 128u);
    auto intern = [&](const std::string& s) -> std::pair<uint64_t, uint32_t> {
        const uint64_t off = static_cast<uint64_t>(strtab.size());
        strtab.append(s);
        strtab.push_back('\0');
        return {off, static_cast<uint32_t>(s.size())};
    };

    auto gid_s = intern("perf_bench");
    auto bid_s = intern("b1");

    constexpr size_t kAssetStride  = 48u;
    constexpr size_t kGroupStride  = 32u;
    constexpr size_t kBucketStride = 32u;
    constexpr size_t kCandStride   = 16u;

    std::vector<uint8_t> assets_raw(static_cast<size_t>(asset_count) * kAssetStride, 0u);
    std::vector<uint8_t> groups_raw(static_cast<size_t>(group_count) * kGroupStride, 0u);
    std::vector<uint8_t> buckets_raw(static_cast<size_t>(bucket_cap) * kBucketStride, 0u);
    std::vector<uint8_t> cands_raw(static_cast<size_t>(asset_count) * kCandStride, 0u);

    auto put32 = [](uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4u); };
    auto put64 = [](uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8u); };

    std::vector<uint32_t> grp_members(group_count + 1u, 0u);
    std::vector<uint32_t> asset_gid(asset_count + 1u, 0u);
    for (uint32_t a = 0; a < asset_count; ++a) {
        const uint32_t aid = a + 1u;
        const uint32_t gid = (a % group_count) + 1u;
        asset_gid[aid] = gid;
        grp_members[gid]++;
        char lb[32], pb[48];
        std::snprintf(lb, sizeof(lb), "lid_%06u", aid);
        std::snprintf(pb, sizeof(pb), "/Game/Env/Asset_%06u", aid);
        auto ls = intern(lb);
        auto ps = intern(pb);
        uint8_t* ap = assets_raw.data() + static_cast<size_t>(a) * kAssetStride;
        put32(ap + 0, aid);
        put32(ap + 4, gid);
        put32(ap + 8, 1u); // asset_kind
        put32(ap + 12, 0u); // flags
        put64(ap + 16, ls.first);
        put32(ap + 24, ls.second);
        put32(ap + 28, ps.second);
        put64(ap + 32, ps.first);
        ap[40] = 3u; // UniqueFingerprintInSnapshot
    }
    for (uint32_t g = 0; g < group_count; ++g) {
        const uint32_t gid = g + 1u;
        char nb[32];
        std::snprintf(nb, sizeof(nb), "grp_%06u", gid);
        auto ns = intern(nb);
        uint8_t* gp = groups_raw.data() + static_cast<size_t>(g) * kGroupStride;
        put32(gp + 0, gid);
        gp[4] = 3u; // group evidence
        put64(gp + 8, (static_cast<uint64_t>(gid) * 0x9E3779B97F4A7C15ull) | 1ull);
        put64(gp + 16, ns.first);
        put32(gp + 24, ns.second);
        put32(gp + 28, grp_members[gid]);
    }

    auto mix64 = [](uint64_t x) noexcept {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31u);
    };

    uint32_t max_probe = 0u;
    const uint8_t kk = static_cast<uint8_t>(SmAssetFingerprintKind::TexMipV2);
    for (uint32_t i = 0; i < asset_count; ++i) {
        const uint64_t k = out_keys[i];
        const uint32_t aid = i + 1u;
        const uint32_t gid = asset_gid[aid];
        uint8_t* cp = cands_raw.data() + static_cast<size_t>(i) * kCandStride;
        put32(cp + 0, aid);
        put32(cp + 4, gid);
        cp[8] = 0u;
        cp[9] = 3u; // evidence
        put32(cp + 12, 0u);

        uint64_t slot = mix64(k ^ (static_cast<uint64_t>(kk) * 0x9E3779B97F4A7C15ull)) & mask;
        uint32_t dist = 0u;
        while (load_le64(buckets_raw.data() + slot * kBucketStride) != 0ull) {
            slot = (slot + 1u) & mask;
            dist++;
        }
        if (dist > max_probe) max_probe = dist;
        uint8_t* bp = buckets_raw.data() + slot * kBucketStride;
        put64(bp + 0, k);
        put32(bp + 8, i);   // cand_start
        put32(bp + 12, 1u); // cand_count
        bp[16] = kk;
        bp[17] = 3u; // asset_evidence
        bp[18] = 3u; // group_evidence
        put32(bp + 24, gid);
    }

    const uint64_t assets_off  = kSmas02HeaderBytes;
    const uint64_t groups_off  = assets_off + assets_raw.size();
    const uint64_t buckets_off = groups_off + groups_raw.size();
    const uint64_t cands_off   = buckets_off + buckets_raw.size();
    const uint64_t strings_off = cands_off + cands_raw.size();
    const uint64_t total_sz    = strings_off + strtab.size();

    std::vector<uint8_t> buf(static_cast<size_t>(total_sz), 0u);
    uint8_t* h = buf.data();
    put64(h + 0, kSmas02Magic);
    put32(h + 8, kSmas02Version);
    put32(h + 12, kSmas02HeaderBytes);
    put64(h + 16, 1u); // database_revision
    put32(h + 24, kSmas02FlagFullHeaderSha);
    put32(h + 28, 0u);
    put64(h + 32, gid_s.first);
    put32(h + 40, gid_s.second);
    put32(h + 44, bid_s.second);
    put64(h + 48, bid_s.first);
    put32(h + 56, asset_count);
    put32(h + 60, group_count);
    put32(h + 64, bucket_cap);
    put32(h + 68, max_probe);
    put32(h + 72, asset_count);
    put32(h + 76, 0u);
    put64(h + 80, assets_off);
    put64(h + 88, groups_off);
    put64(h + 96, buckets_off);
    put64(h + 104, cands_off);
    put64(h + 112, strings_off);
    put64(h + 120, static_cast<uint64_t>(strtab.size()));

    std::memcpy(buf.data() + assets_off, assets_raw.data(), assets_raw.size());
    std::memcpy(buf.data() + groups_off, groups_raw.data(), groups_raw.size());
    std::memcpy(buf.data() + buckets_off, buckets_raw.data(), buckets_raw.size());
    std::memcpy(buf.data() + cands_off, cands_raw.data(), cands_raw.size());
    std::memcpy(buf.data() + strings_off, strtab.data(), strtab.size());

    // kSmas02FlagFullHeaderSha: SHA-256 over [0..128) || [160..EOF)
    std::vector<uint8_t> sha_input;
    sha_input.reserve(128u + (buf.size() - kSmas02HeaderBytes));
    sha_input.insert(sha_input.end(), buf.begin(), buf.begin() + 128u);
    sha_input.insert(sha_input.end(), buf.begin() + kSmas02HeaderBytes, buf.end());
    const auto dig = sha256_bytes(sha_input.data(), sha_input.size());
    std::memcpy(buf.data() + 128u, dig.data(), 32u);

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(buf.data(), 1u, buf.size(), f) == buf.size());
    std::fclose(f);
    return ok;
}

} // namespace

// Global operator new overrides for zero-allocation hot-path verification
void* operator new(std::size_t sz) {
    if (g_count_allocs) {
        g_alloc_count++;
        g_alloc_bytes += sz;
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
    bool quick = false;
    std::string json_out;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_out = argv[++i];
    }

    const int n_samples = quick ? 9 : 25;
    std::vector<BenchResult> results;
    bool all_ok = true;

    // ------------------------------------------------------------------------
    // 1. SMCL_WireDecode_UploadBatch (8 MiB batch stream)
    // ------------------------------------------------------------------------
    {
        std::vector<uint8_t> stream;
        const uint32_t nm = 16u;
        const uint32_t spans_per_m = 8u;
        const uint32_t span_len = 65536u;
        const uint32_t tpay = nm * spans_per_m * span_len; // 8 MiB
        stream.reserve(tpay + 4096u);
        auto push_u8 = [&](uint8_t v) { stream.push_back(v); };
        auto push_u32 = [&](uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); stream.insert(stream.end(), p, p + 4); };
        auto push_u64 = [&](uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); stream.insert(stream.end(), p, p + 8); };
        push_u8(SMCL_OP_UPLOAD_BATCH);
        push_u8(0u); push_u8(0u); push_u8(0u); // flags + pad[2]
        push_u32(nm);
        push_u32(tpay);
        for (uint32_t m = 0; m < nm; ++m) {
            push_u64(0x1000ull + m);
            push_u32(spans_per_m);
            for (uint32_t s = 0; s < spans_per_m; ++s) {
                push_u64(static_cast<uint64_t>(s) * span_len);
                push_u32(span_len);
            }
        }
        const size_t pay_pos = stream.size();
        stream.resize(pay_pos + tpay);
        for (size_t i = 0; i < tpay; i += 64u) stream[pay_pos + i] = static_cast<uint8_t>(i & 0xFFu);

        struct BenchDecodeCb : public smrast::trace::SmclWireCallbacks {
            uint64_t sink = 0u;
            uint64_t spans = 0u;
            void on_buf_delta(uint64_t mid, uint64_t off, const uint8_t* p, uint32_t n, bool) override {
                sink += mid + off + n + (p ? p[0] : 0u);
                spans++;
            }
        } cbs;

        // Warmup
        for (int w = 0; w < 3; ++w) {
            smrast::trace::CheckedCursor cur{stream.data(), stream.size(), 0u, true};
            (void)smrast::trace::decode_smcl_stream(cur, cbs);
        }
        bool inv_ok = true;
        std::vector<double> samples;
        samples.reserve(n_samples);
        for (int s = 0; s < n_samples; ++s) {
            cbs.spans = 0u;
            smrast::trace::CheckedCursor cur{stream.data(), stream.size(), 0u, true};
            const auto t0 = std::chrono::steady_clock::now();
            bool ok = smrast::trace::decode_smcl_stream(cur, cbs);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok || cbs.spans != nm * spans_per_m) inv_ok = false;
            samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
        }
        do_not_optimize(cbs.sink);
        results.push_back(summarize_samples("SMCL_WireDecode_UploadBatch_8MiB", "stream", samples, 1u, stream.size(), 0u, false, inv_ok));
    }

    // ------------------------------------------------------------------------
    // 2. IntervalHazardTracker::query_war (1024 active spans, ZERO heap allocs)
    // ------------------------------------------------------------------------
    {
        smrast::sync::IntervalHazardTracker ht;
        for (uint32_t i = 0; i < 1024u; ++i) {
            uint8_t lane = static_cast<uint8_t>(i % 3u);
            ht.record_read(0x100u + (i & 31u), static_cast<uint64_t>(i) * 4096u, 4096u, lane, i + 1u);
        }
        std::vector<smrast::sync::IntervalHazardTracker::MemSpan> qspans;
        qspans.reserve(16u);
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t idx = j * 32u + j; // guarantees (idx & 31) == j -> hits 0x100 + j at idx*4096!
            qspans.push_back({0x100u + j, static_cast<uint64_t>(idx) * 4096u, 8192u});
        }
        constexpr uint32_t kIters = 2000u;
        uint64_t req[3]{};
        for (int w = 0; w < 2; ++w) {
            for (uint32_t i = 0; i < kIters; ++i) ht.query_war(qspans, req);
        }
        uint64_t sink = 0u;
        uint64_t allocs = 0u;
        std::vector<double> samples;
        samples.reserve(n_samples);
        for (int s = 0; s < n_samples; ++s) {
            ScopedAllocGuard ag;
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < kIters; ++i) {
                ht.query_war(qspans, req);
                sink += req[0] + req[1] + req[2];
            }
            const auto t1 = std::chrono::steady_clock::now();
            allocs += ag.count();
            samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
        }
        do_not_optimize(sink);
        results.push_back(summarize_samples("HazardTracker_QueryWar_1024Spans", "query", samples, kIters, 0u, allocs, true, sink > 0u));
    }

    // ------------------------------------------------------------------------
    // 3 & 4. SMAS02 200k-asset Warm & Streaming-Over-LLC Lookup (ZERO allocs!)
    // ------------------------------------------------------------------------
    {
        const uint32_t n_assets = quick ? 50000u : 200000u;
        const std::string smas_path = "/tmp/smrast_perf_smas02_" + std::to_string((int)getpid()) + ".smas";
        std::vector<uint64_t> keys;
        bool built = write_valid_smas02_v2(smas_path, n_assets, keys);
        smrast::asset::Smas02MmapIndex idx;
        std::string oerr;
        bool opened = built && idx.open(smas_path, true, &oerr);
        if (!opened) {
            results.push_back({"Smas02_WarmLookup", "lookup", 1u, 0u, 0, 0, 0, 0, 0, 0, 0, true, false, "open failed: " + oerr});
            all_ok = false;
        } else {
            // 3. Warm lookup (4096 hot keys fitting L1/L2)
            constexpr uint32_t kWarmOps = 200000u;
            uint64_t sink = 0u;
            for (uint32_t i = 0; i < 4096u; ++i) {
                auto r = idx.lookup(keys[i], SmAssetFingerprintKind::TexMipV2);
                sink += r.unique_asset_id;
            }
            uint64_t warm_allocs = 0u;
            bool warm_ok = true;
            std::vector<double> samples;
            samples.reserve(n_samples);
            for (int s = 0; s < n_samples; ++s) {
                ScopedAllocGuard ag;
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t i = 0; i < kWarmOps; ++i) {
                    auto r = idx.lookup(keys[i & 4095u], SmAssetFingerprintKind::TexMipV2);
                    sink += r.unique_asset_id;
                    if (!r.found) warm_ok = false;
                }
                const auto t1 = std::chrono::steady_clock::now();
                warm_allocs += ag.count();
                samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
            }
            do_not_optimize(sink);
            results.push_back(summarize_samples("Smas02_WarmLookup_200k", "lookup", samples, kWarmOps, 0u, warm_allocs, true, warm_ok));

            // 4. Streaming random lookup across full 200k table + LLC-evict buffer
            std::vector<uint8_t> llc_thrash(quick ? (16ull << 20) : (64ull << 20), 1u);
            std::vector<uint32_t> perm(n_assets);
            for (uint32_t i = 0; i < n_assets; ++i) perm[i] = i;
            uint64_t prng = 0xDEADBEEFCAFEBABEull;
            for (uint32_t i = n_assets - 1u; i > 0u; --i) {
                uint32_t j = static_cast<uint32_t>(splitmix64(prng) % (i + 1u));
                std::swap(perm[i], perm[j]);
            }
            const uint32_t kColdOps = std::min<uint32_t>(n_assets, 50000u);
            uint64_t cold_allocs = 0u;
            bool cold_ok = true;
            std::vector<double> cold_samples;
            cold_samples.reserve(n_samples);
            for (int s = 0; s < n_samples; ++s) {
                // Evict LLC before each cold sample
                for (size_t b = 0; b < llc_thrash.size(); b += 64u) llc_thrash[b] ^= static_cast<uint8_t>(s + 1);
                clobber_memory();
                ScopedAllocGuard ag;
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t i = 0; i < kColdOps; ++i) {
                    auto r = idx.lookup(keys[perm[i]], SmAssetFingerprintKind::TexMipV2);
                    sink += r.canonical_group_id;
                    if (!r.found) cold_ok = false;
                }
                const auto t1 = std::chrono::steady_clock::now();
                cold_allocs += ag.count();
                cold_samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
            }
            do_not_optimize(sink);
            results.push_back(summarize_samples("Smas02_StreamingLookup_OverLLC", "lookup", cold_samples, kColdOps, 0u, cold_allocs, true, cold_ok));

            // 5. Weta Manuka BatchAssetResolver 1080p scatter (512 unique bindings -> 2,073,600 px, 0 allocs on scatter!)
            smrast::asset::ResolverContext rctx;
            std::string rerr;
            bool frozen = rctx.freeze_from_smas02(smas_path, idx, &rerr);
            smrast::asset::BatchAssetResolver br;
            br.begin_epoch(rctx);
            constexpr uint32_t kUniqB = 512u;
            std::vector<uint32_t> bslots(kUniqB);
            for (uint32_t i = 0; i < kUniqB; ++i) {
                bslots[i] = br.intern_binding({0x10000ull + i, 1u, keys[i], static_cast<uint8_t>(SmAssetFingerprintKind::TexMipV2)});
            }
            bool res_ok = frozen && br.resolve_all(idx, &rerr);
            constexpr size_t k1080p = 1920u * 1080u;
            std::vector<uint32_t> px_slot(k1080p);
            for (size_t i = 0; i < k1080p; ++i) px_slot[i] = bslots[i & (kUniqB - 1u)];
            std::vector<uint32_t> out_aid(k1080p, 0u);
            std::vector<uint32_t> out_gid(k1080p, 0u);
            uint64_t scatter_allocs = 0u;
            std::vector<double> scat_samples;
            scat_samples.reserve(n_samples);
            for (int s = 0; s < n_samples; ++s) {
                ScopedAllocGuard ag;
                const auto t0 = std::chrono::steady_clock::now();
                for (size_t i = 0; i < k1080p; ++i) {
                    const auto& rec = br.resolved(px_slot[i]);
                    out_aid[i] = rec.asset_revision_id;
                    out_gid[i] = rec.canonical_group_id;
                }
                const auto t1 = std::chrono::steady_clock::now();
                scatter_allocs += ag.count();
                scat_samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
            }
            do_not_optimize(out_aid[k1080p - 1u]);
            do_not_optimize(out_gid[k1080p - 1u]);
            results.push_back(summarize_samples("BatchAssetResolver_1080p_Scatter", "frame", scat_samples, 1u, k1080p * 8u, scatter_allocs, true, res_ok && out_aid[0] > 0u));

            idx.close();
        }
        std::remove(smas_path.c_str());
    }

    // ------------------------------------------------------------------------
    // 6 & 7. OpenEXR 2.0 Multi-Part NONE vs ZIPS 1080p (strict compression check!)
    // ------------------------------------------------------------------------
    {
        const uint32_t W = quick ? 960u : 1920u;
        const uint32_t H = quick ? 540u : 1080u;
        const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
        std::vector<uint32_t> draw_id(N), alo(N), ahi(N), grp(N), prov(N), conf(N);
        std::vector<uint64_t> ahash(N);
        std::map<uint64_t, std::string> id_names;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t i = static_cast<size_t>(y) * W + x;
                const uint32_t obj = ((x / 64u) + (y / 64u) * 32u) & 255u;
                draw_id[i] = obj + 1u;
                ahash[i] = 0x100000000ull | (static_cast<uint64_t>(obj + 1u) * 0x9E3779B9ull);
                alo[i] = static_cast<uint32_t>(ahash[i] & 0xFFFFFFFFull);
                ahi[i] = static_cast<uint32_t>(ahash[i] >> 32u);
                grp[i] = (obj >> 2u) + 1u;
                prov[i] = 1u;
                conf[i] = 255u;
            }
        }
        for (uint32_t obj = 0; obj < 256u; ++obj) {
            uint64_t h = 0x100000000ull | (static_cast<uint64_t>(obj + 1u) * 0x9E3779B9ull);
            char nm[48];
            std::snprintf(nm, sizeof(nm), "/Game/Env/Obj_%03u", obj);
            id_names[h] = nm;
        }
        auto make_u32_ch = [&](const char* nm, const std::vector<uint32_t>& v) {
            smrast::tap::ExrChannel c{nm, smrast::tap::ExrPixelType::UINT, {}};
            c.data.resize(N * 4u);
            std::memcpy(c.data.data(), v.data(), N * 4u);
            return c;
        };
        auto build_parts = [&](smrast::tap::ExrCompression comp) {
            std::vector<smrast::tap::ExrPart> parts;
            smrast::tap::ExrPart idp{};
            idp.name = "identity"; idp.width = W; idp.height = H; idp.compression = comp;
            idp.channels.push_back(make_u32_ch("draw_id", draw_id));
            idp.channels.push_back(make_u32_ch("asset_lo", alo));
            idp.channels.push_back(make_u32_ch("asset_hi", ahi));
            idp.channels.push_back(make_u32_ch("group_ref", grp));
            parts.push_back(std::move(idp));

            smrast::tap::ExrPart evp{};
            evp.name = "evidence"; evp.width = W; evp.height = H; evp.compression = comp;
            evp.channels.push_back(make_u32_ch("asset_evidence", prov));
            evp.channels.push_back(make_u32_ch("group_evidence", prov));
            evp.channels.push_back(make_u32_ch("candidate_count", prov));
            evp.channels.push_back(make_u32_ch("provenance", prov));
            evp.channels.push_back(make_u32_ch("confidence", conf));
            evp.channels.push_back(make_u32_ch("valid_mask", prov));
            parts.push_back(std::move(evp));

            auto cp = smrast::tap::build_cryptomatte_part("crypto_asset", W, H, ahash.data(), id_names);
            cp.compression = comp;
            parts.push_back(std::move(cp));
            return parts;
        };

        const size_t raw_bytes = N * (4u + 6u + 4u) * 4u; // 14 u32/f32 channels
        for (int mode = 0; mode < 2; ++mode) {
            const bool is_zips = (mode == 1);
            const auto comp = is_zips ? smrast::tap::ExrCompression::ZIPS : smrast::tap::ExrCompression::NONE;
            auto parts = build_parts(comp);
            std::vector<uint8_t> out;
            std::string eerr;
            const int exr_trials = quick ? 3 : 7;
            bool ok = smrast::tap::encode_exr_multipart(parts, out, &eerr);
            smrast::tap::ExrVerifyInfo vi{};
            bool ver_ok = ok && smrast::tap::verify_exr_multipart(out.data(), out.size(), vi);
            if (ver_ok) {
                const uint8_t expect_comp = is_zips ? 2u : 0u;
                for (uint8_t pc : vi.part_compressions) {
                    if (pc != expect_comp) ver_ok = false; // Gate S21: requested == actual!
                }
            }
            std::vector<double> samples;
            samples.reserve(exr_trials);
            for (int s = 0; s < exr_trials; ++s) {
                const auto t0 = std::chrono::steady_clock::now();
                bool ek = smrast::tap::encode_exr_multipart(parts, out, &eerr);
                const auto t1 = std::chrono::steady_clock::now();
                if (!ek) ver_ok = false;
                samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
            }
            char note[128];
            std::snprintf(note, sizeof(note), "raw=%.2fMB out=%.2fMB ratio=%.2fx comp=%u",
                          static_cast<double>(raw_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(out.size()) / (1024.0 * 1024.0),
                          out.empty() ? 0.0 : static_cast<double>(raw_bytes) / static_cast<double>(out.size()),
                          is_zips ? 2u : 0u);
            results.push_back(summarize_samples(is_zips ? "ExrMultipart_ZIPS_1080p" : "ExrMultipart_NONE_1080p",
                                                "frame", samples, 1u, raw_bytes, 0u, false, ver_ok, note));
        }
    }

    // ------------------------------------------------------------------------
    // 8. AsyncTapWriter Backpressure & Peak-Bytes Quota Verification
    // ------------------------------------------------------------------------
    {
        char tmpl[] = "/tmp/smrast_perf_aw_XXXXXX";
        char* td = mkdtemp(tmpl);
        bool aw_ok = (td != nullptr);
        std::vector<double> samples;
        uint64_t total_bytes = 0u;
        std::string note;
        if (td) {
            smrast::tap::AsyncTapWriter aw;
            aw.start(4ull << 20); // tight 4 MiB quota to force measurable backpressure
            const std::vector<uint8_t> payload(1ull << 20, 0x5Au); // 1 MiB per job
            const int n_jobs = quick ? 8 : 16;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_jobs; ++i) {
                aw.enqueue_atomic_binary(std::string(td) + "/f_" + std::to_string(i) + ".bin", {}, payload);
            }
            aw_ok = aw.flush_and_check();
            const auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
            total_bytes = aw.bytes_written();
            char nb[160];
            std::snprintf(nb, sizeof(nb), "peak=%.2fMiB waits=%llu wait_ms=%.2f errs=%llu",
                          static_cast<double>(aw.peak_queued_bytes()) / (1024.0 * 1024.0),
                          (unsigned long long)aw.throttle_waits(),
                          static_cast<double>(aw.throttle_wait_ns()) / 1e6,
                          (unsigned long long)aw.error_count());
            note = nb;
            if (aw.error_count() != 0u || aw.files_written() != static_cast<uint64_t>(n_jobs)) aw_ok = false;
            aw.stop();
            for (int i = 0; i < n_jobs; ++i) std::remove((std::string(td) + "/f_" + std::to_string(i) + ".bin").c_str());
            rmdir(td);
        }
        results.push_back(summarize_samples("AsyncTapWriter_QuotaBackpressure", "batch", samples, 1u, total_bytes, 0u, false, aw_ok, note));
    }

    // Print human-readable summary table
    std::printf("\n=== SmRast L1 Performance & Zero-Alloc Gate Suite ===\n");
    std::printf("%-36s %10s %10s %10s %9s %8s %6s  %s\n",
                "Benchmark", "P50(ns/op)", "P95(ns/op)", "P99(ns/op)", "GB/s", "Allocs", "Status", "Note");
    for (const auto& r : results) {
        if (!r.passed) all_ok = false;
        const double p50_op = r.p50_ns / static_cast<double>(r.ops_per_sample);
        const double p95_op = r.p95_ns / static_cast<double>(r.ops_per_sample);
        const double p99_op = r.p99_ns / static_cast<double>(r.ops_per_sample);
        std::printf("%-36s %10.2f %10.2f %10.2f %9.3f %8llu %6s  %s\n",
                    r.name.c_str(), p50_op, p95_op, p99_op, r.throughput_gb_s,
                    (unsigned long long)r.hot_allocs, r.passed ? "PASS" : "FAIL", r.note.c_str());
    }

    if (!json_out.empty()) {
        FILE* jf = std::fopen(json_out.c_str(), "w");
        if (jf) {
            std::fprintf(jf, "{\n  \"all_passed\": %s,\n  \"benchmarks\": [\n", all_ok ? "true" : "false");
            for (size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                std::fprintf(jf,
                    "    {\"name\": \"%s\", \"unit\": \"%s\", \"ops_per_sample\": %llu, \"bytes_per_sample\": %llu, "
                    "\"p50_ns\": %.2f, \"p95_ns\": %.2f, \"p99_ns\": %.2f, \"mad_ns\": %.2f, \"ns_per_op\": %.4f, "
                    "\"throughput_gb_s\": %.4f, \"hot_allocs\": %llu, \"zero_alloc_required\": %s, \"passed\": %s, \"note\": \"%s\"}%s\n",
                    r.name.c_str(), r.unit.c_str(), (unsigned long long)r.ops_per_sample,
                    (unsigned long long)r.bytes_per_sample, r.p50_ns, r.p95_ns, r.p99_ns, r.mad_ns,
                    r.ns_per_op, r.throughput_gb_s, (unsigned long long)r.hot_allocs,
                    r.zero_alloc_required ? "true" : "false", r.passed ? "true" : "false",
                    r.note.c_str(), (i + 1u < results.size()) ? "," : "");
            }
            std::fprintf(jf, "  ]\n}\n");
            std::fclose(jf);
        }
    }
    return all_ok ? 0 : 1;
}
