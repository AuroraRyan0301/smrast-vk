// SMAS02 Read-Only Mmap Cold/Warm Lookup P50/P95/P99/Max Latency & RSS Benchmark (P2-09).
// Usage:
//   smrast_smas02_bench <snapshot.smas02> [--queries N] [--json <out.json>]

#include "smrast/asset/smas02_reader.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

static uint64_t read_proc_rss_kb() {
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0ull;
    char line[256];
    uint64_t kb = 0ull;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmRSS:", 6) == 0) {
            unsigned long long v = 0;
            if (std::sscanf(line + 6, "%llu", &v) == 1) kb = v;
            break;
        }
    }
    std::fclose(f);
    return kb;
}

static inline uint64_t splitmix64(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct LatencyStats {
    uint64_t queries = 0;
    uint64_t hits = 0;
    uint64_t ambiguous = 0;
    double total_ms = 0.0;
    double qps = 0.0;
    double p50_ns = 0.0;
    double p95_ns = 0.0;
    double p99_ns = 0.0;
    double p999_ns = 0.0;
    double max_ns = 0.0;
};

static LatencyStats run_lookup_bench(const smrast::asset::Smas02MmapIndex& idx,
                                     const std::vector<std::pair<uint64_t, SmAssetFingerprintKind>>& keys,
                                     uint64_t num_queries) {
    LatencyStats st{};
    if (keys.empty() || num_queries == 0u) return st;
    // Measure per-batch (batch=16) latencies to stay well above clock resolution while capturing tail spikes,
    // and normalize to per-lookup nanoseconds.
    constexpr uint64_t kBatch = 16u;
    const uint64_t batches = std::max<uint64_t>(1u, num_queries / kBatch);
    std::vector<double> samples_ns;
    samples_ns.reserve(batches);

    volatile uint64_t sink = 0;
    uint64_t hits = 0, amb = 0;
    const size_t nk = keys.size();
    uint64_t pos = 0;

    auto wall0 = std::chrono::steady_clock::now();
    for (uint64_t b = 0; b < batches; ++b) {
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t k = 0; k < kBatch; ++k) {
            const auto& kv = keys[pos % nk];
            pos++;
            auto r = idx.lookup(kv.first, kv.second);
            if (r.found) {
                hits++;
                if (r.evidence == smrast::common::EvidenceClass::Ambiguous) amb++;
                sink ^= r.first_asset_id ^ r.canonical_group_id;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(kBatch);
        samples_ns.push_back(ns);
    }
    auto wall1 = std::chrono::steady_clock::now();
    (void)sink;

    std::sort(samples_ns.begin(), samples_ns.end());
    auto pct = [&](double p) -> double {
        size_t i = static_cast<size_t>(p * static_cast<double>(samples_ns.size() - 1u));
        return samples_ns[std::min(i, samples_ns.size() - 1u)];
    };

    st.queries = batches * kBatch;
    st.hits = hits;
    st.ambiguous = amb;
    st.total_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
    st.qps = (st.total_ms > 0.0) ? (static_cast<double>(st.queries) / (st.total_ms * 1e-3)) : 0.0;
    st.p50_ns = pct(0.50);
    st.p95_ns = pct(0.95);
    st.p99_ns = pct(0.99);
    st.p999_ns = pct(0.999);
    st.max_ns = samples_ns.back();
    return st;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <snapshot.smas02> [--queries N] [--json <out.json>]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];
    uint64_t num_queries = 1000000ull;
    std::string out_json;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--queries") == 0 && i + 1 < argc) num_queries = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) out_json = argv[++i];
    }

    struct stat sb{};
    if (stat(path.c_str(), &sb) != 0) {
        std::fprintf(stderr, "[smas02-bench] ERROR: cannot stat %s\n", path.c_str());
        return 2;
    }
    const uint64_t file_bytes = static_cast<uint64_t>(sb.st_size);
    const uint64_t rss_before_kb = read_proc_rss_kb();

    // 1. Cold open + full SHA-256 verification
    smrast::asset::Smas02MmapIndex idx;
    std::string err;
    auto o0 = std::chrono::steady_clock::now();
    if (!idx.open(path, true, &err)) {
        std::fprintf(stderr, "[smas02-bench] ERROR: open(verify_sha256=true) failed: %s\n", err.c_str());
        return 1;
    }
    auto o1 = std::chrono::steady_clock::now();
    const double open_sha_ms = std::chrono::duration<double, std::milli>(o1 - o0).count();
    const uint64_t rss_after_open_kb = read_proc_rss_kb();

    // 2. Fast mmap open (verify_sha256=false)
    smrast::asset::Smas02MmapIndex idx_fast;
    auto f0 = std::chrono::steady_clock::now();
    if (!idx_fast.open(path, false, &err)) {
        std::fprintf(stderr, "[smas02-bench] ERROR: open(verify_sha256=false) failed: %s\n", err.c_str());
        return 1;
    }
    auto f1 = std::chrono::steady_clock::now();
    const double open_fast_ms = std::chrono::duration<double, std::milli>(f1 - f0).count();
    idx_fast.close();

    // 3. Extract real resident keys directly from bucket section of SMAS02 file for realistic lookup bench
    std::vector<std::pair<uint64_t, SmAssetFingerprintKind>> all_keys;
    uint64_t non_empty_buckets = 0, ambiguous_buckets = 0;
    {
        FILE* bf = std::fopen(path.c_str(), "rb");
        if (!bf) return 2;
        uint8_t hdr[160]{};
        if (std::fread(hdr, 1, 160, bf) != 160) { std::fclose(bf); return 2; }
        uint32_t bucket_cnt = 0;
        uint64_t buckets_off = 0;
        std::memcpy(&bucket_cnt, hdr + 64, 4);
        std::memcpy(&buckets_off, hdr + 96, 8);
        std::fseek(bf, static_cast<long>(buckets_off), SEEK_SET);
        all_keys.reserve(bucket_cnt / 2u);
        std::vector<uint8_t> chunk(4096u * 32u);
        uint32_t rem = bucket_cnt;
        while (rem > 0u) {
            const uint32_t take = std::min<uint32_t>(rem, 4096u);
            if (std::fread(chunk.data(), 32u, take, bf) != take) break;
            for (uint32_t i = 0; i < take; ++i) {
                const uint8_t* b = chunk.data() + static_cast<size_t>(i) * 32u;
                uint64_t kh = 0;
                uint32_t cc = 0;
                std::memcpy(&kh, b + 0, 8);
                std::memcpy(&cc, b + 12, 4);
                const uint8_t kk = b[16];
                const uint8_t ev = b[17];
                if (kh != 0ull && cc > 0u) {
                    non_empty_buckets++;
                    if (ev == static_cast<uint8_t>(smrast::common::EvidenceClass::Ambiguous)) ambiguous_buckets++;
                    all_keys.push_back({kh, static_cast<SmAssetFingerprintKind>(kk)});
                }
            }
            rem -= take;
        }
        std::fclose(bf);
    }

    // Shuffle keys deterministically for cold random full-table scan
    uint64_t rng = 0xBEEF2026CAFEBABEull;
    for (size_t i = all_keys.size(); i > 1u; --i) {
        size_t j = static_cast<size_t>(splitmix64(rng) % i);
        std::swap(all_keys[i - 1u], all_keys[j]);
    }

    // Cold random across full table
    LatencyStats cold_st = run_lookup_bench(idx, all_keys, num_queries);

    // Warm realistic frame working set (4,096 hot textures/meshes)
    std::vector<std::pair<uint64_t, SmAssetFingerprintKind>> hot_keys(
        all_keys.begin(), all_keys.begin() + std::min<size_t>(all_keys.size(), 4096u));
    (void)run_lookup_bench(idx, hot_keys, 16384u); // warmup L1/L2/L3 cache
    LatencyStats warm_st = run_lookup_bench(idx, hot_keys, num_queries);

    // Guaranteed-miss queries
    std::vector<std::pair<uint64_t, SmAssetFingerprintKind>> miss_keys;
    miss_keys.reserve(65536u);
    for (uint32_t i = 0; i < 65536u; ++i) {
        miss_keys.push_back({splitmix64(rng) | 1ull, SmAssetFingerprintKind::TexMipV2});
    }
    LatencyStats miss_st = run_lookup_bench(idx, miss_keys, std::min<uint64_t>(num_queries, 250000ull));

    const uint64_t rss_after_bench_kb = read_proc_rss_kb();
    const auto& info = idx.info();
    const double load_factor = info.bucket_count ? (static_cast<double>(non_empty_buckets) / static_cast<double>(info.bucket_count)) : 0.0;

    char jbuf[4096];
    int n = std::snprintf(
        jbuf, sizeof(jbuf),
        "{\n"
        "  \"snapshot_path\": \"%s\",\n"
        "  \"game_id\": \"%s\",\n"
        "  \"build_id\": \"%s\",\n"
        "  \"database_revision\": %llu,\n"
        "  \"sha256_hex\": \"%s\",\n"
        "  \"file_bytes\": %llu,\n"
        "  \"asset_count\": %u,\n"
        "  \"group_count\": %u,\n"
        "  \"key_count\": %llu,\n"
        "  \"bucket_count\": %u,\n"
        "  \"candidate_count\": %u,\n"
        "  \"max_probe\": %u,\n"
        "  \"ambiguous_buckets\": %llu,\n"
        "  \"load_factor\": %.4f,\n"
        "  \"open_verify_sha256_ms\": %.3f,\n"
        "  \"open_fast_mmap_ms\": %.3f,\n"
        "  \"rss_kb\": {\"before\": %llu, \"after_open\": %llu, \"after_bench\": %llu},\n"
        "  \"cold_random\": {\"queries\": %llu, \"hits\": %llu, \"ambiguous\": %llu, \"qps\": %.0f, \"p50_ns\": %.1f, \"p95_ns\": %.1f, \"p99_ns\": %.1f, \"p999_ns\": %.1f, \"max_ns\": %.1f},\n"
        "  \"warm_hotset_4k\": {\"queries\": %llu, \"hits\": %llu, \"ambiguous\": %llu, \"qps\": %.0f, \"p50_ns\": %.1f, \"p95_ns\": %.1f, \"p99_ns\": %.1f, \"p999_ns\": %.1f, \"max_ns\": %.1f},\n"
        "  \"miss_lookup\": {\"queries\": %llu, \"hits\": %llu, \"qps\": %.0f, \"p50_ns\": %.1f, \"p95_ns\": %.1f, \"p99_ns\": %.1f, \"max_ns\": %.1f}\n"
        "}\n",
        path.c_str(), info.game_id.c_str(), info.build_id.c_str(),
        (unsigned long long)info.database_revision, info.sha256_hex.c_str(),
        (unsigned long long)file_bytes, info.asset_count, info.group_count,
        (unsigned long long)non_empty_buckets, info.bucket_count, info.candidate_count,
        info.max_probe, (unsigned long long)ambiguous_buckets, load_factor,
        open_sha_ms, open_fast_ms,
        (unsigned long long)rss_before_kb, (unsigned long long)rss_after_open_kb, (unsigned long long)rss_after_bench_kb,
        (unsigned long long)cold_st.queries, (unsigned long long)cold_st.hits, (unsigned long long)cold_st.ambiguous,
        cold_st.qps, cold_st.p50_ns, cold_st.p95_ns, cold_st.p99_ns, cold_st.p999_ns, cold_st.max_ns,
        (unsigned long long)warm_st.queries, (unsigned long long)warm_st.hits, (unsigned long long)warm_st.ambiguous,
        warm_st.qps, warm_st.p50_ns, warm_st.p95_ns, warm_st.p99_ns, warm_st.p999_ns, warm_st.max_ns,
        (unsigned long long)miss_st.queries, (unsigned long long)miss_st.hits,
        miss_st.qps, miss_st.p50_ns, miss_st.p95_ns, miss_st.p99_ns, miss_st.max_ns);

    std::fwrite(jbuf, 1, static_cast<size_t>(std::max(0, n)), stdout);
    if (!out_json.empty()) {
        if (FILE* jf = std::fopen(out_json.c_str(), "wb")) {
            std::fwrite(jbuf, 1, static_cast<size_t>(std::max(0, n)), jf);
            std::fclose(jf);
        }
    }
    return 0;
}
