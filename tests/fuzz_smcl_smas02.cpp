// Standalone libFuzzer-compatible + deterministic smoke fuzzer for SMCL wire, SMAS02 mmap,
// and SPIR-V IR binary rewriters (P0-08 / P2-05 / P2-07).
//
// Build with libFuzzer (clang++):
//   clang++ -O1 -g -std=c++17 -DSMRAST_LIBFUZZER -fsanitize=fuzzer,address,undefined -Iinclude
//     tests/fuzz_smcl_smas02.cpp src/sync/sync_graph.cpp src/trace/trace_scanner.cpp
//     src/asset/smas02_reader.cpp src/smrast_spirv_ir.cpp src/smrast_trace_opt.cpp -o build/fuzz_smcl_smas02 -ldl -lpthread
//
// Build & run deterministic ASan+UBSan smoke mode (make fuzz-smoke):
//   ./build/fuzz_smcl_smas02_smoke

#include "smrast/asset/smas02_reader.h"
#include "smrast/sync/sync_graph.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast_spirv_ir.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

static void fuzz_one_input(const uint8_t* data, size_t size) {
    if (!data || size < 2u) return;
    const uint8_t selector = data[0] % 3u;
    const uint8_t* payload = data + 1u;
    const size_t plen = size - 1u;

    if (selector == 0u) {
        // Target 0: SMCL wire stream parser -> SyncGraph
        std::vector<uint8_t> buf(28u + plen, 0u);
        const uint64_t magic = 0x0031304C434D53ull;
        const uint64_t fid = 1ull;
        std::memcpy(buf.data(), &magic, 8u);
        std::memcpy(buf.data() + 8u, &fid, 8u);
        std::memcpy(buf.data() + 28u, payload, plen);
        smrast::sync::SyncGraph g;
        smrast::trace::TraceScanSummary sum{};
        (void)smrast::trace::scan_smcl_stream_into_sync_graph(buf.data(), buf.size(), fid, g, sum);
    } else if (selector == 1u) {
        // Target 1: SMAS02 mmap reader & SHA-256 verifier
        char tmp_path[128];
        std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/smrast_libfuzz_smas02_%d.bin", (int)getpid());
        if (FILE* f = std::fopen(tmp_path, "wb")) {
            std::fwrite(payload, 1u, plen, f);
            std::fclose(f);
            smrast::asset::Smas02MmapIndex idx;
            std::string err;
            if (idx.open(tmp_path, true, &err)) {
                (void)idx.lookup(0x123456789ABCDEF0ull, SmAssetFingerprintKind::TexMipV2);
            }
            std::remove(tmp_path);
        }
    } else {
        // Target 2: SPIR-V IR validator & binary rewriters
        const size_t nwords = plen / 4u;
        if (nwords == 0u) return;
        std::vector<uint32_t> spv(nwords);
        std::memcpy(spv.data(), payload, nwords * 4u);
        if (spv.size() >= 5u && (payload[0] & 1u)) {
            spv[0] = SM_SPIRV_MAGIC;
            spv[1] = 0x00010500u;
            spv[3] = std::max<uint32_t>(spv[3] & 0x3FFu, 16u);
            spv[4] = 0u;
        }
        if (sm_spirv_validate_stream(spv)) {
            auto c1 = spv;
            (void)sm_spirv_patch_fs_append_asset_mrt(c1, 2u, 3u);
            auto c2 = spv;
            (void)sm_spirv_patch_cs_ssbo_taint(c2, 0x100000000ull, 0x200000000ull, 64u, 256u);
            auto c3 = spv;
            (void)sm_spirv_patch_vs_ssbo_taint(c3, 0x100000000ull, 0x200000000ull, 64u, 256u, 4u);
            auto c4 = spv;
            (void)sm_lower_msaa_image_to_1x(c4);
            (void)sm_spirv_detect_fs_normal_mrt(spv);
            (void)sm_spirv_reflect_builtins(spv);
        }
    }
}

#ifdef SMRAST_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    fuzz_one_input(data, size);
    return 0;
}
#else
static inline uint64_t splitmix64(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

int main() {
    uint64_t rng = 0xF0225EEDCAFE0001ull;
    uint64_t smcl_runs = 0, smas_runs = 0, spv_runs = 0;

    // 5,000 SMCL wire mutations (including targeted opcodes 0x01..0x76 + UINT32_MAX overflow payloads)
    for (int i = 0; i < 5000; ++i) {
        const size_t n = 2u + static_cast<size_t>(splitmix64(rng) % 256u);
        std::vector<uint8_t> d(n, 0u);
        d[0] = 0u;
        for (size_t k = 1u; k < n; ++k) d[k] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
        if ((i % 4) == 0 && n > 6u) {
            static const uint8_t kOps[] = {0x47, 0x4E, 0x5C, 0x5D, 0x5F, 0x62, 0x67, 0x6D, 0x6E, 0x6F, 0x72, 0x74, 0x75, 0x76};
            d[1] = kOps[i % (sizeof(kOps) / sizeof(kOps[0]))];
            if ((i % 8) == 0) std::memset(d.data() + 2u, 0xFF, std::min<size_t>(n - 2u, 32u));
        }
        fuzz_one_input(d.data(), d.size());
        smcl_runs++;
    }

    // 2,000 SMAS02 mutated/truncated/header-spoofed binaries
    for (int i = 0; i < 2000; ++i) {
        const size_t n = 2u + static_cast<size_t>(splitmix64(rng) % 512u);
        std::vector<uint8_t> d(n, 0u);
        d[0] = 1u;
        for (size_t k = 1u; k < n; ++k) d[k] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
        if (n >= 17u && (i % 2) == 0) {
            std::memcpy(d.data() + 1u, "SMAS02\0\0", 8u);
            uint32_t ver = 2u, hsz = 160u;
            std::memcpy(d.data() + 9u, &ver, 4u);
            std::memcpy(d.data() + 13u, &hsz, 4u);
        }
        fuzz_one_input(d.data(), d.size());
        smas_runs++;
    }

    // 500 SPIR-V mutated binary modules
    for (int i = 0; i < 500; ++i) {
        const size_t n = 1u + 4u * (5u + static_cast<size_t>(splitmix64(rng) % 64u));
        std::vector<uint8_t> d(n, 0u);
        d[0] = 2u;
        for (size_t k = 1u; k < n; ++k) d[k] = static_cast<uint8_t>(splitmix64(rng) & 0xFFu);
        fuzz_one_input(d.data(), d.size());
        spv_runs++;
    }

    std::printf("[fuzz-smoke] PASS: smcl=%llu smas02=%llu spirv=%llu total=%llu (0 crashes/UB/ASan faults)\n",
                (unsigned long long)smcl_runs, (unsigned long long)smas_runs,
                (unsigned long long)spv_runs, (unsigned long long)(smcl_runs + smas_runs + spv_runs));
    return 0;
}
#endif
