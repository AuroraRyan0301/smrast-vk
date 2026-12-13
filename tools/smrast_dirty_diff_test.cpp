// Real Linux 4-Backend Capture Dirty-Tracking Differential Test (P0-02 / P2-08).
// Links the actual production `src/smrast_calllog.cpp` (zero mocks) and drives identical
// 8-frame adversarial memory mutation workloads (page boundaries, cross-page straddles,
// 4-thread concurrent writes, unmap/remap, bulk writes, XOR rollback) through ALL 4
// capture backends: `memcmp`, `writewatch`, `uffd` (PAGEMAP_SCAN), and `softdirty`.
//
// Reconstructs the exact memory image from the emitted `.smcl.zst` + `pool/` after EVERY
// frame and asserts 100% byte-for-byte equality against ground truth across all 4 backends.

#include "smrast_calllog.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast/trace/trace_scanner.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <dirent.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static constexpr size_t kRingSize  = 768u * 1024u; // 3x 256 KiB writewatch blocks (192 pages; verifies N04 untouched initial blocks!)
static constexpr size_t kTransSize =  64u * 1024u; // 16 pages
static constexpr uint64_t kMemRing  = 0x1111000011110000ull;
static constexpr uint64_t kMemTrans = 0x2222000022220000ull;
static constexpr int kNumFrames = 8;

static void apply_frame_mutations(int frame, uint8_t* ring, uint8_t* trans, bool is_real_map,
                                  uint8_t* trans_backing = nullptr, uint8_t** trans_ptr_io = nullptr) {
    switch (frame) {
        case 1: {
            // Edge 1-byte writes + cross-page 8-byte straddle [4092..4100) + tail byte
            ring[0] = 0x11u;
            ring[4095] = 0x22u;
            const uint64_t straddle = 0x0102030405060708ull;
            std::memcpy(ring + 4092u, &straddle, 8u);
            ring[kRingSize - 1u] = 0xEEu;
            trans[17] = 0xA5u;
            trans[4096 + 33] = 0x5Au;
            break;
        }
        case 2: {
            // 4 concurrent threads writing disjoint pages simultaneously
            std::vector<std::thread> ts;
            for (int t = 0; t < 4; ++t) {
                ts.emplace_back([&, t]() {
                    const size_t pg = static_cast<size_t>(8 + t * 4);
                    for (size_t k = 0; k < 256u; ++k) {
                        ring[pg * 4096u + k * 7u] = static_cast<uint8_t>((t * 53 + k) & 0xFFu);
                    }
                });
            }
            for (auto& th : ts) th.join();
            break;
        }
        case 3: {
            // Zero-change frame: must preserve exact state without corruption
            break;
        }
        case 4: {
            // Unaligned partial writes + repeated overwrites (last-write-wins)
            for (int rep = 0; rep < 5; ++rep) {
                for (size_t i = 0; i < 137u; ++i) {
                    ring[12345u + i] = static_cast<uint8_t>((rep * 37 + i) & 0xFFu);
                }
            }
            trans[8191u] = 0x77u;
            trans[8192u] = 0x88u;
            break;
        }
        case 5: {
            // Unmap + remap transient buffer (tests map/unmap lifecycle tracking)
            if (is_real_map && trans_backing && trans_ptr_io) {
                sm_calllog_on_unmap_memory((VkDeviceMemory)(uintptr_t)kMemTrans);
                void* app_ptr = trans_backing;
                sm_calllog_on_map_memory((VkDeviceMemory)(uintptr_t)kMemTrans, trans_backing, 0, kTransSize, false, 0x6u, &app_ptr);
                *trans_ptr_io = reinterpret_cast<uint8_t*>(app_ptr);
                trans = *trans_ptr_io;
            }
            for (size_t i = 0; i < 512u; ++i) {
                trans[16384u + i] = static_cast<uint8_t>((i * 13u + 9u) & 0xFFu);
            }
            ring[65536u + 55u] = 0xCCu;
            break;
        }
        case 6: {
            // 64 KiB contiguous bulk write spanning 16 full pages
            for (size_t i = 0; i < 65536u; ++i) {
                ring[131072u + i] = static_cast<uint8_t>(((i >> 3) ^ (i * 3u)) & 0xFFu);
            }
            break;
        }
        case 7: {
            // Sparse alternating 1-byte writes across 32 pages
            for (size_t pg = 0; pg < 32u; ++pg) {
                ring[pg * 4096u + 777u] ^= static_cast<uint8_t>(0x3Cu + pg);
            }
            break;
        }
        case 8: {
            // Overwrite back to initial pattern on part of buffer (tests XOR delta cancellation)
            for (size_t i = 0; i < 4096u; ++i) {
                ring[i] = static_cast<uint8_t>((i * 7u + 1u) & 0xFFu);
            }
            trans[17] = static_cast<uint8_t>((17u * 11u + 3u) & 0xFFu);
            break;
        }
        default: break;
    }
}

static void init_buffers(uint8_t* ring, uint8_t* trans) {
    for (size_t i = 0; i < kRingSize; ++i) ring[i] = static_cast<uint8_t>((i * 7u + 1u) & 0xFFu);
    for (size_t i = 0; i < kTransSize; ++i) trans[i] = static_cast<uint8_t>((i * 11u + 3u) & 0xFFu);
}

static int run_child_capture(const std::string& mode, const std::string& out_dir) {
    setenv("SMRAST_CALLLOG_DIR", out_dir.c_str(), 1);
    setenv("SMRAST_CALLLOG_DIRTY_MODE", mode.c_str(), 1);
    setenv("SMRAST_CALLLOG_AUTO", "1", 1);
    setenv("SMRAST_CALLLOG_ASYNC_DIFF", "0", 1); // deterministic synchronous capture before shutdown

    sm_calllog_set_standalone_layer(true);
    sm_calllog_init_env();

    uint8_t* ring = reinterpret_cast<uint8_t*>(
        mmap(nullptr, kRingSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    uint8_t* trans = reinterpret_cast<uint8_t*>(
        mmap(nullptr, kTransSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (ring == MAP_FAILED || trans == MAP_FAILED) return 11;

    init_buffers(ring, trans);

    sm_calllog_on_alloc_memory((VkDeviceMemory)(uintptr_t)kMemRing, kRingSize, 1u, 1u);
    sm_calllog_on_alloc_memory((VkDeviceMemory)(uintptr_t)kMemTrans, kTransSize, 1u, 1u);

    void* ring_app = ring;
    void* trans_app = trans;
    sm_calllog_on_map_memory((VkDeviceMemory)(uintptr_t)kMemRing, ring, 0, kRingSize, false, 0x6u, &ring_app);
    sm_calllog_on_map_memory((VkDeviceMemory)(uintptr_t)kMemTrans, trans, 0, kTransSize, false, 0x6u, &trans_app);
    uint8_t* r_ptr = reinterpret_cast<uint8_t*>(ring_app);
    uint8_t* t_ptr = reinterpret_cast<uint8_t*>(trans_app);

    for (int f = 1; f <= kNumFrames; ++f) {
        apply_frame_mutations(f, r_ptr, t_ptr, true, trans, &t_ptr);
        sm_calllog_harvest_dirty();
        sm_calllog_on_present(static_cast<uint64_t>(f), (VkImage)(uintptr_t)0x9999ull, 64u, 64u, VK_FORMAT_R8G8B8A8_UNORM);
    }

    sm_calllog_on_unmap_memory((VkDeviceMemory)(uintptr_t)kMemRing);
    sm_calllog_on_unmap_memory((VkDeviceMemory)(uintptr_t)kMemTrans);
    sm_calllog_shutdown();
    const uint64_t cap_errs = sm_calllog_capture_errors();
    const SmCaptureSessionState st = sm_calllog_session_state();

    munmap(ring, kRingSize);
    munmap(trans, kTransSize);
    return (cap_errs == 0u && st == SmCaptureSessionState::Closed) ? 0 : 2;
}

static bool replay_stream_mem(const uint8_t* data, size_t len, bool is_init,
                              const std::string& pool_dir, smrast::replay::ZstdDec& zstd,
                              std::unordered_map<uint64_t, std::vector<uint8_t>>& vmem,
                              uint64_t& delta_ops, uint64_t& delta_bytes) {
    smrast::trace::CheckedCursor c{data, len, 0, true};
    if (is_init) {
        uint64_t m = c.u64(); uint32_t v = c.u32(); (void)c.u32();
        if (!c.ok || m != 0x003230494C434D53ull || v != 2u) return false;
    } else {
        uint64_t m = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32();
        if (!c.ok || m != 0x0031304C434D53ull) return false;
    }
    while (c.ok && c.off < c.len) {
        uint8_t op = c.u8();
        switch (op) {
            case SMCL_OP_ALLOC_MEM: {
                uint64_t mid = c.u64(), sz = c.u64(); (void)c.u32(); (void)c.u32();
                if (c.ok && vmem[mid].size() < sz) vmem[mid].resize(static_cast<size_t>(sz), 0u);
                break;
            }
            case SMCL_OP_ALLOC_MEM_V2: {
                uint64_t mid = c.u64(), sz = c.u64(); c.skip(36u);
                if (c.ok && vmem[mid].size() < sz) vmem[mid].resize(static_cast<size_t>(sz), 0u);
                break;
            }
            case SMCL_OP_POOL_BLOB_REF: {
                uint64_t mid = c.u64(), off = c.u64(); (void)c.u64();
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (!c.ok) return false;
                std::string pf = smrast::replay::find_pool_file(pool_dir, h0, h1, "mem");
                std::vector<uint8_t> blob;
                if (pf.empty() || !zstd.read_file(pf, blob)) return false;
                auto& dst = vmem[mid];
                if (dst.size() < off + blob.size()) dst.resize(static_cast<size_t>(off + blob.size()), 0u);
                std::memcpy(dst.data() + off, blob.data(), blob.size());
                delta_ops++; delta_bytes += blob.size();
                break;
            }
            case SMCL_OP_POOL_CHUNKS_REF: {
                uint64_t mid = c.u64(), off = c.u64();
                uint32_t ccnt = c.u32();
                for (uint32_t i = 0; i < ccnt && c.ok; ++i) {
                    uint32_t clen = c.u32();
                    uint64_t h0 = c.u64(), h1 = c.u64();
                    std::string pf = smrast::replay::find_pool_file(pool_dir, h0, h1, "chk");
                    std::vector<uint8_t> blob;
                    if (pf.empty() || !zstd.read_file(pf, blob)) return false;
                    auto& dst = vmem[mid];
                    if (dst.size() < off + blob.size()) dst.resize(static_cast<size_t>(off + blob.size()), 0u);
                    std::memcpy(dst.data() + off, blob.data(), blob.size());
                    off += clen;
                    delta_ops++; delta_bytes += blob.size();
                }
                break;
            }
            case SMCL_OP_BUF_DELTA:
            case SMCL_OP_BUF_DELTA_XOR: {
                uint64_t mid = c.u64(), off = c.u64();
                uint32_t slen = c.u32();
                const uint8_t* ptr = c.bytes(slen);
                if (!c.ok || !ptr) return false;
                auto& dst = vmem[mid];
                if (dst.size() < off + slen) dst.resize(static_cast<size_t>(off + slen), 0u);
                if (op == SMCL_OP_BUF_DELTA_XOR) {
                    for (uint32_t k = 0; k < slen; ++k) dst[off + k] ^= ptr[k];
                } else {
                    std::memcpy(dst.data() + off, ptr, slen);
                }
                delta_ops++; delta_bytes += slen;
                break;
            }
            case SMCL_OP_PRESENT: c.skip(20u); break;
            case SMCL_OP_PRESENT_V2: c.skip(40u); break;
            default:
                std::fprintf(stderr, "[dirty-diff] unexpected opcode 0x%02x\n", (unsigned)op);
                return false;
        }
    }
    return c.ok;
}

static void rm_rf_tmp(const std::string& dir) {
    std::string cmd = "rm -rf " + dir;
    (void)std::system(cmd.c_str());
}

} // namespace

int main() {
    // Precompute exact ground-truth per-frame memory images
    std::vector<std::vector<uint8_t>> gt_ring(kNumFrames + 1), gt_trans(kNumFrames + 1);
    std::vector<uint8_t> cur_ring(kRingSize), cur_trans(kTransSize);
    init_buffers(cur_ring.data(), cur_trans.data());
    for (int f = 1; f <= kNumFrames; ++f) {
        apply_frame_mutations(f, cur_ring.data(), cur_trans.data(), false);
        gt_ring[f] = cur_ring;
        gt_trans[f] = cur_trans;
    }

    smrast::replay::ZstdDec zstd;
    zstd.init();

    const std::vector<std::string> modes = {"memcmp", "writewatch", "uffd", "softdirty"};
    bool all_ok = true;

    for (const auto& mode : modes) {
        const std::string dir = "/tmp/smrast_dirty_diff_" + std::to_string((int)getpid()) + "_" + mode;
        rm_rf_tmp(dir);
        auto t0 = std::chrono::steady_clock::now();
        pid_t pid = fork();
        if (pid == 0) {
            _exit(run_child_capture(mode, dir));
        }
        int status = 0;
        waitpid(pid, &status, 0);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "[dirty-diff] FAIL mode=%s child status=0x%x\n", mode.c_str(), status);
            all_ok = false;
            rm_rf_tmp(dir);
            continue;
        }

        std::unordered_map<uint64_t, std::vector<uint8_t>> vmem;
        uint64_t delta_ops = 0, delta_bytes = 0;
        const std::string pool_dir = dir + "/pool";
        bool mode_ok = true;

        std::vector<uint8_t> ipkt;
        std::string ipath = dir + "/init.smcl.zst";
        struct stat ist{};
        if (stat(ipath.c_str(), &ist) != 0) ipath = dir + "/init.smcl";
        if (stat(ipath.c_str(), &ist) == 0) {
            if (!zstd.read_file(ipath, ipkt) || !replay_stream_mem(ipkt.data(), ipkt.size(), true, pool_dir, zstd, vmem, delta_ops, delta_bytes)) {
                std::fprintf(stderr, "[dirty-diff] FAIL mode=%s init decode error\n", mode.c_str());
                mode_ok = false;
            }
        }

        int frames_matched = 0;
        for (int f = 1; f <= kNumFrames && mode_ok; ++f) {
            char fbuf[256];
            std::snprintf(fbuf, sizeof(fbuf), "%s/f%06d.smcl.zst", dir.c_str(), f);
            std::string fpath = fbuf;
            if (stat(fpath.c_str(), &ist) != 0) {
                std::snprintf(fbuf, sizeof(fbuf), "%s/f%06d.smcl", dir.c_str(), f);
                fpath = fbuf;
            }
            std::vector<uint8_t> fpkt;
            if (!zstd.read_file(fpath, fpkt) || !replay_stream_mem(fpkt.data(), fpkt.size(), false, pool_dir, zstd, vmem, delta_ops, delta_bytes)) {
                std::fprintf(stderr, "[dirty-diff] FAIL mode=%s frame=%d decode error\n", mode.c_str(), f);
                mode_ok = false;
                break;
            }
            const auto& r_mem = vmem[kMemRing];
            const auto& t_mem = vmem[kMemTrans];
            if (r_mem.size() != kRingSize || std::memcmp(r_mem.data(), gt_ring[f].data(), kRingSize) != 0) {
                size_t first_diff = 0;
                while (first_diff < std::min(r_mem.size(), kRingSize) && r_mem[first_diff] == gt_ring[f][first_diff]) first_diff++;
                std::fprintf(stderr, "[dirty-diff] MISMATCH mode=%s frame=%d RING first_diff=%zu (got=%02x exp=%02x)\n",
                             mode.c_str(), f, first_diff,
                             first_diff < r_mem.size() ? (unsigned)r_mem[first_diff] : 0u,
                             first_diff < kRingSize ? (unsigned)gt_ring[f][first_diff] : 0u);
                mode_ok = false;
                break;
            }
            if (t_mem.size() != kTransSize || std::memcmp(t_mem.data(), gt_trans[f].data(), kTransSize) != 0) {
                size_t first_diff = 0;
                while (first_diff < std::min(t_mem.size(), kTransSize) && t_mem[first_diff] == gt_trans[f][first_diff]) first_diff++;
                std::fprintf(stderr, "[dirty-diff] MISMATCH mode=%s frame=%d TRANS first_diff=%zu\n", mode.c_str(), f, first_diff);
                mode_ok = false;
                break;
            }
            frames_matched++;
        }

        std::printf("[dirty-diff] mode=%-10s status=%s frames=%d/%d delta_ops=%llu delta_bytes=%llu time=%.1fms\n",
                    mode.c_str(), mode_ok ? "PASS (100% bit-exact)" : "FAIL",
                    frames_matched, kNumFrames,
                    (unsigned long long)delta_ops, (unsigned long long)delta_bytes, ms);
        if (!mode_ok) all_ok = false;
        rm_rf_tmp(dir);
    }

    return all_ok ? 0 : 1;
}
