// Real Linux 4-Backend Capture Dirty-Tracking Differential Test (P0-02 / P2-08).
// Links the actual production `src/smrast_calllog.cpp` (zero mocks) and drives identical
// 8-frame adversarial memory mutation workloads (page boundaries, cross-page straddles,
// 4-thread concurrent writes, unmap/remap, bulk writes, XOR rollback) through ALL 4
// capture backends: `memcmp`, `writewatch`, `uffd` (PAGEMAP_SCAN), and `softdirty`.
//
// Reconstructs the exact memory image from the emitted `.smcl.zst` + `pool/` after EVERY
// frame and asserts 100% byte-for-byte equality against ground truth across all 4 backends.

#include "smrast_calllog.h"
#include "smrast_seccmd.h"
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
            case SMCL_OP_CREATE_BUFFER: c.skip(24u); break;
            case SMCL_OP_CREATE_BUFFER_V2: c.skip(36u); break;
            case SMCL_OP_BIND_BUF_MEM: c.skip(24u); break;
            case SMCL_OP_GET_BDA: c.skip(24u); break;
            case SMCL_OP_SHADER_MODULE: c.skip(28u); break;
            case SMCL_OP_ALLOC_DS: c.skip(16u); break;
            case SMCL_OP_ALLOC_DS_V2: c.skip(20u); break;
            case SMCL_OP_SUBMIT_CB_POOL: c.skip(20u); break;
            case SMCL_OP_UPDATE_DS: {
                uint32_t wc = c.u32();
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    (void)c.u64(); (void)c.u32(); (void)c.u32();
                    uint32_t dc = c.u32(); (void)c.u32();
                    uint8_t kind = c.u8();
                    if (kind == 1u) c.skip((size_t)dc * 24u);
                    else if (kind == 2u) c.skip((size_t)dc * 20u);
                    else if (kind == 3u || kind == 4u) c.skip((size_t)dc * 8u);
                }
                break;
            }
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

    const std::vector<std::string> modes = {"memcmp", "writewatch", "uffd", "softdirty", "touched", "auto"};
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

    // Dedicated CB-driven Touched-Range + Dynamic UBO + Unmap-before-Submit + BDA Fail-Closed Upgrade test
    // Runs both synchronous (ASYNC_DIFF=0) and async DirtyArena encoder (ASYNC_DIFF=1).
    for (int async_mode = 0; async_mode <= 1; ++async_mode) {
        const std::string tdir = "/tmp/smrast_touched_cb_" + std::to_string((int)getpid()) + "_a" + std::to_string(async_mode);
        rm_rf_tmp(tdir);
        pid_t pid = fork();
        if (pid == 0) {
            setenv("SMRAST_CALLLOG_DIR", tdir.c_str(), 1);
            setenv("SMRAST_CALLLOG_DIRTY_MODE", "touched", 1);
            setenv("SMRAST_CALLLOG_AUTO", "1", 1);
            setenv("SMRAST_CALLLOG_ASYNC_DIFF", async_mode ? "1" : "0", 1);
            sm_calllog_set_standalone_layer(true);
            sm_calllog_init_env();

            constexpr size_t kSlabSz = 512u * 1024u;
            constexpr uint64_t kMemMain = 0x3333000011110000ull;
            constexpr uint64_t kMemBda  = 0x4444000022220000ull;
            constexpr uint64_t kMemStg  = 0x5555000033330000ull;
            uint8_t* p_main = reinterpret_cast<uint8_t*>(mmap(nullptr, kSlabSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            uint8_t* p_bda  = reinterpret_cast<uint8_t*>(mmap(nullptr, 65536u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            uint8_t* p_stg  = reinterpret_cast<uint8_t*>(mmap(nullptr, 65536u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            if (p_main == MAP_FAILED || p_bda == MAP_FAILED || p_stg == MAP_FAILED) _exit(2);

            VkDeviceMemory m_main = (VkDeviceMemory)(uintptr_t)kMemMain;
            VkDeviceMemory m_bda  = (VkDeviceMemory)(uintptr_t)kMemBda;
            VkDeviceMemory m_stg  = (VkDeviceMemory)(uintptr_t)kMemStg;
            sm_calllog_on_alloc_memory(m_main, kSlabSz, 0, 1);
            sm_calllog_on_alloc_memory(m_bda, 65536u, 0, 1);
            sm_calllog_on_alloc_memory(m_stg, 65536u, 0, 1);

            VkBuffer b_copy = (VkBuffer)(uintptr_t)0xB001ull;
            VkBuffer b_ubo  = (VkBuffer)(uintptr_t)0xB002ull;
            VkBuffer b_dl   = (VkBuffer)(uintptr_t)0xB003ull;
            VkBuffer b_bda  = (VkBuffer)(uintptr_t)0xB004ull;
            VkBuffer b_stg  = (VkBuffer)(uintptr_t)0xB005ull;
            VkBufferCreateInfo bci{}; bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = 65536u; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            sm_calllog_on_create_buffer(b_copy, &bci);
            bci.size = 65536u; bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            sm_calllog_on_create_buffer(b_ubo, &bci);
            bci.size = 65536u; bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            sm_calllog_on_create_buffer(b_dl, &bci);
            bci.size = 65536u; bci.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            sm_calllog_on_create_buffer(b_bda, &bci);
            bci.size = 65536u; bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            sm_calllog_on_create_buffer(b_stg, &bci);

            sm_calllog_on_bind_buffer_mem(b_copy, m_main, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, 65536u);
            sm_calllog_on_bind_buffer_mem(b_ubo,  m_main, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 131072u, 65536u);
            sm_calllog_on_bind_buffer_mem(b_bda,  m_bda,  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0, 65536u);
            sm_calllog_on_bind_buffer_mem(b_stg,  m_stg,  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0, 65536u);

            void* app_main = p_main;
            void* app_bda  = p_bda;
            void* app_stg  = p_stg;
            sm_calllog_on_map_memory(m_main, p_main, 0, kSlabSz, false, 0x6u, &app_main);
            sm_calllog_on_map_memory(m_bda,  p_bda,  0, 65536u,  false, 0x6u, &app_bda);
            sm_calllog_on_map_memory(m_stg,  p_stg,  0, 65536u,  false, 0x6u, &app_stg);

            // Descriptor set with binding 0 = DEVICE_LOCAL dyn UBO, binding 1 = HV dyn UBO (tests dyn_offs alignment!)
            VkDescriptorSet ds = (VkDescriptorSet)(uintptr_t)0xD001ull;
            VkDescriptorSetLayout dsl = (VkDescriptorSetLayout)(uintptr_t)0xD101ull;
            sm_calllog_on_alloc_ds(ds, dsl, 0u);
            VkDescriptorBufferInfo dbi0{b_dl, 0, 256u};
            VkDescriptorBufferInfo dbi1{b_ubo, 0, 1024u};
            VkWriteDescriptorSet ws[2]{};
            ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[0].dstSet = ds; ws[0].dstBinding = 0; ws[0].descriptorCount = 1;
            ws[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; ws[0].pBufferInfo = &dbi0;
            ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            ws[1].dstSet = ds; ws[1].dstBinding = 1; ws[1].descriptorCount = 1;
            ws[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC; ws[1].pBufferInfo = &dbi1;
            sm_calllog_on_update_ds(2u, ws, 0u, nullptr);

            // Frame 1: COPY_BUF [4096..8192) on b_copy + BIND_DS(dyn_off[0]=512, dyn_off[1]=8192) + DISPATCH on b_ubo
            // Plus write untouched canary byte at offset 300000 (proves true CB slicing, not full scan).
            for (size_t i = 0; i < 4096u; ++i) p_main[4096u + i] = static_cast<uint8_t>((i * 5u + 3u) & 0xFFu);
            for (size_t i = 0; i < 1024u; ++i) p_main[131072u + 8192u + i] = static_cast<uint8_t>((i * 9u + 7u) & 0xFFu);
            p_main[300000u] = 0xABu;

            // Unmap-before-submit staging upload on m_stg
            for (size_t i = 0; i < 2048u; ++i) p_stg[1024u + i] = static_cast<uint8_t>((i * 17u + 1u) & 0xFFu);
            sm_calllog_on_unmap_memory(m_stg);

            std::vector<SmSecCmd> cmds1;
            {
                SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF;
                c.h[0] = (uint64_t)(uintptr_t)b_copy; c.u[0] = 1u;
                VkBufferCopy rg{4096u, 0u, 4096u};
                c.blob.resize(sizeof(rg)); std::memcpy(c.blob.data(), &rg, sizeof(rg));
                cmds1.push_back(std::move(c));
            }
            {
                SmSecCmd c{}; c.type = SmSecCmd::BIND_DS;
                c.u[2] = 1u;
                c.blob.resize(8u); uint64_t dsh = (uint64_t)(uintptr_t)ds;
                std::memcpy(c.blob.data(), &dsh, 8u);
                c.dyn_offs = {512u, 8192u};
                cmds1.push_back(std::move(c));
            }
            {
                SmSecCmd c{}; c.type = SmSecCmd::DISPATCH;
                c.u[0] = 1u; c.u[1] = 1u; c.u[2] = 1u;
                cmds1.push_back(std::move(c));
            }
            void* cb1 = (void*)(uintptr_t)0xC001ull;
            sm_calllog_register_cb(cb1, cmds1);
            void* cbs1[1] = {cb1};
            sm_calllog_harvest_dirty(cbs1, 1u);
            sm_calllog_on_present(1u, VK_NULL_HANDLE, 64, 64, VK_FORMAT_R8G8B8A8_UNORM);

            // Frame 2: First test DXVK 2.6 eager GetBDA + boilerplate OpCapability(5347) shader
            // (must NOT prematurely promote slab out of TOUCHED_RANGE), THEN load a real SPIR-V
            // with OpTypePointer(PhysicalStorageBuffer=5349) which MUST fail-closed promote m_bda!
            p_bda[123u] = 0x42u; // written BEFORE upgrade (must be flushed by upgrade!)
            sm_calllog_on_get_bda(b_bda, 0x700000000000ull);
            const uint32_t spv_dxvk_boilerplate[] = {
                0x07230203u, 0x00010500u, 0u, 10u, 0u,
                (2u << 16) | 17u, 5347u,          // OpCapability PhysicalStorageBufferAddresses (DXVK boilerplate)
                (3u << 16) | 14u, 5348u, 3u,      // OpMemoryModel PhysicalStorageBuffer64 Vulkan
                (4u << 16) | 32u, 2u, 2u, 1u      // OpTypePointer Uniform (NOT PhysicalStorageBuffer)
            };
            sm_calllog_on_shader_module(0x5001ull, spv_dxvk_boilerplate, sizeof(spv_dxvk_boilerplate));
            // Now emit a REAL PhysicalStorageBuffer pointer shader -> MUST immediately promote m_bda!
            const uint32_t spv_real_bda[] = {
                0x07230203u, 0x00010500u, 0u, 10u, 0u,
                (2u << 16) | 17u, 5347u,          // OpCapability PhysicalStorageBufferAddresses
                (3u << 16) | 14u, 5348u, 3u,      // OpMemoryModel PhysicalStorageBuffer64 Vulkan
                (4u << 16) | 32u, 3u, 5349u, 1u   // OpTypePointer PhysicalStorageBuffer (REAL BDA deref!)
            };
            sm_calllog_on_shader_module(0x5002ull, spv_real_bda, sizeof(spv_real_bda));
            p_bda[20000u] = 0x99u; // written AFTER upgrade, NOT referenced in any CB!
            p_bda[20001u] = 0x77u;

            std::vector<SmSecCmd> cmds2;
            {
                SmSecCmd c{}; c.type = SmSecCmd::DISPATCH;
                c.u[0] = 1u; c.u[1] = 1u; c.u[2] = 1u;
                cmds2.push_back(std::move(c));
            }
            void* cb2 = (void*)(uintptr_t)0xC002ull;
            sm_calllog_register_cb(cb2, cmds2);
            void* cbs2[1] = {cb2};
            sm_calllog_harvest_dirty(cbs2, 1u);
            sm_calllog_on_present(2u, VK_NULL_HANDLE, 64, 64, VK_FORMAT_R8G8B8A8_UNORM);

            sm_calllog_on_unmap_memory(m_main);
            sm_calllog_on_unmap_memory(m_bda);
            sm_calllog_shutdown();
            munmap(p_main, kSlabSz);
            munmap(p_bda, 65536u);
            munmap(p_stg, 65536u);
            _exit(0);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
            std::fprintf(stderr, "[dirty-diff] FAIL touched-cb async=%d child status=0x%x\n", async_mode, st);
            rm_rf_tmp(tdir);
            return 1;
        }
        std::unordered_map<uint64_t, std::vector<uint8_t>> vmem;
        uint64_t dops = 0, dbytes = 0;
        const std::string pdir = tdir + "/pool";
        auto load_apply = [&](const std::string& path, bool is_init) -> bool {
            struct stat st2{};
            if (stat(path.c_str(), &st2) != 0) return is_init;
            std::vector<uint8_t> pkt;
            return zstd.read_file(path, pkt) && replay_stream_mem(pkt.data(), pkt.size(), is_init, pdir, zstd, vmem, dops, dbytes);
        };
        bool ok = load_apply(tdir + "/init.smcl.zst", true)
               && load_apply(tdir + "/f000001.smcl.zst", false);
        if (ok) {
            const auto& vm_main = vmem[0x3333000011110000ull];
            const auto& vm_stg  = vmem[0x5555000033330000ull];
            for (size_t i = 0; i < 4096u && ok; ++i) {
                uint8_t exp = static_cast<uint8_t>((i * 5u + 3u) & 0xFFu);
                if (vm_main.size() <= 4096u + i || vm_main[4096u + i] != exp) ok = false;
            }
            for (size_t i = 0; i < 1024u && ok; ++i) {
                uint8_t exp = static_cast<uint8_t>((i * 9u + 7u) & 0xFFu);
                if (vm_main.size() <= 131072u + 8192u + i || vm_main[131072u + 8192u + i] != exp) ok = false;
            }
            if (ok && vm_main.size() > 300000u && vm_main[300000u] == 0xABu) {
                std::fprintf(stderr, "[dirty-diff] FAIL touched-cb async=%d scanned untouched byte 300000 (not slicing!)\n", async_mode);
                ok = false;
            }
            for (size_t i = 0; i < 2048u && ok; ++i) {
                uint8_t exp = static_cast<uint8_t>((i * 17u + 1u) & 0xFFu);
                if (vm_stg.size() <= 1024u + i || vm_stg[1024u + i] != exp) ok = false;
            }
        }
        if (ok) ok = load_apply(tdir + "/f000002.smcl.zst", false);
        if (ok) {
            const auto& vm_bda = vmem[0x4444000022220000ull];
            if (vm_bda.size() <= 20001u || vm_bda[123u] != 0x42u || vm_bda[20000u] != 0x99u || vm_bda[20001u] != 0x77u) {
                std::fprintf(stderr, "[dirty-diff] FAIL touched-cb async=%d BDA upgrade mismatch (123=%02x 20000=%02x 20001=%02x)\n",
                             async_mode,
                             vm_bda.size() > 123u ? (unsigned)vm_bda[123u] : 0u,
                             vm_bda.size() > 20000u ? (unsigned)vm_bda[20000u] : 0u,
                             vm_bda.size() > 20001u ? (unsigned)vm_bda[20001u] : 0u);
                ok = false;
            }
        }
        rm_rf_tmp(tdir);
        if (!ok) {
            std::fprintf(stderr, "[dirty-diff] FAIL touched-cb async=%d\n", async_mode);
            all_ok = false;
        } else {
            std::printf("[dirty-diff] mode=touched-cb(async=%d) status=PASS (exact CB slice + dyn UBO + unmap-before-submit + BDA auto-upgrade)\n",
                        async_mode);
        }
    }

    return all_ok ? 0 : 1;
}
