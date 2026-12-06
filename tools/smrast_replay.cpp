// Standalone offline SmRast Call-Log (.smcl / .smcl.zst) verifier & replayer
// Usage:
//   smrast_replay <calllog_dir> [--verify] [--vk-check /path/to/libvulkan_smrast.so]
//
// Zero build-time dependency on libzstd headers (uses dlopen("libzstd.so.1")).

#include "smrast_calllog.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <dirent.h>
#include <dlfcn.h>
#include <sys/stat.h>

namespace {

using PfnZstdDecompress = size_t(*)(void*, size_t, const void*, size_t);
using PfnZstdContentSize = unsigned long long(*)(const void*, size_t);
using PfnZstdIsErr = unsigned(*)(size_t);

struct ZstdDec {
    void* lib = nullptr;
    PfnZstdDecompress decompress = nullptr;
    PfnZstdContentSize content_size = nullptr;
    PfnZstdIsErr is_err = nullptr;
    bool init() {
        lib = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return false;
        decompress = (PfnZstdDecompress)dlsym(lib, "ZSTD_decompress");
        content_size = (PfnZstdContentSize)dlsym(lib, "ZSTD_getFrameContentSize");
        is_err = (PfnZstdIsErr)dlsym(lib, "ZSTD_isError");
        return decompress && content_size && is_err;
    }
    bool read_file(const std::string& path, std::vector<uint8_t>& out) const {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); return false; }
        std::vector<uint8_t> raw((size_t)sz);
        if (fread(raw.data(), 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return false; }
        fclose(f);
        bool is_zst = (path.size() > 4 && path.compare(path.size() - 4, 4, ".zst") == 0);
        if (!is_zst) { out = std::move(raw); return true; }
        if (!decompress) return false;
        unsigned long long dsz = content_size(raw.data(), raw.size());
        if (dsz == (unsigned long long)-1 || dsz == (unsigned long long)-2 || dsz > 512ull * 1024ull * 1024ull) {
            return false;
        }
        out.resize((size_t)dsz);
        size_t res = decompress(out.data(), out.size(), raw.data(), raw.size());
        if (is_err(res) || res != out.size()) return false;
        return true;
    }
};

struct Cursor {
    const uint8_t* p = nullptr;
    size_t len = 0;
    size_t off = 0;
    bool ok = true;
    bool need(size_t n) { if (off + n > len) { ok = false; return false; } return true; }
    uint8_t u8()   { if (!need(1)) return 0; return p[off++]; }
    uint32_t u32() { if (!need(4)) return 0; uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    int32_t i32()  { if (!need(4)) return 0; int32_t v;  std::memcpy(&v, p + off, 4); off += 4; return v; }
    uint64_t u64() { if (!need(8)) return 0; uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; }
    const uint8_t* bytes(size_t n) { if (!need(n)) return nullptr; const uint8_t* r = p + off; off += n; return r; }
};

struct ReplayStats {
    uint64_t frames = 0;
    uint64_t gops = 0;
    uint64_t raw_bytes = 0;
    uint64_t draws = 0;
    uint64_t dispatches = 0;
    uint64_t rp_begins = 0;
    uint64_t rp_repeats = 0;
    uint64_t buf_deltas = 0;
    uint64_t buf_delta_bytes = 0;
    uint64_t pool_refs = 0;
    uint64_t pool_missing = 0;
    uint64_t shaders = 0;
    uint64_t copies = 0;
    uint64_t decode_errors = 0;
};

static std::string find_pool_file(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s.zst", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    struct stat st{};
    if (stat(p, &st) == 0) return p;
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    if (stat(p, &st) == 0) return p;
    return {};
}

static bool vk_validate_pool_shaders(const std::string& icd_path, const std::string& pool_dir,
                                     const std::vector<std::string>& spv_files, const ZstdDec& zstd) {
    void* lib = dlopen(icd_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "[vk-check] dlopen(%s) failed: %s\n", icd_path.c_str(), dlerror()); return false; }
    auto get_inst_proc = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    if (!get_inst_proc) get_inst_proc = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    if (!get_inst_proc) { fprintf(stderr, "[vk-check] missing vk_icdGetInstanceProcAddr\n"); return false; }
    auto fnCreateInst = (PFN_vkCreateInstance)get_inst_proc(VK_NULL_HANDLE, "vkCreateInstance");
    if (!fnCreateInst) { fprintf(stderr, "[vk-check] missing vkCreateInstance\n"); return false; }

    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "smrast_replay", 1, "smrast", 1, VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
    VkInstance inst = VK_NULL_HANDLE;
    if (fnCreateInst(&ici, nullptr, &inst) != VK_SUCCESS) { fprintf(stderr, "[vk-check] vkCreateInstance failed\n"); return false; }

    auto fnEnumPD   = (PFN_vkEnumeratePhysicalDevices)get_inst_proc(inst, "vkEnumeratePhysicalDevices");
    auto fnCreateD  = (PFN_vkCreateDevice)get_inst_proc(inst, "vkCreateDevice");
    auto fnDestroyI = (PFN_vkDestroyInstance)get_inst_proc(inst, "vkDestroyInstance");
    auto fnGetDevP  = (PFN_vkGetDeviceProcAddr)get_inst_proc(inst, "vkGetDeviceProcAddr");

    uint32_t pdc = 1; VkPhysicalDevice pd = VK_NULL_HANDLE;
    if (!fnEnumPD || fnEnumPD(inst, &pdc, &pd) != VK_SUCCESS || pdc == 0) {
        fprintf(stderr, "[vk-check] no physical device\n"); fnDestroyI(inst, nullptr); return false;
    }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &prio};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
    VkDevice dev = VK_NULL_HANDLE;
    if (fnCreateD(pd, &dci, nullptr, &dev) != VK_SUCCESS) {
        fprintf(stderr, "[vk-check] vkCreateDevice failed\n"); fnDestroyI(inst, nullptr); return false;
    }
    auto fnCreateSM  = (PFN_vkCreateShaderModule)fnGetDevP(dev, "vkCreateShaderModule");
    auto fnDestroySM = (PFN_vkDestroyShaderModule)fnGetDevP(dev, "vkDestroyShaderModule");
    auto fnDestroyD  = (PFN_vkDestroyDevice)fnGetDevP(dev, "vkDestroyDevice");

    size_t ok_cnt = 0, fail_cnt = 0;
    for (const auto& f : spv_files) {
        std::vector<uint8_t> spv;
        if (!zstd.read_file(pool_dir + "/" + f, spv) || spv.size() < 20 || (spv.size() & 3) != 0) { fail_cnt++; continue; }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
        VkShaderModule sm = VK_NULL_HANDLE;
        if (fnCreateSM(dev, &smci, nullptr, &sm) == VK_SUCCESS && sm) {
            fnDestroySM(dev, sm, nullptr);
            ok_cnt++;
        } else {
            fail_cnt++;
        }
    }
    printf("[vk-check] Validated %zu/%zu deduplicated SPIR-V shaders via %s (fail=%zu)\n",
           ok_cnt, spv_files.size(), icd_path.c_str(), fail_cnt);
    fnDestroyD(dev, nullptr);
    fnDestroyI(inst, nullptr);
    return fail_cnt == 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <calllog_dir> [--verify] [--vk-check /path/to/libvulkan_smrast.so]\n", argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string pool_dir = dir + "/pool";
    std::string vk_icd;
    bool verify_mem = false;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) verify_mem = true;
        else if (strcmp(argv[i], "--vk-check") == 0 && i + 1 < argc) vk_icd = argv[++i];
    }

    ZstdDec zstd;
    if (!zstd.init()) {
        fprintf(stderr, "[smrast_replay] WARNING: libzstd.so.1 not available\n");
    }

    std::vector<std::string> frame_files;
    if (DIR* d = opendir(dir.c_str())) {
        while (auto* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.size() > 6 && name[0] == 'f' && name.find(".smcl") != std::string::npos) {
                frame_files.push_back(name);
            }
        }
        closedir(d);
    }
    std::sort(frame_files.begin(), frame_files.end());

    std::vector<std::string> spv_files;
    if (DIR* d = opendir(pool_dir.c_str())) {
        while (auto* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.find(".spv") != std::string::npos) spv_files.push_back(name);
        }
        closedir(d);
    }
    std::sort(spv_files.begin(), spv_files.end());

    ReplayStats st{};
    std::unordered_map<uint64_t, std::vector<uint8_t>> vmem;

    for (const auto& fn : frame_files) {
        std::vector<uint8_t> pkt;
        if (!zstd.read_file(dir + "/" + fn, pkt) || pkt.size() < 28) {
            fprintf(stderr, "[smrast_replay] ERROR: failed to read/decompress %s\n", fn.c_str());
            st.decode_errors++;
            continue;
        }
        Cursor c{pkt.data(), pkt.size(), 0, true};
        uint64_t magic = c.u64();
        uint64_t fid = c.u64();
        uint32_t is_gop = c.u32();
        uint32_t hdr_draws = c.u32();
        uint32_t hdr_disp = c.u32();
        (void)fid; (void)hdr_draws; (void)hdr_disp;
        if (magic != 0x0031304C434D53ull) {
            fprintf(stderr, "[smrast_replay] ERROR: bad magic in %s\n", fn.c_str());
            st.decode_errors++;
            continue;
        }
        st.frames++;
        if (is_gop) st.gops++;
        st.raw_bytes += pkt.size();

        while (c.ok && c.off < c.len) {
            uint8_t op = c.u8();
            switch (op) {
                case SMCL_OP_POOL_BLOB_REF: {
                    uint64_t mem = c.u64(), off = c.u64(), sz = c.u64(), h0 = c.u64(), h1 = c.u64();
                    st.pool_refs++;
                    std::string pf = find_pool_file(pool_dir, h0, h1, "mem");
                    if (pf.empty()) {
                        st.pool_missing++;
                    } else if (verify_mem) {
                        std::vector<uint8_t> blob;
                        if (zstd.read_file(pf, blob)) {
                            auto& dst = vmem[mem];
                            if (dst.size() < off + blob.size()) dst.resize((size_t)(off + blob.size()));
                            std::memcpy(dst.data() + off, blob.data(), blob.size());
                        } else {
                            st.pool_missing++;
                        }
                    }
                    (void)sz;
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    uint64_t mem = c.u64(), off = c.u64();
                    uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    st.buf_deltas++;
                    st.buf_delta_bytes += slen;
                    if (verify_mem && ptr) {
                        auto& dst = vmem[mem];
                        if (dst.size() < off + slen) dst.resize((size_t)(off + slen));
                        if (op == SMCL_OP_BUF_DELTA_XOR) {
                            for (uint32_t k = 0; k < slen; ++k) dst[off + k] ^= ptr[k];
                        } else {
                            std::memcpy(dst.data() + off, ptr, slen);
                        }
                    }
                    break;
                }
                case SMCL_OP_SHADER_MODULE: {
                    uint64_t mod = c.u64(); uint32_t cb = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    (void)mod; (void)cb;
                    st.shaders++;
                    if (find_pool_file(pool_dir, h0, h1, "spv").empty()) st.pool_missing++;
                    break;
                }
                case SMCL_OP_COPY_BUF: {
                    (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32();
                    for (uint32_t i = 0; i < rc; ++i) { (void)c.u64(); (void)c.u64(); (void)c.u64(); }
                    st.copies++;
                    break;
                }
                case SMCL_OP_COPY_BUF_TO_IMG: {
                    (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32();
                    for (uint32_t i = 0; i < rc; ++i) { (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32(); }
                    st.copies++;
                    break;
                }
                case SMCL_OP_BEGIN_RENDERING: {
                    (void)c.u32(); (void)c.u32(); (void)c.u32();
                    st.rp_begins++;
                    break;
                }
                case SMCL_OP_END_RENDERING: break;
                case SMCL_OP_BIND_PIPE: (void)c.u8(); (void)c.u64(); break;
                case SMCL_OP_DRAW:
                case SMCL_OP_DRAW_IDX: {
                    (void)c.u32(); (void)c.u32(); (void)c.u32(); (void)c.i32(); (void)c.u32();
                    st.draws++;
                    break;
                }
                case SMCL_OP_DRAW_IND:
                case SMCL_OP_DRAW_IDX_IND: {
                    (void)c.u32(); (void)c.u32(); (void)c.u32(); (void)c.i32(); (void)c.u32();
                    (void)c.u64(); (void)c.u64();
                    st.draws++;
                    break;
                }
                case SMCL_OP_DISPATCH: {
                    (void)c.u32(); (void)c.u32(); (void)c.u32();
                    st.dispatches++;
                    break;
                }
                case SMCL_OP_DISPATCH_IND: {
                    (void)c.u64(); (void)c.u64();
                    st.dispatches++;
                    break;
                }
                case SMCL_OP_REPEAT_RP_BLOCK: {
                    (void)c.u64(); (void)c.u32();
                    st.rp_repeats++;
                    break;
                }
                default:
                    fprintf(stderr, "[smrast_replay] ERROR: unknown op 0x%02x at off=%zu/%zu in %s\n",
                            op, c.off, c.len, fn.c_str());
                    c.ok = false;
                    st.decode_errors++;
                    break;
            }
        }
        if (!c.ok) st.decode_errors++;
    }

    printf("[smrast_replay] Dir: %s\n", dir.c_str());
    printf("  Frames: %llu (GOPs=%llu), Raw=%.2f MB, DecodeErrors=%llu\n",
           (unsigned long long)st.frames, (unsigned long long)st.gops,
           (double)st.raw_bytes / (1024.0 * 1024.0), (unsigned long long)st.decode_errors);
    printf("  Draws=%llu, Dispatches=%llu, RPs=%llu, RP_Repeats=%llu (%.1f%% dedup), Copies=%llu\n",
           (unsigned long long)st.draws, (unsigned long long)st.dispatches,
           (unsigned long long)st.rp_begins, (unsigned long long)st.rp_repeats,
           (st.rp_begins + st.rp_repeats) ? (100.0 * (double)st.rp_repeats / (double)(st.rp_begins + st.rp_repeats)) : 0.0,
           (unsigned long long)st.copies);
    printf("  BufDeltas=%llu (%.2f MB), PoolRefs=%llu (missing=%llu), PoolSPVs=%zu, ReconstructedMemRegions=%zu\n",
           (unsigned long long)st.buf_deltas, (double)st.buf_delta_bytes / (1024.0 * 1024.0),
           (unsigned long long)st.pool_refs, (unsigned long long)st.pool_missing,
           spv_files.size(), vmem.size());

    bool vk_ok = true;
    if (!vk_icd.empty() && !spv_files.empty()) {
        vk_ok = vk_validate_pool_shaders(vk_icd, pool_dir, spv_files, zstd);
    }
    return (st.decode_errors == 0 && st.pool_missing == 0 && vk_ok) ? 0 : 2;
}
