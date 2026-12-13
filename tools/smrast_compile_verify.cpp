// Section 5.3: Offline Trace Compiler Equivalence Verifier & Pass Bisector.
// Usage:
//   smrast_compile_verify <raw_trace_dir> <compiled_trace_dir> [--max-frames N] [--bisect]
//
// Verifies bit-exact host-visible memory shadow SHA-256 equivalence at EVERY frame
// boundary between raw SMCL and compiled SMCL/SMGP using canonical decode_smcl_stream,
// and on mismatch with --bisect isolates the exact first diverging optimization pass & frame!

#include "smrast_calllog.h"
#include "smrast_trace_compiler.h"
#include "smrast/common/checked_math.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast/trace/wire_decoder.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using smrast::replay::ZstdDec;
using smrast::trace::CheckedCursor;
using smrast::trace::SmclWireCallbacks;

struct ShadowTraceSim final : SmclWireCallbacks {
    std::map<uint64_t, std::vector<uint8_t>> mems;
    std::string cur_pool_dir;
    const ZstdDec* cur_zstd = nullptr;
    uint64_t submits = 0u;

    void apply_write(uint64_t mid, uint64_t off, const uint8_t* src, size_t len, bool is_xor) {
        auto it = mems.find(mid);
        if (it == mems.end()) return;
        auto& buf = it->second;
        if (off >= buf.size()) return;
        const size_t n = std::min<size_t>(len, buf.size() - static_cast<size_t>(off));
        if (is_xor) {
            for (size_t i = 0; i < n; ++i) buf[static_cast<size_t>(off) + i] ^= src[i];
        } else {
            std::memcpy(buf.data() + off, src, n);
        }
    }

    void on_alloc_mem(uint64_t mem, uint64_t size, uint32_t host_visible) override {
        if (host_visible && size <= (1ull << 31)) {
            mems[mem].assign(static_cast<size_t>(size), 0u);
        }
    }
    void on_destroy(uint8_t kind, uint64_t handle) override {
        if (kind == 0u) mems.erase(handle);
    }
    void on_buf_delta(uint64_t mem, uint64_t off, const uint8_t* data, uint32_t len, bool is_xor) override {
        if (data && len > 0u) apply_write(mem, off, data, len, is_xor);
    }
    void on_pool_mem_ref(uint64_t mem, uint64_t off, uint64_t len,
                         uint64_t h0, uint64_t h1, const char* ext) override {
        if (!cur_zstd) return;
        std::string fp = smrast::replay::find_pool_file(cur_pool_dir, h0, h1, ext ? ext : "mem");
        std::vector<uint8_t> raw;
        if (!fp.empty() && cur_zstd->read_file(fp, raw)) {
            apply_write(mem, off, raw.data(), std::min<size_t>(raw.size(), static_cast<size_t>(len)), false);
        }
    }
    void on_cb_submit(uint64_t, uint64_t, uint32_t) override { submits++; }
    void on_sq_cb_submit(uint64_t, uint64_t, uint32_t) override { submits++; }
    void on_submit_mq(uint64_t, uint64_t, uint8_t, bool,
                      const std::vector<SmClSemOpV2>&,
                      const std::vector<SmClSemOpV2>&, uint32_t) override { submits++; }

    bool exec_packet(const uint8_t* data, size_t len, const std::string& pool_dir, const ZstdDec& zstd) {
        if (!data || len < 28u) return false;
        CheckedCursor c{data, len, 0u};
        uint64_t magic = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32();
        if (!c.ok || magic != 0x0031304C434D53ull) return false;
        cur_pool_dir = pool_dir;
        cur_zstd = &zstd;
        return smrast::trace::decode_smcl_stream(c, *this);
    }

    std::map<uint64_t, std::string> mem_digests() const {
        std::map<uint64_t, std::string> out;
        for (const auto& kv : mems) {
            out[kv.first] = smrast::common::sha256_hex(smrast::common::sha256_bytes(kv.second.data(), kv.second.size()));
        }
        return out;
    }
};

struct FrameStreamReader {
    std::string dir;
    std::string pool_dir;
    std::vector<std::string> init_files;
    std::vector<std::string> frame_files;
    std::vector<std::string> gop_files;

    bool scan(const std::string& d) {
        dir = d;
        pool_dir = d + "/pool";
        DIR* dp = opendir(d.c_str());
        if (!dp) return false;
        while (auto* e = readdir(dp)) {
            std::string nm = e->d_name;
            if (nm.rfind("init", 0) == 0 && nm.find(".smcl") != std::string::npos) init_files.push_back(nm);
            else if (nm.size() > 6 && nm[0] == 'f' && nm.find(".smcl") != std::string::npos) frame_files.push_back(nm);
            else if (nm.size() > 6 && nm[0] == 'g' && nm.find(".smgp") != std::string::npos) gop_files.push_back(nm);
        }
        closedir(dp);
        std::sort(init_files.begin(), init_files.end());
        std::sort(frame_files.begin(), frame_files.end());
        std::sort(gop_files.begin(), gop_files.end());
        return !frame_files.empty() || !gop_files.empty();
    }

    bool load_all_frames(const ZstdDec& zstd, uint64_t max_frames,
                         std::vector<std::vector<uint8_t>>& out_inits,
                         std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& out_frames) const {
        for (const auto& fn : init_files) {
            std::vector<uint8_t> raw;
            if (!zstd.read_file(dir + "/" + fn, raw)) return false;
            out_inits.push_back(std::move(raw));
        }
        if (!gop_files.empty()) {
            for (const auto& gf : gop_files) {
                std::vector<uint8_t> pack;
                if (!zstd.read_file(dir + "/" + gf, pack) || pack.size() < 16u) return false;
                uint64_t magic = 0u; uint32_t ver = 0u, nf = 0u;
                std::memcpy(&magic, pack.data() + 0u, 8u);
                std::memcpy(&ver,   pack.data() + 8u, 4u);
                std::memcpy(&nf,    pack.data() + 12u, 4u);
                if (magic != SM_GOP_PACK_MAGIC || ver != SM_GOP_PACK_VERSION) return false;
                const size_t tbl_off = 16u;
                const size_t data_base = tbl_off + static_cast<size_t>(nf) * sizeof(SmGopFrameEntry);
                if (data_base > pack.size()) return false;
                for (uint32_t i = 0u; i < nf; ++i) {
                    SmGopFrameEntry ent{};
                    std::memcpy(&ent, pack.data() + tbl_off + i * sizeof(SmGopFrameEntry), sizeof(ent));
                    if (static_cast<size_t>(ent.raw_off) + ent.raw_len > pack.size()) return false;
                    std::vector<uint8_t> f(pack.data() + ent.raw_off, pack.data() + ent.raw_off + ent.raw_len);
                    out_frames.emplace_back(ent.frame_id, std::move(f));
                    if (max_frames > 0u && out_frames.size() >= max_frames) return true;
                }
            }
        } else {
            for (const auto& ff : frame_files) {
                std::vector<uint8_t> raw;
                if (!zstd.read_file(dir + "/" + ff, raw) || raw.size() < 28u) return false;
                uint64_t fid = 0u; std::memcpy(&fid, raw.data() + 8u, 8u);
                out_frames.emplace_back(fid, std::move(raw));
                if (max_frames > 0u && out_frames.size() >= max_frames) break;
            }
        }
        return true;
    }
};

struct CompareResult {
    bool equivalent = false;
    uint64_t frames_checked = 0u;
    uint64_t first_bad_frame = 0u;
    uint64_t first_bad_mem = 0u;
    std::string detail;
};

CompareResult compare_traces(const std::string& raw_dir, const std::string& cmp_dir,
                             const ZstdDec& zstd, uint64_t max_frames) {
    CompareResult r{};
    FrameStreamReader r_raw, r_cmp;
    if (!r_raw.scan(raw_dir) || !r_cmp.scan(cmp_dir)) {
        r.detail = "failed scanning raw or compiled trace directory";
        return r;
    }
    std::vector<std::vector<uint8_t>> raw_inits, cmp_inits;
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> raw_frames, cmp_frames;
    if (!r_raw.load_all_frames(zstd, max_frames, raw_inits, raw_frames) ||
        !r_cmp.load_all_frames(zstd, max_frames, cmp_inits, cmp_frames)) {
        r.detail = "failed decoding packets";
        return r;
    }
    if (raw_frames.size() != cmp_frames.size()) {
        r.detail = "frame count mismatch: raw=" + std::to_string(raw_frames.size()) +
                   " cmp=" + std::to_string(cmp_frames.size());
        return r;
    }

    ShadowTraceSim sim_raw, sim_cmp;
    for (const auto& ip : raw_inits) {
        if (!sim_raw.exec_packet(ip.data(), ip.size(), r_raw.pool_dir, zstd)) {
            r.detail = "raw init packet decode failed"; return r;
        }
    }
    for (const auto& ip : cmp_inits) {
        if (!sim_cmp.exec_packet(ip.data(), ip.size(), r_cmp.pool_dir, zstd)) {
            r.detail = "compiled init packet decode failed"; return r;
        }
    }

    for (size_t i = 0; i < raw_frames.size(); ++i) {
        if (!sim_raw.exec_packet(raw_frames[i].second.data(), raw_frames[i].second.size(), r_raw.pool_dir, zstd)) {
            r.first_bad_frame = raw_frames[i].first;
            r.detail = "raw frame decode failed"; return r;
        }
        if (!sim_cmp.exec_packet(cmp_frames[i].second.data(), cmp_frames[i].second.size(), r_cmp.pool_dir, zstd)) {
            r.first_bad_frame = cmp_frames[i].first;
            r.detail = "compiled frame decode failed"; return r;
        }
        const auto d_raw = sim_raw.mem_digests();
        const auto d_cmp = sim_cmp.mem_digests();
        if (d_raw != d_cmp) {
            r.first_bad_frame = raw_frames[i].first;
            for (const auto& kv : d_raw) {
                auto it = d_cmp.find(kv.first);
                if (it == d_cmp.end() || it->second != kv.second) {
                    r.first_bad_mem = kv.first;
                    r.detail = "host-visible memory SHA-256 mismatch at frame " + std::to_string(r.first_bad_frame) +
                               " mem=" + std::to_string(kv.first);
                    return r;
                }
            }
            r.detail = "extra live memory in compiled trace at frame " + std::to_string(r.first_bad_frame);
            return r;
        }
        r.frames_checked++;
    }
    r.equivalent = true;
    return r;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <raw_trace_dir> <compiled_trace_dir> [--max-frames N] [--bisect]\n", argv[0]);
        return 1;
    }
    std::string raw_dir = argv[1];
    std::string cmp_dir = argv[2];
    uint64_t max_frames = 0u;
    bool do_bisect = false;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) max_frames = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--bisect") == 0) do_bisect = true;
    }

    ZstdDec zstd;
    if (!zstd.init()) {
        fprintf(stderr, "[smrast_compile_verify] ERROR: libzstd unavailable\n");
        return 2;
    }

    CompareResult res = compare_traces(raw_dir, cmp_dir, zstd, max_frames);
    if (res.equivalent) {
        printf("[smrast_compile_verify] PASS: %llu/%llu frames bit-exact memory shadow parity (%s == %s)\n",
               (unsigned long long)res.frames_checked, (unsigned long long)res.frames_checked,
               raw_dir.c_str(), cmp_dir.c_str());
        return 0;
    }

    fprintf(stderr, "[smrast_compile_verify] FAIL: %s (first_bad_frame=%llu mem=%llu)\n",
            res.detail.c_str(), (unsigned long long)res.first_bad_frame, (unsigned long long)res.first_bad_mem);

    if (do_bisect) {
        struct PassProbe { const char* name; bool mem; bool xor_m; bool ds; bool prune; bool pp; };
        const PassProbe probes[] = {
            {"identity_passthrough", false, false, false, false, false},
            {"pass1_mem_only",       true,  false, false, false, false},
            {"pass1_mem_xor",        true,  true,  false, false, false},
            {"pass2_copyds",         true,  true,  true,  false, false},
            {"pass4_prune_dead",     true,  true,  true,  true,  false},
            {"pass5_pingpong",       true,  true,  true,  true,  true},
        };
        for (const auto& pr : probes) {
            char tmpl[] = "/tmp/smrast_bisect_XXXXXX";
            char* td = mkdtemp(tmpl);
            if (!td) break;
            SmTraceCompileOptions opts{};
            opts.src_dir = raw_dir;
            opts.dst_dir = td;
            opts.optimize_mem = pr.mem;
            opts.adaptive_xor = pr.xor_m;
            opts.optimize_copy_ds = pr.ds;
            opts.prune_dead_objects = pr.prune;
            opts.rename_ds_pingpong = pr.pp;
            opts.gop_size = 0u;
            opts.max_frames = max_frames;
            opts.pool_closure = SmPoolClosureMode::Symlink;
            SmTraceCompileStats st{};
            bool ok = sm_compile_trace_dir(opts, st);
            CompareResult cr = ok ? compare_traces(raw_dir, td, zstd, max_frames) : CompareResult{false, 0, 0, 0, "compile_failed"};
            fprintf(stderr, "  [bisect] %-22s -> %s (%s)\n", pr.name, cr.equivalent ? "OK" : "FIRST_DIVERGENCE", cr.detail.c_str());
            if (!cr.equivalent) break;
        }
    }
    return 1;
}
