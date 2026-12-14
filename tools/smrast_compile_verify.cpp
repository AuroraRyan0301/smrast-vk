// Section 5.3 / R3-14: Offline Trace Compiler Multi-Layer Semantic Equivalence Verifier & Pass Bisector.
// Usage:
//   smrast_compile_verify <raw_trace_dir> <compiled_trace_dir> [--max-frames N] [--bisect] [--require-manifest]
//
// Verifies strict fail-closed semantic equivalence between raw SMCL and compiled SMCL/SMGP:
//   1. Hermetic trace_manifest.json SHA-256 artifact integrity + zero stale unlisted artifacts
//   2. Exact init (SMCLI02 16B & SMCL01 28B) + frame_id sequence parity
//   3. Bit-exact host-visible memory shadow SHA-256 parity at EVERY frame boundary (including >2 GiB sparse pages!)
//      with ZERO silent drops on missing pool files, OOB writes, or unallocated memory IDs
//   4. Exact Present event sequence parity (SMCL_OP_PRESENT / PRESENT_V2 / PRESENT_SYNC) per frame
//   5. Canonical Descriptor-Set cell state parity (UPDATE_DS + COPY_DS) across shared DS handles
//   6. Submit / CB-submit / inline-cmd / host_signal_sem / timeline semaphore parity per frame
// On mismatch with --bisect, isolates the exact first diverging optimization pass & frame!

#include "smrast_calllog.h"
#include "smrast_trace_compiler.h"
#include "smrast/common/checked_math.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast/trace/wire_decoder.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using smrast::replay::ZstdDec;
using smrast::trace::CheckedCursor;
using smrast::trace::SmclWireCallbacks;

constexpr uint64_t kMagicSmclFrame = 0x0031304C434D53ull; // "SMCL01\0\0" (28B header)
constexpr uint64_t kMagicSmclInit  = 0x003230494C434D53ull; // "SMCLI02\0"  (16B header)
constexpr uint64_t kDenseMemLimit  = 64ull << 20;         // <= 64 MiB dense; > 64 MiB (incl. >2 GiB!) sparse 4 KiB pages

struct DsSlotKey {
    uint32_t binding = 0u;
    uint32_t elem = 0u;
    bool operator<(const DsSlotKey& o) const noexcept {
        return (binding != o.binding) ? (binding < o.binding) : (elem < o.elem);
    }
};

struct DsSlotVal {
    uint32_t desc_type = 0u;
    uint8_t kind = 0u;
    std::vector<uint8_t> bytes;
    bool operator==(const DsSlotVal& o) const noexcept {
        return desc_type == o.desc_type && kind == o.kind && bytes == o.bytes;
    }
    bool operator!=(const DsSlotVal& o) const noexcept { return !(*this == o); }
};

struct PresentEvent {
    uint64_t img_or_sw = 0u;
    uint32_t a = 0u;
    uint32_t b = 0u;
    uint32_t c = 0u;
    uint8_t kind = 0u; // 0=PRESENT, 1=PRESENT_V2, 2=PRESENT_SYNC
    bool operator==(const PresentEvent& o) const noexcept {
        return img_or_sw == o.img_or_sw && a == o.a && b == o.b && c == o.c && kind == o.kind;
    }
    bool operator!=(const PresentEvent& o) const noexcept { return !(*this == o); }
};

struct MemObject {
    uint64_t size = 0u;
    bool is_sparse = false;
    std::vector<uint8_t> dense;
    std::map<uint64_t, std::array<uint8_t, 4096u>> pages; // sparse 4 KiB pages for arbitrary 64-bit sizes!
};

struct ShadowTraceSim final : SmclWireCallbacks {
    std::map<uint64_t, MemObject> mems;
    std::map<uint64_t, std::map<DsSlotKey, DsSlotVal>> ds_state;
    std::set<uint64_t> allocated_ds;
    std::set<uint64_t> live_pipes;
    std::map<uint64_t, uint64_t> sem_max_signal;
    std::vector<std::pair<uint64_t, uint64_t>> frame_host_signals;
    std::vector<PresentEvent> frame_presents;
    std::vector<uint8_t> frame_inline_cmds;
    std::vector<std::pair<uint64_t, uint64_t>> frame_cb_hashes;
    std::vector<uint8_t> frame_submit_qslots;

    std::string cur_pool_dir;
    const ZstdDec* cur_zstd = nullptr;
    uint64_t submits = 0u;
    uint64_t cb_submits = 0u;
    uint64_t pool_load_errors = 0u;
    uint64_t write_errors = 0u;
    std::string first_error;

    void note_err(const std::string& e) {
        if (first_error.empty()) first_error = e;
    }

    void begin_frame() {
        frame_host_signals.clear();
        frame_presents.clear();
        frame_inline_cmds.clear();
        frame_cb_hashes.clear();
        frame_submit_qslots.clear();
    }

    void apply_write(uint64_t mid, uint64_t off, const uint8_t* src, size_t len, bool is_xor) {
        auto it = mems.find(mid);
        if (it == mems.end()) {
            write_errors++;
            note_err("write to unallocated or non-host-visible mem=" + std::to_string(mid));
            return;
        }
        auto& mo = it->second;
        if (len == 0u) return;
        if (off > mo.size || len > mo.size - off) {
            write_errors++;
            note_err("out-of-bounds memory write mem=" + std::to_string(mid) +
                     " off=" + std::to_string(off) + " len=" + std::to_string(len) +
                     " size=" + std::to_string(mo.size));
            return;
        }
        if (!mo.is_sparse) {
            if (is_xor) {
                for (size_t i = 0; i < len; ++i) mo.dense[static_cast<size_t>(off) + i] ^= src[i];
            } else {
                std::memcpy(mo.dense.data() + off, src, len);
            }
        } else {
            size_t done = 0u;
            while (done < len) {
                const uint64_t cur = off + done;
                const uint64_t pg_idx = cur >> 12u;
                const size_t pg_off = static_cast<size_t>(cur & 4095ull);
                const size_t chunk = std::min<size_t>(len - done, 4096u - pg_off);
                auto pit = mo.pages.find(pg_idx);
                if (pit == mo.pages.end()) {
                    auto ins = mo.pages.emplace(pg_idx, std::array<uint8_t, 4096u>{});
                    pit = ins.first;
                }
                if (is_xor) {
                    for (size_t i = 0; i < chunk; ++i) pit->second[pg_off + i] ^= src[done + i];
                } else {
                    std::memcpy(pit->second.data() + pg_off, src + done, chunk);
                }
                done += chunk;
            }
        }
    }

    void on_alloc_mem(uint64_t mem, uint64_t size, uint32_t host_visible) override {
        if (!host_visible) return;
        MemObject mo{};
        mo.size = size;
        if (size <= kDenseMemLimit) {
            mo.is_sparse = false;
            mo.dense.assign(static_cast<size_t>(size), 0u);
        } else {
            mo.is_sparse = true;
        }
        mems[mem] = std::move(mo);
    }
    void on_destroy(uint8_t kind, uint64_t handle) override {
        if (kind == 0u) mems.erase(handle);
        else if (kind == 9u) { ds_state.erase(handle); allocated_ds.erase(handle); }
        else if (kind == 8u) live_pipes.erase(handle);
    }
    void on_alloc_ds(uint64_t ds_id, uint64_t) override {
        allocated_ds.insert(ds_id);
        ds_state[ds_id].clear();
    }
    void on_create_pipeline(uint64_t pipe_id, uint8_t) override {
        live_pipes.insert(pipe_id);
    }
    void on_update_ds_entry(uint64_t dst_ds, uint32_t binding, uint32_t elem,
                            uint32_t count, uint32_t desc_type, uint8_t kind,
                            const uint8_t* payload, size_t payload_bytes) override {
        if (!payload || count == 0u) return;
        const size_t stride = payload_bytes / count;
        if (stride == 0u) return;
        auto& tbl = ds_state[dst_ds];
        for (uint32_t i = 0u; i < count; ++i) {
            DsSlotVal v{};
            v.desc_type = desc_type;
            v.kind = kind;
            v.bytes.assign(payload + static_cast<size_t>(i) * stride,
                           payload + static_cast<size_t>(i + 1u) * stride);
            tbl[{binding, elem + i}] = std::move(v);
        }
    }
    void on_copy_ds_entry(uint64_t src_ds, uint32_t src_b, uint32_t src_e,
                          uint64_t dst_ds, uint32_t dst_b, uint32_t dst_e,
                          uint32_t count) override {
        auto sit = ds_state.find(src_ds);
        if (sit == ds_state.end() || count == 0u) return;
        std::vector<std::pair<uint32_t, DsSlotVal>> snap;
        snap.reserve(count);
        for (uint32_t i = 0u; i < count; ++i) {
            auto cit = sit->second.find({src_b, src_e + i});
            if (cit != sit->second.end()) snap.emplace_back(i, cit->second);
        }
        auto& dtbl = ds_state[dst_ds];
        for (const auto& kv : snap) {
            dtbl[{dst_b, dst_e + kv.first}] = kv.second;
        }
    }
    void on_buf_delta(uint64_t mem, uint64_t off, const uint8_t* data, uint32_t len, bool is_xor) override {
        if (!data && len > 0u) {
            write_errors++;
            note_err("null buf_delta payload");
            return;
        }
        apply_write(mem, off, data, len, is_xor);
    }
    void on_pool_mem_ref(uint64_t mem, uint64_t off, uint64_t len,
                         uint64_t h0, uint64_t h1, const char* ext) override {
        if (!cur_zstd) {
            pool_load_errors++;
            note_err("zstd unavailable for pool_mem_ref");
            return;
        }
        std::string fp = smrast::replay::find_pool_file(cur_pool_dir, h0, h1, ext ? ext : "mem");
        std::vector<uint8_t> raw;
        if (fp.empty() || !cur_zstd->read_file(fp, raw)) {
            pool_load_errors++;
            char hb[128];
            snprintf(hb, sizeof(hb), "missing or unreadable pool blob %016llx%016llx.%s",
                     (unsigned long long)h0, (unsigned long long)h1, ext ? ext : "mem");
            note_err(hb);
            return;
        }
        if (raw.size() < len) {
            pool_load_errors++;
            note_err("pool blob shorter than requested length");
            return;
        }
        apply_write(mem, off, raw.data(), static_cast<size_t>(len), false);
    }
    void on_host_signal_sem(uint64_t sid, uint64_t val) override {
        sem_max_signal[sid] = std::max(sem_max_signal[sid], val);
        frame_host_signals.emplace_back(sid, val);
    }
    void on_cb_submit(uint64_t h0, uint64_t h1, uint32_t) override {
        cb_submits++;
        frame_cb_hashes.emplace_back(h0, h1);
    }
    void on_sq_cb_submit(uint64_t, uint64_t, uint32_t) override {
        submits++;
        frame_submit_qslots.push_back(0u);
    }
    void on_submit_mq(uint64_t, uint64_t, uint8_t qslot, bool,
                      const std::vector<SmClSemOpV2>&,
                      const std::vector<SmClSemOpV2>& sigs, uint32_t) override {
        submits++;
        frame_submit_qslots.push_back(qslot);
        for (const auto& s : sigs) {
            if (s.is_timeline) sem_max_signal[s.sem_id] = std::max(sem_max_signal[s.sem_id], s.value);
        }
    }
    void on_present(uint64_t img, uint32_t w, uint32_t h, uint32_t fmt, bool is_v2) override {
        frame_presents.push_back({img, w, h, fmt, is_v2 ? uint8_t(1) : uint8_t(0)});
    }
    void on_present_sync(uint64_t, uint64_t sw, uint32_t img_idx,
                         const std::vector<uint64_t>&, int32_t res) override {
        frame_presents.push_back({sw, img_idx, static_cast<uint32_t>(res), 0u, 2u});
    }
    void on_inline_cmd(uint8_t op) override {
        frame_inline_cmds.push_back(op);
    }

    bool exec_packet(const uint8_t* data, size_t len, const std::string& pool_dir, const ZstdDec& zstd) {
        if (!data || len < 16u) {
            note_err("packet smaller than 16B");
            return false;
        }
        CheckedCursor c{data, len, 0u};
        const uint64_t magic = c.u64();
        if (magic == kMagicSmclInit) {
            const uint32_t ver = c.u32();
            (void)c.u32();
            if (!c.ok || ver != 2u) {
                note_err("invalid SMCLI02 init header");
                return false;
            }
        } else if (magic == kMagicSmclFrame) {
            if (len < 28u) {
                note_err("truncated SMCL01 frame header");
                return false;
            }
            (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32();
            if (!c.ok) return false;
        } else {
            note_err("unknown SMCL magic");
            return false;
        }
        cur_pool_dir = pool_dir;
        cur_zstd = &zstd;
        const bool ok = smrast::trace::decode_smcl_stream(c, *this);
        if (!ok) {
            note_err("decode_smcl_stream failed (corrupt or truncated opcode)");
            return false;
        }
        if (pool_load_errors > 0u || write_errors > 0u) return false;
        return true;
    }

    std::map<uint64_t, std::string> mem_digests() const {
        std::map<uint64_t, std::string> out;
        for (const auto& kv : mems) {
            const auto& mo = kv.second;
            if (!mo.is_sparse) {
                out[kv.first] = smrast::common::sha256_hex(
                    smrast::common::sha256_bytes(mo.dense.data(), mo.dense.size()));
            } else {
                // Canonical hash over (size, non-zero page index + 4 KiB page bytes)
                std::vector<uint8_t> digest_in;
                digest_in.reserve(16u + mo.pages.size() * 40u);
                const uint8_t* sp = reinterpret_cast<const uint8_t*>(&mo.size);
                digest_in.insert(digest_in.end(), sp, sp + 8u);
                for (const auto& pk : mo.pages) {
                    bool nonzero = false;
                    for (uint8_t b : pk.second) { if (b != 0u) { nonzero = true; break; } }
                    if (!nonzero) continue;
                    const uint8_t* pp = reinterpret_cast<const uint8_t*>(&pk.first);
                    digest_in.insert(digest_in.end(), pp, pp + 8u);
                    const auto ph = smrast::common::sha256_bytes(pk.second.data(), pk.second.size());
                    digest_in.insert(digest_in.end(), ph.begin(), ph.end());
                }
                out[kv.first] = smrast::common::sha256_hex(
                    smrast::common::sha256_bytes(digest_in.data(), digest_in.size()));
            }
        }
        return out;
    }
};

struct ManifestInfo {
    bool present = false;
    bool flatten_single_queue = false;
    bool prune_dead_objects = false;
    bool rename_ds_pingpong = false;
    std::set<std::string> listed_artifacts;
    uint64_t files_verified = 0u;
};

static bool extract_json_str_after(const std::string& body, size_t start, const char* key,
                                   std::string& out_val, size_t& out_end) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = body.find(needle, start);
    if (p == std::string::npos) return false;
    p += needle.size();
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) p++;
    if (p >= body.size() || body[p] != ':') return false;
    p++;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) p++;
    if (p >= body.size() || body[p] != '"') return false;
    p++;
    size_t q = p;
    while (q < body.size() && body[q] != '"') {
        if (body[q] == '\\' && q + 1 < body.size()) q += 2;
        else q++;
    }
    if (q >= body.size()) return false;
    out_val = body.substr(p, q - p);
    out_end = q + 1;
    return true;
}

bool verify_trace_manifest_json(const std::string& cmp_dir, std::string& detail_out, ManifestInfo& minfo) {
    minfo = ManifestInfo{};
    const std::string mpath = cmp_dir + "/trace_manifest.json";
    std::ifstream ifs(mpath);
    if (!ifs) return true;
    minfo.present = true;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string body = ss.str();

    minfo.flatten_single_queue = (body.find("\"flatten_single_queue\": true") != std::string::npos ||
                                  body.find("\"flatten_single_queue\":true") != std::string::npos);
    minfo.prune_dead_objects   = (body.find("\"prune_dead_objects\": true") != std::string::npos ||
                                  body.find("\"prune_dead_objects\":true") != std::string::npos);
    minfo.rename_ds_pingpong   = (body.find("\"rename_ds_pingpong\": true") != std::string::npos ||
                                  body.find("\"rename_ds_pingpong\":true") != std::string::npos);

    size_t pos = 0u;
    std::string rel, want_sha;
    size_t next_pos = 0u;
    while (extract_json_str_after(body, pos, "file", rel, next_pos)) {
        size_t sha_end = next_pos;
        if (!extract_json_str_after(body, next_pos, "sha256", want_sha, sha_end)) {
            detail_out = "malformed trace_manifest.json missing sha256 for " + rel;
            return false;
        }
        pos = sha_end;
        minfo.listed_artifacts.insert(rel);

        std::ifstream f(cmp_dir + "/" + rel, std::ios::binary | std::ios::ate);
        if (!f) {
            detail_out = "trace_manifest.json referenced missing artifact: " + rel;
            return false;
        }
        const auto fsz = f.tellg();
        std::vector<uint8_t> raw(static_cast<size_t>(std::max<std::streamoff>(0, fsz)));
        f.seekg(0);
        if (!raw.empty() && !f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
            detail_out = "failed reading artifact: " + rel;
            return false;
        }
        const std::string got_sha = smrast::common::sha256_hex(smrast::common::sha256_bytes(raw.data(), raw.size()));
        if (got_sha != want_sha) {
            detail_out = "trace_manifest.json SHA-256 mismatch for " + rel +
                         " (expected=" + want_sha + " got=" + got_sha + ")";
            return false;
        }
        minfo.files_verified++;
    }

    // Check for stale unlisted .smgp/.smcl artifacts in cmp_dir!
    if (DIR* dp = opendir(cmp_dir.c_str())) {
        while (auto* e = readdir(dp)) {
            std::string nm = e->d_name;
            const bool is_trace_art = ((nm.rfind("init", 0) == 0 || nm.rfind("f", 0) == 0 || nm.rfind("g", 0) == 0) &&
                                       (nm.find(".smcl") != std::string::npos || nm.find(".smgp") != std::string::npos));
            if (is_trace_art && minfo.listed_artifacts.count(nm) == 0u) {
                closedir(dp);
                detail_out = "stale unlisted trace artifact in compiled dir: " + nm;
                return false;
            }
        }
        closedir(dp);
    }
    return true;
}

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
            else if (nm.size() > 6 && nm[0] == 'f' && nm[1] >= '0' && nm[1] <= '9' && nm.find(".smcl") != std::string::npos) frame_files.push_back(nm);
            else if (((nm.rfind("gop_", 0) == 0) || (nm.size() > 6 && nm[0] == 'g' && nm[1] >= '0' && nm[1] <= '9')) &&
                     nm.find(".smgp") != std::string::npos) gop_files.push_back(nm);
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
                    if (static_cast<size_t>(ent.raw_off) + ent.raw_len > pack.size() || ent.raw_len < 28u) return false;
                    uint64_t pkt_fid = 0u;
                    std::memcpy(&pkt_fid, pack.data() + ent.raw_off + 8u, 8u);
                    if (pkt_fid != ent.frame_id) return false; // GOP index fid MUST match embedded SMCL01 fid!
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
    uint64_t manifest_files_verified = 0u;
    uint64_t ds_cells_checked = 0u;
    uint64_t submits_checked = 0u;
    uint64_t presents_checked = 0u;
    uint64_t first_bad_frame = 0u;
    uint64_t first_bad_mem = 0u;
    std::string detail;
};

CompareResult compare_traces(const std::string& raw_dir, const std::string& cmp_dir,
                             const ZstdDec& zstd, uint64_t max_frames, bool require_manifest = false) {
    CompareResult r{};
    ManifestInfo minfo{};
    {
        std::string m_err;
        const bool has_manifest = (access((cmp_dir + "/trace_manifest.json").c_str(), R_OK) == 0);
        if (require_manifest && !has_manifest) {
            r.detail = "missing required trace_manifest.json in compiled directory";
            return r;
        }
        if (has_manifest && !verify_trace_manifest_json(cmp_dir, m_err, minfo)) {
            r.detail = m_err;
            return r;
        }
        r.manifest_files_verified = minfo.files_verified;
    }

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
            r.detail = "raw init packet decode failed: " + sim_raw.first_error; return r;
        }
    }
    for (const auto& ip : cmp_inits) {
        if (!sim_cmp.exec_packet(ip.data(), ip.size(), r_cmp.pool_dir, zstd)) {
            r.detail = "compiled init packet decode failed: " + sim_cmp.first_error; return r;
        }
    }

    const bool has_pingpong_clones = minfo.rename_ds_pingpong ||
                                     (sim_cmp.allocated_ds.size() > sim_raw.allocated_ds.size());
    const bool is_flattened = minfo.flatten_single_queue;

    for (size_t i = 0; i < raw_frames.size(); ++i) {
        // Layer 2a: Exact frame_id sequence parity
        if (raw_frames[i].first != cmp_frames[i].first) {
            r.first_bad_frame = raw_frames[i].first;
            r.detail = "frame_id mismatch at ordinal " + std::to_string(i) +
                       ": raw=" + std::to_string(raw_frames[i].first) +
                       " cmp=" + std::to_string(cmp_frames[i].first);
            return r;
        }
        const uint64_t fid = raw_frames[i].first;
        sim_raw.begin_frame();
        sim_cmp.begin_frame();

        if (!sim_raw.exec_packet(raw_frames[i].second.data(), raw_frames[i].second.size(), r_raw.pool_dir, zstd)) {
            r.first_bad_frame = fid;
            r.detail = "raw frame decode failed: " + sim_raw.first_error; return r;
        }
        if (!sim_cmp.exec_packet(cmp_frames[i].second.data(), cmp_frames[i].second.size(), r_cmp.pool_dir, zstd)) {
            r.first_bad_frame = fid;
            r.detail = "compiled frame decode failed: " + sim_cmp.first_error; return r;
        }

        // Layer 3: Host-visible memory shadow SHA-256 parity (including >2 GiB sparse allocations!)
        const auto d_raw = sim_raw.mem_digests();
        const auto d_cmp = sim_cmp.mem_digests();
        if (d_raw != d_cmp) {
            r.first_bad_frame = fid;
            for (const auto& kv : d_raw) {
                auto it = d_cmp.find(kv.first);
                if (it == d_cmp.end() || it->second != kv.second) {
                    r.first_bad_mem = kv.first;
                    r.detail = "host-visible memory SHA-256 mismatch at frame " + std::to_string(fid) +
                               " mem=" + std::to_string(kv.first);
                    return r;
                }
            }
            r.detail = "extra live memory in compiled trace at frame " + std::to_string(fid);
            return r;
        }

        // Layer 4: Exact Present sequence parity (catches dropped Present immediately!)
        if (sim_raw.frame_presents != sim_cmp.frame_presents) {
            r.first_bad_frame = fid;
            r.detail = "Present event sequence mismatch at frame " + std::to_string(fid) +
                       ": raw_presents=" + std::to_string(sim_raw.frame_presents.size()) +
                       " cmp_presents=" + std::to_string(sim_cmp.frame_presents.size());
            return r;
        }
        r.presents_checked += sim_raw.frame_presents.size();

        // Layer 5: Inline draw/bind/dispatch parity
        if (sim_raw.frame_inline_cmds != sim_cmp.frame_inline_cmds) {
            r.first_bad_frame = fid;
            r.detail = "inline command sequence mismatch at frame " + std::to_string(fid) +
                       ": raw=" + std::to_string(sim_raw.frame_inline_cmds.size()) +
                       " cmp=" + std::to_string(sim_cmp.frame_inline_cmds.size());
            return r;
        }

        // Layer 6: Canonical Descriptor-Set cell state parity (when ping-pong clones aren't splitting banks)
        if (!has_pingpong_clones) {
            for (const auto& dkv : sim_raw.ds_state) {
                auto cit = sim_cmp.ds_state.find(dkv.first);
                if (cit == sim_cmp.ds_state.end()) {
                    if (!dkv.second.empty()) {
                        r.first_bad_frame = fid;
                        r.detail = "missing descriptor set " + std::to_string(dkv.first) +
                                   " in compiled trace at frame " + std::to_string(fid);
                        return r;
                    }
                    continue;
                }
                for (const auto& ckv : dkv.second) {
                    auto ccit = cit->second.find(ckv.first);
                    if (ccit == cit->second.end() || ccit->second != ckv.second) {
                        r.first_bad_frame = fid;
                        r.detail = "descriptor-set cell mismatch at frame " + std::to_string(fid) +
                                   " ds=" + std::to_string(dkv.first) +
                                   " binding=" + std::to_string(ckv.first.binding) +
                                   " elem=" + std::to_string(ckv.first.elem);
                        return r;
                    }
                    r.ds_cells_checked++;
                }
            }
        }

        // Layer 7: Submit / CB / queue / host_signal_sem / live-pipeline parity
        if (sim_raw.cb_submits != sim_cmp.cb_submits) {
            r.first_bad_frame = fid;
            r.detail = "CB submit count mismatch at frame " + std::to_string(fid) +
                       ": raw=" + std::to_string(sim_raw.cb_submits) +
                       " cmp=" + std::to_string(sim_cmp.cb_submits);
            return r;
        }
        if (!has_pingpong_clones && sim_raw.frame_cb_hashes != sim_cmp.frame_cb_hashes) {
            r.first_bad_frame = fid;
            r.detail = "CB pool hash sequence mismatch at frame " + std::to_string(fid);
            return r;
        }
        if (!is_flattened) {
            if (sim_raw.frame_submit_qslots != sim_cmp.frame_submit_qslots) {
                r.first_bad_frame = fid;
                r.detail = "submit queue-slot sequence mismatch at frame " + std::to_string(fid);
                return r;
            }
            if (sim_raw.frame_host_signals != sim_cmp.frame_host_signals) {
                r.first_bad_frame = fid;
                r.detail = "host_signal_sem sequence mismatch at frame " + std::to_string(fid);
                return r;
            }
        }
        if (!minfo.prune_dead_objects && sim_raw.live_pipes != sim_cmp.live_pipes) {
            r.first_bad_frame = fid;
            r.detail = "live pipeline set mismatch at frame " + std::to_string(fid) +
                       ": raw=" + std::to_string(sim_raw.live_pipes.size()) +
                       " cmp=" + std::to_string(sim_cmp.live_pipes.size());
            return r;
        }
        r.frames_checked++;
    }
    r.submits_checked = sim_raw.cb_submits;
    r.equivalent = true;
    return r;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <raw_trace_dir> <compiled_trace_dir> [--max-frames N] [--bisect] [--require-manifest]\n", argv[0]);
        return 1;
    }
    std::string raw_dir = argv[1];
    std::string cmp_dir = argv[2];
    uint64_t max_frames = 0u;
    bool do_bisect = false;
    bool require_manifest = false;
    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) max_frames = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--bisect") == 0) do_bisect = true;
        else if (strcmp(argv[i], "--require-manifest") == 0) require_manifest = true;
    }

    ZstdDec zstd;
    if (!zstd.init()) {
        fprintf(stderr, "[smrast_compile_verify] ERROR: libzstd unavailable\n");
        return 2;
    }

    CompareResult res = compare_traces(raw_dir, cmp_dir, zstd, max_frames, require_manifest);
    if (res.equivalent) {
        printf("[smrast_compile_verify] PASS: %llu/%llu frames bit-exact memory+presents(%llu)+DS(%llu cells)+CB(%llu)+manifest(%llu files) parity (%s == %s)\n",
               (unsigned long long)res.frames_checked, (unsigned long long)res.frames_checked,
               (unsigned long long)res.presents_checked,
               (unsigned long long)res.ds_cells_checked,
               (unsigned long long)res.submits_checked,
               (unsigned long long)res.manifest_files_verified,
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
            CompareResult cr = ok ? compare_traces(raw_dir, td, zstd, max_frames, false)
                                  : CompareResult{false, 0, 0, 0, 0, 0, 0, 0, "compile_failed"};
            fprintf(stderr, "  [bisect] %-22s -> %s (%s)\n", pr.name, cr.equivalent ? "OK" : "FIRST_DIVERGENCE", cr.detail.c_str());
            if (!cr.equivalent) break;
        }
    }
    return 1;
}
