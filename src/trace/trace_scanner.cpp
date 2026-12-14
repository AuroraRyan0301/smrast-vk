#include "smrast/trace/trace_scanner.h"
#include "smrast/trace/wire_decoder.h"

#include "smrast_calllog.h"
#include "smrast_trace_compiler.h"

#include <algorithm>
#include <cstdio>
#include <dirent.h>
#include <dlfcn.h>

namespace smrast::trace {

namespace {

struct ZstdReader {
    using fn_decomp = size_t (*)(void*, size_t, const void*, size_t);
    using fn_get_cs = unsigned long long (*)(const void*, size_t);
    using fn_is_err = unsigned (*)(size_t);
    using fn_create_dctx = void* (*)();
    using fn_free_dctx = size_t (*)(void*);
    using fn_dstream = size_t (*)(void*, void*, void*);

    struct ZstdInBuf  { const void* src; size_t size; size_t pos; };
    struct ZstdOutBuf { void* dst; size_t size; size_t pos; };

    void* lib = nullptr;
    fn_decomp decomp = nullptr;
    fn_get_cs get_cs = nullptr;
    fn_is_err is_err = nullptr;
    fn_create_dctx create_dctx = nullptr;
    fn_free_dctx free_dctx = nullptr;
    fn_dstream dstream = nullptr;

    bool init() {
        const char* libs[] = {"libzstd.so.1", "libzstd.so", "libzstd.1.dylib", "libzstd.dylib"};
        for (const char* name : libs) {
            lib = dlopen(name, RTLD_LAZY);
            if (lib) break;
        }
        if (!lib) return false;
        decomp      = reinterpret_cast<fn_decomp>(dlsym(lib, "ZSTD_decompress"));
        get_cs      = reinterpret_cast<fn_get_cs>(dlsym(lib, "ZSTD_getFrameContentSize"));
        is_err      = reinterpret_cast<fn_is_err>(dlsym(lib, "ZSTD_isError"));
        create_dctx = reinterpret_cast<fn_create_dctx>(dlsym(lib, "ZSTD_createDStream"));
        free_dctx   = reinterpret_cast<fn_free_dctx>(dlsym(lib, "ZSTD_freeDStream"));
        dstream     = reinterpret_cast<fn_dstream>(dlsym(lib, "ZSTD_decompressStream"));
        return decomp && get_cs && is_err;
    }

    ~ZstdReader() { if (lib) dlclose(lib); }

    bool read_file(const std::string& path, std::vector<uint8_t>& out) const {
        out.clear();
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        std::fseek(f, 0, SEEK_END);
        long fsz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (fsz <= 0) { std::fclose(f); return false; }
        std::vector<uint8_t> raw(static_cast<size_t>(fsz));
        if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
            std::fclose(f);
            return false;
        }
        std::fclose(f);

        const bool is_zst = (raw.size() >= 4u &&
                             raw[0] == 0x28u && raw[1] == 0xB5u && raw[2] == 0x2Fu && raw[3] == 0xFDu);
        if (!is_zst) {
            out.swap(raw);
            return true;
        }
        if (!decomp || !get_cs || !is_err) return false;
        unsigned long long csz = get_cs(raw.data(), raw.size());
        if (csz != ~0ull && csz != (~0ull - 1ull) && csz <= (2ull << 30u)) {
            out.resize(static_cast<size_t>(csz));
            size_t r = decomp(out.data(), out.size(), raw.data(), raw.size());
            if (is_err(r)) { out.clear(); return false; }
            out.resize(r);
            return true;
        }
        if (!create_dctx || !free_dctx || !dstream) return false;
        void* dctx = create_dctx();
        if (!dctx) return false;
        ZstdInBuf in{raw.data(), raw.size(), 0u};
        std::vector<uint8_t> chunk(262144u);
        bool ok = true;
        while (in.pos < in.size) {
            ZstdOutBuf ob{chunk.data(), chunk.size(), 0u};
            size_t ret = dstream(dctx, &ob, &in);
            if (is_err(ret)) { ok = false; break; }
            if (ob.pos > 0u) out.insert(out.end(), chunk.data(), chunk.data() + ob.pos);
        }
        free_dctx(dctx);
        if (!ok) out.clear();
        return ok;
    }
};

static bool ends_with(const std::string& s, const char* suf) {
    size_t sl = std::strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

struct SyncGraphScanCallbacks final : public SmclWireCallbacks {
    smrast::sync::SyncGraph& graph;
    TraceScanSummary& summary;
    uint64_t eff_fid = 0ull;
    bool had_unknown_op = false;

    SyncGraphScanCallbacks(smrast::sync::SyncGraph& g, TraceScanSummary& s, uint64_t fid)
        : graph(g), summary(s), eff_fid(fid) {}

    void on_record(uint8_t /*op*/) override { summary.total_records++; }

    void on_destroy(uint8_t kind, uint64_t oid) override {
        if (kind == SMCL_DESTROY_SEM) graph.destroy_semaphore(oid);
    }

    void on_create_semaphore(uint64_t sid, uint8_t sty, uint64_t ival) override {
        graph.create_semaphore(sid, sty != 0u, ival);
        summary.semaphores_created++;
    }

    void on_host_signal_sem(uint64_t sid, uint64_t val) override {
        smrast::sync::SubmitNode n{};
        n.frame_id = eff_fid;
        n.kind = smrast::sync::NodeKind::HostSignal;
        n.signals.push_back({graph.current_semaphore(sid, true), true, val, 0ull});
        graph.add_node(std::move(n));
        summary.host_signals++;
    }

    void on_register_queue(uint64_t qid, uint32_t fam, uint32_t idx,
                           uint32_t cflags, uint32_t qflags, uint8_t cslot) override {
        smrast::sync::QueueKey qk{};
        qk.queue_id = qid;
        qk.family = fam;
        qk.index = idx;
        qk.create_flags = cflags;
        qk.qfam_flags = qflags;
        qk.compat_slot = cslot;
        graph.register_queue(qk);
        summary.queues_registered++;
    }

    void on_submit_commit(uint64_t sid, int32_t vr) override {
        graph.record_submit_commit(sid, vr);
    }

    void on_host_wait_sync(uint8_t /*kind*/, uint64_t /*oid*/, uint64_t /*val*/, int32_t /*vr*/) override {
        summary.host_waits++;
    }

    void on_acquire_sync(uint64_t /*sc_id*/, uint32_t /*img_idx*/, uint64_t sem_id,
                         uint64_t /*fence_id*/, int32_t vr) override {
        summary.acquire_syncs++;
        if (sem_id != 0ull && (vr == 0 || vr == 1000001003 /* VK_SUBOPTIMAL_KHR */)) {
            smrast::sync::SubmitNode n{};
            n.frame_id = eff_fid;
            n.kind = smrast::sync::NodeKind::AcquireImage;
            n.logical_queue_id = 0ull;
            n.signals.push_back({graph.current_semaphore(sem_id, false), false, 0ull, 0ull});
            graph.add_node(std::move(n));
        }
    }

    void on_present_sync(uint64_t qid, uint64_t /*sc_id*/, uint32_t /*img_idx*/,
                         const std::vector<uint64_t>& wait_sems, int32_t /*vr*/) override {
        smrast::sync::SubmitNode n{};
        n.frame_id = eff_fid;
        n.kind = smrast::sync::NodeKind::Present;
        n.logical_queue_id = qid;
        n.waits.reserve(wait_sems.size());
        for (uint64_t sh : wait_sems) {
            if (sh != 0ull) {
                n.waits.push_back({graph.current_semaphore(sh, false), false, 0ull, 0ull});
            }
        }
        summary.present_syncs++;
        if (!n.waits.empty()) graph.add_node(std::move(n));
    }

    void on_sq_cb_submit(uint64_t /*h0*/, uint64_t /*h1*/, uint32_t /*rlen*/) override {
        smrast::sync::SubmitNode n{};
        n.frame_id = eff_fid;
        n.compat_slot = 0u;
        n.kind = smrast::sync::NodeKind::ApplicationSubmit;
        graph.add_node(std::move(n));
        summary.sq_submits++;
    }

    void on_submit_mq(uint64_t submit_id, uint64_t queue_id, uint8_t qslot, bool is_v2,
                      const std::vector<SmClSemOpV2>& waits,
                      const std::vector<SmClSemOpV2>& sigs,
                      uint32_t /*cb_count*/) override {
        smrast::sync::SubmitNode n{};
        n.node_id = submit_id;
        n.frame_id = eff_fid;
        n.logical_queue_id = queue_id;
        n.compat_slot = qslot;
        n.kind = smrast::sync::NodeKind::ApplicationSubmit;
        n.waits.reserve(waits.size());
        for (const auto& w : waits) {
            if (w.sem_id && (is_v2 || w.value > 0ull)) {
                const bool is_tl = is_v2 ? (w.is_timeline != 0u) : true;
                n.waits.push_back({graph.current_semaphore(w.sem_id, is_tl), is_tl, w.value, w.stage_mask});
            }
        }
        n.signals.reserve(sigs.size());
        for (const auto& s : sigs) {
            if (s.sem_id && (is_v2 || s.value > 0ull)) {
                const bool is_tl = is_v2 ? (s.is_timeline != 0u) : true;
                n.signals.push_back({graph.current_semaphore(s.sem_id, is_tl), is_tl, s.value, s.stage_mask});
            }
        }
        graph.add_node(std::move(n));
        if (is_v2) summary.mq_v2_submits++;
        else summary.mq_submits++;
    }

    void on_bind_sparse_mq(uint8_t qslot,
                           const std::vector<SmClSemOpV2>& waits,
                           const std::vector<SmClSemOpV2>& sigs) override {
        smrast::sync::SubmitNode n{};
        n.frame_id = eff_fid;
        n.compat_slot = qslot;
        n.kind = smrast::sync::NodeKind::BindSparse;
        for (const auto& w : waits) {
            if (w.sem_id && w.value > 0ull) {
                n.waits.push_back({graph.current_semaphore(w.sem_id, true), true, w.value, 0ull});
            }
        }
        for (const auto& s : sigs) {
            if (s.sem_id && s.value > 0ull) {
                n.signals.push_back({graph.current_semaphore(s.sem_id, true), true, s.value, 0ull});
            }
        }
        graph.add_node(std::move(n));
        summary.sparse_mq_submits++;
    }

    void on_unknown_op(uint8_t op, size_t offset) override {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "Unknown SMCL opcode 0x%02x at offset %zu (frame %llu)",
                      (unsigned)op, offset, (unsigned long long)eff_fid);
        summary.error_detail = buf;
        had_unknown_op = true;
    }
};

} // namespace

bool scan_smcl_stream_into_sync_graph(const uint8_t* data, size_t len, uint64_t frame_id,
                                      smrast::sync::SyncGraph& graph, TraceScanSummary& summary) {
    if (!data || len < 16u) {
        summary.decode_errors++;
        return false;
    }
    CheckedCursor c{data, len, 0u, true};
    uint64_t magic = c.u64();
    uint64_t hdr_fid = 0ull;
    if (magic == 0x003230494C434D53ull) { // "SMCLI02\0" (16-byte init header)
        (void)c.u32(); (void)c.u32();
    } else if (magic == 0x0031304C434D53ull) { // "SMCL01\0" (28-byte frame header)
        hdr_fid = c.u64();
        (void)c.u32(); (void)c.u32(); (void)c.u32();
    } else {
        summary.decode_errors++;
        summary.error_detail = "Invalid SMCL stream magic";
        return false;
    }
    if (!c.ok) {
        summary.decode_errors++;
        summary.error_detail = "Truncated SMCL header";
        return false;
    }
    const uint64_t eff_fid = (frame_id != 0ull) ? frame_id : hdr_fid;
    SyncGraphScanCallbacks cb(graph, summary, eff_fid);
    if (!decode_smcl_stream(c, cb) || !c.ok) {
        summary.decode_errors++;
        if (!cb.had_unknown_op && summary.error_detail.empty()) {
            summary.error_detail = "Truncated SMCL record in frame " + std::to_string(eff_fid);
        }
        return false;
    }
    return true;
}

bool scan_trace_dir_to_sync_graph(const std::string& trace_dir,
                                  smrast::sync::SyncGraph& graph,
                                  TraceScanSummary& summary) {
    ZstdReader zr;
    zr.init();

    DIR* dp = opendir(trace_dir.c_str());
    if (!dp) {
        summary.error_detail = "Cannot open directory: " + trace_dir;
        return false;
    }
    std::string init_file;
    std::vector<std::string> init_chunks, frame_files, gop_files;
    while (struct dirent* ent = readdir(dp)) {
        std::string name = ent->d_name;
        const bool is_smcl = ends_with(name, ".smcl.zst") || ends_with(name, ".smcl");
        const bool is_smgp = ends_with(name, ".smgp.zst") || ends_with(name, ".smgp");
        if (name == "init.smcl.zst" || name == "init.smcl") {
            init_file = name;
        } else if ((name.rfind("init_chunk_", 0) == 0 || name.rfind("init_p", 0) == 0) && is_smcl) {
            init_chunks.push_back(name);
        } else if (name.size() > 6 && name[0] == 'f' && name[1] >= '0' && name[1] <= '9' && is_smcl) {
            frame_files.push_back(name);
        } else if (((name.rfind("gop_", 0) == 0) ||
                    (name.size() > 6 && name[0] == 'g' && name[1] >= '0' && name[1] <= '9')) && is_smgp) {
            gop_files.push_back(name);
        }
    }
    closedir(dp);
    std::sort(init_chunks.begin(), init_chunks.end());
    std::sort(frame_files.begin(), frame_files.end());
    std::sort(gop_files.begin(), gop_files.end());
    if (gop_files.empty() && frame_files.empty() && init_file.empty() && init_chunks.empty()) {
        summary.error_detail = "No SMCL/SMGP trace files found in " + trace_dir;
        summary.ok = false;
        return false;
    }

    std::vector<uint8_t> buf;
    if (!init_file.empty()) {
        if (!zr.read_file(trace_dir + "/" + init_file, buf)) {
            summary.error_detail = "Failed reading " + init_file;
            return false;
        }
        summary.init_files++;
        if (!scan_smcl_stream_into_sync_graph(buf.data(), buf.size(), 0ull, graph, summary)) return false;
    }
    for (const auto& ic : init_chunks) {
        if (!zr.read_file(trace_dir + "/" + ic, buf)) {
            summary.error_detail = "Failed reading " + ic;
            return false;
        }
        summary.init_files++;
        if (!scan_smcl_stream_into_sync_graph(buf.data(), buf.size(), 0ull, graph, summary)) return false;
    }

    if (!gop_files.empty()) {
        for (const auto& gf : gop_files) {
            if (!zr.read_file(trace_dir + "/" + gf, buf)) {
                summary.error_detail = "Failed reading " + gf;
                return false;
            }
            summary.gop_files++;
            std::vector<SmGopFrameEntry> entries;
            if (!sm_decode_gop_pack_index(buf.data(), buf.size(), entries)) {
                summary.decode_errors++;
                summary.error_detail = "Corrupt GOP index in " + gf;
                return false;
            }
            for (const auto& ge : entries) {
                summary.frames_scanned++;
                if (!scan_smcl_stream_into_sync_graph(buf.data() + ge.raw_off, ge.raw_len, ge.frame_id, graph, summary)) {
                    return false;
                }
            }
        }
    } else {
        for (const auto& ff : frame_files) {
            if (!zr.read_file(trace_dir + "/" + ff, buf)) {
                summary.error_detail = "Failed reading " + ff;
                return false;
            }
            summary.frame_files++;
            summary.frames_scanned++;
            if (!scan_smcl_stream_into_sync_graph(buf.data(), buf.size(), 0ull, graph, summary)) return false;
        }
    }

    summary.ok = (summary.decode_errors == 0u);
    return summary.ok;
}

} // namespace smrast::trace
