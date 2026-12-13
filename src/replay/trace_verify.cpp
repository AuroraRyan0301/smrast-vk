#include "smrast/replay/trace_verify.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast/trace/wire_decoder.h"
#include "smrast_calllog.h"
#include "smrast_trace_compiler.h"

#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <unordered_map>

namespace smrast::replay {

int run_trace_verify(const std::string& dir,
                     const std::string& pool_dir,
                     const std::vector<std::string>& init_chunk_files,
                     const std::vector<std::string>& frame_files,
                     const std::vector<std::string>& gop_files,
                     bool verify_mem,
                     uint64_t max_frames,
                     TraceVerifyStats* out_stats) {
    using Cursor = smrast::trace::CheckedCursor;
    ZstdDec zstd;
    zstd.init();
    TraceVerifyStats st{};
    std::unordered_map<uint64_t, std::vector<uint8_t>> vmem;

    struct VerifyVisitor final : smrast::trace::SmclWireCallbacks {
        const std::string& pool_dir;
        ZstdDec& zstd;
        bool verify_mem;
        TraceVerifyStats& st;
        std::unordered_map<uint64_t, std::vector<uint8_t>>& vmem;

        VerifyVisitor(const std::string& pd, ZstdDec& z, bool vm, TraceVerifyStats& s,
                      std::unordered_map<uint64_t, std::vector<uint8_t>>& m)
            : pool_dir(pd), zstd(z), verify_mem(vm), st(s), vmem(m) {}

        void on_pool_ref(const char* ext, uint64_t h0, uint64_t h1) override {
            if (find_pool_file(pool_dir, h0, h1, ext).empty()) st.pool_missing++;
        }
        void on_pool_mem_ref(uint64_t mem, uint64_t off, uint64_t /*len*/,
                             uint64_t h0, uint64_t h1, const char* ext) override {
            st.pool_refs++;
            std::string pf = find_pool_file(pool_dir, h0, h1, ext);
            if (pf.empty()) {
                st.pool_missing++;
            } else if (verify_mem) {
                std::vector<uint8_t> blob;
                if (zstd.read_file(pf, blob)) {
                    auto& dst = vmem[mem];
                    if (dst.size() < off + blob.size()) dst.resize(static_cast<size_t>(off + blob.size()));
                    std::memcpy(dst.data() + off, blob.data(), blob.size());
                } else {
                    st.pool_missing++;
                }
            }
        }
        void on_buf_delta(uint64_t mem, uint64_t off, const uint8_t* ptr, uint32_t slen, bool is_xor) override {
            st.buf_deltas++;
            st.buf_delta_bytes += slen;
            if (verify_mem && ptr) {
                auto& dst = vmem[mem];
                if (dst.size() < off + slen) dst.resize(static_cast<size_t>(off + slen));
                if (is_xor) {
                    for (uint32_t k = 0; k < slen; ++k) dst[off + k] ^= ptr[k];
                } else {
                    std::memcpy(dst.data() + off, ptr, slen);
                }
            }
        }
        void on_destroy(uint8_t, uint64_t) override { st.destroys++; }
        void on_copy_ds(uint32_t cc) override { st.copy_ds += cc; }
        void on_sparse_bind(uint8_t, bool) override { st.sparse_binds++; }
        void on_cb_submit(uint64_t h0, uint64_t h1, uint32_t) override {
            st.cb_submits++;
            if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
        }
        void on_unknown_op(uint8_t, size_t) override { st.decode_errors++; }
    } visitor(pool_dir, zstd, verify_mem, st, vmem);

    auto verify_stream = [&](Cursor& c) {
        if (!smrast::trace::decode_smcl_stream(c, visitor)) st.decode_errors++;
    };

    {
        std::string init_path = dir + "/init.smcl.zst";
        struct stat ist{};
        if (stat(init_path.c_str(), &ist) != 0) init_path = dir + "/init.smcl";
        std::vector<uint8_t> ipkt;
        if (stat(init_path.c_str(), &ist) == 0 && zstd.read_file(init_path, ipkt) && ipkt.size() >= 16) {
            Cursor ic{ipkt.data(), ipkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
            if (im == 0x003230494C434D53ull && iv == 2u) verify_stream(ic);
            else st.decode_errors++;
        }
        for (const auto& icfn : init_chunk_files) {
            std::vector<uint8_t> cpkt;
            if (zstd.read_file(dir + "/" + icfn, cpkt) && cpkt.size() >= 16) {
                st.raw_bytes += cpkt.size();
                Cursor ic{cpkt.data(), cpkt.size(), 0, true};
                uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
                if (im == 0x003230494C434D53ull && iv == 2u) verify_stream(ic);
                else st.decode_errors++;
            } else {
                st.decode_errors++;
            }
        }
    }
    for (const auto& fn : frame_files) {
        std::vector<uint8_t> pkt;
        if (!zstd.read_file(dir + "/" + fn, pkt) || pkt.size() < 28) { st.decode_errors++; continue; }
        Cursor c{pkt.data(), pkt.size(), 0, true};
        uint64_t magic = c.u64(); (void)c.u64(); uint32_t is_gop = c.u32(); (void)c.u32(); (void)c.u32();
        if (magic != 0x0031304C434D53ull) { st.decode_errors++; continue; }
        st.frames++; if (is_gop) st.gops++; st.raw_bytes += pkt.size();
        verify_stream(c);
    }
    for (const auto& gfn : gop_files) {
        std::vector<uint8_t> gbuf;
        if (!zstd.read_file(dir + "/" + gfn, gbuf)) { st.decode_errors++; continue; }
        std::vector<SmGopFrameEntry> entries;
        if (!sm_decode_gop_pack_index(gbuf.data(), gbuf.size(), entries)) { st.decode_errors++; continue; }
        st.gops++;
        for (const auto& ge : entries) {
            if (max_frames > 0 && st.frames >= max_frames) break;
            if (ge.raw_len < 28u || static_cast<size_t>(ge.raw_off) + ge.raw_len > gbuf.size()) { st.decode_errors++; continue; }
            Cursor c{gbuf.data() + ge.raw_off, ge.raw_len, 0, true};
            uint64_t magic = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32();
            if (magic != 0x0031304C434D53ull) { st.decode_errors++; continue; }
            st.frames++; st.raw_bytes += ge.raw_len;
            verify_stream(c);
        }
    }
    if (out_stats) *out_stats = st;
    std::printf("[smrast_replay] Dir: %s\n", dir.c_str());
    std::printf("  Frames: %llu (GOPs=%llu, Presents=%llu), Raw=%.2f MB, DecodeErrors=%llu\n",
                (unsigned long long)st.frames, (unsigned long long)st.gops, (unsigned long long)st.presents,
                (double)st.raw_bytes / (1024.0 * 1024.0), (unsigned long long)st.decode_errors);
    std::printf("  CB_Submits=%llu, Draws=%llu, Dispatches=%llu, RPs=%llu, RP_Repeats=%llu, BufDeltas=%llu (%.2f MB), Sparse=%llu, CopyDS=%llu, Destroys=%llu, PoolMissing=%llu\n",
                (unsigned long long)st.cb_submits, (unsigned long long)st.draws, (unsigned long long)st.dispatches,
                (unsigned long long)st.rp_begins, (unsigned long long)st.rp_repeats,
                (unsigned long long)st.buf_deltas, (double)st.buf_delta_bytes / (1024.0 * 1024.0),
                (unsigned long long)st.sparse_binds, (unsigned long long)st.copy_ds, (unsigned long long)st.destroys,
                (unsigned long long)st.pool_missing);
    return (st.decode_errors == 0 && st.pool_missing == 0) ? 0 : 2;
}

} // namespace smrast::replay
