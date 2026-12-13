#include "smrast/trace/trace_scanner.h"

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

static bool skip_stage_extras(CheckedCursor& c) {
    uint8_t em = c.u8();
    if (em & 1u) c.skip(16u);
    if (em & 2u) c.skip(4u);
    if (em & 4u) c.skip(4u);
    if (c.u8()) {
        uint32_t ec = c.u32();
        c.skip_array(ec, sizeof(VkSpecializationMapEntry));
        uint32_t dsz = c.u32();
        c.skip(dsz);
    }
    return c.ok;
}

static bool skip_bind_sparse_infos(CheckedCursor& c) {
    uint32_t ic = c.u32();
    for (uint32_t i = 0; i < ic && c.ok; ++i) {
        uint32_t bbc = c.u32();
        for (uint32_t j = 0; j < bbc && c.ok; ++j) {
            (void)c.u64();
            uint32_t bc = c.u32();
            c.skip_array(bc, 36u);
        }
        uint32_t ioc = c.u32();
        for (uint32_t j = 0; j < ioc && c.ok; ++j) {
            (void)c.u64();
            uint32_t bc = c.u32();
            c.skip_array(bc, 36u);
        }
        uint32_t ibc = c.u32();
        for (uint32_t j = 0; j < ibc && c.ok; ++j) {
            (void)c.u64();
            uint32_t bc = c.u32();
            c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u);
        }
    }
    return c.ok;
}

static bool ends_with(const std::string& s, const char* suf) {
    size_t sl = std::strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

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

    while (c.ok && c.off < c.len) {
        uint8_t op = c.u8();
        summary.total_records++;
        switch (op) {
            case SMCL_OP_ALLOC_MEM: c.skip(24u); break;
            case SMCL_OP_ALLOC_MEM_V2: c.skip(52u); break;
            case SMCL_OP_FREE_MEM: c.skip(8u); break;
            case SMCL_OP_DESTROY_OBJ: {
                uint8_t kind = c.u8();
                uint64_t oid = c.u64();
                if (c.ok && kind == SMCL_DESTROY_SEM) graph.destroy_semaphore(oid);
                break;
            }
            case SMCL_OP_CREATE_BUFFER: c.skip(24u); break;
            case SMCL_OP_CREATE_BUFFER_V2: c.skip(36u); break;
            case SMCL_OP_QUEUE_BIND_SPARSE: skip_bind_sparse_infos(c); break;
            case SMCL_OP_BIND_BUF_MEM:
            case SMCL_OP_GET_BDA:
            case SMCL_OP_BIND_IMG_MEM:
            case SMCL_OP_GET_AS_BDA: c.skip(24u); break;
            case SMCL_OP_CREATE_IMAGE: c.skip(52u); break;
            case SMCL_OP_CREATE_IMAGE_V2: {
                c.skip(52u);
                uint32_t vfc = c.u32();
                c.skip_array(vfc, sizeof(VkFormat));
                break;
            }
            case SMCL_OP_CREATE_SWAPCHAIN_IMG: c.skip(20u); break;
            case SMCL_OP_CREATE_IMG_VIEW: c.skip(48u); break;
            case SMCL_OP_CREATE_IMG_VIEW_V2: {
                c.skip(48u);
                uint8_t em = c.u8();
                if (em & 1u) c.skip(4u);
                if (em & 2u) c.skip(4u);
                if (em & 4u) c.skip(8u);
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW: c.skip(36u); break;
            case SMCL_OP_CREATE_BUF_VIEW_V2: c.skip(44u); break;
            case SMCL_OP_CREATE_SAMPLER: c.skip(8u + sizeof(VkSamplerCreateInfo)); break;
            case SMCL_OP_CREATE_SAMPLER_V2: {
                c.skip(8u + sizeof(VkSamplerCreateInfo));
                uint8_t em = c.u8();
                if (em & 1u) c.skip(sizeof(VkClearColorValue) + 4u);
                if (em & 2u) c.skip(4u);
                break;
            }
            case SMCL_OP_SHADER_MODULE: {
                c.skip(28u);
                break;
            }
            case SMCL_OP_CREATE_DSL: {
                c.skip(12u);
                uint32_t bc = c.u32();
                c.skip_array(bc, 16u);
                break;
            }
            case SMCL_OP_CREATE_DSL_V2: {
                c.skip(12u);
                uint32_t bc = c.u32();
                for (uint32_t i = 0; i < bc && c.ok; ++i) {
                    c.skip(8u);
                    uint32_t dc = c.u32();
                    c.skip(4u);
                    if (c.u8()) c.skip_array(dc, 8u);
                }
                uint32_t bfc = c.u32();
                c.skip_array(bfc, 4u);
                uint32_t mlc = c.u32();
                for (uint32_t i = 0; i < mlc && c.ok; ++i) {
                    uint32_t tc = c.u32();
                    c.skip_array(tc, 4u);
                }
                break;
            }
            case SMCL_OP_CREATE_PIPE_LAYOUT: {
                c.skip(8u);
                uint32_t sc = c.u32(); c.skip_array(sc, 8u);
                uint32_t pc = c.u32(); c.skip_array(pc, sizeof(VkPushConstantRange));
                break;
            }
            case SMCL_OP_CREATE_RENDER_PASS: {
                c.skip(8u);
                uint32_t ac = c.u32(); c.skip_array(ac, sizeof(VkAttachmentDescription));
                uint32_t sc = c.u32();
                for (uint32_t i = 0; i < sc && c.ok; ++i) {
                    uint32_t cc = c.u32(); c.skip_array(cc, sizeof(VkAttachmentReference));
                    if (c.u32()) c.skip(sizeof(VkAttachmentReference));
                    uint32_t ic = c.u32(); c.skip_array(ic, sizeof(VkAttachmentReference));
                }
                break;
            }
            case SMCL_OP_CREATE_FRAMEBUFFER: {
                c.skip(28u);
                uint32_t ac = c.u32(); c.skip_array(ac, 8u);
                break;
            }
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2: {
                c.skip(28u);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) {
                    c.skip(12u);
                    uint32_t nl = c.u32(); c.skip(nl);
                    skip_stage_extras(c);
                }
                uint32_t vbc = c.u32(); c.skip_array(vbc, sizeof(VkVertexInputBindingDescription));
                uint32_t vac = c.u32(); c.skip_array(vac, sizeof(VkVertexInputAttributeDescription));
                c.skip(sizeof(VkPipelineInputAssemblyStateCreateInfo) + sizeof(VkPipelineRasterizationStateCreateInfo));
                if (c.u32()) c.skip(sizeof(VkPipelineDepthStencilStateCreateInfo));
                uint32_t cbc = c.u32(); c.skip_array(cbc, sizeof(VkPipelineColorBlendAttachmentState));
                c.skip(24u);
                if (c.u32()) c.skip(sizeof(VkViewport));
                if (c.u32()) c.skip(sizeof(VkRect2D));
                uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
                if (c.u32()) {
                    uint32_t dc = c.u32();
                    c.skip_array(dc, sizeof(VkFormat));
                    c.skip(8u);
                }
                if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                    uint32_t em = c.u32();
                    if (em & (1u << 0)) c.skip(sizeof(VkPipelineMultisampleStateCreateInfo) + 5u);
                    if (em & (1u << 1)) c.skip(4u);
                    if (em & (1u << 2)) { uint32_t vc = c.u32(); c.skip_array(vc, sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                    if (em & (1u << 3)) c.skip(4u);
                    if (em & (1u << 4)) c.skip(4u);
                    if (em & (1u << 5)) c.skip(4u);
                    if (em & (1u << 6)) c.skip(12u);
                    if (em & (1u << 7)) c.skip(16u);
                    if (em & (1u << 8)) c.skip(8u);
                    if (em & (1u << 9)) c.skip(16u);
                    if (em & (1u << 10)) c.skip(8u);
                }
                break;
            }
            case SMCL_OP_CREATE_COMP_PIPE: {
                c.skip(24u);
                uint32_t nl = c.u32(); c.skip(nl);
                skip_stage_extras(c);
                break;
            }
            case SMCL_OP_ALLOC_DS: c.skip(16u); break;
            case SMCL_OP_ALLOC_DS_V2: c.skip(20u); break;
            case SMCL_OP_UPDATE_DS: {
                uint32_t wc = c.u32();
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    c.skip(16u);
                    uint32_t dc = c.u32();
                    (void)c.u32();
                    uint8_t kind = c.u8();
                    if (kind == 1u) c.skip_array(dc, 24u);
                    else if (kind == 2u) c.skip_array(dc, 20u);
                    else if (kind == 3u) c.skip_array(dc, 8u);
                    else if (kind == 4u) c.skip_array(dc, 8u);
                }
                break;
            }
            case SMCL_OP_COPY_DS: {
                uint32_t cc = c.u32();
                c.skip_array(cc, 36u);
                break;
            }
            case SMCL_OP_BUF_DELTA:
            case SMCL_OP_BUF_DELTA_XOR: {
                c.skip(16u);
                uint32_t sl = c.u32();
                c.skip(sl);
                break;
            }
            case SMCL_OP_POOL_BLOB_REF: c.skip(40u); break;
            case SMCL_OP_POOL_CHUNKS_REF: {
                c.skip(16u);
                uint32_t cc = c.u32();
                c.skip_array(cc, 20u);
                break;
            }
            case SMCL_OP_CREATE_QUERY_POOL: c.skip(24u); break;
            case SMCL_OP_HOST_RESET_QPOOL: c.skip(16u); break;
            case SMCL_OP_CREATE_AS: c.skip(48u); break;
            case SMCL_OP_CREATE_RT_PIPE: {
                c.skip(24u);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) {
                    c.skip(12u);
                    uint32_t nl = c.u32(); c.skip(nl);
                    skip_stage_extras(c);
                }
                uint32_t gc = c.u32(); c.skip_array(gc, 20u);
                uint32_t dc = c.u32(); c.skip_array(dc, 4u);
                break;
            }
            case SMCL_OP_RT_GROUP_HANDLES: {
                c.skip(12u);
                uint32_t gc = c.u32(), hsz = c.u32();
                c.skip_array(gc, hsz);
                break;
            }
            case SMCL_OP_CREATE_MICROMAP: c.skip(48u); break;
            case SMCL_OP_CREATE_SEMAPHORE: {
                uint64_t sid = c.u64();
                uint8_t sty = c.u8();
                uint64_t ival = c.u64();
                if (c.ok) {
                    graph.create_semaphore(sid, sty != 0u, ival);
                    summary.semaphores_created++;
                }
                break;
            }
            case SMCL_OP_HOST_SIGNAL_SEM: {
                uint64_t sid = c.u64();
                uint64_t val = c.u64();
                if (c.ok) {
                    smrast::sync::SubmitNode n{};
                    n.frame_id = eff_fid;
                    n.kind = smrast::sync::NodeKind::HostSignal;
                    n.signals.push_back({graph.current_semaphore(sid, true), true, val, 0ull});
                    graph.add_node(std::move(n));
                    summary.host_signals++;
                }
                break;
            }
            case SMCL_OP_REGISTER_QUEUE: {
                smrast::sync::QueueKey qk{};
                qk.queue_id = c.u64();
                qk.family = c.u32();
                qk.index = c.u32();
                qk.create_flags = c.u32();
                qk.qfam_flags = c.u32();
                qk.compat_slot = c.u8();
                if (c.ok) {
                    graph.register_queue(qk);
                    summary.queues_registered++;
                }
                break;
            }
            case SMCL_OP_SUBMIT_COMMIT: {
                uint64_t sid = c.u64();
                int32_t vr = c.i32();
                if (c.ok) graph.record_submit_commit(sid, vr);
                break;
            }
            case SMCL_OP_HOST_WAIT_SYNC: {
                (void)c.u8();
                (void)c.u64();
                (void)c.u64();
                (void)c.i32();
                if (c.ok) summary.host_waits++;
                break;
            }
            case SMCL_OP_ACQUIRE_SYNC: {
                uint64_t sc_id = c.u64();
                uint32_t img_idx = c.u32();
                uint64_t sem_id = c.u64();
                uint64_t fence_id = c.u64();
                int32_t vr = c.i32();
                (void)sc_id; (void)img_idx; (void)fence_id;
                if (c.ok) {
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
                break;
            }
            case SMCL_OP_PRESENT_SYNC: {
                uint64_t qid = c.u64();
                uint64_t sc_id = c.u64();
                uint32_t img_idx = c.u32();
                int32_t vr = c.i32();
                uint32_t wc = c.u32();
                (void)sc_id; (void)img_idx; (void)vr;
                if (!c.ok || wc > c.remaining() / 8u) { c.ok = false; break; }
                smrast::sync::SubmitNode n{};
                n.frame_id = eff_fid;
                n.kind = smrast::sync::NodeKind::Present;
                n.logical_queue_id = qid;
                n.waits.reserve(wc);
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    uint64_t sh = c.u64();
                    if (c.ok && sh != 0ull) {
                        n.waits.push_back({graph.current_semaphore(sh, false), false, 0ull, 0ull});
                    }
                }
                if (c.ok) {
                    summary.present_syncs++;
                    if (!n.waits.empty()) graph.add_node(std::move(n));
                }
                break;
            }
            case SMCL_OP_SUBMIT_CB_POOL: {
                c.skip(20u);
                if (c.ok) {
                    smrast::sync::SubmitNode n{};
                    n.frame_id = eff_fid;
                    n.compat_slot = 0u;
                    n.kind = smrast::sync::NodeKind::ApplicationSubmit;
                    graph.add_node(std::move(n));
                    summary.sq_submits++;
                }
                break;
            }
            case SMCL_OP_SUBMIT_MQ: {
                uint8_t qslot = c.u8();
                uint32_t wc = c.u32();
                if (!c.ok || wc > c.remaining() / 24u) { c.ok = false; break; }
                smrast::sync::SubmitNode n{};
                n.frame_id = eff_fid;
                n.compat_slot = qslot;
                n.kind = smrast::sync::NodeKind::ApplicationSubmit;
                n.waits.reserve(wc);
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                    if (c.ok && sh && val > 0) {
                        n.waits.push_back({graph.current_semaphore(sh, true), true, val, stg});
                    }
                }
                uint32_t cc = c.u32();
                c.skip_array(cc, 20u);
                uint32_t sc = c.u32();
                if (!c.ok || sc > c.remaining() / 24u) { c.ok = false; break; }
                n.signals.reserve(sc);
                for (uint32_t i = 0; i < sc && c.ok; ++i) {
                    uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                    if (c.ok && sh && val > 0) {
                        n.signals.push_back({graph.current_semaphore(sh, true), true, val, stg});
                    }
                }
                if (c.ok) {
                    graph.add_node(std::move(n));
                    summary.mq_submits++;
                }
                break;
            }
            case SMCL_OP_SUBMIT_MQ_V2: {
                uint64_t sid = c.u64(), qid = c.u64();
                uint8_t qslot = c.u8();
                (void)c.u8(); // flags
                uint32_t wc = c.u32();
                if (!c.ok || wc > c.remaining() / 25u) { c.ok = false; break; }
                smrast::sync::SubmitNode n{};
                n.node_id = sid;
                n.frame_id = eff_fid;
                n.logical_queue_id = qid;
                n.compat_slot = qslot;
                n.kind = smrast::sync::NodeKind::ApplicationSubmit;
                n.waits.reserve(wc);
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                    uint8_t is_tl = c.u8();
                    if (c.ok && sh) {
                        n.waits.push_back({graph.current_semaphore(sh, is_tl != 0u), is_tl != 0u, val, stg});
                    }
                }
                uint32_t cc = c.u32();
                c.skip_array(cc, 20u);
                uint32_t sc = c.u32();
                if (!c.ok || sc > c.remaining() / 25u) { c.ok = false; break; }
                n.signals.reserve(sc);
                for (uint32_t i = 0; i < sc && c.ok; ++i) {
                    uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                    uint8_t is_tl = c.u8();
                    if (c.ok && sh) {
                        n.signals.push_back({graph.current_semaphore(sh, is_tl != 0u), is_tl != 0u, val, stg});
                    }
                }
                if (c.ok) {
                    graph.add_node(std::move(n));
                    summary.mq_v2_submits++;
                }
                break;
            }
            case SMCL_OP_BIND_SPARSE_MQ: {
                uint8_t qslot = c.u8();
                uint32_t wc = c.u32();
                if (!c.ok || wc > c.remaining() / 16u) { c.ok = false; break; }
                smrast::sync::SubmitNode n{};
                n.frame_id = eff_fid;
                n.compat_slot = qslot;
                n.kind = smrast::sync::NodeKind::BindSparse;
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    uint64_t sh = c.u64(), val = c.u64();
                    if (c.ok && sh && val > 0) {
                        n.waits.push_back({graph.current_semaphore(sh, true), true, val, 0ull});
                    }
                }
                uint32_t sc = c.u32();
                if (!c.ok || sc > c.remaining() / 16u) { c.ok = false; break; }
                for (uint32_t i = 0; i < sc && c.ok; ++i) {
                    uint64_t sh = c.u64(), val = c.u64();
                    if (c.ok && sh && val > 0) {
                        n.signals.push_back({graph.current_semaphore(sh, true), true, val, 0ull});
                    }
                }
                skip_bind_sparse_infos(c);
                if (c.ok) {
                    graph.add_node(std::move(n));
                    summary.sparse_mq_submits++;
                }
                break;
            }
            case SMCL_OP_PRESENT: c.skip(20u); break;
            case SMCL_OP_PRESENT_V2: c.skip(40u); break;
            case SMCL_OP_UPLOAD_BATCH: {
                c.skip(3u);
                uint32_t mc = c.u32(), tot_pay = c.u32();
                for (uint32_t m = 0; m < mc && c.ok; ++m) {
                    (void)c.u64();
                    uint32_t sc = c.u32();
                    c.skip_array(sc, 12u);
                }
                c.skip(tot_pay);
                break;
            }
            case SMCL_OP_FRAME_PIPELINE_HINT: c.skip(8u); break;
            case SMCL_OP_SUBMIT_CB_INLINE: {
                uint32_t rlen = c.u32();
                c.skip(rlen);
                break;
            }
            case SMCL_OP_COPY_BUF: { c.skip(16u); uint32_t rc = c.u32(); c.skip_array(rc, 24u); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { c.skip(16u); uint32_t rc = c.u32(); c.skip_array(rc, 20u); break; }
            case SMCL_OP_BEGIN_RENDERING: c.skip(12u); break;
            case SMCL_OP_END_RENDERING: break;
            case SMCL_OP_BIND_PIPE: c.skip(9u); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.skip(20u); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.skip(36u); break;
            case SMCL_OP_DISPATCH: c.skip(12u); break;
            case SMCL_OP_DISPATCH_IND: c.skip(16u); break;
            case SMCL_OP_REPEAT_RP_BLOCK: c.skip(12u); break;
            default: {
                char buf[128];
                std::snprintf(buf, sizeof(buf), "Unknown SMCL opcode 0x%02x at offset %zu (frame %llu)",
                              (unsigned)op, c.off - 1u, (unsigned long long)eff_fid);
                summary.error_detail = buf;
                summary.decode_errors++;
                return false;
            }
        }
    }
    if (!c.ok) {
        summary.decode_errors++;
        summary.error_detail = "Truncated SMCL record in frame " + std::to_string(eff_fid);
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
        if (name == "init.smcl.zst" || name == "init.smcl") init_file = name;
        else if (name.rfind("init_chunk_", 0) == 0 && (ends_with(name, ".smcl.zst") || ends_with(name, ".smcl"))) init_chunks.push_back(name);
        else if (name.rfind("f", 0) == 0 && (ends_with(name, ".smcl.zst") || ends_with(name, ".smcl"))) frame_files.push_back(name);
        else if (name.rfind("gop_", 0) == 0 && (ends_with(name, ".smgp.zst") || ends_with(name, ".smgp"))) gop_files.push_back(name);
    }
    closedir(dp);
    std::sort(init_chunks.begin(), init_chunks.end());
    std::sort(frame_files.begin(), frame_files.end());
    std::sort(gop_files.begin(), gop_files.end());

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
