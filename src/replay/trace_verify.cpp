#include "smrast/replay/trace_verify.h"
#include "smrast/replay/zstd_pool.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast_calllog.h"
#include "smrast_trace_compiler.h"

#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <unordered_map>
#include <vulkan/vulkan.h>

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

    auto verify_stream = [&](Cursor& c, bool is_init) {
        auto skip_stage_extras = [&]() {
            uint8_t ext_mask = c.u8();
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (find_pool_file(pool_dir, h0, h1, "spv").empty()) st.pool_missing++;
            }
            if (ext_mask & 2u) (void)c.u32();
            if (ext_mask & 4u) (void)c.u32();
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32();
                c.skip_array(ec, sizeof(VkSpecializationMapEntry));
                uint32_t dsz = c.u32();
                c.skip(dsz);
            }
        };
        while (c.off < c.len && c.ok) {
            uint8_t op = c.u8();
            switch (op) {
                case SMCL_OP_ALLOC_MEM: c.skip(24); break;
                case SMCL_OP_ALLOC_MEM_V2: c.skip(52); break;
                case SMCL_OP_FREE_MEM: c.skip(8); st.destroys++; break;
                case SMCL_OP_DESTROY_OBJ: c.skip(9); st.destroys++; break;
                case SMCL_OP_CREATE_BUFFER: c.skip(24); break;
                case SMCL_OP_CREATE_BUFFER_V2: c.skip(36); break;
                case SMCL_OP_BIND_BUF_MEM:
                case SMCL_OP_BIND_IMG_MEM: c.skip(24); break;
                case SMCL_OP_QUEUE_BIND_SPARSE: {
                    st.sparse_binds++;
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic && c.ok; ++i) {
                        uint32_t bbc = c.u32();
                        for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                        uint32_t ioc = c.u32();
                        for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                        uint32_t ibc = c.u32();
                        for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u); }
                    }
                    break;
                }
                case SMCL_OP_GET_BDA: c.skip(24); break;
                case SMCL_OP_CREATE_IMAGE: c.skip(52); break;
                case SMCL_OP_CREATE_IMAGE_V2: { c.skip(52); uint32_t fc = c.u32(); c.skip_array(fc, 4u); break; }
                case SMCL_OP_CREATE_SWAPCHAIN_IMG: c.skip(20); break;
                case SMCL_OP_CREATE_IMG_VIEW: c.skip(48); break;
                case SMCL_OP_CREATE_IMG_VIEW_V2: {
                    c.skip(48);
                    uint8_t em = c.u8();
                    if (em & 1u) c.skip(4);
                    if (em & 2u) c.skip(4);
                    if (em & 4u) c.skip(8);
                    break;
                }
                case SMCL_OP_CREATE_BUF_VIEW: c.skip(36); break;
                case SMCL_OP_CREATE_BUF_VIEW_V2: c.skip(44); break;
                case SMCL_OP_CREATE_SAMPLER: c.skip(8 + sizeof(VkSamplerCreateInfo)); break;
                case SMCL_OP_CREATE_SAMPLER_V2: {
                    c.skip(8 + sizeof(VkSamplerCreateInfo));
                    uint8_t em = c.u8();
                    if (em & 1u) c.skip(sizeof(VkClearColorValue) + 4);
                    if (em & 2u) c.skip(4);
                    break;
                }
                case SMCL_OP_SHADER_MODULE: {
                    (void)c.u64(); (void)c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    if (find_pool_file(pool_dir, h0, h1, "spv").empty()) st.pool_missing++;
                    break;
                }
                case SMCL_OP_CREATE_DSL: { c.skip(12); uint32_t cnt = c.u32(); c.skip_array(cnt, 16u); break; }
                case SMCL_OP_CREATE_DSL_V2: {
                    c.skip(12);
                    uint32_t cnt = c.u32();
                    for (uint32_t i = 0; i < cnt && c.ok; ++i) {
                        (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32();
                        if (c.u8()) c.skip_array(dc, 8u);
                    }
                    uint32_t bfc = c.u32(); c.skip_array(bfc, 4u);
                    uint32_t mlc = c.u32();
                    for (uint32_t i = 0; i < mlc && c.ok; ++i) { uint32_t tc = c.u32(); c.skip_array(tc, 4u); }
                    break;
                }
                case SMCL_OP_CREATE_PIPE_LAYOUT: {
                    (void)c.u64(); uint32_t sc = c.u32(); c.skip_array(sc, 8u);
                    uint32_t pc = c.u32(); c.skip_array(pc, sizeof(VkPushConstantRange));
                    break;
                }
                case SMCL_OP_CREATE_RENDER_PASS: {
                    (void)c.u64(); uint32_t ac = c.u32(); c.skip_array(ac, sizeof(VkAttachmentDescription));
                    uint32_t sc = c.u32();
                    for (uint32_t s = 0; s < sc && c.ok; ++s) {
                        uint32_t cc = c.u32(); c.skip_array(cc, sizeof(VkAttachmentReference));
                        uint32_t hd = c.u32(); if (hd) c.skip(sizeof(VkAttachmentReference));
                        uint32_t ic = c.u32(); c.skip_array(ic, sizeof(VkAttachmentReference));
                    }
                    break;
                }
                case SMCL_OP_CREATE_FRAMEBUFFER: { c.skip(28); uint32_t ac = c.u32(); c.skip_array(ac, 8u); break; }
                case SMCL_OP_CREATE_GFX_PIPE:
                case SMCL_OP_CREATE_GFX_PIPE_V2: {
                    c.skip(28);
                    uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc && c.ok; ++i) { c.skip(12); (void)c.str(); skip_stage_extras(); }
                    uint32_t vbc = c.u32(); c.skip_array(vbc, sizeof(VkVertexInputBindingDescription));
                    uint32_t vac = c.u32(); c.skip_array(vac, sizeof(VkVertexInputAttributeDescription));
                    c.skip(sizeof(VkPipelineInputAssemblyStateCreateInfo));
                    c.skip(sizeof(VkPipelineRasterizationStateCreateInfo));
                    uint32_t hds = c.u32(); if (hds) c.skip(sizeof(VkPipelineDepthStencilStateCreateInfo));
                    uint32_t cbc = c.u32(); c.skip_array(cbc, sizeof(VkPipelineColorBlendAttachmentState));
                    c.skip(24);
                    uint32_t has_svp = c.u32(); if (has_svp) c.skip(sizeof(VkViewport));
                    uint32_t has_ssc = c.u32(); if (has_ssc) c.skip(sizeof(VkRect2D));
                    uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
                    uint32_t has_dr = c.u32();
                    if (has_dr) { uint32_t dc = c.u32(); c.skip_array(dc, sizeof(VkFormat)); c.skip(8); }
                    if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                        uint32_t em = c.u32();
                        if (em & (1u << 0)) c.skip(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                        if (em & (1u << 1)) c.skip(4);
                        if (em & (1u << 2)) { uint32_t vc = c.u32(); c.skip_array(vc, sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                        if (em & (1u << 3)) c.skip(4);
                        if (em & (1u << 4)) c.skip(4);
                        if (em & (1u << 5)) c.skip(4);
                        if (em & (1u << 6)) c.skip(12);
                        if (em & (1u << 7)) c.skip(16);
                        if (em & (1u << 8)) c.skip(8);
                        if (em & (1u << 9)) c.skip(16);
                        if (em & (1u << 10)) c.skip(8);
                    }
                    break;
                }
                case SMCL_OP_CREATE_COMP_PIPE: { c.skip(24); (void)c.str(); skip_stage_extras(); break; }
                case SMCL_OP_ALLOC_DS: c.skip(16); break;
                case SMCL_OP_ALLOC_DS_V2: c.skip(20); break;
                case SMCL_OP_COPY_DS: { uint32_t cc = c.u32(); c.skip_array(cc, 36u); st.copy_ds += cc; break; }
                case SMCL_OP_POOL_BLOB_REF: {
                    uint64_t mem = c.u64(), off = c.u64(); (void)c.u64(); uint64_t h0 = c.u64(), h1 = c.u64();
                    st.pool_refs++;
                    std::string pf = find_pool_file(pool_dir, h0, h1, "mem");
                    if (pf.empty()) st.pool_missing++;
                    else if (verify_mem) {
                        std::vector<uint8_t> blob;
                        if (zstd.read_file(pf, blob)) {
                            auto& dst = vmem[mem];
                            if (dst.size() < off + blob.size()) dst.resize((size_t)(off + blob.size()));
                            std::memcpy(dst.data() + off, blob.data(), blob.size());
                        } else st.pool_missing++;
                    }
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    uint64_t mem = c.u64(), off = c.u64(); uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    st.buf_deltas++; st.buf_delta_bytes += slen;
                    if (verify_mem && ptr) {
                        auto& dst = vmem[mem];
                        if (dst.size() < off + slen) dst.resize((size_t)(off + slen));
                        if (op == SMCL_OP_BUF_DELTA_XOR) for (uint32_t k = 0; k < slen; ++k) dst[off + k] ^= ptr[k];
                        else std::memcpy(dst.data() + off, ptr, slen);
                    }
                    break;
                }
                case SMCL_OP_UPDATE_DS: {
                    uint32_t wc = c.u32();
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        c.skip(16); uint32_t dc = c.u32(); (void)c.u32(); uint8_t kind = c.u8();
                        if (kind == 1) c.skip_array(dc, 24u);
                        else if (kind == 2) c.skip_array(dc, 20u);
                        else if (kind == 3 || kind == 4) c.skip_array(dc, 8u);
                    }
                    break;
                }
                case SMCL_OP_POOL_CHUNKS_REF: {
                    uint64_t mem = c.u64(), off = c.u64();
                    uint32_t ccnt = c.u32();
                    for (uint32_t ci = 0; ci < ccnt && c.ok; ++ci) {
                        uint32_t clen = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                        st.pool_refs++;
                        std::string pf = find_pool_file(pool_dir, h0, h1, "chk");
                        if (pf.empty()) st.pool_missing++;
                        else if (verify_mem) {
                            std::vector<uint8_t> blob;
                            if (zstd.read_file(pf, blob)) {
                                auto& dst = vmem[mem];
                                if (dst.size() < off + blob.size()) dst.resize((size_t)(off + blob.size()));
                                std::memcpy(dst.data() + off, blob.data(), blob.size());
                            } else st.pool_missing++;
                        }
                        off += clen;
                    }
                    break;
                }
                case SMCL_OP_CREATE_QUERY_POOL: c.skip(24); break;
                case SMCL_OP_HOST_RESET_QPOOL: c.skip(16); break;
                case SMCL_OP_CREATE_AS: c.skip(48); break;
                case SMCL_OP_GET_AS_BDA: c.skip(24); break;
                case SMCL_OP_CREATE_RT_PIPE: {
                    c.skip(24);
                    uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc && c.ok; ++i) { c.skip(12); (void)c.str(); skip_stage_extras(); }
                    uint32_t grc = c.u32(); c.skip_array(grc, 20u);
                    uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
                    break;
                }
                case SMCL_OP_RT_GROUP_HANDLES: { c.skip(12); uint32_t gc = c.u32(), hsz = c.u32(); c.skip_array(gc, hsz); break; }
                case SMCL_OP_CREATE_MICROMAP: c.skip(48); break;
                case SMCL_OP_SUBMIT_CB_POOL: {
                    uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                    st.cb_submits++;
                    if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
                    break;
                }
                case SMCL_OP_CREATE_SEMAPHORE: c.skip(17); break;
                case SMCL_OP_HOST_SIGNAL_SEM: c.skip(16); break;
                case SMCL_OP_REGISTER_QUEUE: c.skip(25); break;
                case SMCL_OP_SUBMIT_COMMIT: c.skip(12); break;
                case SMCL_OP_HOST_WAIT_SYNC: c.skip(21); break;
                case SMCL_OP_ACQUIRE_SYNC: c.skip(32); break;
                case SMCL_OP_PRESENT_SYNC: { c.skip(24); uint32_t wc = c.u32(); c.skip_array(wc, 8u); break; }
                case SMCL_OP_SUBMIT_MQ: {
                    (void)c.u8();
                    uint32_t wc = c.u32(); c.skip_array(wc, 24u);
                    uint32_t cc = c.u32();
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                        st.cb_submits++;
                        if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
                    }
                    uint32_t sc = c.u32(); c.skip_array(sc, 24u);
                    break;
                }
                case SMCL_OP_SUBMIT_MQ_V2: {
                    c.skip(18);
                    uint32_t wc = c.u32(); c.skip_array(wc, 25u);
                    uint32_t cc = c.u32();
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                        st.cb_submits++;
                        if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
                    }
                    uint32_t sc = c.u32(); c.skip_array(sc, 25u);
                    break;
                }
                case SMCL_OP_BIND_SPARSE_MQ: {
                    st.sparse_binds++;
                    (void)c.u8();
                    uint32_t wc = c.u32(); c.skip_array(wc, 16u);
                    uint32_t sc = c.u32(); c.skip_array(sc, 16u);
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic && c.ok; ++i) {
                        uint32_t bbc = c.u32();
                        for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                        uint32_t ioc = c.u32();
                        for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                        uint32_t ibc = c.u32();
                        for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u); }
                    }
                    break;
                }
                case SMCL_OP_PRESENT: c.skip(20); st.presents++; break;
                case SMCL_OP_PRESENT_V2: c.skip(40); st.presents++; break;
                case SMCL_OP_UPLOAD_BATCH: {
                    uint8_t flags = c.u8(); (void)c.u8(); (void)c.u8();
                    const bool is_xor = ((flags & SMCL_UPLOAD_FLAG_XOR) != 0u);
                    uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
                    if (!c.ok || mcnt > c.remaining() / 12u) { c.ok = false; break; }
                    struct VSpan { uint64_t off; uint32_t len; };
                    struct VGrp { uint64_t mid; std::vector<VSpan> spans; };
                    std::vector<VGrp> grps(mcnt);
                    for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                        grps[m].mid = c.u64();
                        uint32_t scnt = c.u32();
                        if (!c.ok || scnt > c.remaining() / 12u) { c.ok = false; break; }
                        grps[m].spans.resize(scnt);
                        st.buf_deltas += scnt;
                        for (uint32_t s = 0; s < scnt && c.ok; ++s) {
                            grps[m].spans[s].off = c.u64();
                            grps[m].spans[s].len = c.u32();
                        }
                    }
                    const uint8_t* ptr = c.bytes(tpay);
                    st.buf_delta_bytes += tpay;
                    if (verify_mem && ptr) {
                        uint64_t poff = 0;
                        for (const auto& g : grps) {
                            auto& dst = vmem[g.mid];
                            for (const auto& sp : g.spans) {
                                if (dst.size() < sp.off + sp.len) dst.resize((size_t)(sp.off + sp.len));
                                if (poff + sp.len <= tpay) {
                                    if (is_xor) {
                                        for (uint32_t k = 0; k < sp.len; ++k) dst[sp.off + k] ^= ptr[poff + k];
                                    } else {
                                        std::memcpy(dst.data() + sp.off, ptr + poff, sp.len);
                                    }
                                }
                                poff += sp.len;
                            }
                        }
                    }
                    break;
                }
                case SMCL_OP_FRAME_PIPELINE_HINT: c.skip(8); break;
                case SMCL_OP_COPY_BUF: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 24u); st.copies++; break; }
                case SMCL_OP_COPY_BUF_TO_IMG: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 20u); st.copies++; break; }
                case SMCL_OP_BEGIN_RENDERING: c.skip(12); st.rp_begins++; break;
                case SMCL_OP_END_RENDERING: break;
                case SMCL_OP_BIND_PIPE: c.skip(9); break;
                case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.skip(20); st.draws++; break;
                case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.skip(36); st.draws++; break;
                case SMCL_OP_DISPATCH: c.skip(12); st.dispatches++; break;
                case SMCL_OP_DISPATCH_IND: c.skip(16); st.dispatches++; break;
                case SMCL_OP_REPEAT_RP_BLOCK: c.skip(12); st.rp_repeats++; break;
                default: st.decode_errors++; c.ok = false; break;
            }
        }
        (void)is_init;
        if (!c.ok) st.decode_errors++;
    };

    {
        std::string init_path = dir + "/init.smcl.zst";
        struct stat ist{};
        if (stat(init_path.c_str(), &ist) != 0) init_path = dir + "/init.smcl";
        std::vector<uint8_t> ipkt;
        if (stat(init_path.c_str(), &ist) == 0 && zstd.read_file(init_path, ipkt) && ipkt.size() >= 16) {
            Cursor ic{ipkt.data(), ipkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
            if (im == 0x003230494C434D53ull && iv == 2u) verify_stream(ic, true);
            else st.decode_errors++;
        }
        for (const auto& icfn : init_chunk_files) {
            std::vector<uint8_t> cpkt;
            if (zstd.read_file(dir + "/" + icfn, cpkt) && cpkt.size() >= 16) {
                st.raw_bytes += cpkt.size();
                Cursor ic{cpkt.data(), cpkt.size(), 0, true};
                uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
                if (im == 0x003230494C434D53ull && iv == 2u) verify_stream(ic, true);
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
        verify_stream(c, false);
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
            verify_stream(c, false);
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
