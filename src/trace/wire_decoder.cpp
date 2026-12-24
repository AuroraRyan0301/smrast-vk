#include "smrast/trace/wire_decoder.h"
#include "smrast_trace_compiler.h"

#include <vulkan/vulkan.h>

namespace smrast::trace {

bool decode_smcl_stream(CheckedCursor& c, SmclWireCallbacks& cb) {
    auto skip_stage_extras = [&]() {
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (c.ok) cb.on_pool_ref("spv", h0, h1);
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
        const size_t op_off = c.off;
        uint8_t op = c.u8();
        cb.on_record(op);
        switch (op) {
            case SMCL_OP_ALLOC_MEM: {
                uint64_t mid = c.u64(), sz = c.u64(); (void)c.u32(); uint32_t hv = c.u32();
                if (c.ok) cb.on_alloc_mem(mid, sz, hv);
                break;
            }
            case SMCL_OP_ALLOC_MEM_V2: {
                uint64_t mid = c.u64(), sz = c.u64(); (void)c.u32(); uint32_t hv = c.u32();
                c.skip(28);
                if (c.ok) cb.on_alloc_mem(mid, sz, hv);
                break;
            }
            case SMCL_OP_FREE_MEM: {
                uint64_t mid = c.u64();
                if (c.ok) cb.on_destroy(0u, mid);
                break;
            }
            case SMCL_OP_DESTROY_OBJ: {
                uint8_t kind = c.u8();
                uint64_t h = c.u64();
                if (c.ok) cb.on_destroy(kind, h);
                break;
            }
            case SMCL_OP_CREATE_BUFFER: c.skip(24); break;
            case SMCL_OP_CREATE_BUFFER_V2: c.skip(36); break;
            case SMCL_OP_BIND_BUF_MEM:
            case SMCL_OP_BIND_IMG_MEM: c.skip(24); break;
            case SMCL_OP_QUEUE_BIND_SPARSE: {
                cb.on_sparse_bind(0u, false);
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) {
                        (void)c.u64(); uint32_t bc = c.u32();
                        c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u);
                    }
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
                uint64_t mid = c.u64(); (void)c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                if (c.ok) {
                    cb.on_pool_ref("spv", h0, h1);
                    cb.on_create_shader_module(mid, h0, h1);
                }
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
            case SMCL_OP_CREATE_RENDER_PASS:
            case SMCL_OP_CREATE_RENDER_PASS_V2: {
                const bool is_v2 = (op == SMCL_OP_CREATE_RENDER_PASS_V2);
                (void)c.u64(); uint32_t ac = c.u32(); c.skip_array(ac, sizeof(VkAttachmentDescription));
                uint32_t sc = c.u32();
                for (uint32_t s = 0; s < sc && c.ok; ++s) {
                    uint32_t cc = c.u32(); c.skip_array(cc, sizeof(VkAttachmentReference));
                    if (is_v2 && c.u32()) c.skip_array(cc, sizeof(VkAttachmentReference));
                    uint32_t hd = c.u32(); if (hd) c.skip(sizeof(VkAttachmentReference));
                    uint32_t ic = c.u32(); c.skip_array(ic, sizeof(VkAttachmentReference));
                }
                if (is_v2) {
                    uint32_t dc = c.u32(); c.skip_array(dc, sizeof(VkSubpassDependency));
                }
                break;
            }
            case SMCL_OP_CREATE_FRAMEBUFFER: { c.skip(28); uint32_t ac = c.u32(); c.skip_array(ac, 8u); break; }
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2: {
                uint64_t pid = c.u64();
                c.skip(20);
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
                if (c.ok) cb.on_create_pipeline(pid, 0u);
                break;
            }
            case SMCL_OP_CREATE_COMP_PIPE: {
                uint64_t pid = c.u64();
                c.skip(16); (void)c.str(); skip_stage_extras();
                if (c.ok) cb.on_create_pipeline(pid, 1u);
                break;
            }
            case SMCL_OP_ALLOC_DS: {
                uint64_t dsid = c.u64(), dsl = c.u64();
                if (c.ok) cb.on_alloc_ds(dsid, dsl);
                break;
            }
            case SMCL_OP_ALLOC_DS_V2: {
                uint64_t dsid = c.u64(), dsl = c.u64(); (void)c.u32();
                if (c.ok) cb.on_alloc_ds(dsid, dsl);
                break;
            }
            case SMCL_OP_COPY_DS: {
                uint32_t cc = c.u32();
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    uint64_t src_id = c.u64();
                    uint32_t src_b = c.u32(), src_e = c.u32();
                    uint64_t dst_id = c.u64();
                    uint32_t dst_b = c.u32(), dst_e = c.u32(), cnt = c.u32();
                    if (c.ok) cb.on_copy_ds_entry(src_id, src_b, src_e, dst_id, dst_b, dst_e, cnt);
                }
                if (c.ok) cb.on_copy_ds(cc);
                break;
            }
            case SMCL_OP_POOL_BLOB_REF: {
                uint64_t mem = c.u64(), off = c.u64(), len = c.u64(), h0 = c.u64(), h1 = c.u64();
                if (c.ok) cb.on_pool_mem_ref(mem, off, len, h0, h1, "mem");
                break;
            }
            case SMCL_OP_BUF_DELTA:
            case SMCL_OP_BUF_DELTA_XOR: {
                uint64_t mem = c.u64(), off = c.u64(); uint32_t slen = c.u32();
                const uint8_t* ptr = c.bytes(slen);
                if (c.ok) cb.on_buf_delta(mem, off, ptr, slen, op == SMCL_OP_BUF_DELTA_XOR);
                break;
            }
            case SMCL_OP_UPDATE_DS: {
                uint32_t wc = c.u32();
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    uint64_t dsid = c.u64();
                    uint32_t b = c.u32(), ae = c.u32(), dc = c.u32(), dt = c.u32();
                    uint8_t kind = c.u8();
                    size_t stride = 0u;
                    if (kind == 1) stride = 24u;
                    else if (kind == 2) stride = 20u;
                    else if (kind == 3 || kind == 4) stride = 8u;
                    size_t pbytes = 0u;
                    const uint8_t* p = nullptr;
                    if (stride > 0u) {
                        if (dc > c.remaining() / stride) { c.ok = false; break; }
                        pbytes = static_cast<size_t>(dc) * stride;
                        p = c.bytes(pbytes);
                    }
                    if (c.ok) cb.on_update_ds_entry(dsid, b, ae, dc, dt, kind, p, pbytes);
                }
                break;
            }
            case SMCL_OP_POOL_CHUNKS_REF: {
                uint64_t mem = c.u64(), off = c.u64();
                uint32_t ccnt = c.u32();
                for (uint32_t ci = 0; ci < ccnt && c.ok; ++ci) {
                    uint32_t clen = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    if (c.ok) cb.on_pool_mem_ref(mem, off, clen, h0, h1, "chk");
                    off += clen;
                }
                break;
            }
            case SMCL_OP_CREATE_QUERY_POOL: c.skip(24); break;
            case SMCL_OP_HOST_RESET_QPOOL: c.skip(16); break;
            case SMCL_OP_CREATE_AS: c.skip(48); break;
            case SMCL_OP_GET_AS_BDA: c.skip(24); break;
            case SMCL_OP_CREATE_RT_PIPE:
            case SMCL_OP_CREATE_RT_PIPE_V2: {
                c.skip(24);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { c.skip(12); (void)c.str(); skip_stage_extras(); }
                uint32_t grc = c.u32(); c.skip_array(grc, 20u);
                uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
                if (op == SMCL_OP_CREATE_RT_PIPE_V2) {
                    if (c.u8()) c.skip(8);
                    uint32_t lc = c.u32(); c.skip_array(lc, 8u);
                }
                break;
            }
            case SMCL_OP_RT_GROUP_HANDLES: { c.skip(12); uint32_t gc = c.u32(), hsz = c.u32(); c.skip_array(gc, hsz); break; }
            case SMCL_OP_CREATE_MICROMAP: c.skip(48); break;
            case SMCL_OP_SUBMIT_CB_POOL: {
                uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t rlen = c.u32();
                if (c.ok) {
                    cb.on_cb_submit(h0, h1, rlen);
                    cb.on_sq_cb_submit(h0, h1, rlen);
                }
                break;
            }
            case SMCL_OP_CREATE_SEMAPHORE: {
                uint64_t sid = c.u64(); uint8_t stype = c.u8(); uint64_t iv = c.u64();
                if (c.ok) cb.on_create_semaphore(sid, stype, iv);
                break;
            }
            case SMCL_OP_HOST_SIGNAL_SEM: {
                uint64_t sid = c.u64(), val = c.u64();
                if (c.ok) cb.on_host_signal_sem(sid, val);
                break;
            }
            case SMCL_OP_REGISTER_QUEUE: {
                uint64_t qid = c.u64();
                uint32_t fam = c.u32(), idx = c.u32(), cf = c.u32(), qf = c.u32();
                uint8_t cslot = c.u8();
                if (c.ok) cb.on_register_queue(qid, fam, idx, cf, qf, cslot);
                break;
            }
            case SMCL_OP_SUBMIT_COMMIT: {
                uint64_t sid = c.u64(); int32_t res = static_cast<int32_t>(c.u32());
                if (c.ok) cb.on_submit_commit(sid, res);
                break;
            }
            case SMCL_OP_HOST_WAIT_SYNC: {
                uint8_t kind = c.u8(); uint64_t oid = c.u64(), val = c.u64(); int32_t res = static_cast<int32_t>(c.u32());
                if (c.ok) cb.on_host_wait_sync(kind, oid, val, res);
                break;
            }
            case SMCL_OP_ACQUIRE_SYNC: {
                uint64_t sw = c.u64(); uint32_t img = c.u32();
                uint64_t sem = c.u64(), fen = c.u64(); int32_t res = static_cast<int32_t>(c.u32());
                if (c.ok) cb.on_acquire_sync(sw, img, sem, fen, res);
                break;
            }
            case SMCL_OP_PRESENT_SYNC: {
                uint64_t qid = c.u64(), sw = c.u64(); uint32_t img = c.u32();
                int32_t res = static_cast<int32_t>(c.u32());
                uint32_t wc = c.u32();
                if (!c.ok || wc > c.remaining() / 8u) { c.ok = false; break; }
                std::vector<uint64_t> wsems(wc);
                for (uint32_t i = 0; i < wc && c.ok; ++i) wsems[i] = c.u64();
                if (c.ok) cb.on_present_sync(qid, sw, img, wsems, res);
                break;
            }
            case SMCL_OP_SUBMIT_MQ:
            case SMCL_OP_SUBMIT_MQ_V2: {
                const bool is_v2 = (op == SMCL_OP_SUBMIT_MQ_V2);
                uint64_t submit_id = is_v2 ? c.u64() : 0ull;
                uint64_t queue_id = is_v2 ? c.u64() : 0ull;
                uint8_t qslot = c.u8();
                if (is_v2) (void)c.u8();
                uint32_t wc = c.u32();
                const size_t wstride = is_v2 ? 25u : 24u;
                if (!c.ok || wc > c.remaining() / wstride) { c.ok = false; break; }
                std::vector<SmClSemOpV2> waits(wc);
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    waits[i].sem_id = c.u64();
                    waits[i].value = c.u64();
                    waits[i].stage_mask = c.u64();
                    waits[i].is_timeline = is_v2 ? c.u8() : 1u;
                }
                uint32_t cc = c.u32();
                if (!c.ok || cc > c.remaining() / 20u) { c.ok = false; break; }
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t rlen = c.u32();
                    if (c.ok) cb.on_cb_submit(h0, h1, rlen);
                }
                uint32_t sc = c.u32();
                if (!c.ok || sc > c.remaining() / wstride) { c.ok = false; break; }
                std::vector<SmClSemOpV2> sigs(sc);
                for (uint32_t i = 0; i < sc && c.ok; ++i) {
                    sigs[i].sem_id = c.u64();
                    sigs[i].value = c.u64();
                    sigs[i].stage_mask = c.u64();
                    sigs[i].is_timeline = is_v2 ? c.u8() : 1u;
                }
                if (c.ok) cb.on_submit_mq(submit_id, queue_id, qslot, is_v2, waits, sigs, cc);
                break;
            }
            case SMCL_OP_BIND_SPARSE_MQ: {
                uint8_t qslot = c.u8();
                cb.on_sparse_bind(qslot, true);
                uint32_t wc = c.u32();
                if (!c.ok || wc > c.remaining() / 16u) { c.ok = false; break; }
                std::vector<SmClSemOpV2> waits(wc);
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    waits[i].sem_id = c.u64();
                    waits[i].value = c.u64();
                    waits[i].stage_mask = 0ull;
                    waits[i].is_timeline = 1u;
                }
                uint32_t sc = c.u32();
                if (!c.ok || sc > c.remaining() / 16u) { c.ok = false; break; }
                std::vector<SmClSemOpV2> sigs(sc);
                for (uint32_t i = 0; i < sc && c.ok; ++i) {
                    sigs[i].sem_id = c.u64();
                    sigs[i].value = c.u64();
                    sigs[i].stage_mask = 0ull;
                    sigs[i].is_timeline = 1u;
                }
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) {
                        (void)c.u64(); uint32_t bc = c.u32();
                        c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u);
                    }
                }
                if (c.ok) cb.on_bind_sparse_mq(qslot, waits, sigs);
                break;
            }
            case SMCL_OP_PRESENT: {
                uint64_t img = c.u64();
                uint32_t w = c.u32(), h = c.u32(), fmt = c.u32();
                if (c.ok) cb.on_present(img, w, h, fmt, false);
                break;
            }
            case SMCL_OP_PRESENT_V2: {
                uint64_t img = c.u64();
                uint32_t w = c.u32(), h = c.u32(), fmt = c.u32();
                c.skip(20);
                if (c.ok) cb.on_present(img, w, h, fmt, true);
                break;
            }
            case SMCL_OP_UPLOAD_BATCH: {
                uint8_t flags = c.u8(); (void)c.u8(); (void)c.u8();
                const bool is_xor = ((flags & SMCL_UPLOAD_FLAG_XOR) != 0u);
                const bool is_shuf4 = ((flags & SMCL_UPLOAD_FLAG_SHUFFLE4) != 0u);
                uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
                if (!c.ok || mcnt > c.remaining() / 12u) { c.ok = false; break; }
                struct VSpan { uint64_t off; uint32_t len; };
                struct VGrp { uint64_t mid; std::vector<VSpan> spans; };
                std::vector<VGrp> grps(mcnt);
                uint64_t span_total = 0u;
                for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                    grps[m].mid = c.u64();
                    uint32_t scnt = c.u32();
                    if (!c.ok || scnt > c.remaining() / 12u) { c.ok = false; break; }
                    grps[m].spans.resize(scnt);
                    for (uint32_t s = 0; s < scnt && c.ok; ++s) {
                        grps[m].spans[s].off = c.u64();
                        grps[m].spans[s].len = c.u32();
                        if (grps[m].spans[s].len > static_cast<uint64_t>(tpay) - span_total) {
                            c.ok = false;
                            break;
                        }
                        span_total += grps[m].spans[s].len;
                    }
                }
                if (!c.ok || span_total != static_cast<uint64_t>(tpay)) { c.ok = false; break; }
                const uint8_t* ptr = c.bytes(tpay);
                if (c.ok && ptr) {
                    std::vector<uint8_t> unshuf_tmp;
                    if (is_shuf4) {
                        if ((tpay & 3u) != 0u) { c.ok = false; break; }
                        unshuf_tmp.resize(tpay);
                        sm_unshuffle4(ptr, unshuf_tmp.data(), tpay);
                        ptr = unshuf_tmp.data();
                    }
                    uint64_t poff = 0;
                    for (const auto& g : grps) {
                        for (const auto& sp : g.spans) {
                            cb.on_buf_delta(g.mid, sp.off, ptr + poff, sp.len, is_xor);
                            poff += sp.len;
                        }
                    }
                }
                break;
            }
            case SMCL_OP_FRAME_PIPELINE_HINT: c.skip(8); break;
            case SMCL_OP_SUBMIT_CB_INLINE: { uint32_t rlen = c.u32(); c.skip(rlen); if (c.ok) cb.on_inline_cmd(op); break; }
            case SMCL_OP_COPY_BUF: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 24u); if (c.ok) cb.on_inline_cmd(op); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 20u); if (c.ok) cb.on_inline_cmd(op); break; }
            case SMCL_OP_BEGIN_RENDERING: c.skip(12); if (c.ok) cb.on_inline_cmd(op); break;
            case SMCL_OP_END_RENDERING: cb.on_inline_cmd(op); break;
            case SMCL_OP_BIND_PIPE: c.skip(9); if (c.ok) cb.on_inline_cmd(op); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.skip(20); if (c.ok) cb.on_inline_cmd(op); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.skip(36); if (c.ok) cb.on_inline_cmd(op); break;
            case SMCL_OP_DISPATCH: c.skip(12); if (c.ok) cb.on_inline_cmd(op); break;
            case SMCL_OP_DISPATCH_IND: c.skip(16); if (c.ok) cb.on_inline_cmd(op); break;
            case SMCL_OP_REPEAT_RP_BLOCK: c.skip(12); if (c.ok) cb.on_inline_cmd(op); break;
            default:
                cb.on_unknown_op(op, op_off);
                c.ok = false;
                break;
        }
    }
    return c.ok;
}

} // namespace smrast::trace
