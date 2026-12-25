#include "smrast/capture/calllog_internal.h"

namespace smrast::capture {

bool write_file_atomic_checked(const std::string& path, const void* data, size_t len) {
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = (len == 0) || (fwrite(data, 1, len, f) == len);
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        unlink(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    return true;
}

Hash128 store_pool_blob_prehashed(const void* data, size_t len, const char* ext, const Hash128& h) {
    const char* eff_ext = ext ? ext : "bin";
    const auto key = pool_seen_key(h, len, eff_ext);
    g_cl.pool_raw_bytes.fetch_add(len, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
        auto it = g_cl.pool_seen.find(key);
        if (it != g_cl.pool_seen.end() && it->second != CallLogState::PoolEntryState::Failed) {
            g_cl.pool_hits.fetch_add(1u, std::memory_order_relaxed);
            return h;
        }
        g_cl.pool_seen[key] = CallLogState::PoolEntryState::Writing;
    }
    g_cl.pool_misses.fetch_add(1u, std::memory_order_relaxed);

    bool do_zstd = (g_cl.zstd.ready() && len > 64);
    char path[512];
    snprintf(path, sizeof(path), "%s/%016llx%016llx.%s%s",
             g_cl.pool_dir.c_str(), (unsigned long long)h.h0, (unsigned long long)h.h1,
             eff_ext, do_zstd ? ".zst" : "");
    if (g_cl.w_started) {
        WriteJob pj;
        pj.is_pool = true;
        pj.use_zstd = do_zstd;
        pj.path = path;
        pj.pkt.resize(len);
        if (len) std::memcpy(pj.pkt.data(), data, len);
        {
            static constexpr size_t kMaxPoolQueueBytes = 256u * 1024u * 1024u;
            std::unique_lock<std::mutex> plk(g_cl.p_mtx);
            if (g_cl.p_queue.size() >= 8192u || g_cl.p_queue_bytes + len > kMaxPoolQueueBytes) {
                g_cl.p_drain_cv.wait(plk, [&] {
                    return (g_cl.p_queue.size() < 4096u && g_cl.p_queue_bytes < kMaxPoolQueueBytes / 2u) || g_cl.p_stop;
                });
            }
            g_cl.p_queue_bytes += pj.pkt.size();
            g_cl.p_queue.push_back(std::move(pj));
        }
        g_cl.p_cv.notify_one();
        return h;
    }
    if (access(path, F_OK) == 0) {
        std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
        g_cl.pool_seen[key] = CallLogState::PoolEntryState::Committed;
        g_cl.pool_hits.fetch_add(1u, std::memory_order_relaxed);
        return h;
    }
    bool wrote_ok = false;
    size_t disk_bytes = 0;
    if (do_zstd) {
        size_t bound = g_cl.zstd.bound(len);
        std::vector<uint8_t> comp(bound);
        size_t csz = g_cl.zstd.compress(comp.data(), bound, data, len, g_cl.zstd.level);
        if (!g_cl.zstd.is_err(csz)) {
            wrote_ok = write_file_atomic_checked(path, comp.data(), csz);
            disk_bytes = csz;
        }
    } else {
        wrote_ok = write_file_atomic_checked(path, data, len);
        disk_bytes = len;
    }
    {
        std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
        g_cl.pool_seen[key] = wrote_ok ? CallLogState::PoolEntryState::Committed : CallLogState::PoolEntryState::Failed;
    }
    if (wrote_ok) {
        g_cl.pool_disk_bytes.fetch_add(disk_bytes, std::memory_order_relaxed);
    } else {
        g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
        fprintf(stderr, "[SmCallLog] ERROR: failed to persist pool blob %s\n", path);
    }
    return h;
}

Hash128 store_pool_blob_locked(const void* data, size_t len, const char* ext) {
    return store_pool_blob_prehashed(data, len, ext, hash128(data, len));
}


void pool_writer_loop() {
    void* cctx = (g_cl.zstd.create_cctx) ? g_cl.zstd.create_cctx() : nullptr;
    std::vector<uint8_t> comp_buf;
    for (;;) {
        WriteJob job;
        {
            std::unique_lock<std::mutex> lk(g_cl.p_mtx);
            g_cl.p_cv.wait(lk, [] { return g_cl.p_stop || !g_cl.p_queue.empty(); });
            if (g_cl.p_queue.empty()) {
                if (g_cl.p_stop) break;
                continue;
            }
            job = std::move(g_cl.p_queue.front());
            g_cl.p_queue.pop_front();
            if (g_cl.p_queue_bytes >= job.pkt.size()) g_cl.p_queue_bytes -= job.pkt.size();
            else g_cl.p_queue_bytes = 0;
            g_cl.p_busy_cnt++;
        }
        size_t disk_bytes = job.pkt.size();
        bool skip_existing_pool = (access(job.path.c_str(), F_OK) == 0);
        if (!skip_existing_pool) {
            bool wrote_ok = false;
            if (job.use_zstd && g_cl.zstd.ready()) {
                size_t bound = g_cl.zstd.bound(job.pkt.size());
                if (comp_buf.size() < bound) comp_buf.resize(bound);
                size_t csz = (cctx && g_cl.zstd.compress_cctx)
                    ? g_cl.zstd.compress_cctx(cctx, comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level)
                    : g_cl.zstd.compress(comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level);
                if (!g_cl.zstd.is_err(csz)) {
                    wrote_ok = write_file_atomic_checked(job.path, comp_buf.data(), csz);
                    disk_bytes = csz;
                }
            } else {
                wrote_ok = write_file_atomic_checked(job.path, job.pkt.data(), job.pkt.size());
                disk_bytes = job.pkt.size();
            }
            if (wrote_ok) {
                g_cl.pool_disk_bytes.fetch_add(disk_bytes, std::memory_order_relaxed);
            } else {
                g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
                fprintf(stderr, "[SmCallLog] ERROR: async pool_writer failed for %s\n", job.path.c_str());
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_cl.p_mtx);
            g_cl.p_busy_cnt--;
            if ((g_cl.p_queue.empty() && g_cl.p_busy_cnt == 0) || g_cl.p_queue.size() < 4096u) {
                g_cl.p_drain_cv.notify_all();
            }
        }
    }
    if (cctx && g_cl.zstd.free_cctx) g_cl.zstd.free_cctx(cctx);
}

// Lossless Stage-1 background descriptor-state deduplicator (runs off the game render thread in encoder_loop()).
// Eliminates redundant identical CopyDS/UpdateDS entries and coalesces adjacent CopyDS epochs into batched ops.
void dedup_copy_ds_in_pkt(std::vector<uint8_t>& pkt, size_t body_off, SmDescStateTracker& tracker) {
    if (pkt.size() <= body_off) return;
    struct PktCur {
        const uint8_t* p = nullptr;
        size_t len = 0;
        size_t off = 0;
        bool ok = true;
        bool need(size_t n) { if (off + n > len) { ok = false; return false; } return true; }
        uint8_t u8()   { if (!need(1)) return 0; return p[off++]; }
        uint32_t u32() { if (!need(4)) return 0; uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
        uint64_t u64() { if (!need(8)) return 0; uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; }
        const uint8_t* bytes(size_t n) { if (!need(n)) return nullptr; const uint8_t* r = p + off; off += n; return r; }
        void skip_str() { uint32_t n = u32(); (void)bytes(n); }
        void skip_stage_extras() {
            uint8_t em = u8();
            if (em & 1u) (void)bytes(16);
            if (em & 2u) (void)u32();
            if (em & 4u) (void)u32();
            if (u8()) {
                uint32_t ec = u32();
                (void)bytes((size_t)ec * sizeof(VkSpecializationMapEntry));
                uint32_t dsz = u32();
                (void)bytes(dsz);
            }
        }
    };

    std::vector<uint8_t> out;
    out.reserve(pkt.size());
    out.insert(out.end(), pkt.begin(), pkt.begin() + (ptrdiff_t)body_off);

    auto emit_copy_batches = [&](const std::vector<std::vector<SmCopyDsEntry>>& batches) {
        for (const auto& b : batches) {
            if (b.empty()) continue;
            append_u8(out, SMCL_OP_COPY_DS);
            append_u32(out, (uint32_t)b.size());
            for (const auto& e : b) {
                append_u64(out, e.src_set);
                append_u32(out, e.src_binding);
                append_u32(out, e.src_elem);
                append_u64(out, e.dst_set);
                append_u32(out, e.dst_binding);
                append_u32(out, e.dst_elem);
                append_u32(out, e.count);
            }
        }
    };
    auto flush_copies = [&]() {
        std::vector<std::vector<SmCopyDsEntry>> batches;
        tracker.flush_copies(batches);
        emit_copy_batches(batches);
    };

    PktCur c{pkt.data(), pkt.size(), body_off, true};
    bool modified = false;
    std::vector<uint8_t> canon;
    std::vector<uint8_t> kept_writes;

    while (c.ok && c.off < c.len) {
        const size_t op_start = c.off;
        const uint8_t op = c.u8();
        switch (op) {
            case SMCL_OP_ALLOC_MEM: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_ALLOC_MEM_V2: (void)c.bytes(52); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_FREE_MEM: (void)c.u64(); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DESTROY_OBJ: {
                flush_copies();
                uint8_t kind = c.u8();
                uint64_t id = c.u64();
                tracker.on_handle_event(kind, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUFFER: {
                uint64_t id = c.u64(); (void)c.bytes(16);
                tracker.on_handle_event(SMCL_DESTROY_BUF, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUFFER_V2: {
                uint64_t id = c.u64(); (void)c.bytes(28);
                tracker.on_handle_event(SMCL_DESTROY_BUF, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_BIND_BUF_MEM: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_GET_BDA: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_IMAGE: (void)c.bytes(52); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_IMAGE_V2: {
                (void)c.bytes(52);
                uint32_t vfc = c.u32(); (void)c.bytes((size_t)vfc * sizeof(VkFormat));
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_BIND_IMG_MEM: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_SWAPCHAIN_IMG: (void)c.bytes(20); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_IMG_VIEW: {
                uint64_t id = c.u64(); (void)c.bytes(40);
                tracker.on_handle_event(SMCL_DESTROY_IVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_IMG_VIEW_V2: {
                uint64_t id = c.u64(); (void)c.bytes(40);
                uint8_t em = c.u8();
                if (em & 1u) (void)c.u32();
                if (em & 2u) (void)c.bytes(4);
                if (em & 4u) (void)c.bytes(8);
                tracker.on_handle_event(SMCL_DESTROY_IVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW: {
                uint64_t id = c.u64(); (void)c.bytes(28);
                tracker.on_handle_event(SMCL_DESTROY_BVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW_V2: {
                uint64_t id = c.u64(); (void)c.bytes(36);
                tracker.on_handle_event(SMCL_DESTROY_BVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_SAMPLER: {
                uint64_t id = c.u64(); (void)c.bytes(sizeof(VkSamplerCreateInfo));
                tracker.on_handle_event(SMCL_DESTROY_SAMP, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_SAMPLER_V2: {
                uint64_t id = c.u64(); (void)c.bytes(sizeof(VkSamplerCreateInfo));
                uint8_t em = c.u8();
                if (em & 1u) (void)c.bytes(sizeof(VkClearColorValue) + 4);
                if (em & 2u) (void)c.u32();
                tracker.on_handle_event(SMCL_DESTROY_SAMP, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SHADER_MODULE: (void)c.bytes(28); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_DSL: {
                (void)c.bytes(12); uint32_t cnt = c.u32(); (void)c.bytes((size_t)cnt * 16u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_DSL_V2: {
                (void)c.bytes(12); uint32_t cnt = c.u32();
                for (uint32_t i = 0; i < cnt && c.ok; ++i) {
                    (void)c.bytes(8); uint32_t dc = c.u32(); (void)c.u32();
                    if (c.u8()) (void)c.bytes((size_t)dc * 8u);
                }
                uint32_t bfc = c.u32(); (void)c.bytes((size_t)bfc * 4u);
                uint32_t mlc = c.u32();
                for (uint32_t i = 0; i < mlc && c.ok; ++i) { uint32_t tc = c.u32(); (void)c.bytes((size_t)tc * 4u); }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_PIPE_LAYOUT: {
                (void)c.u64(); uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 8u);
                uint32_t pc = c.u32(); (void)c.bytes((size_t)pc * sizeof(VkPushConstantRange));
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_RENDER_PASS:
            case SMCL_OP_CREATE_RENDER_PASS_V2: {
                const bool is_v2 = (op == SMCL_OP_CREATE_RENDER_PASS_V2);
                (void)c.u64(); uint32_t ac = c.u32(); (void)c.bytes((size_t)ac * sizeof(VkAttachmentDescription));
                uint32_t sc = c.u32();
                for (uint32_t s = 0; s < sc && c.ok; ++s) {
                    uint32_t cc = c.u32(); (void)c.bytes((size_t)cc * sizeof(VkAttachmentReference));
                    if (is_v2 && c.u32()) (void)c.bytes((size_t)cc * sizeof(VkAttachmentReference));
                    if (c.u32()) (void)c.bytes(sizeof(VkAttachmentReference));
                    uint32_t ic = c.u32(); (void)c.bytes((size_t)ic * sizeof(VkAttachmentReference));
                }
                if (is_v2) {
                    uint32_t dc = c.u32(); (void)c.bytes((size_t)dc * sizeof(VkSubpassDependency));
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_FRAMEBUFFER: {
                (void)c.bytes(28); uint32_t ac = c.u32(); (void)c.bytes((size_t)ac * 8u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2: {
                (void)c.bytes(28);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { (void)c.bytes(12); c.skip_str(); c.skip_stage_extras(); }
                uint32_t vbc = c.u32(); (void)c.bytes((size_t)vbc * sizeof(VkVertexInputBindingDescription));
                uint32_t vac = c.u32(); (void)c.bytes((size_t)vac * sizeof(VkVertexInputAttributeDescription));
                (void)c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo) + sizeof(VkPipelineRasterizationStateCreateInfo));
                if (c.u32()) (void)c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                uint32_t cbc = c.u32(); (void)c.bytes((size_t)cbc * sizeof(VkPipelineColorBlendAttachmentState) + 24u);
                if (c.u32()) (void)c.bytes(sizeof(VkViewport));
                if (c.u32()) (void)c.bytes(sizeof(VkRect2D));
                uint32_t dsc = c.u32(); (void)c.bytes((size_t)dsc * sizeof(VkDynamicState));
                if (c.u32()) { uint32_t dc = c.u32(); (void)c.bytes((size_t)dc * sizeof(VkFormat) + 8u); }
                if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                    uint32_t em = c.u32();
                    if (em & (1u << 0)) (void)c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                    if (em & (1u << 1)) (void)c.u32();
                    if (em & (1u << 2)) { uint32_t vc = c.u32(); (void)c.bytes((size_t)vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                    if (em & (1u << 3)) (void)c.u32();
                    if (em & (1u << 4)) (void)c.u32();
                    if (em & (1u << 5)) (void)c.u32();
                    if (em & (1u << 6)) (void)c.bytes(12);
                    if (em & (1u << 7)) (void)c.bytes(16);
                    if (em & (1u << 8)) (void)c.bytes(8);
                    if (em & (1u << 9)) (void)c.bytes(16);
                    if (em & (1u << 10)) (void)c.bytes(8);
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_COMP_PIPE: {
                (void)c.bytes(24); c.skip_str(); c.skip_stage_extras();
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_ALLOC_DS: {
                flush_copies();
                uint64_t dsid = c.u64(); (void)c.u64();
                tracker.on_alloc_ds(dsid);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_ALLOC_DS_V2: {
                flush_copies();
                uint64_t dsid = c.u64(); (void)c.u64(); (void)c.u32();
                tracker.on_alloc_ds(dsid);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_UPDATE_DS: {
                flush_copies();
                uint32_t wc = c.u32();
                kept_writes.clear();
                uint32_t kept_wc = 0;
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    const size_t w_start = c.off;
                    uint64_t dsid = c.u64();
                    uint32_t bind = c.u32(), elem = c.u32(), dc = c.u32(), dt = c.u32();
                    uint8_t kind = c.u8();
                    bool any_changed = false;
                    for (uint32_t k = 0; k < dc && c.ok; ++k) {
                        canon.clear();
                        append_u8(canon, kind);
                        append_u32(canon, dt);
                        if (kind == 1) {
                            uint64_t rb = c.u64(), bo = c.u64(), br = c.u64();
                            append_u64(canon, rb);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_BUF, rb));
                            append_u64(canon, bo);
                            append_u64(canon, br);
                        } else if (kind == 2) {
                            uint64_t rs = c.u64(), rv = c.u64();
                            uint32_t lay = c.u32();
                            append_u64(canon, rs);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_SAMP, rs));
                            append_u64(canon, rv);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_IVIEW, rv));
                            append_u32(canon, lay);
                        } else if (kind == 3) {
                            uint64_t rbv = c.u64();
                            append_u64(canon, rbv);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_BVIEW, rbv));
                        } else if (kind == 4) {
                            uint64_t ras = c.u64();
                            append_u64(canon, ras);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_AS, ras));
                        }
                        if (tracker.record_write_slot(dsid, bind, elem + k, canon.data(), canon.size())) {
                            any_changed = true;
                        }
                    }
                    if (any_changed) {
                        append_bytes(kept_writes, c.p + w_start, c.off - w_start);
                        kept_wc++;
                    } else {
                        modified = true;
                    }
                }
                if (kept_wc > 0) {
                    append_u8(out, SMCL_OP_UPDATE_DS);
                    append_u32(out, kept_wc);
                    append_bytes(out, kept_writes.data(), kept_writes.size());
                }
                break;
            }
            case SMCL_OP_COPY_DS: {
                modified = true;
                uint32_t cc = c.u32();
                tracker.stat_copy_ops_in++;
                std::vector<std::vector<SmCopyDsEntry>> flushed;
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    SmCopyDsEntry e{};
                    e.src_set = c.u64(); e.src_binding = c.u32(); e.src_elem = c.u32();
                    e.dst_set = c.u64(); e.dst_binding = c.u32(); e.dst_elem = c.u32();
                    e.count = c.u32();
                    tracker.record_copy(e, flushed);
                }
                if (!flushed.empty()) emit_copy_batches(flushed);
                break;
            }
            case SMCL_OP_BUF_DELTA:
            case SMCL_OP_BUF_DELTA_XOR: {
                (void)c.bytes(16); uint32_t slen = c.u32(); (void)c.bytes(slen);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_POOL_BLOB_REF: (void)c.bytes(40); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_POOL_CHUNKS_REF: {
                (void)c.bytes(16); uint32_t ccnt = c.u32(); (void)c.bytes((size_t)ccnt * 20u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_QUERY_POOL: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_HOST_RESET_QPOOL: (void)c.bytes(16); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_AS: {
                uint64_t id = c.u64(); (void)c.bytes(40);
                tracker.on_handle_event(SMCL_DESTROY_AS, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_GET_AS_BDA: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_RT_PIPE:
            case SMCL_OP_CREATE_RT_PIPE_V2: {
                (void)c.bytes(24);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { (void)c.bytes(12); c.skip_str(); c.skip_stage_extras(); }
                uint32_t grc = c.u32(); (void)c.bytes((size_t)grc * 20u);
                uint32_t dsc = c.u32(); (void)c.bytes((size_t)dsc * sizeof(VkDynamicState));
                if (op == SMCL_OP_CREATE_RT_PIPE_V2) {
                    if (c.u8()) (void)c.bytes(8);
                    uint32_t lc = c.u32(); (void)c.bytes((size_t)lc * 8u);
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_RT_GROUP_HANDLES: {
                (void)c.bytes(12); uint32_t gc = c.u32(), hsz = c.u32();
                (void)c.bytes((size_t)gc * (size_t)hsz);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_MICROMAP: (void)c.bytes(48); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_SEMAPHORE: (void)c.bytes(17); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_HOST_SIGNAL_SEM: (void)c.bytes(16); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_SUBMIT_CB_INLINE: {
                flush_copies();
                uint32_t rlen = c.u32(); (void)c.bytes(rlen);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_CB_POOL: {
                flush_copies();
                (void)c.bytes(20);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_MQ: {
                flush_copies();
                (void)c.u8();
                uint32_t wc = c.u32(); (void)c.bytes((size_t)wc * 24u);
                uint32_t cc = c.u32(); (void)c.bytes((size_t)cc * 20u);
                uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 24u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_REGISTER_QUEUE: {
                (void)c.bytes(25u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_MQ_V2: {
                flush_copies();
                (void)c.bytes(18u); // submit_id(8), queue_id(8), compat_slot(1), flags(1)
                uint32_t wc = c.u32(); (void)c.bytes((size_t)wc * 25u);
                uint32_t cc = c.u32(); (void)c.bytes((size_t)cc * 20u);
                uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 25u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_COMMIT: {
                (void)c.bytes(12u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_HOST_WAIT_SYNC: {
                (void)c.bytes(21u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_ACQUIRE_SYNC: {
                (void)c.bytes(32u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_PRESENT_SYNC: {
                (void)c.bytes(24u);
                uint32_t wc = c.u32();
                (void)c.bytes(static_cast<size_t>(wc) * 8u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_QUEUE_BIND_SPARSE: {
                flush_copies();
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_BIND_SPARSE_MQ: {
                flush_copies();
                (void)c.u8();
                uint32_t wc = c.u32(); (void)c.bytes((size_t)wc * 16u);
                uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 16u);
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_PRESENT: flush_copies(); (void)c.bytes(20); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_PRESENT_V2: flush_copies(); (void)c.bytes(40); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_COPY_BUF: { (void)c.bytes(16); uint32_t rc = c.u32(); (void)c.bytes((size_t)rc * 24u); append_bytes(out, c.p + op_start, c.off - op_start); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.bytes(16); uint32_t rc = c.u32(); (void)c.bytes((size_t)rc * 20u); append_bytes(out, c.p + op_start, c.off - op_start); break; }
            case SMCL_OP_BEGIN_RENDERING: (void)c.bytes(12); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_END_RENDERING: append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_BIND_PIPE: (void)c.bytes(9); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: (void)c.bytes(20); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: (void)c.bytes(36); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DISPATCH: (void)c.bytes(12); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DISPATCH_IND: (void)c.bytes(16); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_REPEAT_RP_BLOCK: (void)c.bytes(12); append_bytes(out, c.p + op_start, c.off - op_start); break;
            default:
                // Fail-safe: leave pkt unmodified if an unknown opcode ever appears
                c.ok = false;
                break;
        }
    }
    if (!c.ok) return;
    flush_copies();
    if (modified) {
        pkt.swap(out);
    }
}

void encoder_loop() {
    for (;;) {
        EncodeJob ej;
        {
            std::unique_lock<std::mutex> lk(g_cl.e_mtx);
            g_cl.e_cv.wait(lk, [] { return g_cl.e_stop || !g_cl.e_queue.empty(); });
            if (g_cl.e_queue.empty()) {
                if (g_cl.e_stop) break;
                continue;
            }
            ej = std::move(g_cl.e_queue.front());
            g_cl.e_queue.pop_front();
            g_cl.e_busy = true;
            const size_t qsz = g_cl.e_queue.size();
            if (qsz == 31u || qsz == 15u || qsz == 7u) g_cl.e_drain_cv.notify_all();
        }
        WriteJob job;
        job.is_init = ej.is_init;
        job.frame_id = ej.frame_id;
        job.is_gop = ej.is_gop;
        job.path = std::move(ej.path);
        job.draws = ej.draws;
        job.dispatches = ej.dispatches;
        job.rp_cnt = ej.rp_cnt;
        job.rp_rep = ej.rp_rep;
        job.scan_us = ej.scan_us;
        job.present_us = ej.present_us;
        job.vclock_ns = ej.vclock_ns;
        job.aud_start = ej.aud_start;
        job.aud_cnt = ej.aud_cnt;

        size_t est_dirty = ej.arena.size + ej.cuts.size() * 64u;
        job.pkt.reserve(ej.raw_ops.size() + est_dirty + 32u);
        if (ej.is_init) {
            append_u64(job.pkt, 0x003230494C434D53ull); // "SMCLI02\0"
            append_u32(job.pkt, 2u);
            append_u32(job.pkt, 0u);
        } else {
            append_u64(job.pkt, 0x0031304C434D53ull); // "SMCL01\0"
            append_u64(job.pkt, ej.frame_id);
            append_u32(job.pkt, ej.is_gop ? 1u : 0u);
            append_u32(job.pkt, ej.draws);
            append_u32(job.pkt, ej.dispatches);
        }

        uint64_t delta_b = 0;
        size_t prev_off = 0;
        for (const auto& cut : ej.cuts) {
            const size_t coff = std::min(cut.stream_off, ej.raw_ops.size());
            if (coff > prev_off) {
                append_bytes(job.pkt, ej.raw_ops.data() + prev_off, coff - prev_off);
                prev_off = coff;
            }
            if (cut.free_mem != VK_NULL_HANDLE) {
                g_cl.shadows.erase(cut.free_mem);
            }
            for (const auto& ent : cut.dirty) {
                diff_raw_dirty_entry_async(ent, ej.arena, job.pkt, delta_b);
            }
        }
        if (prev_off < ej.raw_ops.size()) {
            append_bytes(job.pkt, ej.raw_ops.data() + prev_off, ej.raw_ops.size() - prev_off);
        }
        if (g_cl.dedup_ds) {
            if (ej.is_init && ej.init_chunk_idx == 0u) g_cl.ds_tracker = SmDescStateTracker{};
            dedup_copy_ds_in_pkt(job.pkt, ej.is_init ? 16u : 28u, g_cl.ds_tracker);
        }
        job.delta_b = delta_b;
        job.pool_hits = g_cl.pool_hits.load(std::memory_order_relaxed);
        job.pool_misses = g_cl.pool_misses.load(std::memory_order_relaxed);
        job.pool_disk_b = g_cl.pool_disk_bytes.load(std::memory_order_relaxed);

        {
            std::unique_lock<std::mutex> wlk(g_cl.w_mtx);
            if (g_cl.w_queue.size() >= 256u) {
                g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 128u || g_cl.w_stop; });
            }
            g_cl.w_queue.push_back(std::move(job));
        }
        g_cl.w_cv.notify_one();

        {
            std::lock_guard<std::mutex> lk(g_cl.e_mtx);
            if (ej.arena.ptr && ej.arena.cap <= 64ull * 1024ull * 1024ull && g_cl.free_arenas.size() < 4u) {
                ej.arena.clear();
                g_cl.free_arenas.push_back(std::move(ej.arena));
            }
            g_cl.e_busy = false;
            if (g_cl.e_queue.empty()) g_cl.e_drain_cv.notify_all();
        }
    }
}

void writer_loop() {
    void* cctx = (g_cl.zstd.create_cctx) ? g_cl.zstd.create_cctx() : nullptr;
    std::vector<uint8_t> comp_buf;
    for (;;) {
        WriteJob job;
        {
            std::unique_lock<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_cv.wait(lk, [] { return g_cl.w_stop || !g_cl.w_queue.empty(); });
            if (g_cl.w_queue.empty()) {
                if (g_cl.w_stop) break;
                continue;
            }
            job = std::move(g_cl.w_queue.front());
            g_cl.w_queue.pop_front();
            g_cl.w_busy_cnt++;
        }
        uint64_t wt0 = cl_now_us();
        size_t disk_bytes = job.pkt.size();
        static std::atomic<uint64_t> s_write_tmp_seq{0};
        bool skip_existing_pool = false;
        if (job.is_pool) {
            struct stat pst{};
            if (stat(job.path.c_str(), &pst) == 0 && S_ISREG(pst.st_mode) && pst.st_size > 0) {
                skip_existing_pool = true;
            }
        }
        bool write_ok = true;
        if (!skip_existing_pool) {
            const uint8_t* out_ptr = job.pkt.data();
            size_t out_len = job.pkt.size();
            if (job.use_zstd && g_cl.zstd.ready()) {
                size_t bound = g_cl.zstd.bound(job.pkt.size());
                if (comp_buf.size() < bound) comp_buf.resize(bound);
                size_t csz = (cctx && g_cl.zstd.compress_cctx)
                    ? g_cl.zstd.compress_cctx(cctx, comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level)
                    : g_cl.zstd.compress(comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level);
                if (!g_cl.zstd.is_err(csz)) {
                    out_ptr = comp_buf.data();
                    out_len = csz;
                }
            }
            disk_bytes = out_len;
            const uint64_t seq = s_write_tmp_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
            const std::string tmp_path = job.path + ".tmp." + std::to_string((int)getpid()) + "." + std::to_string(seq);
            FILE* f = fopen(tmp_path.c_str(), "wb");
            if (!f) {
                write_ok = false;
                fprintf(stderr, "[SmCallLog] ERROR: fopen(%s) failed: %s\n", tmp_path.c_str(), strerror(errno));
            } else {
                if (out_len > 0u && fwrite(out_ptr, 1, out_len, f) != out_len) {
                    write_ok = false;
                    fprintf(stderr, "[SmCallLog] ERROR: short fwrite(%s): %s\n", tmp_path.c_str(), strerror(errno));
                }
                if (write_ok && fflush(f) != 0) {
                    write_ok = false;
                    fprintf(stderr, "[SmCallLog] ERROR: fflush(%s) failed: %s\n", tmp_path.c_str(), strerror(errno));
                }
                if (fclose(f) != 0 && write_ok) {
                    write_ok = false;
                    fprintf(stderr, "[SmCallLog] ERROR: fclose(%s) failed: %s\n", tmp_path.c_str(), strerror(errno));
                }
                if (write_ok) {
                    if (rename(tmp_path.c_str(), job.path.c_str()) != 0) {
                        write_ok = false;
                        fprintf(stderr, "[SmCallLog] ERROR: rename(%s -> %s) failed: %s\n",
                                tmp_path.c_str(), job.path.c_str(), strerror(errno));
                        remove(tmp_path.c_str());
                    }
                } else {
                    remove(tmp_path.c_str());
                }
            }
        }
        if (!write_ok) {
            g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
            g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
        }
        uint64_t write_us = cl_now_us() - wt0;
        if (write_ok && job.is_pool) {
            g_cl.pool_disk_bytes.fetch_add(disk_bytes, std::memory_order_relaxed);
        } else if (write_ok && !job.is_init && g_cl.index_f &&
                   g_cl.capture_errors.load(std::memory_order_acquire) == 0u) {
            std::lock_guard<std::mutex> ilk(g_cl.index_mtx);
            if (g_cl.index_f && g_cl.capture_errors.load(std::memory_order_acquire) == 0u) {
                int fn = fprintf(g_cl.index_f,
                                 "{\"frame\":%llu,\"gop\":%d,\"raw_b\":%zu,\"disk_b\":%zu,\"delta_b\":%llu,\"draws\":%u,\"dispatches\":%u,\"rp_cnt\":%zu,\"rp_rep\":%u,\"scan_us\":%llu,\"present_us\":%llu,\"write_us\":%llu,\"pool_hits\":%llu,\"pool_misses\":%llu,\"pool_disk_b\":%llu,\"vclock_ns\":%llu,\"aud_start\":%llu,\"aud_cnt\":%u}\n",
                                 (unsigned long long)job.frame_id, (int)job.is_gop, job.pkt.size(), disk_bytes,
                                 (unsigned long long)job.delta_b, job.draws, job.dispatches,
                                 job.rp_cnt, job.rp_rep,
                                 (unsigned long long)job.scan_us, (unsigned long long)job.present_us, (unsigned long long)write_us,
                                 (unsigned long long)job.pool_hits, (unsigned long long)job.pool_misses,
                                 (unsigned long long)g_cl.pool_disk_bytes.load(std::memory_order_relaxed),
                                 (unsigned long long)job.vclock_ns, (unsigned long long)job.aud_start, job.aud_cnt);
                if (fn < 0 || ferror(g_cl.index_f)) {
                    g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
                    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
                } else if ((job.frame_id % 15u) == 0u) {
                    if (fflush(g_cl.index_f) != 0) {
                        g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
                        g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
                    }
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_busy_cnt--;
            if ((g_cl.w_queue.empty() && g_cl.w_busy_cnt == 0) || g_cl.w_queue.size() == 127u) g_cl.w_drain_cv.notify_all();
        }
    }
    if (cctx && g_cl.zstd.free_cctx) g_cl.zstd.free_cctx(cctx);
}

static std::string alloc_init_chunk_path_locked(uint32_t& out_idx) {
    out_idx = g_cl.init_chunk_seq++;
    if (out_idx == 0u) {
        return g_cl.dir + "/init.smcl" + (g_cl.zstd.ready() ? ".zst" : "");
    }
    char ibuf[512];
    snprintf(ibuf, sizeof(ibuf), "%s/init_p%04u.smcl%s",
             g_cl.dir.c_str(), out_idx, g_cl.zstd.ready() ? ".zst" : "");
    return std::string(ibuf);
}

void enqueue_init_flush_locked() {
    if (g_cl.post_stop_idle || g_cl.snapshot_mode) return;
    if (!g_cl.recording) flush_ds_pending_locked();
    if (g_cl.init_stream.empty() && g_cl.init_cuts.empty()) {
        g_cl.init_dirty = false;
        return;
    }
    if (!g_cl.init_dirty) return;
    uint32_t cidx = 0u;
    std::string chunk_path = alloc_init_chunk_path_locked(cidx);
    if (g_cl.async_diff && g_cl.w_started) {
        EncodeJob ij;
        ij.is_init = true;
        ij.init_chunk_idx = cidx;
        ij.path = std::move(chunk_path);
        ij.raw_ops = std::move(g_cl.init_stream);
        ij.cuts = std::move(g_cl.init_cuts);
        ij.arena = std::move(g_cl.init_arena);
        g_cl.init_stream.clear();
        g_cl.init_cuts.clear();
        g_cl.init_dirty = false;
        {
            std::unique_lock<std::mutex> elk(g_cl.e_mtx);
            if (g_cl.e_queue.size() >= 32u) {
                g_cl.e_drain_cv.wait(elk, [] { return g_cl.e_queue.size() < 16u || g_cl.e_stop; });
            }
            g_cl.e_queue.push_back(std::move(ij));
            if (!g_cl.free_arenas.empty()) {
                g_cl.init_arena = std::move(g_cl.free_arenas.back());
                g_cl.free_arenas.pop_back();
            }
        }
        g_cl.e_cv.notify_one();
        return;
    }
    WriteJob ij;
    ij.is_init = true;
    ij.path = std::move(chunk_path);
    ij.pkt.reserve(g_cl.init_stream.size() + 16);
    append_u64(ij.pkt, 0x003230494C434D53ull); // "SMCLI02\0"
    append_u32(ij.pkt, 2u);
    append_u32(ij.pkt, 0u);
    append_bytes(ij.pkt, g_cl.init_stream.data(), g_cl.init_stream.size());
    std::vector<uint8_t>().swap(g_cl.init_stream);
    g_cl.init_cuts.clear();
    g_cl.init_arena = DirtyArena{};
    g_cl.init_dirty = false;
    {
        std::lock_guard<std::mutex> wlk(g_cl.w_mtx);
        g_cl.w_queue.push_back(std::move(ij));
    }
    g_cl.w_cv.notify_one();
}

void maybe_auto_flush_init_locked(bool half_threshold) {
    if (g_cl.recording || g_cl.post_stop_idle || g_cl.snapshot_mode || g_cl.present_frames != 0ull) return;
    if (g_cl.init_flush_bytes == 0u || !g_cl.w_started || !g_cl.init_dirty) return;
    const size_t thresh = half_threshold ? std::max<size_t>(4ull * 1024ull * 1024ull, g_cl.init_flush_bytes / 2u)
                                         : g_cl.init_flush_bytes;
    if (g_cl.init_arena.size >= thresh || g_cl.init_stream.size() >= thresh || g_cl.init_cuts.size() >= 16384u) {
        enqueue_init_flush_locked();
    }
}

void drain_writer() {
    {
        std::unique_lock<std::mutex> lk(g_cl.e_mtx);
        g_cl.e_drain_cv.wait(lk, [] {
            return g_cl.e_queue.empty() && !g_cl.e_busy &&
                   g_cl.e_inflight_enq.load(std::memory_order_acquire) == 0u;
        });
    }
    {
        std::unique_lock<std::mutex> lk(g_cl.p_mtx);
        g_cl.p_drain_cv.wait(lk, [] { return g_cl.p_queue.empty() && g_cl.p_busy_cnt == 0; });
    }
    std::unique_lock<std::mutex> lk(g_cl.w_mtx);
    g_cl.w_drain_cv.wait(lk, [] {
        return g_cl.w_queue.empty() && g_cl.w_busy_cnt == 0 &&
               g_cl.w_inflight_enq.load(std::memory_order_acquire) == 0u;
    });
}


} // namespace smrast::capture
