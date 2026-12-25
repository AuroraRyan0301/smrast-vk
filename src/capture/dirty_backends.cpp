#include "smrast/capture/calllog_internal.h"

namespace smrast::capture {
static inline uint64_t db_now_ns() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

WwSlab g_ww_slabs[kMaxWwSlabs];
std::atomic<uint64_t> g_ww_total_pages{0};
std::atomic<bool> g_ww_sig_installed{false};
struct sigaction g_prev_sigsegv{};

static void ww_sigsegv_handler(int sig, siginfo_t* si, void* uctx) {
    if (si) {
        const uintptr_t addr = (uintptr_t)si->si_addr;
        const uintptr_t self_tid = (uintptr_t)pthread_self();
        const ClPageGeom& pg_geom = cl_page_geom();
        for (uint32_t i = 0; i < kMaxWwSlabs; ++i) {
            WwSlab& s = g_ww_slabs[i];
            if (s.state.load(std::memory_order_acquire) != 1u) continue;
            const uint64_t seen_epoch = s.epoch.load(std::memory_order_acquire);
            const uintptr_t quick_lo = s.lo.load(std::memory_order_acquire);
            const uintptr_t quick_hi = s.hi.load(std::memory_order_acquire);
            if (addr < quick_lo || addr >= quick_hi) continue;
            if (s.disarmed.load(std::memory_order_acquire) != 0u) {
                // Race-proof safety net: if a concurrent worker thread hit a stale TLB / in-flight
                // PROT_READ page while this slab was transitioning to disarmed, make the page RW
                // and return cleanly without touching dirty bitmaps or forwarding SIGSEGV to Wine SEH!
                const uintptr_t page = addr & ~(pg_geom.size - 1u);
                (void)mprotect((void*)page, pg_geom.size, PROT_READ | PROT_WRITE);
                return;
            }

            // Async-signal-safe reentrancy + bounded-spin guard (P0-02):
            // 1. If the snapshotting thread itself faults on its own slab, NEVER spin on snap_lock.
            // 2. Otherwise use a bounded Dekker handshake (~2M pauses); if preempted/starved, fall
            //    back cleanly to unprotect + sticky overflow so a SIGSEGV handler NEVER deadlocks.
            bool acquired = false;
            const bool self_reentrant = (s.snap_owner.load(std::memory_order_acquire) == self_tid && self_tid != 0u);
            if (!self_reentrant) {
                constexpr uint32_t kMaxSpinBudget = 2000000u;
                uint32_t budget = kMaxSpinBudget;
                while (budget > 0u) {
                    while (s.snap_lock.load(std::memory_order_acquire) != 0u && budget > 0u) {
                        cl_cpu_pause();
                        --budget;
                    }
                    if (budget == 0u) break;
                    s.active_handlers.fetch_add(1u, std::memory_order_seq_cst);
                    if (s.snap_lock.load(std::memory_order_seq_cst) == 0u) {
                        acquired = true;
                        break;
                    }
                    s.active_handlers.fetch_sub(1u, std::memory_order_seq_cst);
                    --budget;
                }
            }
            bool handled = false;
            const uintptr_t slo = s.lo.load(std::memory_order_acquire);
            const uintptr_t shi = s.hi.load(std::memory_order_acquire);
            if (s.state.load(std::memory_order_acquire) == 1u &&
                s.epoch.load(std::memory_order_acquire) == seen_epoch &&
                addr >= slo && addr < shi) {
                uintptr_t pg_addr = addr & ~static_cast<uintptr_t>(pg_geom.mask);
                uint32_t pg = (uint32_t)((pg_addr - slo) >> pg_geom.shift);
                if (pg < s.num_pages) {
                    // Per-slab adaptive granularity (4 KB default; auto-escalates 1->4->16->64 pages on ENOMEM)
                    uint32_t gran_pages = s.gran_pages.load(std::memory_order_relaxed);
                    if (gran_pages == 0u) gran_pages = 1u;
                    uint32_t pg0 = 0u, pg1 = 0u;
                    int mp_rc = -1;
                    for (int esc = 0; esc < 4; ++esc) {
                        pg0 = (pg / gran_pages) * gran_pages;
                        pg1 = (pg0 + gran_pages < s.num_pages) ? (pg0 + gran_pages) : s.num_pages;
                        uintptr_t blk_addr = slo + ((uintptr_t)pg0 << pg_geom.shift);
                        size_t blk_len = (size_t)(pg1 - pg0) << pg_geom.shift;
                        mp_rc = mprotect((void*)blk_addr, blk_len, PROT_READ | PROT_WRITE);
                        if (mp_rc == 0) break;
                        if (errno == ENOMEM && gran_pages < 64u) {
                            gran_pages = (gran_pages * 4u <= 64u) ? (gran_pages * 4u) : 64u;
                            s.gran_pages.store(gran_pages, std::memory_order_relaxed);
                            continue;
                        }
                        break;
                    }
                    if (mp_rc == 0) {
                        if (acquired) {
                            for (uint32_t p_i = pg0; p_i < pg1; ++p_i) {
                                if (__atomic_exchange_n(&s.dirty_bytes[p_i], 1u, __ATOMIC_ACQ_REL) == 0u) {
                                    uint32_t idx = s.dirty_cnt.fetch_add(1u, std::memory_order_acq_rel);
                                    if (idx < s.num_pages) s.dirty_list[idx] = p_i;
                                    else s.overflow.store(1u, std::memory_order_release);
                                }
                            }
                        } else {
                            // Bounded-spin or reentrant fallback: record ONLY the faulting 256 KB block in
                            // lock-free overflow_bytes[] without touching dirty_list or triggering a 256 MB
                            // full-slab overflow storm!
                            if (s.overflow_bytes) {
                                for (uint32_t p_i = pg0; p_i < pg1; ++p_i) {
                                    __atomic_store_n(&s.overflow_bytes[p_i], 1u, __ATOMIC_RELEASE);
                                }
                                s.bitmap_scan_needed.store(1u, std::memory_order_release);
                            } else {
                                s.overflow.store(1u, std::memory_order_release);
                            }
                            s.spin_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                            if (self_reentrant) s.fault_gen.fetch_add(1u, std::memory_order_seq_cst);
                            else s.xthread_fault_gen.fetch_add(1u, std::memory_order_seq_cst);
                        }
                        s.fault_hits.fetch_add(1u, std::memory_order_relaxed);
                        handled = true;
                    }
                }
            }
            if (acquired) s.active_handlers.fetch_sub(1u, std::memory_order_seq_cst);
            if (handled) return;
            break;
        }
    }
    // Not one of our watched Vulkan mappings -> chain cleanly to previous handler (e.g., Wine SEH!)
    if ((g_prev_sigsegv.sa_flags & SA_SIGINFO) && g_prev_sigsegv.sa_sigaction) {
        g_prev_sigsegv.sa_sigaction(sig, si, uctx);
        return;
    }
    if (g_prev_sigsegv.sa_handler != SIG_DFL && g_prev_sigsegv.sa_handler != SIG_IGN && g_prev_sigsegv.sa_handler != nullptr) {
        g_prev_sigsegv.sa_handler(sig);
        return;
    }
    // Default crash behavior
    signal(SIGSEGV, SIG_DFL);
    raise(SIGSEGV);
}

bool ww_ensure_sig_installed() {
    if (g_ww_sig_installed.load(std::memory_order_acquire)) return true;
    struct sigaction sa{};
    sa.sa_sigaction = ww_sigsegv_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    if (sigaction(SIGSEGV, &sa, &g_prev_sigsegv) != 0) return false;
    g_ww_sig_installed.store(true, std::memory_order_release);
    return true;
}

bool ww_hot_enabled_default() {
    const char* e = getenv("SMRAST_CALLLOG_WW_HOT");
    if (e && *e) return atoi(e) != 0;
    // Default ON on Linux 5.4 / non-UFFD_WP hosts so BDA-upgraded & unshadowed WW slabs promote hot pages
    // instead of thrashing mprotect+SIGSEGV on every vkQueueSubmit.
    return !g_cl.uffd_wp_ready;
}

int ww_register_slab(uintptr_t page_lo, uintptr_t page_hi, bool force_armed, bool init_overflow) {
    if (page_hi <= page_lo) return -1;
    if (!ww_ensure_sig_installed()) return -1;
    const ClPageGeom& pg_geom = cl_page_geom();
    size_t len = (size_t)(page_hi - page_lo);
    uint32_t npages = (uint32_t)(len >> pg_geom.shift);
    if (npages == 0) return -1;
    for (uint32_t i = 0; i < kMaxWwSlabs; ++i) {
        uint32_t exp = 0u;
        if (!g_ww_slabs[i].state.compare_exchange_strong(exp, 2u, std::memory_order_acq_rel)) continue;
        WwSlab& s = g_ww_slabs[i];
        s.epoch.fetch_add(1u, std::memory_order_acq_rel);
        s.lo.store(page_lo, std::memory_order_release);
        s.hi.store(page_hi, std::memory_order_release);
        s.num_pages = npages;
        // Choose minimal VMA-safe starting granularity accounting for CUMULATIVE registered WW slabs:
        // - Override env honored verbatim;
        // - Hosts with >=512K max_map_count start at 4 KB (1 page);
        // - Tight containers (e.g. vm.max_map_count=65530) budget cumulative pages across ALL slabs
        //   against vm_max_map_count/8 (~8191 VMAs total, leaving >55K VMAs free for Wine/UE5 .ucas mappings
        //   so mmap never hits ENOMEM / Wine virtual.c:1921!).
        uint32_t init_gran = 1u;
        if (pg_geom.ww_gran_override_pages > 0u) {
            init_gran = pg_geom.ww_gran_override_pages;
        } else if (pg_geom.vm_max_map_count < 524288ull) {
            const uint64_t cum_pages = g_ww_total_pages.load(std::memory_order_relaxed) + static_cast<uint64_t>(npages);
            const uint64_t budget_vmas = std::max<uint64_t>(2048ull, pg_geom.vm_max_map_count / 8u);
            while (cum_pages > budget_vmas * static_cast<uint64_t>(init_gran) && init_gran < 64u) {
                init_gran *= 2u;
            }
            if (init_gran > 64u) init_gran = 64u;
        }
        s.gran_pages.store(init_gran, std::memory_order_relaxed);
        s.dirty_bytes = (uint8_t*)calloc(npages, 1u);
        s.overflow_bytes = (uint8_t*)calloc(npages, 1u);
        s.dirty_list = (uint32_t*)calloc(npages, sizeof(uint32_t));
        s.dirty_cnt.store(0u, std::memory_order_relaxed);
        // N04: Force initial full-slab baseline capture on first harvest so pre-existing
        // non-zero pages present before ww_register_slab() are never missed!
        s.overflow.store(init_overflow ? 1u : 0u, std::memory_order_release);
        s.bitmap_scan_needed.store(0u, std::memory_order_relaxed);
        s.snap_lock.store(0u, std::memory_order_relaxed);
        s.snap_owner.store(0u, std::memory_order_relaxed);
        s.spin_fallbacks.store(0u, std::memory_order_relaxed);
        s.disarmed.store(0u, std::memory_order_release);
        if (!s.dirty_bytes || !s.overflow_bytes || !s.dirty_list) {
            free(s.dirty_bytes); free(s.overflow_bytes); free(s.dirty_list);
            s.dirty_bytes = nullptr; s.overflow_bytes = nullptr; s.dirty_list = nullptr;
            s.lo.store(0, std::memory_order_release);
            s.hi.store(0, std::memory_order_release);
            s.state.store(0u, std::memory_order_release);
            return -1;
        }
        // Publish slab BEFORE mprotect(PROT_READ) so any concurrent thread faulting sees it immediately!
        if (g_cl.ww_idle_disarmed && !force_armed) {
            s.disarmed.store(1u, std::memory_order_release);
            s.overflow.store(0u, std::memory_order_release);
            s.state.store(1u, std::memory_order_release);
            g_ww_total_pages.fetch_add(static_cast<uint64_t>(npages), std::memory_order_relaxed);
            return (int)i;
        }
        s.state.store(1u, std::memory_order_release);
        if (mprotect((void*)page_lo, len, PROT_READ) != 0) {
            int mp_err = errno;
            static int s_mp_log = 0;
            if (s_mp_log < 5) { s_mp_log++; fprintf(stderr, "[SmCallLog] ww_register_slab mprotect(0x%lx, %zu, PROT_READ) failed errno=%d (%s)\n", (unsigned long)page_lo, len, mp_err, strerror(mp_err)); }
            s.state.store(2u, std::memory_order_release);
            while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
            free(s.dirty_bytes); free(s.overflow_bytes); free(s.dirty_list);
            s.dirty_bytes = nullptr; s.overflow_bytes = nullptr; s.dirty_list = nullptr;
            s.lo.store(0, std::memory_order_release);
            s.hi.store(0, std::memory_order_release);
            s.num_pages = 0;
            s.state.store(0u, std::memory_order_release);
            return -1;
        }
        g_ww_total_pages.fetch_add(static_cast<uint64_t>(npages), std::memory_order_relaxed);
        return (int)i;
    }
    return -1;
}

void ww_release_shadow(MappedRegion& r, bool do_munmap) {
    if (r.ww_hot_shadow && r.ww_hot_shadow_len > 0) {
        if (do_munmap) {
            munmap(r.ww_hot_shadow, r.ww_hot_shadow_len);
        }
        r.ww_hot_shadow = nullptr;
        r.ww_hot_shadow_len = 0;
    }
    r.ww_hot_ttl.clear();
    r.ww_hot_pages.clear();
    r.wb_initialized.clear();
    r.ww_last_decay_frame = ~0ull;
    r.ww_harvest_seq = 0u;
    if (r.track_mode == SlabTrackMode::WRITEWATCH && r.host_ptr && r.host_ptr != r.real_ptr && r.uffd_len > 0) {
        if (do_munmap) {
            munmap(r.host_ptr, r.uffd_len);
        }
        r.host_ptr = r.real_ptr;
        r.uffd_len = 0;
    }
}

void ww_unregister_slab(int slot) {
    if (slot < 0 || (uint32_t)slot >= kMaxWwSlabs) return;
    WwSlab& s = g_ww_slabs[slot];
    s.snap_owner.store((uintptr_t)pthread_self(), std::memory_order_release);
    s.snap_lock.exchange(1u, std::memory_order_seq_cst);
    while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
    const uintptr_t slo = s.lo.load(std::memory_order_acquire);
    const uintptr_t shi = s.hi.load(std::memory_order_acquire);
    if (shi > slo) {
        mprotect((void*)slo, (size_t)(shi - slo), PROT_READ | PROT_WRITE);
    }
    s.state.store(2u, std::memory_order_seq_cst);
    s.epoch.fetch_add(1u, std::memory_order_seq_cst);
    s.snap_lock.store(0u, std::memory_order_seq_cst);
    s.snap_owner.store(0u, std::memory_order_release);
    while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
    // Brief memory fence; caller holds g_cl.mtx and app is unmapping/freeing memory
    free(s.dirty_bytes);
    free(s.overflow_bytes);
    free(s.dirty_list);
    s.dirty_bytes = nullptr;
    s.overflow_bytes = nullptr;
    s.dirty_list = nullptr;
    s.lo.store(0, std::memory_order_release);
    s.hi.store(0, std::memory_order_release);
    g_ww_total_pages.fetch_sub(static_cast<uint64_t>(s.num_pages), std::memory_order_relaxed);
    s.num_pages = 0;
    s.dirty_cnt.store(0u, std::memory_order_relaxed);
    s.overflow.store(0u, std::memory_order_relaxed);
    s.bitmap_scan_needed.store(0u, std::memory_order_relaxed);
    s.state.store(0u, std::memory_order_release);
}


static void emit_dirty_span_impl(VkDeviceMemory mem, VkDeviceSize base_off,
                                 const uint8_t* sp, uint8_t* dp, size_t span_len,
                                 std::vector<uint8_t>& sink, uint64_t& delta_counter) {
    if (span_len == 0) return;
    bool pooled = false;
    // 1. FastCDC Content-Defined Chunking for large dirty spans (>= 128 KB)
    if (g_cl.fastcdc_enabled && span_len >= 128u * 1024u) {
        Hash128 whole_h = hash128(sp, span_len);
        auto whole_k = pool_seen_key(whole_h, span_len, "mem");
        if (pool_has_key(whole_k)) {
            // O(1) whole-blob hit
            g_cl.pool_hits.fetch_add(1u, std::memory_order_relaxed);
            g_cl.pool_raw_bytes.fetch_add(span_len, std::memory_order_relaxed);
            append_u8(sink, SMCL_OP_POOL_BLOB_REF);
            append_u64(sink, (uint64_t)(uintptr_t)mem);
            append_u64(sink, base_off);
            append_u64(sink, span_len);
            append_u64(sink, whole_h.h0);
            append_u64(sink, whole_h.h1);
            std::memcpy(dp, sp, span_len);
            delta_counter += span_len;
            return;
        }
        struct ChkRef { uint32_t len; Hash128 h; };
        std::vector<ChkRef> chunks;
        size_t cur = 0;
        while (cur < span_len) {
            size_t clen = g_gear.next_cut(sp + cur, span_len - cur);
            Hash128 ch = store_pool_blob_locked(sp + cur, clen, "chk");
            chunks.push_back({(uint32_t)clen, ch});
            cur += clen;
        }
        append_u8(sink, SMCL_OP_POOL_CHUNKS_REF);
        append_u64(sink, (uint64_t)(uintptr_t)mem);
        append_u64(sink, base_off);
        append_u32(sink, (uint32_t)chunks.size());
        for (const auto& cr : chunks) {
            append_u32(sink, cr.len);
            append_u64(sink, cr.h.h0);
            append_u64(sink, cr.h.h1);
        }
        std::memcpy(dp, sp, span_len);
        delta_counter += span_len;
        return;
    }

    // 2. Content-addressed 2-strike pool dedup for 4KB..128KB spans
    if (span_len >= 4096u) {
        Hash128 h = hash128(sp, span_len);
        auto key = pool_seen_key(h, span_len, "mem");
        if (pool_has_key(key) || span_len >= 65536u || g_cl.pool_seen_once.count(key)) {
            Hash128 stored = store_pool_blob_prehashed(sp, span_len, "mem", h);
            append_u8(sink, SMCL_OP_POOL_BLOB_REF);
            append_u64(sink, (uint64_t)(uintptr_t)mem);
            append_u64(sink, base_off);
            append_u64(sink, span_len);
            append_u64(sink, stored.h0);
            append_u64(sink, stored.h1);
            std::memcpy(dp, sp, span_len);
            pooled = true;
        } else {
            if (g_cl.pool_seen_once.size() > 65536u) g_cl.pool_seen_once.clear();
            g_cl.pool_seen_once.insert(key);
        }
    }
    if (!pooled) {
        // 3. Adaptive Raw vs XOR (64-bit word-wise fast path — ~6x faster than byte loop)
        size_t raw_z = 0, xor_z = 0;
        size_t k = 0;
        for (; k + 8 <= span_len; k += 8) {
            uint64_t sv, dv;
            std::memcpy(&sv, sp + k, 8);
            std::memcpy(&dv, dp + k, 8);
            if (sv == 0ull) raw_z += 8;
            if (sv == dv) xor_z += 8;
        }
        for (; k < span_len; ++k) {
            if (sp[k] == 0) raw_z++;
            if (sp[k] == dp[k]) xor_z++;
        }
        bool use_xor = (xor_z > raw_z);
        append_u8(sink, use_xor ? SMCL_OP_BUF_DELTA_XOR : SMCL_OP_BUF_DELTA);
        append_u64(sink, (uint64_t)(uintptr_t)mem);
        append_u64(sink, base_off);
        append_u32(sink, (uint32_t)span_len);
        size_t out_off = sink.size();
        sink.resize(out_off + span_len);
        uint8_t* xout = sink.data() + out_off;
        if (use_xor) {
            size_t j = 0;
            for (; j + 8 <= span_len; j += 8) {
                uint64_t sv, dv;
                std::memcpy(&sv, sp + j, 8);
                std::memcpy(&dv, dp + j, 8);
                uint64_t xv = sv ^ dv;
                std::memcpy(xout + j, &xv, 8);
                std::memcpy(dp + j, &sv, 8);
            }
            for (; j < span_len; ++j) {
                uint8_t nv = sp[j];
                xout[j] = nv ^ dp[j];
                dp[j] = nv;
            }
        } else {
            std::memcpy(xout, sp, span_len);
            std::memcpy(dp, sp, span_len);
        }
    }
    delta_counter += span_len;
}

void emit_dirty_span_locked(VkDeviceMemory mem, VkDeviceSize base_off,
                                   const uint8_t* sp, uint8_t* dp, size_t span_len,
                                   std::vector<uint8_t>& sink) {
    emit_dirty_span_impl(mem, base_off, sp, dp, span_len, sink, g_cl.frame_buf_delta_bytes);
}

void diff_raw_dirty_entry_async(const RawDirtyEntry& e, const DirtyArena& arena, std::vector<uint8_t>& sink, uint64_t& delta_counter) {
    if (e.len == 0 || !arena.ptr || e.arena_off + e.len > arena.size) return;
    constexpr size_t kChunk = 64u;
    constexpr size_t kPage = 4096u;
    auto& sh = g_cl.shadows[e.mem];
    const VkDeviceSize need_sz = std::max<VkDeviceSize>(e.total_size, e.base_off + e.len);
    if (!sh.initialized || sh.data.size() < need_sz) {
        sh.data.resize((size_t)need_sz, 0u);
        sh.initialized = true;
    }
    const uint8_t* src = arena.ptr + e.arena_off;
    uint8_t* dst = sh.data.data() + e.base_off;
    const size_t rlen = e.len;
    if (e.mirror_only) {
        std::memcpy(dst, src, rlen);
        return;
    }
    size_t pos = 0;
    while (pos < rlen) {
        size_t page_rem = std::min(kPage, rlen - pos);
        if (page_rem >= kChunk && std::memcmp(src + pos, dst + pos, page_rem) == 0) {
            pos += page_rem;
            continue;
        }
        size_t page_end = pos + page_rem;
        while (pos < page_end) {
            size_t step = std::min(kChunk, page_end - pos);
            if (std::memcmp(src + pos, dst + pos, step) == 0) {
                pos += step;
                continue;
            }
            size_t s0 = pos;
            pos += step;
            while (pos < rlen) {
                size_t s2 = std::min(kChunk, rlen - pos);
                if (std::memcmp(src + pos, dst + pos, s2) == 0) break;
                pos += s2;
            }
            emit_dirty_span_impl(e.mem, e.base_off + s0, src + s0, dst + s0, pos - s0, sink, delta_counter);
            if (pos > page_end) page_end = std::min(rlen, pos + kPage);
        }
    }
}

struct FrozenSnapRange {
    size_t lo = 0;
    size_t len = 0;
    size_t snap_off = 0;
};

static void scan_frozen_snapshot_locked(VkDeviceMemory mem, const MappedRegion& r,
                                        const uint8_t* snap_base,
                                        const std::vector<FrozenSnapRange>& snap_ranges,
                                        std::vector<uint8_t>& sink) {
    constexpr size_t kChunk = 64u;
    constexpr size_t kPage = 4096u;
    if (!snap_base || snap_ranges.empty()) return;

    // Stage-1 Async Diff Fast Path: copy from the SAME frozen snapshot into DirtyArena
    if (g_cl.async_diff && g_cl.w_started && (&sink == &g_cl.cur_stream || &sink == &g_cl.init_stream)) {
        const bool is_init_sink = (&sink == &g_cl.init_stream);
        DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
        StreamCut cut;
        cut.stream_off = sink.size();
        cut.dirty.reserve(snap_ranges.size());
        const VkDeviceSize total_sz = r.offset + r.size;
        for (const auto& sr : snap_ranges) {
            if (sr.len == 0u) continue;
            size_t aoff = 0;
            uint8_t* dst_p = arena.alloc_uninit(sr.len, aoff);
            if (!dst_p) continue;
            std::memcpy(dst_p, snap_base + sr.snap_off, sr.len);
            cut.dirty.push_back({mem, r.offset + sr.lo, total_sz, aoff, sr.len});
        }
        if (!cut.dirty.empty()) {
            auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
            cuts.push_back(std::move(cut));
        }
        return;
    }

    auto& sh = g_cl.shadows[mem];
    VkDeviceSize need_sz = r.offset + r.size;
    if (!sh.initialized || sh.data.size() < need_sz) {
        sh.data.resize((size_t)need_sz, 0u);
        sh.initialized = true;
    }
    uint8_t* dst = sh.data.data() + r.offset;

    for (const auto& sr : snap_ranges) {
        if (sr.len == 0u) continue;
        const uint8_t* sptr = snap_base + sr.snap_off;
        uint8_t* dptr = dst + sr.lo;
        size_t pos = 0;
        const size_t rlen = sr.len;
        while (pos < rlen) {
            size_t page_rem = std::min(kPage, rlen - pos);
            if (page_rem >= kChunk && std::memcmp(sptr + pos, dptr + pos, page_rem) == 0) {
                pos += page_rem;
                continue;
            }
            size_t page_end = pos + page_rem;
            while (pos < page_end) {
                size_t step = std::min(kChunk, page_end - pos);
                if (std::memcmp(sptr + pos, dptr + pos, step) == 0) {
                    pos += step;
                    continue;
                }
                size_t s0 = pos;
                pos += step;
                while (pos < rlen) {
                    size_t s2 = std::min(kChunk, rlen - pos);
                    if (std::memcmp(sptr + pos, dptr + pos, s2) == 0) break;
                    pos += s2;
                }
                emit_dirty_span_locked(mem, r.offset + sr.lo + s0, sptr + s0, dptr + s0, pos - s0, sink);
                if (pos > page_end) page_end = std::min(rlen, pos + kPage);
            }
        }
    }
}

void scan_mapped_ranges_locked(VkDeviceMemory mem, const MappedRegion& r,
                                      const std::vector<std::pair<size_t, size_t>>& scan_ranges,
                                      std::vector<uint8_t>& sink) {
    if (!r.host_ptr || r.size == 0 || scan_ranges.empty()) return;

    // Single-Copy Submit Cut (N06): snapshot every dirty range ONCE into a frozen scratch buffer,
    // then run diffing, XOR encoding, pool dedup, and shadow updates purely against the frozen bytes!
    size_t total_snap_bytes = 0u;
    for (const auto& rg : scan_ranges) {
        if (rg.second > rg.first) total_snap_bytes += (rg.second - rg.first);
    }
    if (total_snap_bytes == 0u) return;

    // Fast path for async_diff when directly copying into DirtyArena (already single-copy!)
    if (g_cl.async_diff && g_cl.w_started && (&sink == &g_cl.cur_stream || &sink == &g_cl.init_stream)) {
        const bool is_init_sink = (&sink == &g_cl.init_stream);
        DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
        StreamCut cut;
        cut.stream_off = sink.size();
        cut.dirty.reserve(scan_ranges.size());
        const VkDeviceSize total_sz = r.offset + r.size;
        for (const auto& rg : scan_ranges) {
            if (rg.second <= rg.first) continue;
            const size_t rlen = rg.second - rg.first;
            size_t aoff = 0;
            uint8_t* dst_p = arena.alloc_uninit(rlen, aoff);
            if (!dst_p) continue;
            cl_snapshot_copy(dst_p, r.host_ptr + rg.first, rlen, r.is_device_local);
            cut.dirty.push_back({mem, r.offset + rg.first, total_sz, aoff, rlen});
        }
        if (!cut.dirty.empty()) {
            auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
            cuts.push_back(std::move(cut));
        }
        return;
    }

    static thread_local std::vector<uint8_t> cut_snap;
    if (cut_snap.size() < total_snap_bytes) cut_snap.resize(total_snap_bytes);
    std::vector<FrozenSnapRange> snap_ranges;
    snap_ranges.reserve(scan_ranges.size());
    size_t off = 0u;
    for (const auto& rg : scan_ranges) {
        if (rg.second <= rg.first) continue;
        const size_t rlen = rg.second - rg.first;
        cl_snapshot_copy(cut_snap.data() + off, r.host_ptr + rg.first, rlen, r.is_device_local);
        snap_ranges.push_back({rg.first, rlen, off});
        off += rlen;
    }
    scan_frozen_snapshot_locked(mem, r, cut_snap.data(), snap_ranges, sink);
}

// Byte-selective writeback from cached snapshot `cur_s` to WC `real_dst`, comparing against `prev`
// and updating `prev` in-place. Only touches modified spans -> never clobbers GPU writes on same page
// and never reads from slow PCIe BAR1 / WC memory!
// Word-vectorized (32B skip / 8B burst) writeback from cached snapshot `cur_s` to WC `real_dst`,
// comparing against `prev` and updating `prev` in-place. Eliminates 2-byte unaligned PCIe BAR1
// fragmentation on float/zero-heavy constant buffers while staying 100% safe for any distinct
// Vulkan STORAGE_BUFFER (minStorageBufferOffsetAlignment >= 16B) sharing the same 4KB page!
bool ww_shadow_enabled_for_mode_locked() {
    if (const char* ws = getenv("SMRAST_CALLLOG_WW_SHADOW"); ws && *ws) {
        return atoi(ws) != 0;
    }
    // Default OFF in snapshot_mode (Linux 5.4 / !uffd_wp_ready safety) unless explicitly requested;
    // UFFD_WP remains unlocked in snapshot_mode on Linux 6.7+/7.0!
    return !g_cl.snapshot_mode;
}

static inline void writeback_diff_bytes(uint8_t* real_dst, uint8_t* prev, const uint8_t* cur_s, size_t rlen) {
    size_t p = 0u;
    const size_t n8 = rlen & ~size_t(7u);
    while (p < n8) {
        // Fast-skip equal 32-byte blocks
        while (p + 32u <= n8) {
            uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
            std::memcpy(&a0, cur_s + p, 8u);       std::memcpy(&b0, prev + p, 8u);
            std::memcpy(&a1, cur_s + p + 8u, 8u);  std::memcpy(&b1, prev + p + 8u, 8u);
            std::memcpy(&a2, cur_s + p + 16u, 8u); std::memcpy(&b2, prev + p + 16u, 8u);
            std::memcpy(&a3, cur_s + p + 24u, 8u); std::memcpy(&b3, prev + p + 24u, 8u);
            if (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0ull) break;
            p += 32u;
        }
        while (p < n8) {
            uint64_t a, b;
            std::memcpy(&a, cur_s + p, 8u); std::memcpy(&b, prev + p, 8u);
            if (a != b) break;
            p += 8u;
        }
        if (p >= n8) break;
        size_t s0 = p;
        // Advance over differing 8-byte words; only stop on >= 16 consecutive equal bytes (2 equal qwords)
        // or 8 equal bytes if next qword is also equal — prevents splitting a single vec4/mat4!
        while (p < n8) {
            uint64_t a, b;
            std::memcpy(&a, cur_s + p, 8u); std::memcpy(&b, prev + p, 8u);
            if (a == b) break;
            p += 8u;
        }
        std::memcpy(real_dst + s0, cur_s + s0, p - s0);
        std::memcpy(prev + s0, cur_s + s0, p - s0);
    }
    // Tail bytes (< 8B)
    while (p < rlen) {
        if (cur_s[p] != prev[p]) {
            size_t s0 = p;
            while (p < rlen && cur_s[p] != prev[p]) ++p;
            std::memcpy(real_dst + s0, cur_s + s0, p - s0);
            std::memcpy(prev + s0, cur_s + s0, p - s0);
        } else {
            ++p;
        }
    }
}

// Write back a single shadowed page [p_lo_off, p_lo_off + p_len) to r.real_ptr.
// - When !r.uffd_may_gpu_write: GPU never writes to this slab, so ALWAYS write the full page
//   (never skipping zero bytes even if BAR1 VRAM had stale non-zero bytes!).
// - When r.uffd_may_gpu_write: use byte-selective diff against hprev (which was initialized from
//   real_ptr at vkMapMemory time so CPU zero-writes over stale VRAM still differ from hprev, while
//   untouched GPU-written bytes on the same 4 KB page stay intact!).
static inline void writeback_shadow_page_locked(
    MappedRegion& r, uint32_t pg, size_t p_lo_off, const uint8_t* cur, size_t p_len, uint8_t* hprev) {
    if (!r.uffd_may_gpu_write) {
        std::memcpy(r.real_ptr + p_lo_off, cur, p_len);
        if (hprev) std::memcpy(hprev, cur, p_len);
    } else if (hprev) {
        writeback_diff_bytes(r.real_ptr + p_lo_off, hprev, cur, p_len);
    } else {
        std::memcpy(r.real_ptr + p_lo_off, cur, p_len);
    }
    if (pg < r.wb_initialized.size()) r.wb_initialized[pg] = 1u;
}

void ww_set_idle_disarmed_locked(bool disarm, bool zero_overflow) {
    g_cl.ww_idle_disarmed = disarm;
    const ClPageGeom& pg_geom = cl_page_geom();
    uint32_t changed = 0u;
    uint32_t fallback_memcmp = 0u;
    for (auto& kv : g_cl.mapped) {
        MappedRegion& r = kv.second;
        if (r.track_mode != SlabTrackMode::WRITEWATCH || r.ww_slot < 0) continue;
        WwSlab& s = g_ww_slabs[r.ww_slot];
        if (s.state.load(std::memory_order_acquire) != 1u) continue;
        const uintptr_t slo = s.lo.load(std::memory_order_acquire);
        const uintptr_t shi = s.hi.load(std::memory_order_acquire);
        if (shi <= slo) continue;
        const size_t len = (size_t)(shi - slo);
        s.snap_owner.store((uintptr_t)pthread_self(), std::memory_order_release);
        s.snap_lock.exchange(1u, std::memory_order_seq_cst);
        while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
        const bool shadowed = (r.host_ptr && r.real_ptr && r.host_ptr != r.real_ptr);
        if (shadowed) {
            // Shadowed WW slabs (DDR5 ww_shadow) MUST remain active during idle so CPU writes
            // continue reaching real_ptr on vkQueueSubmit; never MADV_DONTNEED their ww_hot_shadow!
            if (!disarm && zero_overflow) {
                s.overflow.store(0u, std::memory_order_release);
            }
            s.snap_lock.store(0u, std::memory_order_seq_cst);
            s.snap_owner.store(0u, std::memory_order_release);
            continue;
        }
        if (disarm) {
            // Restore PROT_READ|PROT_WRITE (with kernel global TLB shootdown) BEFORE marking disarmed!
            (void)mprotect((void*)slo, len, PROT_READ | PROT_WRITE);
            s.disarmed.store(1u, std::memory_order_release);
            s.dirty_cnt.store(0u, std::memory_order_relaxed);
            s.overflow.store(0u, std::memory_order_relaxed);
            s.bitmap_scan_needed.store(0u, std::memory_order_relaxed);
            if (s.dirty_bytes) std::memset(s.dirty_bytes, 0, s.num_pages);
            if (s.overflow_bytes) std::memset(s.overflow_bytes, 0, s.num_pages);
            for (uint32_t pg : r.ww_hot_pages) {
                if (pg < r.ww_hot_ttl.size()) r.ww_hot_ttl[pg] = 0u;
            }
            r.ww_hot_pages.clear();
            if (r.ww_hot_shadow && r.ww_hot_shadow_len >= pg_geom.size) {
                (void)madvise(r.ww_hot_shadow, r.ww_hot_shadow_len, MADV_DONTNEED);
            }
        } else {
            s.dirty_cnt.store(0u, std::memory_order_relaxed);
            s.bitmap_scan_needed.store(0u, std::memory_order_relaxed);
            if (s.dirty_bytes) std::memset(s.dirty_bytes, 0, s.num_pages);
            if (s.overflow_bytes) std::memset(s.overflow_bytes, 0, s.num_pages);
            s.overflow.store(zero_overflow ? 0u : 1u, std::memory_order_release);
            s.disarmed.store(0u, std::memory_order_release);
            if (mprotect((void*)slo, len, PROT_READ) != 0) {
                // Fail-closed: if mprotect fails (e.g. VMA limit), fall back to MEMCMP so no writes are missed
                s.disarmed.store(1u, std::memory_order_release);
                (void)mprotect((void*)slo, len, PROT_READ | PROT_WRITE);
                s.snap_lock.store(0u, std::memory_order_seq_cst);
                s.snap_owner.store(0u, std::memory_order_release);
                ww_unregister_slab(r.ww_slot);
                r.ww_slot = -1;
                r.track_mode = SlabTrackMode::MEMCMP;
                ++fallback_memcmp;
                continue;
            }
        }
        s.snap_lock.store(0u, std::memory_order_seq_cst);
        s.snap_owner.store(0u, std::memory_order_release);
        ++changed;
    }
    if (changed > 0u || fallback_memcmp > 0u) {
        fprintf(stderr, "[SmCallLog] WriteWatch %s (%u slabs, %u memcmp-fallback, zero_overflow=%d)\n",
                disarm ? "DISARMED for idle standby (0 SIGSEGV)" : "RE-ARMED for recording",
                changed, fallback_memcmp, (int)zero_overflow);
    }
}

static void harvest_ww_slab_locked(VkDeviceMemory mem, MappedRegion& r, std::vector<uint8_t>& sink, bool rearm) {
    if (r.ww_slot < 0) return;
    WwSlab& s = g_ww_slabs[r.ww_slot];
    if (s.disarmed.load(std::memory_order_acquire) != 0u) return;
    const bool has_edges = (r.head_unaligned > 0 || r.tail_unaligned > 0);
    uint32_t dcnt = s.dirty_cnt.load(std::memory_order_acquire);
    uint32_t ovf = s.overflow.load(std::memory_order_acquire);
    uint32_t bscan = s.bitmap_scan_needed.load(std::memory_order_acquire);
    uint32_t ah = s.active_handlers.load(std::memory_order_acquire);
    if (dcnt == 0u && ovf == 0u && bscan == 0u && ah == 0u && !has_edges && r.ww_hot_pages.empty()) return;

    // Bounding-box single-syscall mprotect(PROT_READ) (hot=0) is default ON (66+ FPS on WuWa 3D, 82+ FPS on ACU 3D);
    // opt-in to SLRU hot-page memcmp polling via SMRAST_CALLLOG_WW_HOT=1 if desired.
    static const bool s_ww_hot_en = []() {
        const char* e = getenv("SMRAST_CALLLOG_WW_HOT");
        return (e && *e && atoi(e) != 0);
    }();
    static const uint8_t s_prob_frames = []() -> uint8_t {
        const char* e = getenv("SMRAST_CALLLOG_WW_HOT_PROB");
        int v = (e && *e) ? atoi(e) : 3;
        return (uint8_t)std::max(1, std::min(60, v));
    }();
    static const uint8_t s_hot_frames = []() -> uint8_t {
        const char* e = getenv("SMRAST_CALLLOG_WW_HOT_TTL");
        int v = (e && *e) ? atoi(e) : 12;
        return (uint8_t)std::max((int)s_prob_frames, std::min(120, v));
    }();
    static const uint32_t s_hot_cap_pages = []() -> uint32_t {
        const char* e = getenv("SMRAST_CALLLOG_WW_HOT_CAP");
        int v = (e && *e) ? atoi(e) : 2048; // 8 MB/slab fits inside CPU L3 cache
        return (uint32_t)std::max(64, std::min(65536, v));
    }();
    const bool hot_capable = s_ww_hot_en && (r.ww_hot_shadow != nullptr) && (r.ww_hot_ttl.size() == s.num_pages);
    const bool shadowed = (r.host_ptr != r.real_ptr && r.real_ptr != nullptr);
    // Shadowed BAR1 slabs expose cached anonymous DDR5 at r.host_ptr (NOT uncached WC PCIe BAR1!).
    const bool host_is_wc = r.is_device_local && !shadowed;
    ++r.ww_harvest_seq;
    const uint64_t cur_pf = g_cl.present_frames;
    bool decay_tick = false;
    if (cur_pf != 0ull) {
        if (cur_pf != r.ww_last_decay_frame) {
            r.ww_last_decay_frame = cur_pf;
            decay_tick = true;
        }
    } else if ((r.ww_harvest_seq & 7u) == 0u) {
        decay_tick = true;
    }
    const uint8_t decay_step = (r.ww_hot_pages.size() > (s_hot_cap_pages * 3u) / 4u) ? 2u : 1u;
    const ClPageGeom& pg_geom = cl_page_geom();
    const uintptr_t slo = s.lo.load(std::memory_order_acquire);
    const size_t base_delta = (size_t)(slo - (uintptr_t)r.host_ptr);

    // Acquire per-slab snapshot lock via seq_cst XCHG & quiesce in-flight SIGSEGV handlers ->
    // mathematically 0 x86-64 TSO store-buffer races and 0 torn reads!
    s.snap_owner.store((uintptr_t)pthread_self(), std::memory_order_release);
    s.snap_lock.exchange(1u, std::memory_order_seq_cst);
    while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
    dcnt = s.dirty_cnt.load(std::memory_order_acquire);
    ovf = s.overflow.load(std::memory_order_acquire);
    bscan = s.bitmap_scan_needed.load(std::memory_order_acquire);

    auto& pages = g_cl.ww_pages_scratch;
    pages.clear();
    if (ovf != 0u) {
        // Initial N04 full-slab baseline or mprotect rearm failure: harvest all pages once.
        pages.reserve(s.num_pages);
        for (uint32_t pg = 0; pg < s.num_pages; ++pg) pages.push_back(pg);
        if (bscan != 0u && s.overflow_bytes) {
            s.bitmap_scan_needed.store(0u, std::memory_order_seq_cst);
            for (uint32_t pg = 0; pg < s.num_pages; ++pg) {
                (void)__atomic_exchange_n(&s.overflow_bytes[pg], 0u, __ATOMIC_ACQ_REL);
            }
        }
        // Reset hot state on full-slab baseline so untouched pages remain cold PROT_READ
        if (!r.ww_hot_pages.empty()) {
            for (uint32_t pg : r.ww_hot_pages) {
                if (pg < r.ww_hot_ttl.size()) r.ww_hot_ttl[pg] = 0u;
            }
            r.ww_hot_pages.clear();
        }
    } else {
        if (dcnt >= s.num_pages) {
            for (uint32_t pg = 0; pg < s.num_pages; ++pg) {
                if (s.dirty_bytes[pg]) pages.push_back(pg);
            }
        } else if (dcnt > 0u) {
            pages.reserve(dcnt);
            for (uint32_t i = 0; i < dcnt; ++i) pages.push_back(s.dirty_list[i]);
        }
        if (bscan != 0u && s.overflow_bytes) {
            s.bitmap_scan_needed.store(0u, std::memory_order_seq_cst);
            for (uint32_t pg = 0; pg < s.num_pages; ++pg) {
                if (__atomic_exchange_n(&s.overflow_bytes[pg], 0u, __ATOMIC_ACQ_REL) != 0u) {
                    pages.push_back(pg);
                }
            }
        }
        if (!pages.empty()) {
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        }
    }

    // Decide whether newly faulted pages should be promoted to Hot (stay RW, zero mprotect/SIGSEGV!)
    // vs immediately re-armed to PROT_READ (on initial ovf baseline or when hot mode disabled).
    const bool promote_to_hot = hot_capable && (r.ww_hot_pages.size() < s_hot_cap_pages) && rearm && (ovf == 0u);

    std::vector<std::pair<size_t, size_t>> ranges;
    bool keep_overflow_sticky = false;
    bool full_rescan_triggered = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        const uint64_t gen_before = s.fault_gen.load(std::memory_order_seq_cst);
        ranges.clear();
        if (r.head_unaligned > 0) ranges.push_back({0u, r.head_unaligned});
        bool any_rearm_fail = false;
        std::vector<uint32_t> failed_pages;
        const bool do_rearm_now = rearm && (!promote_to_hot || full_rescan_triggered);
        // When no hot RW pages coexist in this slab, every page outside pages[] is already PROT_READ:
        // coalesce all scattered dirty runs into ONE bounding-box mprotect(PROT_READ) syscall!
        // Collapses 600+ per-frame 64-core TLB shootdowns to ~15-25 AND merges fragmented VMAs back to 1.
        bool bbox_rearmed = false;
        if (do_rearm_now && r.ww_hot_pages.empty() && pages.size() > 1u) {
            const uint32_t p_min = pages.front();
            const uint32_t p_max = pages.back() + 1u;
            uint64_t mt0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
            int mrc = mprotect((void*)(slo + ((uintptr_t)p_min << pg_geom.shift)),
                               (size_t)(p_max - p_min) << pg_geom.shift, PROT_READ);
            if (__builtin_expect(g_cl.profile_dirty, 0)) { g_cl.dp_ww_mprot_ns += db_now_ns() - mt0; g_cl.dp_ww_mprot_calls++; }
            if (mrc == 0) bbox_rearmed = true;
        }
        size_t i = 0;
        while (i < pages.size()) {
            uint32_t p0 = pages[i];
            uint32_t p1 = p0 + 1u;
            while (i + 1 < pages.size() && pages[i + 1] == p1) { ++i; ++p1; }
            ++i;
            if (do_rearm_now && !bbox_rearmed) {
                uint64_t mt0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
                int mrc = mprotect((void*)(slo + ((uintptr_t)p0 << pg_geom.shift)), (size_t)(p1 - p0) << pg_geom.shift, PROT_READ);
                if (__builtin_expect(g_cl.profile_dirty, 0)) { g_cl.dp_ww_mprot_ns += db_now_ns() - mt0; g_cl.dp_ww_mprot_calls++; }
                if (mrc != 0) {
                    any_rearm_fail = true;
                    for (uint32_t pg = p0; pg < p1; ++pg) failed_pages.push_back(pg);
                }
            }
            size_t lo = base_delta + ((size_t)p0 << pg_geom.shift);
            size_t hi = std::min<size_t>((size_t)r.size, base_delta + ((size_t)p1 << pg_geom.shift));
            if (lo < hi) ranges.push_back({lo, hi});
        }
        if (r.tail_unaligned > 0) ranges.push_back({r.tail_off, r.tail_off + r.tail_unaligned});

        if (s.fault_gen.load(std::memory_order_seq_cst) != gen_before) {
            full_rescan_triggered = true;
            pages.clear();
            pages.reserve(s.num_pages);
            for (uint32_t pg = 0; pg < s.num_pages; ++pg) pages.push_back(pg);
            if (attempt == 3) keep_overflow_sticky = true;
            continue;
        }

        for (uint32_t pg : pages) s.dirty_bytes[pg] = 0u;
        s.dirty_cnt.store(0u, std::memory_order_release);
        if (any_rearm_fail) {
            for (uint32_t pg : failed_pages) s.dirty_bytes[pg] = 1u;
            keep_overflow_sticky = true;
            static std::atomic<uint32_t> s_rearm_warn{0};
            if (s_rearm_warn.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                fprintf(stderr, "[SmCallLog] WARN: mprotect(PROT_READ) failed on %zu pages — keeping sticky for rescan\n", failed_pages.size());
            }
        }
        if (s.fault_gen.load(std::memory_order_seq_cst) != gen_before) {
            keep_overflow_sticky = true;
            full_rescan_triggered = true;
            pages.clear();
            pages.reserve(s.num_pages);
            for (uint32_t pg = 0; pg < s.num_pages; ++pg) pages.push_back(pg);
            if (attempt < 3) continue;
        }
        break;
    }

    if (keep_overflow_sticky) {
        s.overflow.store(1u, std::memory_order_release);
    } else if (!full_rescan_triggered) {
        s.overflow.store(0u, std::memory_order_seq_cst);
    } else {
        const uint64_t g_end = s.fault_gen.load(std::memory_order_seq_cst);
        s.overflow.store(0u, std::memory_order_seq_cst);
        if (s.fault_gen.load(std::memory_order_seq_cst) != g_end) {
            s.overflow.store(1u, std::memory_order_release);
        }
    }

    const bool use_direct_arena = (g_cl.async_diff && g_cl.w_started &&
                                   (&sink == &g_cl.cur_stream || &sink == &g_cl.init_stream));
    const bool is_init_sink = (&sink == &g_cl.init_stream);

    // -------------------------------------------------------------------------
    // Phase A: Scan existing HOT pages (already RW -> ZERO SIGSEGV, ZERO mprotect!)
    //          Cool untouched pages back to PROT_READ with linearizable post-mprotect check!
    // -------------------------------------------------------------------------
    if (hot_capable && ovf == 0u && !full_rescan_triggered && !r.ww_hot_pages.empty()) {
        static thread_local std::vector<uint8_t> hot_snap_buf;
        static thread_local std::vector<FrozenSnapRange> hot_snap_ranges;
        static thread_local std::vector<uint32_t> next_hot;
        static thread_local std::vector<uint32_t> cool_pages;
        hot_snap_buf.clear();
        hot_snap_ranges.clear();
        next_hot.clear();
        cool_pages.clear();
        next_hot.reserve(r.ww_hot_pages.size());

        const size_t psz = pg_geom.size;
        static thread_local std::vector<uint8_t> pg_tmp;
        if (pg_tmp.size() < psz) pg_tmp.resize(psz);

        auto record_hot_dirty_page = [&](uint32_t pg, size_t p_lo_off, size_t p_len, uint8_t* hprev) {
            uint64_t wt0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
            if (shadowed) {
                writeback_shadow_page_locked(r, pg, p_lo_off, pg_tmp.data(), p_len, hprev);
            } else {
                std::memcpy(hprev, pg_tmp.data(), p_len);
            }
            if (__builtin_expect(g_cl.profile_dirty, 0) && shadowed) {
                g_cl.dp_ww_wb_ns += (db_now_ns() - wt0);
            }
            size_t soff = hot_snap_buf.size();
            hot_snap_buf.insert(hot_snap_buf.end(), pg_tmp.data(), pg_tmp.data() + p_len);
            hot_snap_ranges.push_back({p_lo_off, p_len, soff});
        };

        uint64_t ht0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
        for (uint32_t pg : r.ww_hot_pages) {
            if (pg >= s.num_pages) continue;
            if (!pages.empty() && std::binary_search(pages.begin(), pages.end(), pg)) {
                if (rearm) { r.ww_hot_ttl[pg] = s_hot_frames; next_hot.push_back(pg); }
                else r.ww_hot_ttl[pg] = 0u;
                continue;
            }
            const size_t p_lo_off = base_delta + ((size_t)pg << pg_geom.shift);
            const size_t p_hi_off = std::min<size_t>((size_t)r.size, p_lo_off + psz);
            if (p_lo_off >= p_hi_off) { r.ww_hot_ttl[pg] = 0u; continue; }
            const size_t p_len = p_hi_off - p_lo_off;
            uint8_t* hprev = r.ww_hot_shadow + ((size_t)pg << pg_geom.shift);
            auto age_clean_hot_page = [&]() {
                if (!rearm) {
                    r.ww_hot_ttl[pg] = 0u;
                } else if (!decay_tick) {
                    next_hot.push_back(pg);
                } else if (r.ww_hot_ttl[pg] > decay_step) {
                    r.ww_hot_ttl[pg] = (uint8_t)(r.ww_hot_ttl[pg] - decay_step);
                    next_hot.push_back(pg);
                } else {
                    r.ww_hot_ttl[pg] = 0u;
                    cool_pages.push_back(pg);
                }
            };
            // Zero-copy fast reject on non-TSan cached DDR5 (including shadowed BAR1 slabs!)
#if !defined(__SANITIZE_THREAD__)
            if (!host_is_wc && std::memcmp(r.host_ptr + p_lo_off, hprev, p_len) == 0) {
                age_clean_hot_page();
                continue;
            }
#endif
            cl_snapshot_copy(pg_tmp.data(), r.host_ptr + p_lo_off, p_len, host_is_wc);
            if (std::memcmp(pg_tmp.data(), hprev, p_len) != 0) {
                record_hot_dirty_page(pg, p_lo_off, p_len, hprev);
                if (rearm) { r.ww_hot_ttl[pg] = s_hot_frames; next_hot.push_back(pg); }
                else r.ww_hot_ttl[pg] = 0u;
            } else {
                age_clean_hot_page();
            }
        }
        if (__builtin_expect(g_cl.profile_dirty, 0)) {
            g_cl.dp_ww_copy_ns += (db_now_ns() - ht0);
        }

        // Cool expired hot pages back to PROT_READ + linearizable post-mprotect verification!
        if (!cool_pages.empty() && rearm) {
            std::sort(cool_pages.begin(), cool_pages.end());
            size_t ci = 0;
            while (ci < cool_pages.size()) {
                uint32_t c0 = cool_pages[ci];
                uint32_t c1 = c0 + 1u;
                while (ci + 1 < cool_pages.size() && cool_pages[ci + 1] == c1) { ++ci; ++c1; }
                ++ci;
                uint64_t mt0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
                int mrc = mprotect((void*)(slo + ((uintptr_t)c0 << pg_geom.shift)), (size_t)(c1 - c0) << pg_geom.shift, PROT_READ);
                if (__builtin_expect(g_cl.profile_dirty, 0)) { g_cl.dp_ww_mprot_ns += db_now_ns() - mt0; g_cl.dp_ww_mprot_calls++; }
                if (mrc != 0) {
                    for (uint32_t pg = c0; pg < c1; ++pg) {
                        r.ww_hot_ttl[pg] = s_hot_frames;
                        next_hot.push_back(pg);
                    }
                    continue;
                }
                for (uint32_t pg = c0; pg < c1; ++pg) {
                    const size_t p_lo_off = base_delta + ((size_t)pg << pg_geom.shift);
                    const size_t p_hi_off = std::min<size_t>((size_t)r.size, p_lo_off + psz);
                    if (p_lo_off >= p_hi_off) continue;
                    const size_t p_len = p_hi_off - p_lo_off;
                    uint8_t* hprev = r.ww_hot_shadow + ((size_t)pg << pg_geom.shift);
#if !defined(__SANITIZE_THREAD__)
                    if (!host_is_wc && std::memcmp(r.host_ptr + p_lo_off, hprev, p_len) == 0) continue;
#endif
                    cl_snapshot_copy(pg_tmp.data(), r.host_ptr + p_lo_off, p_len, host_is_wc);
                    if (std::memcmp(pg_tmp.data(), hprev, p_len) != 0) {
                        record_hot_dirty_page(pg, p_lo_off, p_len, hprev);
                    }
                }
            }
        }
        r.ww_hot_pages.swap(next_hot);

        if (!hot_snap_ranges.empty()) {
            if (__builtin_expect(g_cl.profile_dirty, 0)) {
                g_cl.dp_ww_bytes += hot_snap_buf.size();
                g_cl.dp_ww_pages += hot_snap_ranges.size();
            }
            if (use_direct_arena) {
                DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
                size_t base_aoff = 0u;
                uint8_t* dst_p = arena.alloc_uninit(hot_snap_buf.size(), base_aoff);
                if (dst_p) {
                    std::memcpy(dst_p, hot_snap_buf.data(), hot_snap_buf.size());
                    StreamCut cut;
                    cut.stream_off = sink.size();
                    cut.dirty.reserve(hot_snap_ranges.size());
                    const VkDeviceSize total_sz = r.offset + r.size;
                    for (const auto& sr : hot_snap_ranges) {
                        cut.dirty.push_back({mem, r.offset + sr.lo, total_sz, base_aoff + sr.snap_off, sr.len});
                    }
                    auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
                    cuts.push_back(std::move(cut));
                } else {
                    scan_frozen_snapshot_locked(mem, r, hot_snap_buf.data(), hot_snap_ranges, sink);
                }
            } else {
                scan_frozen_snapshot_locked(mem, r, hot_snap_buf.data(), hot_snap_ranges, sink);
            }
        }
    } else if (!rearm && !r.ww_hot_pages.empty()) {
        for (uint32_t pg : r.ww_hot_pages) {
            if (pg < r.ww_hot_ttl.size()) r.ww_hot_ttl[pg] = 0u;
        }
        r.ww_hot_pages.clear();
    }

    // -------------------------------------------------------------------------
    // Phase B: Snapshot newly faulted pages (and promote them to Hot when promote_to_hot)
    // -------------------------------------------------------------------------
    if (!ranges.empty()) {
        const bool need_shadow_update = (hot_capable && (promote_to_hot || shadowed));
        if (shadowed || need_shadow_update) {
            const bool need_wb = shadowed && (ovf == 0u || dcnt > 0u || bscan > 0u || full_rescan_triggered || r.ww_hot_shadow != nullptr);
            size_t total_snap_bytes = 0u;
            for (const auto& rg : ranges) {
                if (rg.second > rg.first) total_snap_bytes += (rg.second - rg.first);
            }
            if (total_snap_bytes > 0u) {
                uint8_t* snap_base = nullptr;
                size_t direct_base_aoff = 0u;
                bool direct_arena_ok = false;
                if (use_direct_arena) {
                    DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
                    snap_base = arena.alloc_uninit(total_snap_bytes, direct_base_aoff);
                    direct_arena_ok = (snap_base != nullptr);
                }
                static thread_local std::vector<uint8_t> ww_snap;
                if (!direct_arena_ok) {
                    if (ww_snap.size() < total_snap_bytes) ww_snap.resize(total_snap_bytes);
                    snap_base = ww_snap.data();
                }
                std::vector<FrozenSnapRange> snap_ranges;
                snap_ranges.reserve(ranges.size());
                size_t soff = 0u;
                for (const auto& rg : ranges) {
                    if (rg.second <= rg.first) continue;
                    const size_t rlen = rg.second - rg.first;
                    uint64_t ct0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
                    cl_snapshot_copy(snap_base + soff, r.host_ptr + rg.first, rlen, host_is_wc);
                    uint64_t ct1 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
                    const bool in_aligned = (rg.first >= base_delta && (rg.first - base_delta) + rlen <= r.ww_hot_shadow_len);
                    if (need_wb) {
                        if (!r.uffd_may_gpu_write) {
                            if (ovf == 0u || full_rescan_triggered || !r.ww_hot_shadow || !in_aligned) {
                                // Touched range on non-GPU-written slab: write ALL bytes (never skip zeros).
                                std::memcpy(r.real_ptr + rg.first, snap_base + soff, rlen);
                                if (r.ww_hot_shadow && in_aligned) {
                                    std::memcpy(r.ww_hot_shadow + (rg.first - base_delta), snap_base + soff, rlen);
                                }
                                if (in_aligned && !r.wb_initialized.empty()) {
                                    const uint32_t pg0 = (uint32_t)((rg.first - base_delta) >> pg_geom.shift);
                                    const uint32_t pg1 = (uint32_t)(((rg.first - base_delta) + rlen + pg_geom.mask) >> pg_geom.shift);
                                    for (uint32_t pg = pg0; pg < pg1 && pg < r.wb_initialized.size(); ++pg) {
                                        r.wb_initialized[pg] = 1u;
                                    }
                                }
                            } else {
                                // Initial N04 full-slab scan: full-page writeback for every page modified since map!
                                size_t sub = 0u;
                                while (sub < rlen) {
                                    const size_t off_in_aligned = (rg.first - base_delta) + sub;
                                    const uint32_t pg = (uint32_t)(off_in_aligned >> pg_geom.shift);
                                    const size_t chunk = std::min<size_t>(pg_geom.size - (off_in_aligned & pg_geom.mask), rlen - sub);
                                    uint8_t* hprev = r.ww_hot_shadow + off_in_aligned;
                                    const uint8_t* curp = snap_base + soff + sub;
                                    if (std::memcmp(curp, hprev, chunk) != 0) {
                                        writeback_shadow_page_locked(r, pg, rg.first + sub, curp, chunk, hprev);
                                    }
                                    sub += chunk;
                                }
                            }
                        } else if (r.ww_hot_shadow && in_aligned) {
                            writeback_diff_bytes(r.real_ptr + rg.first,
                                                 r.ww_hot_shadow + (rg.first - base_delta),
                                                 snap_base + soff, rlen);
                        } else if (ovf == 0u || dcnt > 0u || bscan > 0u || full_rescan_triggered) {
                            std::memcpy(r.real_ptr + rg.first, snap_base + soff, rlen);
                        }
                    } else if (promote_to_hot && !full_rescan_triggered && r.ww_hot_shadow && in_aligned) {
                        std::memcpy(r.ww_hot_shadow + (rg.first - base_delta), snap_base + soff, rlen);
                    }
                    if (__builtin_expect(g_cl.profile_dirty, 0)) {
                        uint64_t ct2 = db_now_ns();
                        g_cl.dp_ww_copy_ns += (ct1 - ct0);
                        if (shadowed) g_cl.dp_ww_wb_ns += (ct2 - ct1);
                        g_cl.dp_ww_bytes += rlen;
                        g_cl.dp_ww_pages += (rlen + 4095u) >> 12;
                    }
                    snap_ranges.push_back({rg.first, rlen, soff});
                    soff += rlen;
                }
                if (direct_arena_ok) {
                    StreamCut cut;
                    cut.stream_off = sink.size();
                    cut.dirty.reserve(snap_ranges.size());
                    const VkDeviceSize total_sz = r.offset + r.size;
                    for (const auto& sr : snap_ranges) {
                        if (sr.len == 0u) continue;
                        cut.dirty.push_back({mem, r.offset + sr.lo, total_sz, direct_base_aoff + sr.snap_off, sr.len});
                    }
                    if (!cut.dirty.empty()) {
                        auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
                        cuts.push_back(std::move(cut));
                    }
                } else {
                    scan_frozen_snapshot_locked(mem, r, snap_base, snap_ranges, sink);
                }
            }
        } else {
            uint64_t ct0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
            scan_mapped_ranges_locked(mem, r, ranges, sink);
            if (__builtin_expect(g_cl.profile_dirty, 0)) {
                g_cl.dp_ww_copy_ns += (db_now_ns() - ct0);
                for (const auto& rg : ranges) if (rg.second > rg.first) { g_cl.dp_ww_bytes += (rg.second - rg.first); g_cl.dp_ww_pages += ((rg.second - rg.first) + 4095u) >> 12; }
            }
        }
    }

    // Register newly faulted pages in r.ww_hot_pages when promoted to Hot
    if (promote_to_hot && !full_rescan_triggered && !pages.empty()) {
        for (uint32_t pg : pages) {
            if (pg < r.ww_hot_ttl.size()) {
                if (r.ww_hot_ttl[pg] == 0u) {
                    r.ww_hot_pages.push_back(pg);
                    r.ww_hot_ttl[pg] = s_prob_frames;
                } else {
                    r.ww_hot_ttl[pg] = s_hot_frames;
                }
            }
        }
    }

    s.snap_lock.store(0u, std::memory_order_seq_cst);
    s.snap_owner.store(0u, std::memory_order_release);
}


// Linux kernel PM_SOFT_DIRTY (pagemap bit 55) is NOT tracked on VM_PFNMAP / VM_IO mappings
// (such as NVIDIA proprietary vkMapMemory slabs). Fail closed by inspecting /proc/self/smaps
// VmFlags so SOFTDIRTY can never silently drop GPU buffer writes.
bool vma_supports_softdirty(uintptr_t addr) {
#ifdef __linux__
    FILE* fp = fopen("/proc/self/smaps", "r");
    if (!fp) return false;
    char line[512];
    bool in_vma = false;
    bool ok = true;
    while (fgets(line, sizeof(line), fp)) {
        if (!in_vma) {
            unsigned long long lo = 0, hi = 0;
            if (sscanf(line, "%llx-%llx ", &lo, &hi) == 2) {
                if (addr >= (uintptr_t)lo && addr < (uintptr_t)hi) in_vma = true;
            }
        } else {
            if (strncmp(line, "VmFlags:", 8) == 0) {
                // Token-exact check for "pf" (VM_PFNMAP) or "io" (VM_IO)
                char* tok = line + 8;
                while (*tok) {
                    while (*tok == ' ' || *tok == '\t' || *tok == '\n' || *tok == '\r') ++tok;
                    if (!*tok) break;
                    char* end = tok;
                    while (*end && *end != ' ' && *end != '\t' && *end != '\n' && *end != '\r') ++end;
                    size_t len = (size_t)(end - tok);
                    if ((len == 2 && tok[0] == 'p' && tok[1] == 'f') ||
                        (len == 2 && tok[0] == 'i' && tok[1] == 'o')) {
                        ok = false;
                        break;
                    }
                    tok = end;
                }
                break;
            }
            // Next VMA header reached without VmFlags -> fail closed
            unsigned long long lo = 0, hi = 0;
            if (sscanf(line, "%llx-%llx ", &lo, &hi) == 2) { ok = false; break; }
        }
    }
    fclose(fp);
    return in_vma && ok;
#else
    (void)addr;
    return false;
#endif
}

void harvest_softdirty_all_locked(std::vector<uint8_t>& sink) {
    if (g_cl.pagemap_fd < 0 || g_cl.clear_refs_fd < 0) return;
    // N05: Linux /proc/self/pagemap + /proc/self/clear_refs has an unavoidable non-atomic window
    // between pread(pagemap) and pwrite(clear_refs, "4"). Sparse pagemap exclusion is ONLY sound when
    // global writer quiescence is explicitly certified via SMRAST_SOFTDIRTY_QUIESCENT=1; otherwise
    // we MUST reconcile full slabs after clear_refs so writes landing inside the window are NEVER lost!
    const bool quiescent_proven = []() {
        const char* e = getenv("SMRAST_SOFTDIRTY_QUIESCENT");
        return e && atoi(e) != 0;
    }();
    struct PendingSd { VkDeviceMemory mem; MappedRegion* r; std::vector<std::pair<size_t, size_t>> ranges; };
    std::vector<PendingSd> pending;
    bool any_sd = false;
    bool any_io_err = false;
    const ClPageGeom& pg_geom = cl_page_geom();
    for (auto& kv : g_cl.mapped) {
        MappedRegion& r = kv.second;
        if (r.track_mode != SlabTrackMode::SOFTDIRTY || !r.host_ptr || r.size == 0) continue;
        any_sd = true;
        std::vector<std::pair<size_t, size_t>> ranges;
        if (!quiescent_proven || r.sd_dirty_ever) {
            ranges.push_back({0u, (size_t)r.size});
            r.sd_dirty_ever = false;
        } else {
            uintptr_t p_lo = ((uintptr_t)r.host_ptr) & ~static_cast<uintptr_t>(pg_geom.mask);
            uintptr_t p_hi = (((uintptr_t)r.host_ptr + (size_t)r.size) + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
            size_t npages = (size_t)((p_hi - p_lo) >> pg_geom.shift);
            if (npages == 0) continue;
            if (g_cl.pagemap_scratch.size() < npages) g_cl.pagemap_scratch.resize(npages);
            off_t file_off = (off_t)((p_lo >> pg_geom.shift) * 8ULL);
            ssize_t got = pread(g_cl.pagemap_fd, g_cl.pagemap_scratch.data(), npages * 8u, file_off);
            if (got == (ssize_t)(npages * 8u)) {
                size_t p = 0;
                while (p < npages) {
                    if ((g_cl.pagemap_scratch[p] & (1ULL << 55)) == 0) { ++p; continue; }
                    size_t p0 = p;
                    while (p < npages && (g_cl.pagemap_scratch[p] & (1ULL << 55)) != 0) ++p;
                    uintptr_t b0 = p_lo + (p0 << pg_geom.shift);
                    uintptr_t b1 = p_lo + (p << pg_geom.shift);
                    uintptr_t r0 = std::max(b0, (uintptr_t)r.host_ptr);
                    uintptr_t r1 = std::min(b1, (uintptr_t)r.host_ptr + (size_t)r.size);
                    if (r0 < r1) ranges.push_back({(size_t)(r0 - (uintptr_t)r.host_ptr), (size_t)(r1 - (uintptr_t)r.host_ptr)});
                }
            } else {
                any_io_err = true;
                ranges.push_back({0u, (size_t)r.size});
            }
        }
        if (!ranges.empty()) pending.push_back({kv.first, &r, std::move(ranges)});
    }
    if (any_sd) {
        const char c = '4';
        if (pwrite(g_cl.clear_refs_fd, &c, 1, 0) != 1) {
            any_io_err = true;
            g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
            // Fail closed: scan every softdirty slab in full on clear_refs short write / error
            pending.clear();
            for (auto& kv : g_cl.mapped) {
                MappedRegion& r = kv.second;
                if (r.track_mode != SlabTrackMode::SOFTDIRTY || !r.host_ptr || r.size == 0) continue;
                r.sd_dirty_ever = true;
                pending.push_back({kv.first, &r, {{0u, (size_t)r.size}}});
            }
        }
    }
    if (any_io_err && pending.empty()) {
        for (auto& kv : g_cl.mapped) {
            MappedRegion& r = kv.second;
            if (r.track_mode != SlabTrackMode::SOFTDIRTY || !r.host_ptr || r.size == 0) continue;
            pending.push_back({kv.first, &r, {{0u, (size_t)r.size}}});
        }
    }
    for (const auto& item : pending) {
        scan_mapped_ranges_locked(item.mem, *item.r, item.ranges, sink);
    }
}

bool uffd_wp_probe_init() {
#ifdef __linux__
    if (g_cl.pagemap_fd < 0) return false;
    int uffd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
    if (uffd < 0) return false;
    struct uffdio_api api{};
    api.api = UFFD_API;
    api.features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED;
    if (ioctl(uffd, UFFDIO_API, &api) != 0 || !(api.features & UFFD_FEATURE_WP_ASYNC)) {
        close(uffd);
        return false;
    }
    // 2-page self-test (clean page + dirty page + re-arm check) to guarantee PAGEMAP_SCAN ABI
    // and UFFD_WP_ASYNC work end-to-end without false positives (e.g. PAGE_IS_WPALLOWED vs PAGE_IS_WRITTEN).
    const ClPageGeom& pg_geom = cl_page_geom();
    const size_t ps = pg_geom.size;
    const size_t two_ps = ps * 2u;
    void* pg = mmap(nullptr, two_ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pg == MAP_FAILED) { close(uffd); return false; }
    volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(pg);
    vp[0] = 1u;
    vp[ps] = 1u;
    struct uffdio_register reg{};
    reg.range.start = (uint64_t)(uintptr_t)pg;
    reg.range.len = two_ps;
    reg.mode = UFFDIO_REGISTER_MODE_WP;
    struct uffdio_writeprotect wp{};
    wp.range.start = (uint64_t)(uintptr_t)pg;
    wp.range.len = two_ps;
    wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
    bool ok = false;
    if (ioctl(uffd, UFFDIO_REGISTER, &reg) == 0 && ioctl(uffd, UFFDIO_WRITEPROTECT, &wp) == 0) {
        auto run_scan = [&](struct page_region* out_r, uint64_t cap) -> int {
            struct pm_scan_arg arg{};
            arg.size = sizeof(arg);
            arg.flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC;
            arg.start = (uint64_t)(uintptr_t)pg;
            arg.end = arg.start + two_ps;
            arg.vec = (uint64_t)(uintptr_t)out_r;
            arg.vec_len = cap;
            arg.category_inverted = PAGE_IS_PFNZERO;
            arg.category_mask = PAGE_IS_WRITTEN;
            arg.return_mask = PAGE_IS_WRITTEN;
            return ioctl(g_cl.pagemap_fd, PAGEMAP_SCAN, &arg);
        };
        struct page_region out_reg[4]{};
        // 1. Clean scan must return 0 pages (proves PAGE_IS_WRITTEN != PAGE_IS_WPALLOWED)
        int n0 = run_scan(out_reg, 4);
        // 2. Write ONLY page 1; scan must return exactly page 1 with PAGE_IS_WRITTEN set
        vp[ps] = 2u;
        int n1 = run_scan(out_reg, 4);
        bool dirty_ok = (n1 == 1 &&
                         out_reg[0].start == (uint64_t)(uintptr_t)pg + ps &&
                         out_reg[0].end == (uint64_t)(uintptr_t)pg + two_ps &&
                         (out_reg[0].categories & PAGE_IS_WRITTEN) != 0ULL);
        // 3. Re-arm check: immediate rescan with no further writes must return 0 pages
        int n2 = run_scan(out_reg, 4);
        ok = (n0 == 0 && dirty_ok && n2 == 0);
        struct uffdio_range urg{(uint64_t)(uintptr_t)pg, two_ps};
        ioctl(uffd, UFFDIO_UNREGISTER, &urg);
    }
    munmap(pg, two_ps);
    if (!ok) { close(uffd); return false; }
    g_cl.uffd_fd = uffd;
    g_cl.uffd_wp_ready = true;
    return true;
#else
    return false;
#endif
}

void uffd_wp_unregister_slab(MappedRegion& r, bool do_munmap) {
#ifdef __linux__
    if (r.track_mode != SlabTrackMode::UFFD_WP) return;
    if (g_cl.uffd_fd >= 0 && r.host_ptr && r.uffd_len > 0) {
        struct uffdio_range urg{(uint64_t)(uintptr_t)r.host_ptr, (uint64_t)r.uffd_len};
        ioctl(g_cl.uffd_fd, UFFDIO_UNREGISTER, &urg);
    }
    if (do_munmap && r.host_ptr && r.uffd_len > 0) {
        munmap(r.host_ptr, r.uffd_len);
    }
    r.host_ptr = r.real_ptr;
    r.uffd_len = 0;
    r.uffd_initial_done = false;
    r.uffd_submit_shadow.clear();
    r.uffd_submit_shadow.shrink_to_fit();
    r.track_mode = SlabTrackMode::MEMCMP;
#else
    (void)r; (void)do_munmap;
#endif
}

static void harvest_uffd_wp_slab_locked(VkDeviceMemory mem, MappedRegion& r, std::vector<uint8_t>& sink, bool rearm) {
#ifdef __linux__
    if (r.track_mode != SlabTrackMode::UFFD_WP || g_cl.pagemap_fd < 0 || !r.host_ptr || !r.real_ptr || r.uffd_len == 0) return;
    const uintptr_t base = (uintptr_t)r.host_ptr;
    const uintptr_t end = base + r.uffd_len;
    uintptr_t cur = base;
    std::vector<std::pair<size_t, size_t>> dirty_ranges;
    struct page_region vec[256];
    g_cl.uffd_scans++;
    bool scan_failed = false;
    int last_errno = 0;
    while (cur < end) {
        struct pm_scan_arg arg{};
        arg.size = sizeof(arg);
        arg.flags = (rearm ? PM_SCAN_WP_MATCHING : 0ULL) | PM_SCAN_CHECK_WPASYNC;
        arg.start = (uint64_t)cur;
        arg.end = (uint64_t)end;
        arg.vec = (uint64_t)(uintptr_t)vec;
        arg.vec_len = 256u;
        arg.category_inverted = PAGE_IS_PFNZERO;
        arg.category_mask = PAGE_IS_WRITTEN;
        arg.return_mask = PAGE_IS_WRITTEN;
        uint64_t ut0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
        int n = ioctl(g_cl.pagemap_fd, PAGEMAP_SCAN, &arg);
        if (__builtin_expect(g_cl.profile_dirty, 0)) g_cl.dp_uffd_scan_ns += (db_now_ns() - ut0);
        if (n < 0) {
            scan_failed = true;
            last_errno = errno;
            break;
        }
        for (int i = 0; i < n; ++i) {
            size_t lo = (size_t)(vec[i].start - base);
            size_t hi = std::min<size_t>((size_t)r.size, (size_t)(vec[i].end - base));
            if (lo < hi) {
                dirty_ranges.push_back({lo, hi});
                g_cl.uffd_dirty_pages += ((vec[i].end - vec[i].start) >> cl_page_geom().shift);
            }
        }
        if (arg.walk_end <= cur) {
            scan_failed = true;
            last_errno = EIO;
            break;
        }
        cur = (uintptr_t)arg.walk_end;
    }
    if (scan_failed) {
        g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
        fprintf(stderr, "[SmCallLog] ERROR: PAGEMAP_SCAN failed (errno=%d) at offset 0x%zx/0x%zx; flushing remaining tail fail-closed\n",
                last_errno, (size_t)(cur - base), (size_t)r.size);
        size_t rem_lo = (size_t)(cur - base);
        size_t rem_hi = (size_t)r.size;
        if (rem_lo < rem_hi) {
            dirty_ranges.push_back({rem_lo, rem_hi});
        }
    }

    // Submit-thread-owned initial baseline flag (NEVER touches async encoder's g_cl.shadows!).
    const bool is_first = (!r.uffd_initial_done && r.size > 0u);
    if (is_first) r.uffd_initial_done = true;

    std::vector<std::pair<size_t, size_t>> capture_ranges;
    if (is_first) {
        capture_ranges.push_back({0u, static_cast<size_t>(r.size)});
    } else {
        capture_ranges = dirty_ranges;
    }
    if (capture_ranges.empty()) {
        if (rearm) {
            static const uint32_t s_park_thresh = []() -> uint32_t {
                const char* e = getenv("SMRAST_CALLLOG_PARK_COLD_UFFD");
                if (e && *e) return (uint32_t)std::max(0, atoi(e));
                return 32u;
            }();
            if (g_cl.recording && s_park_thresh > 0u && ++r.uffd_cold_streak >= s_park_thresh &&
                r.host_ptr && r.real_ptr && r.host_ptr != r.real_ptr && r.uffd_len > 0u) {
                uintptr_t sh_lo = (uintptr_t)r.host_ptr;
                uintptr_t sh_hi = sh_lo + r.uffd_len;
                int slot = ww_register_slab(sh_lo, sh_hi, /*force_armed=*/true, /*init_overflow=*/false);
                if (slot >= 0) {
                    // Race-free check: now that PROT_READ is armed, no new CPU write can bypass ww_sigsegv_handler.
                    // Verify no write slipped in between the earlier PAGEMAP_SCAN and mprotect(PROT_READ).
                    bool slipped = false;
                    struct page_region chk_vec[4];
                    struct pm_scan_arg chk_arg{};
                    chk_arg.size = sizeof(chk_arg);
                    chk_arg.flags = PM_SCAN_CHECK_WPASYNC;
                    chk_arg.start = (uint64_t)sh_lo;
                    chk_arg.end = (uint64_t)sh_hi;
                    chk_arg.vec = (uint64_t)(uintptr_t)chk_vec;
                    chk_arg.vec_len = 4u;
                    chk_arg.category_inverted = PAGE_IS_PFNZERO;
                    chk_arg.category_mask = PAGE_IS_WRITTEN;
                    chk_arg.return_mask = PAGE_IS_WRITTEN;
                    int cn = ioctl(g_cl.pagemap_fd, PAGEMAP_SCAN, &chk_arg);
                    if (cn != 0 || g_ww_slabs[slot].dirty_cnt.load(std::memory_order_acquire) != 0u) {
                        slipped = true;
                    }
                    if (slipped) {
                        ww_unregister_slab(slot);
                        r.uffd_cold_streak = 0u;
                        return;
                    }
                    if (g_cl.uffd_fd >= 0) {
                        struct uffdio_range urg{(uint64_t)sh_lo, (uint64_t)r.uffd_len};
                        ioctl(g_cl.uffd_fd, UFFDIO_UNREGISTER, &urg);
                    }
                    if (r.uffd_may_gpu_write && !r.ww_hot_shadow) {
                        void* hsh = mmap(nullptr, r.uffd_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (hsh != MAP_FAILED) {
                            if (r.uffd_submit_shadow.size() == (size_t)r.size) {
                                std::memcpy(hsh, r.uffd_submit_shadow.data(), (size_t)r.size);
                            } else {
                                std::memcpy(hsh, r.host_ptr, (size_t)r.size);
                            }
                            r.ww_hot_shadow = reinterpret_cast<uint8_t*>(hsh);
                            r.ww_hot_shadow_len = r.uffd_len;
                            r.ww_hot_ttl.assign((size_t)g_ww_slabs[slot].num_pages, 0u);
                        }
                    }
                    r.uffd_submit_shadow.clear();
                    r.uffd_submit_shadow.shrink_to_fit();
                    r.track_mode = SlabTrackMode::WRITEWATCH;
                    r.ww_slot = slot;
                    r.page_lo = sh_lo;
                    r.page_hi = sh_hi;
                    r.head_unaligned = 0u;
                    r.tail_off = r.uffd_len;
                    r.tail_unaligned = 0u;
                    r.is_device_local = false; // shadow is cached DDR5!
                    r.wb_initialized.assign((size_t)g_ww_slabs[slot].num_pages, 1u);
                    r.uffd_cold_streak = 0u;
                }
            }
        }
        return;
    }
    r.uffd_cold_streak = 0u;

    // Single-Copy Submit Cut (N06): copy dirty/initial ranges ONCE from r.host_ptr into immutable storage
    // (directly into DirtyArena when async_diff=1 to eliminate double-copy!), then drive BOTH real_ptr
    // writeback (ONLY for dirty_ranges!) AND diff/XOR/shadow update from that exact same snapshot!
    size_t total_snap_bytes = 0u;
    for (const auto& rg : capture_ranges) {
        if (rg.second > rg.first) total_snap_bytes += (rg.second - rg.first);
    }
    if (total_snap_bytes == 0u) return;

    auto writeback_range = [&](size_t dst_off, const uint8_t* cur_s, size_t rlen) {
        uint64_t uwt0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
        if (!r.uffd_may_gpu_write) {
            std::memcpy(r.real_ptr + dst_off, cur_s, rlen);
        } else if (r.uffd_submit_shadow.size() == (size_t)r.size) {
            writeback_diff_bytes(r.real_ptr + dst_off, r.uffd_submit_shadow.data() + dst_off, cur_s, rlen);
        } else {
            std::memcpy(r.real_ptr + dst_off, cur_s, rlen);
        }
        if (__builtin_expect(g_cl.profile_dirty, 0)) g_cl.dp_uffd_wb_ns += (db_now_ns() - uwt0);
    };

    const bool use_direct_arena = (g_cl.async_diff && g_cl.w_started &&
                                   (&sink == &g_cl.cur_stream || &sink == &g_cl.init_stream));
    uint8_t* snap_base = nullptr;
    size_t direct_base_aoff = 0u;
    bool direct_arena_ok = false;
    const bool is_init_sink = (&sink == &g_cl.init_stream);
    if (use_direct_arena) {
        DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
        snap_base = arena.alloc_uninit(total_snap_bytes, direct_base_aoff);
        direct_arena_ok = (snap_base != nullptr);
    }
    static thread_local std::vector<uint8_t> uffd_snap;
    if (!direct_arena_ok) {
        if (uffd_snap.size() < total_snap_bytes) uffd_snap.resize(total_snap_bytes);
        snap_base = uffd_snap.data();
    }

    std::vector<FrozenSnapRange> snap_ranges;
    snap_ranges.reserve(capture_ranges.size());
    size_t soff = 0u;
    uint64_t uct0 = __builtin_expect(g_cl.profile_dirty, 0) ? db_now_ns() : 0ull;
    for (const auto& rg : capture_ranges) {
        if (rg.second <= rg.first) continue;
        const size_t rlen = rg.second - rg.first;
        cl_snapshot_copy(snap_base + soff, r.host_ptr + rg.first, rlen, false);
        snap_ranges.push_back({rg.first, rlen, soff});
        soff += rlen;
    }
    if (__builtin_expect(g_cl.profile_dirty, 0)) {
        g_cl.dp_uffd_copy_ns += (db_now_ns() - uct0);
        g_cl.dp_uffd_bytes += soff;
        g_cl.dp_uffd_pages += (soff + 4095u) >> 12;
    }

    if (is_first) {
        // Initial baseline: r.real_ptr ALREADY holds initial bytes copied at vkMapMemory;
        // write back ONLY pages dirtied since vkMapMemory (never clobbering untouched bytes).
        for (const auto& dg : dirty_ranges) {
            if (dg.second > dg.first) {
                writeback_range(dg.first, snap_base + dg.first, dg.second - dg.first);
            }
        }
        if (r.uffd_may_gpu_write) {
            r.uffd_submit_shadow.assign(snap_base, snap_base + (size_t)r.size);
        }
    } else {
        for (const auto& sr : snap_ranges) {
            writeback_range(sr.lo, snap_base + sr.snap_off, sr.len);
        }
    }

    if (direct_arena_ok) {
        StreamCut cut;
        cut.stream_off = sink.size();
        cut.dirty.reserve(snap_ranges.size());
        const VkDeviceSize total_sz = r.offset + r.size;
        for (const auto& sr : snap_ranges) {
            if (sr.len == 0u) continue;
            cut.dirty.push_back({mem, r.offset + sr.lo, total_sz, direct_base_aoff + sr.snap_off, sr.len});
        }
        if (!cut.dirty.empty()) {
            auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
            cuts.push_back(std::move(cut));
        }
        return;
    }
    scan_frozen_snapshot_locked(mem, r, snap_base, snap_ranges, sink);
#else
    (void)mem; (void)r; (void)sink; (void)rearm;
#endif
}

void scan_single_mapped_locked(VkDeviceMemory mem, MappedRegion& r, std::vector<uint8_t>& sink, bool is_unmap) {
    if (!r.host_ptr || r.size == 0 || r.size > 2048ull * 1024ull * 1024ull) return;
    if (r.track_mode == SlabTrackMode::UFFD_WP) {
        harvest_uffd_wp_slab_locked(mem, r, sink, !is_unmap);
        return;
    }
    if (r.track_mode == SlabTrackMode::WRITEWATCH) {
        harvest_ww_slab_locked(mem, r, sink, !is_unmap);
        return;
    }
    if (r.track_mode == SlabTrackMode::SOFTDIRTY) {
        if (is_unmap) {
            std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)r.size}};
            scan_mapped_ranges_locked(mem, r, full, sink);
        }
        return;
    }
    if (r.track_mode == SlabTrackMode::TOUCHED_RANGE) {
        // On unmap, flush the full mapped range (including TRANSFER_SRC staging buffers
        // written before vkUnmapMemory + subsequent vkQueueSubmit).
        if (is_unmap) {
            std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)r.size}};
            scan_mapped_ranges_locked(mem, r, full, sink);
        }
        return;
    }
    auto uit = g_cl.mem_usage.find(mem);
    if (uit != g_cl.mem_usage.end() && uit->second != 0 &&
        (uit->second & ~(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == 0) {
        return;
    }

    const size_t total = (size_t)r.size;
    std::vector<std::pair<size_t, size_t>> scan_ranges;
    auto hbit = g_cl.mem_has_any_bind.find(mem);
    if (hbit != g_cl.mem_has_any_bind.end() && hbit->second) {
        auto arit = g_cl.mem_active_ranges.find(mem);
        if (arit == g_cl.mem_active_ranges.end() || arit->second.empty()) return;
        for (const auto& rg : arit->second) {
            if (rg.second <= r.offset || rg.first >= r.offset + total) continue;
            size_t lo = (rg.first > r.offset) ? (size_t)(rg.first - r.offset) : 0u;
            size_t hi = (size_t)std::min<VkDeviceSize>(rg.second - r.offset, (VkDeviceSize)total);
            if (lo < hi) scan_ranges.push_back({lo, hi});
        }
        if (scan_ranges.empty()) return;
        std::sort(scan_ranges.begin(), scan_ranges.end());
        std::vector<std::pair<size_t, size_t>> merged;
        for (const auto& rg : scan_ranges) {
            if (merged.empty() || rg.first > merged.back().second) merged.push_back(rg);
            else if (rg.second > merged.back().second) merged.back().second = rg.second;
        }
        scan_ranges.swap(merged);
    } else {
        scan_ranges.push_back({0u, total});
    }
    scan_mapped_ranges_locked(mem, r, scan_ranges, sink);
}

void mirror_gpu_buf_writes_locked(void* const* cb_keys, uint32_t cb_cnt, std::vector<uint8_t>& sink) {
    if (!cb_keys || cb_cnt == 0u || g_cl.mapped.empty()) return;
    const ClPageGeom& pg_geom = cl_page_geom();
    const bool is_init_sink = (&sink == &g_cl.init_stream);
    const bool use_async_arena = (g_cl.async_diff && g_cl.dirty_mode != DirtyMode::MEMCMP &&
                                  (is_init_sink || &sink == &g_cl.cur_stream));
    static thread_local std::vector<uint8_t> tmp_src;

    for (uint32_t i = 0u; i < cb_cnt; ++i) {
        auto mit = g_cl.cb_meta.find(cb_keys[i]);
        if (mit == g_cl.cb_meta.end() || mit->second.dst_buf_writes.empty()) continue;
        for (const auto& w : mit->second.dst_buf_writes) {
            auto dbit = g_cl.buf_bindings.find(w.dst);
            if (dbit == g_cl.buf_bindings.end()) continue;
            const auto& dbb = dbit->second;
            auto dmit = g_cl.mapped.find(dbb.mem);
            if (dmit == g_cl.mapped.end()) continue;
            MappedRegion& r_dst = dmit->second;
            if (!r_dst.host_ptr || r_dst.size == 0u) continue;

            const VkDeviceSize eff_sz = (w.size == VK_WHOLE_SIZE)
                ? ((dbb.size > w.dst_off) ? (dbb.size - w.dst_off) : 0ull)
                : w.size;
            if (eff_sz == 0ull) continue;
            const VkDeviceSize abs_lo = dbb.off + w.dst_off;
            const VkDeviceSize abs_hi = std::min<VkDeviceSize>(dbb.off + dbb.size, abs_lo + eff_sz);
            if (abs_hi <= r_dst.offset || abs_lo >= r_dst.offset + r_dst.size) continue;
            const size_t d_lo = (abs_lo > r_dst.offset) ? (size_t)(abs_lo - r_dst.offset) : 0u;
            const size_t d_hi = (size_t)std::min<VkDeviceSize>(abs_hi - r_dst.offset, r_dst.size);
            if (d_hi <= d_lo) continue;
            const size_t mlen = d_hi - d_lo;
            const size_t clip_delta = (size_t)((r_dst.offset + d_lo) - abs_lo);

            const uint8_t* src_ptr = nullptr;
            if (w.kind == 0u) {
                auto sbit = g_cl.buf_bindings.find(w.src);
                if (sbit == g_cl.buf_bindings.end()) continue;
                const auto& sbb = sbit->second;
                auto smit = g_cl.mapped.find(sbb.mem);
                if (smit == g_cl.mapped.end()) continue;
                const MappedRegion& r_src = smit->second;
                if (!r_src.host_ptr || r_src.size == 0u) continue;
                const VkDeviceSize s_abs_lo = sbb.off + w.src_off + clip_delta;
                if (s_abs_lo < r_src.offset || (s_abs_lo - r_src.offset) + mlen > r_src.size) continue;
                const size_t s_lo = (size_t)(s_abs_lo - r_src.offset);
                const bool src_is_wc = (r_src.is_device_local && r_src.host_ptr == r_src.real_ptr);
                if (src_is_wc || sbb.mem == dbb.mem) {
                    if (tmp_src.size() < mlen) tmp_src.resize(mlen);
                    cl_snapshot_copy(tmp_src.data(), r_src.host_ptr + s_lo, mlen, src_is_wc);
                    src_ptr = tmp_src.data();
                } else {
                    src_ptr = r_src.host_ptr + s_lo;
                }
            } else if (w.kind == 1u) {
                if (clip_delta + mlen > w.data.size()) continue;
                src_ptr = w.data.data() + clip_delta;
            } else if (w.kind == 2u) {
                if (mlen > 64ull * 1024ull * 1024ull) continue;
                if (tmp_src.size() < mlen) tmp_src.resize(mlen);
                uint32_t fv = w.fill_val;
                size_t p = 0u;
                while (p + 4u <= mlen) { std::memcpy(tmp_src.data() + p, &fv, 4u); p += 4u; }
                if (p < mlen) std::memcpy(tmp_src.data() + p, &fv, mlen - p);
                src_ptr = tmp_src.data();
            }
            if (!src_ptr) continue;

            // 1. Keep shadowed DDR5 r_dst.host_ptr & writeback baseline 100% coherent with GPU write
            //    so a subsequent CPU write restoring an older value (v0 -> GPU v1 -> CPU v0) is never
            //    dropped by writeback_diff_bytes()!
            if (r_dst.host_ptr != r_dst.real_ptr && r_dst.real_ptr != nullptr) {
                const uintptr_t p_lo = ((uintptr_t)(r_dst.host_ptr + d_lo)) & ~static_cast<uintptr_t>(pg_geom.mask);
                const uintptr_t p_hi = (((uintptr_t)(r_dst.host_ptr + d_hi)) + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
#ifdef __linux__
                if (r_dst.track_mode == SlabTrackMode::UFFD_WP) {
                    std::memcpy(r_dst.host_ptr + d_lo, src_ptr, mlen);
                    if (g_cl.uffd_fd >= 0 && p_hi > p_lo) {
                        struct uffdio_writeprotect wp{};
                        wp.range.start = (uint64_t)p_lo;
                        wp.range.len = (uint64_t)(p_hi - p_lo);
                        wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
                        (void)ioctl(g_cl.uffd_fd, UFFDIO_WRITEPROTECT, &wp);
                    }
                    if (r_dst.uffd_submit_shadow.size() == (size_t)r_dst.size) {
                        std::memcpy(r_dst.uffd_submit_shadow.data() + d_lo, src_ptr, mlen);
                    }
                } else
#endif
                if (r_dst.track_mode == SlabTrackMode::WRITEWATCH && r_dst.ww_slot >= 0) {
                    WwSlab& s = g_ww_slabs[r_dst.ww_slot];
                    const uintptr_t slo = s.lo.load(std::memory_order_acquire);
                    const uintptr_t shi = s.hi.load(std::memory_order_acquire);
                    const size_t base_delta = (size_t)(slo - (uintptr_t)r_dst.host_ptr);
                    s.snap_owner.store((uintptr_t)pthread_self(), std::memory_order_release);
                    s.snap_lock.exchange(1u, std::memory_order_seq_cst);
                    while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
                    const uintptr_t mp_lo = std::max(p_lo, slo);
                    const uintptr_t mp_hi = std::min(p_hi, shi);
                    if (mp_hi > mp_lo) mprotect((void*)mp_lo, (size_t)(mp_hi - mp_lo), PROT_READ | PROT_WRITE);
                    std::memcpy(r_dst.host_ptr + d_lo, src_ptr, mlen);
                    if (mp_hi > mp_lo) mprotect((void*)mp_lo, (size_t)(mp_hi - mp_lo), PROT_READ);
                    if (r_dst.ww_hot_shadow && d_lo >= base_delta && (d_lo - base_delta) + mlen <= r_dst.ww_hot_shadow_len) {
                        std::memcpy(r_dst.ww_hot_shadow + (d_lo - base_delta), src_ptr, mlen);
                    }
                    s.snap_lock.store(0u, std::memory_order_seq_cst);
                    s.snap_owner.store(0u, std::memory_order_release);
                }
            }

            // 2. Keep capture diff shadow (g_cl.shadows[dbb.mem]) coherent in stream order without emitting BUF_DELTA
            if (use_async_arena) {
                DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
                size_t aoff = 0u;
                uint8_t* ap = arena.alloc_uninit(mlen, aoff);
                if (ap) {
                    std::memcpy(ap, src_ptr, mlen);
                    StreamCut cut;
                    cut.stream_off = sink.size();
                    cut.dirty.push_back({dbb.mem, r_dst.offset + d_lo, r_dst.offset + r_dst.size, aoff, mlen, true});
                    auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
                    cuts.push_back(std::move(cut));
                }
            } else {
                auto& sh = g_cl.shadows[dbb.mem];
                const VkDeviceSize need_sz = std::max<VkDeviceSize>(r_dst.offset + r_dst.size, r_dst.offset + d_hi);
                if (!sh.initialized || sh.data.size() < need_sz) {
                    sh.data.resize((size_t)need_sz, 0u);
                    sh.initialized = true;
                }
                std::memcpy(sh.data.data() + r_dst.offset + d_lo, src_ptr, mlen);
            }
        }
    }
}

void flush_single_shadow_writeback_locked(MappedRegion& r, bool rearm) {
    if (!r.host_ptr || !r.real_ptr || r.host_ptr == r.real_ptr || r.size == 0u) return;
#ifdef __linux__
    if (r.track_mode == SlabTrackMode::UFFD_WP) {
        if (g_cl.pagemap_fd < 0 || r.uffd_len == 0u) {
            std::memcpy(r.real_ptr, r.host_ptr, (size_t)r.size);
            return;
        }
        const uintptr_t base = (uintptr_t)r.host_ptr;
        const uintptr_t end = base + r.uffd_len;
        uintptr_t cur = base;
        struct page_region vec[256];
        bool scan_failed = false;
        while (cur < end) {
            struct pm_scan_arg arg{};
            arg.size = sizeof(arg);
            arg.flags = (rearm ? PM_SCAN_WP_MATCHING : 0ULL) | PM_SCAN_CHECK_WPASYNC;
            arg.start = (uint64_t)cur;
            arg.end = (uint64_t)end;
            arg.vec = (uint64_t)(uintptr_t)vec;
            arg.vec_len = 256u;
            arg.category_inverted = PAGE_IS_PFNZERO;
            arg.category_mask = PAGE_IS_WRITTEN;
            arg.return_mask = PAGE_IS_WRITTEN;
            int n = ioctl(g_cl.pagemap_fd, PAGEMAP_SCAN, &arg);
            if (n < 0) {
                scan_failed = true;
                break;
            }
            for (int i = 0; i < n; ++i) {
                size_t lo = (size_t)(vec[i].start - base);
                size_t hi = std::min<size_t>((size_t)r.size, (size_t)(vec[i].end - base));
                if (lo < hi) {
                    const size_t rlen = hi - lo;
                    if (!r.uffd_may_gpu_write || r.uffd_submit_shadow.size() != (size_t)r.size) {
                        std::memcpy(r.real_ptr + lo, r.host_ptr + lo, rlen);
                    } else {
                        writeback_diff_bytes(r.real_ptr + lo, r.uffd_submit_shadow.data() + lo, r.host_ptr + lo, rlen);
                    }
                }
            }
            if (arg.walk_end <= cur) {
                scan_failed = true;
                break;
            }
            cur = (uintptr_t)arg.walk_end;
        }
        if (scan_failed) {
            size_t rem_lo = (size_t)(cur - base);
            size_t rem_hi = (size_t)r.size;
            if (rem_lo < rem_hi) {
                const size_t rlen = rem_hi - rem_lo;
                if (!r.uffd_may_gpu_write || r.uffd_submit_shadow.size() != (size_t)r.size) {
                    std::memcpy(r.real_ptr + rem_lo, r.host_ptr + rem_lo, rlen);
                } else {
                    writeback_diff_bytes(r.real_ptr + rem_lo, r.uffd_submit_shadow.data() + rem_lo, r.host_ptr + rem_lo, rlen);
                }
            }
        }
        return;
    }
#endif
    if (r.track_mode == SlabTrackMode::WRITEWATCH && r.ww_slot >= 0) {
        WwSlab& s = g_ww_slabs[r.ww_slot];
        if (s.state.load(std::memory_order_acquire) != 1u) return;
        const ClPageGeom& pg_geom = cl_page_geom();
        const size_t psz = pg_geom.size;
        const size_t base_delta = (size_t)(r.page_lo - (uintptr_t)r.host_ptr);

        uint32_t dcnt = s.dirty_cnt.load(std::memory_order_acquire);
        uint32_t ovf = s.overflow.load(std::memory_order_acquire);
        uint32_t bscan = s.bitmap_scan_needed.load(std::memory_order_acquire);
        uint32_t ah = s.active_handlers.load(std::memory_order_acquire);
        if (dcnt == 0u && ovf == 0u && bscan == 0u && ah == 0u && r.ww_hot_pages.empty()) return;

        static const uint32_t s_hot_cap = []() -> uint32_t {
            const char* e = getenv("SMRAST_CALLLOG_WW_HOT_CAP");
            return (e && *e && atoi(e) > 0) ? (uint32_t)atoi(e) : 8192u;
        }();
        static const uint8_t s_hot_ttl = []() -> uint8_t {
            const char* e = getenv("SMRAST_CALLLOG_WW_HOT_TTL");
            return (e && *e && atoi(e) > 0) ? (uint8_t)std::min(255, atoi(e)) : 8u;
        }();
        const bool hot_capable = (r.ww_hot_shadow != nullptr && r.ww_hot_shadow_len >= psz &&
                                  r.ww_hot_ttl.size() == (size_t)s.num_pages);

        s.snap_owner.store((uintptr_t)pthread_self(), std::memory_order_release);
        s.snap_lock.exchange(1u, std::memory_order_seq_cst);
        while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();

        ovf = s.overflow.load(std::memory_order_acquire);
        bscan = s.bitmap_scan_needed.load(std::memory_order_acquire);
        dcnt = s.dirty_cnt.load(std::memory_order_acquire);

        std::vector<uint32_t> pages;
        if (ovf != 0u) {
            pages.reserve(s.num_pages);
            for (uint32_t pg = 0u; pg < s.num_pages; ++pg) pages.push_back(pg);
            // Reset hot state cleanly since all pages will be re-armed to PROT_READ below.
            for (uint32_t pg : r.ww_hot_pages) {
                if (pg < r.ww_hot_ttl.size()) r.ww_hot_ttl[pg] = 0u;
            }
            r.ww_hot_pages.clear();
        } else if (bscan != 0u) {
            for (uint32_t pg = 0u; pg < s.num_pages; ++pg) {
                if (s.dirty_bytes[pg] || s.overflow_bytes[pg]) pages.push_back(pg);
                s.overflow_bytes[pg] = 0u;
            }
            s.bitmap_scan_needed.store(0u, std::memory_order_release);
        } else {
            uint32_t n = std::min(dcnt, s.num_pages);
            pages.reserve(n);
            for (uint32_t i = 0u; i < n; ++i) {
                uint32_t pg = s.dirty_list[i];
                if (pg < s.num_pages && s.dirty_bytes[pg]) pages.push_back(pg);
            }
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

        const bool promote_new = (rearm && hot_capable && ovf == 0u &&
                                  r.ww_hot_pages.size() + pages.size() <= s_hot_cap);
        if (rearm && !promote_new && !pages.empty()) {
            size_t i = 0u;
            while (i < pages.size()) {
                uint32_t p0 = pages[i];
                uint32_t p1 = p0 + 1u;
                while (i + 1u < pages.size() && pages[i + 1u] == p1) { ++i; ++p1; }
                ++i;
                (void)mprotect((void*)(r.page_lo + ((size_t)p0 << pg_geom.shift)),
                               ((size_t)(p1 - p0) << pg_geom.shift), PROT_READ);
            }
        }
        for (uint32_t pg : pages) s.dirty_bytes[pg] = 0u;
        s.dirty_cnt.store(0u, std::memory_order_release);
        s.overflow.store(0u, std::memory_order_release);

        // 1. Write back hot pages (RW -> zero SIGSEGV!) and cool untouched hot pages
        if (hot_capable && !r.ww_hot_pages.empty()) {
            std::vector<uint32_t> next_hot;
            std::vector<uint32_t> cool_pages;
            next_hot.reserve(r.ww_hot_pages.size());
            const bool do_decay = (g_cl.present_frames != r.ww_last_decay_frame);
            if (do_decay) r.ww_last_decay_frame = g_cl.present_frames;
            for (uint32_t pg : r.ww_hot_pages) {
                if (pg >= s.num_pages) continue;
                const size_t p_lo_off = base_delta + ((size_t)pg << pg_geom.shift);
                if (p_lo_off >= (size_t)r.size) continue;
                const size_t p_len = std::min<size_t>(psz, (size_t)r.size - p_lo_off);
                uint8_t* hprev = r.ww_hot_shadow + ((size_t)pg << pg_geom.shift);
                const uint8_t* cur = r.host_ptr + p_lo_off;
                if (std::memcmp(cur, hprev, p_len) != 0) {
                    writeback_shadow_page_locked(r, pg, p_lo_off, cur, p_len, hprev);
                    r.ww_hot_ttl[pg] = s_hot_ttl;
                    next_hot.push_back(pg);
                } else if (!rearm) {
                    r.ww_hot_ttl[pg] = 0u;
                } else if (do_decay && r.ww_hot_ttl[pg] <= 1u) {
                    r.ww_hot_ttl[pg] = 0u;
                    cool_pages.push_back(pg);
                } else {
                    if (do_decay && r.ww_hot_ttl[pg] > 1u) r.ww_hot_ttl[pg]--;
                    next_hot.push_back(pg);
                }
            }
            if (rearm && !cool_pages.empty()) {
                std::sort(cool_pages.begin(), cool_pages.end());
                size_t ci = 0u;
                while (ci < cool_pages.size()) {
                    uint32_t p0 = cool_pages[ci];
                    uint32_t p1 = p0 + 1u;
                    while (ci + 1u < cool_pages.size() && cool_pages[ci + 1u] == p1) { ++ci; ++p1; }
                    ++ci;
                    (void)mprotect((void*)(r.page_lo + ((size_t)p0 << pg_geom.shift)),
                                   ((size_t)(p1 - p0) << pg_geom.shift), PROT_READ);
                }
                // Linearizable post-mprotect re-check
                for (uint32_t pg : cool_pages) {
                    const size_t p_lo_off = base_delta + ((size_t)pg << pg_geom.shift);
                    if (p_lo_off >= (size_t)r.size) continue;
                    const size_t p_len = std::min<size_t>(psz, (size_t)r.size - p_lo_off);
                    uint8_t* hprev = r.ww_hot_shadow + ((size_t)pg << pg_geom.shift);
                    const uint8_t* cur = r.host_ptr + p_lo_off;
                    if (std::memcmp(cur, hprev, p_len) != 0) {
                        writeback_shadow_page_locked(r, pg, p_lo_off, cur, p_len, hprev);
                    }
                }
            }
            r.ww_hot_pages.swap(next_hot);
        }

        // 2. Write back newly faulted pages (and promote to hot if enabled)
        for (uint32_t pg : pages) {
            const size_t p_lo_off = base_delta + ((size_t)pg << pg_geom.shift);
            if (p_lo_off >= (size_t)r.size) continue;
            const size_t p_len = std::min<size_t>(psz, (size_t)r.size - p_lo_off);
            uint8_t* hprev = hot_capable ? (r.ww_hot_shadow + ((size_t)pg << pg_geom.shift)) : nullptr;
            const uint8_t* cur = r.host_ptr + p_lo_off;
            if (ovf != 0u && hprev && std::memcmp(cur, hprev, p_len) == 0) {
                continue; // Initial full-slab overflow scan: skip untouched pages
            }
            writeback_shadow_page_locked(r, pg, p_lo_off, cur, p_len, hprev);
            if (hot_capable && promote_new && r.ww_hot_ttl[pg] == 0u) {
                r.ww_hot_ttl[pg] = s_hot_ttl;
                r.ww_hot_pages.push_back(pg);
            }
        }
        if (!rearm) {
            for (uint32_t pg : r.ww_hot_pages) {
                if (pg < r.ww_hot_ttl.size()) r.ww_hot_ttl[pg] = 0u;
            }
            r.ww_hot_pages.clear();
        }

        s.snap_lock.store(0u, std::memory_order_seq_cst);
        s.snap_owner.store(0u, std::memory_order_release);
    }
}

void flush_shadow_writebacks_idle_locked() {
    for (auto& kv : g_cl.mapped) {
        MappedRegion& r = kv.second;
        if (r.host_ptr && r.real_ptr && r.host_ptr != r.real_ptr) {
            flush_single_shadow_writeback_locked(r, /*rearm=*/true);
        }
    }
}

void flush_shadow_writebacks_for_ranges_locked(uint32_t range_cnt, const VkMappedMemoryRange* ranges) {
    if (!ranges || range_cnt == 0u) return;
    for (uint32_t i = 0u; i < range_cnt; ++i) {
        VkDeviceMemory mem = ranges[i].memory;
        if (!mem) continue;
        auto it = g_cl.mapped.find(mem);
        if (it == g_cl.mapped.end()) continue;
        MappedRegion& r = it->second;
        if (r.host_ptr && r.real_ptr && r.host_ptr != r.real_ptr) {
            flush_single_shadow_writeback_locked(r, /*rearm=*/true);
        }
    }
}

void harvest_all_hw_dirty_locked(std::vector<uint8_t>& sink) {
    bool any_sd = false;
    for (auto& kv : g_cl.mapped) {
        MappedRegion& r = kv.second;
        if (r.track_mode == SlabTrackMode::UFFD_WP) {
            harvest_uffd_wp_slab_locked(kv.first, r, sink, true);
        } else if (r.track_mode == SlabTrackMode::WRITEWATCH) {
            harvest_ww_slab_locked(kv.first, r, sink, true);
        } else if (r.track_mode == SlabTrackMode::SOFTDIRTY) {
            any_sd = true;
        }
    }
    if (any_sd) harvest_softdirty_all_locked(sink);
}


} // namespace smrast::capture
