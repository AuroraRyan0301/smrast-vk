#include "smrast_trace_compiler.h"

#include <algorithm>
#include <cstring>

namespace {

inline void push_u8(std::vector<uint8_t>& out, uint8_t v) {
    out.push_back(v);
}

inline void push_u16(std::vector<uint8_t>& out, uint16_t v) {
    const size_t off = out.size();
    out.resize(off + 2);
    std::memcpy(out.data() + off, &v, 2);
}

inline void push_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t off = out.size();
    out.resize(off + 4);
    std::memcpy(out.data() + off, &v, 4);
}

inline void push_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t off = out.size();
    out.resize(off + 8);
    std::memcpy(out.data() + off, &v, 8);
}

inline uint64_t make_handle_key(uint8_t kind, uint64_t id) {
    return (static_cast<uint64_t>(kind) << 56) ^ (id * 0x9E3779B97F4A7C15ull) ^ (id >> 7);
}

} // namespace

// ============================================================================
// Pass 1: SmWriteCoalescer
// ============================================================================

void SmWriteCoalescer::on_alloc_mem(uint64_t mem_id, uint64_t size_bytes) {
    auto& sh = mems_[mem_id];
    sh.alloc_size = size_bytes;
    sh.untracked_external = false;
    sh.committed.clear();
    sh.staging.clear();
    sh.known_valid.clear();
    sh.valid_tag = 1u;
    sh.has_valid_since_inv = false;
    sh.in_valid_gpu_list = false;
    sh.dirty_ivs.clear();
    sh.is_dirty = false;
}

void SmWriteCoalescer::on_free_mem(uint64_t mem_id) {
    gpu_writable_mems_.erase(mem_id);
    auto it = mems_.find(mem_id);
    if (it != mems_.end()) {
        if (it->second.is_dirty) {
            dirty_mems_.erase(std::remove(dirty_mems_.begin(), dirty_mems_.end(), mem_id), dirty_mems_.end());
        }
        mems_.erase(it);
    }
}

void SmWriteCoalescer::mark_has_valid(uint64_t mem_id, MemShadow& sh) {
    sh.has_valid_since_inv = true;
    if (!sh.in_valid_gpu_list && gpu_writable_mems_.count(mem_id) != 0u) {
        sh.in_valid_gpu_list = true;
        valid_gpu_mems_.push_back(mem_id);
    }
}

void SmWriteCoalescer::mark_gpu_writable(uint64_t mem_id) {
    if (!gpu_writable_mems_.insert(mem_id).second) return;
    auto it = mems_.find(mem_id);
    if (it != mems_.end() && it->second.has_valid_since_inv && !it->second.in_valid_gpu_list) {
        it->second.in_valid_gpu_list = true;
        valid_gpu_mems_.push_back(mem_id);
    }
}

void SmWriteCoalescer::record_write(uint64_t mem_id, uint64_t off, const uint8_t* data, size_t len, bool is_xor) {
    if (!data || len == 0) return;
    if (len > static_cast<size_t>(UINT64_MAX - off)) return; // checked arithmetic: reject u64 wrap
    stat_input_writes++;
    if (is_xor) stat_input_xor_writes++;
    stat_input_bytes += len;

    auto ins = mems_.emplace(mem_id, MemShadow{});
    auto& sh = ins.first->second;
    if (ins.second && default_untracked_external_) sh.untracked_external = true;
    const uint64_t end = off + static_cast<uint64_t>(len);
    if (sh.alloc_size > 0 && end > sh.alloc_size) {
        if (off >= sh.alloc_size) return;
        len = static_cast<size_t>(sh.alloc_size - off);
    }
    const uint64_t clamped_end = off + static_cast<uint64_t>(len);
    if (sh.staging.size() < clamped_end) {
        sh.staging.resize(static_cast<size_t>(clamped_end), 0u);
        sh.committed.resize(static_cast<size_t>(clamped_end), 0u);
        const uint8_t init_valid = sh.untracked_external ? 0u : sh.valid_tag;
        sh.known_valid.resize(static_cast<size_t>(clamped_end), init_valid);
        if (!sh.untracked_external) mark_has_valid(mem_id, sh);
    }

    uint8_t* dst = sh.staging.data() + off;
    if (is_xor) {
        size_t k = 0;
        for (; k + 8 <= len; k += 8) {
            uint64_t a, b;
            std::memcpy(&a, dst + k, 8);
            std::memcpy(&b, data + k, 8);
            a ^= b;
            std::memcpy(dst + k, &a, 8);
        }
        for (; k < len; ++k) dst[k] ^= data[k];
    } else {
        std::memcpy(dst, data, len);
    }

    sh.dirty_ivs.push_back({off, clamped_end});
    if (!sh.is_dirty) {
        sh.is_dirty = true;
        dirty_mems_.push_back(mem_id);
    }
}

void SmWriteCoalescer::apply_external_committed_write(uint64_t mem_id, uint64_t off, const uint8_t* data, size_t len) {
    if (!data || len == 0) return;
    if (len > static_cast<size_t>(UINT64_MAX - off)) return;
    auto ins = mems_.emplace(mem_id, MemShadow{});
    auto& sh = ins.first->second;
    if (ins.second && default_untracked_external_) sh.untracked_external = true;
    const uint64_t end = off + static_cast<uint64_t>(len);
    if (sh.alloc_size > 0 && end > sh.alloc_size) {
        if (off >= sh.alloc_size) return;
        len = static_cast<size_t>(sh.alloc_size - off);
    }
    const uint64_t clamped_end = off + static_cast<uint64_t>(len);
    if (sh.staging.size() < clamped_end) {
        sh.staging.resize(static_cast<size_t>(clamped_end), 0u);
        sh.committed.resize(static_cast<size_t>(clamped_end), 0u);
        const uint8_t init_valid = sh.untracked_external ? 0u : sh.valid_tag;
        sh.known_valid.resize(static_cast<size_t>(clamped_end), init_valid);
    }
    std::memcpy(sh.committed.data() + off, data, len);
    std::memcpy(sh.staging.data() + off, data, len);
    std::memset(sh.known_valid.data() + off, sh.valid_tag, len);
    mark_has_valid(mem_id, sh);
}

void SmWriteCoalescer::invalidate_gpu_write(uint64_t mem_id, uint64_t off, uint64_t len) {
    if (len == 0) return;
    auto it = mems_.find(mem_id);
    if (it == mems_.end()) return;
    MemShadow& sh = it->second;
    if (sh.known_valid.empty() || off >= sh.known_valid.size()) return;
    const uint64_t avail = static_cast<uint64_t>(sh.known_valid.size()) - off;
    const size_t n = static_cast<size_t>(std::min<uint64_t>(len, avail));
    std::memset(sh.known_valid.data() + off, 0u, n);
}

void SmWriteCoalescer::invalidate_all_gpu_writes(uint64_t mem_id) {
    auto it = mems_.find(mem_id);
    if (it == mems_.end()) return;
    MemShadow& sh = it->second;
    if (sh.known_valid.empty() || !sh.has_valid_since_inv) return;
    if (sh.valid_tag < 255u) {
        sh.valid_tag++;
    } else {
        std::memset(sh.known_valid.data(), 0u, sh.known_valid.size());
        sh.valid_tag = 1u;
    }
    sh.has_valid_since_inv = false;
}

void SmWriteCoalescer::mark_untracked_external(uint64_t mem_id) {
    auto& sh = mems_[mem_id];
    sh.untracked_external = true;
    invalidate_all_gpu_writes(mem_id);
}

bool SmWriteCoalescer::is_untracked_external(uint64_t mem_id) const {
    auto it = mems_.find(mem_id);
    if (it == mems_.end()) return default_untracked_external_;
    return it->second.untracked_external;
}

void SmWriteCoalescer::invalidate_all_gpu_writable() {
    if (valid_gpu_mems_.empty()) return;
    for (uint64_t mid : valid_gpu_mems_) {
        auto it = mems_.find(mid);
        if (it == mems_.end()) continue;
        MemShadow& sh = it->second;
        sh.in_valid_gpu_list = false;
        if (sh.known_valid.empty() || !sh.has_valid_since_inv) continue;
        if (sh.valid_tag < 255u) {
            sh.valid_tag++;
        } else {
            std::memset(sh.known_valid.data(), 0u, sh.known_valid.size());
            sh.valid_tag = 1u;
        }
        sh.has_valid_since_inv = false;
    }
    valid_gpu_mems_.clear();
}

bool SmWriteCoalescer::flush_epoch(uint8_t war_lane_mask, SmUploadBatch& out_batch) {
    out_batch.groups.clear();
    out_batch.payload.clear();
    out_batch.war_lane_mask = war_lane_mask;
    out_batch.flags = SMCL_UPLOAD_FLAG_DISJOINT_ALIGNED;

    if (dirty_mems_.empty()) return false;

    std::sort(dirty_mems_.begin(), dirty_mems_.end());
    bool all_4b_aligned = true;

    struct PendingMemEmit {
        uint64_t mid = 0;
        std::vector<std::pair<uint64_t, uint64_t>> merged_ivs;
        std::vector<SmUploadSpan> spans;
    };
    std::vector<PendingMemEmit> emits;
    emits.reserve(dirty_mems_.size());
    size_t total_payload_bytes = 0;

    for (uint64_t mid : dirty_mems_) {
        auto it = mems_.find(mid);
        if (it == mems_.end()) continue;
        MemShadow& sh = it->second;
        sh.is_dirty = false;
        if (sh.dirty_ivs.empty()) continue;

        // 1. Sort & merge raw dirty intervals into disjoint intervals
        std::sort(sh.dirty_ivs.begin(), sh.dirty_ivs.end());
        std::vector<std::pair<uint64_t, uint64_t>> merged;
        merged.reserve(sh.dirty_ivs.size());
        for (const auto& iv : sh.dirty_ivs) {
            if (iv.first >= iv.second) continue;
            if (!merged.empty() && iv.first <= merged.back().second) {
                if (iv.second > merged.back().second) merged.back().second = iv.second;
            } else {
                merged.push_back(iv);
            }
        }
        sh.dirty_ivs.clear();

        // 2. Exact byte-level diff against committed shadow (eliminates dead overwrites & no-op bytes)
        // Bytes marked known_valid==0 (UnknownAfterGPUWrite/Alias) are NEVER treated as equal no-ops!
        std::vector<std::pair<uint64_t, uint64_t>> changed;
        const uint8_t* stg = sh.staging.data();
        const uint8_t* com = sh.committed.data();
        const uint8_t* kvp = sh.known_valid.data();
        const uint8_t cur_tag = sh.valid_tag;
        const uint64_t cur_tag8 = 0x0101010101010101ull * static_cast<uint64_t>(cur_tag);
        bool any_unknown_in_mem = false;
        auto byte_eq_known = [&](uint64_t p) -> bool {
            return kvp[p] == cur_tag && stg[p] == com[p];
        };
        for (const auto& iv : merged) {
            uint64_t pos = iv.first;
            const uint64_t end = iv.second;
            while (pos < end) {
                while (pos + 8 <= end) {
                    uint64_t a, b, kv8;
                    std::memcpy(&a, stg + pos, 8);
                    std::memcpy(&b, com + pos, 8);
                    std::memcpy(&kv8, kvp + pos, 8);
                    if (kv8 != cur_tag8 || a != b) break;
                    pos += 8;
                }
                while (pos < end && byte_eq_known(pos)) pos++;
                if (pos >= end) break;

                const uint64_t diff_start = pos;
                while (pos < end) {
                    while (pos < end && !byte_eq_known(pos)) {
                        if (kvp[pos] != cur_tag) any_unknown_in_mem = true;
                        pos++;
                    }
                    uint64_t eq_start = pos;
                    while (pos + 8 <= end) {
                        uint64_t a, b, kv8;
                        std::memcpy(&a, stg + pos, 8);
                        std::memcpy(&b, com + pos, 8);
                        std::memcpy(&kv8, kvp + pos, 8);
                        if (kv8 != cur_tag8 || a != b) break;
                        pos += 8;
                    }
                    while (pos < end && byte_eq_known(pos)) pos++;
                    if (pos - eq_start >= 256 || pos >= end) {
                        changed.push_back({diff_start, eq_start});
                        break;
                    }
                }
            }
        }

        if (changed.empty()) {
            // Still ensure committed == staging for any no-op intervals
            for (const auto& iv : merged) {
                std::memcpy(sh.committed.data() + iv.first, sh.staging.data() + iv.first,
                            static_cast<size_t>(iv.second - iv.first));
            }
            continue;
        }

        // 3. Coalesce nearby changed spans within coalesce_gap_ and align to 4-byte boundaries
        // Only widen/coalesce across gaps whose bytes are 100% KnownCPUBytes (never overwrite unknown GPU bytes!).
        const uint64_t max_bound = (sh.alloc_size > 0) ? sh.alloc_size : static_cast<uint64_t>(sh.committed.size());
        auto range_all_known = [&](uint64_t r0, uint64_t r1) -> bool {
            if (r1 > sh.known_valid.size()) return false;
            for (uint64_t q = r0; q < r1; ++q) {
                if (kvp[q] != cur_tag) return false;
            }
            return true;
        };
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(changed.size());
        for (const auto& ch : changed) {
            uint64_t s = ch.first;
            uint64_t e = ch.second;
            uint64_t a_s = s & ~3ull;
            uint64_t a_e = (e + 3ull) & ~3ull;
            if (a_e <= max_bound && range_all_known(a_s, s) && range_all_known(e, a_e)) {
                s = a_s;
                e = a_e;
            }
            if (!spans.empty() && s <= spans.back().second + static_cast<uint64_t>(coalesce_gap_) &&
                range_all_known(spans.back().second, s)) {
                if (e > spans.back().second) spans.back().second = e;
            } else {
                spans.push_back({s, e});
            }
        }

        uint64_t max_end = spans.back().second;
        if (sh.committed.size() < max_end) {
            sh.committed.resize(static_cast<size_t>(max_end), 0u);
            sh.staging.resize(static_cast<size_t>(max_end), 0u);
            sh.known_valid.resize(static_cast<size_t>(max_end), cur_tag);
            mark_has_valid(mid, sh);
        }
        (void)any_unknown_in_mem;

        PendingMemEmit pme;
        pme.mid = mid;
        pme.merged_ivs = std::move(merged);
        pme.spans.reserve(spans.size());
        for (const auto& sp : spans) {
            const uint64_t slen = sp.second - sp.first;
            if (slen == 0) continue;
            uint64_t cur = sp.first;
            uint64_t rem = slen;
            while (rem > 0) {
                const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(rem, 0x7FFFFFFCu));
                if ((cur & 3ull) != 0 || (chunk & 3u) != 0) all_4b_aligned = false;
                pme.spans.push_back({cur, chunk});
                total_payload_bytes += chunk;
                cur += chunk;
                rem -= chunk;
            }
        }
        if (!pme.spans.empty()) emits.push_back(std::move(pme));
    }
    dirty_mems_.clear();

    if (emits.empty()) {
        stat_noop_epochs++;
        return false;
    }

    // 4. Adaptive RAW vs XOR selection: only emit XOR when ALL emitted bytes have known_valid==1
    // (never XOR against UnknownAfterGPUWrite!) and (stg ^ com) has strictly >6.25% more zero bytes.
    bool use_xor = false;
    if (adaptive_xor_ && total_payload_bytes >= 64u) {
        size_t raw_z = 0, xor_z = 0;
        bool all_known = true;
        for (const auto& em : emits) {
            const MemShadow& sh = mems_.at(em.mid);
            const uint8_t* stg = sh.staging.data();
            const uint8_t* com = sh.committed.data();
            const uint8_t* kvp = sh.known_valid.data();
            const uint8_t em_tag = sh.valid_tag;
            const uint64_t em_tag8 = 0x0101010101010101ull * static_cast<uint64_t>(em_tag);
            for (const auto& sp : em.spans) {
                const uint8_t* sp_p = stg + sp.dst_off;
                const uint8_t* cp_p = com + sp.dst_off;
                const uint8_t* kp_p = kvp + sp.dst_off;
                size_t k = 0;
                for (; k + 8 <= sp.len; k += 8) {
                    uint64_t sv, cv, kv8;
                    std::memcpy(&sv, sp_p + k, 8);
                    std::memcpy(&cv, cp_p + k, 8);
                    std::memcpy(&kv8, kp_p + k, 8);
                    if (kv8 != em_tag8) { all_known = false; break; }
                    if (sv == 0ull) raw_z += 8u;
                    if (sv == cv) xor_z += 8u;
                }
                if (!all_known) break;
                for (; k < sp.len; ++k) {
                    if (kp_p[k] != em_tag) { all_known = false; break; }
                    if (sp_p[k] == 0u) raw_z++;
                    if (sp_p[k] == cp_p[k]) xor_z++;
                }
                if (!all_known) break;
            }
            if (!all_known) break;
        }
        if (all_known && xor_z > raw_z + (total_payload_bytes / 16u)) {
            use_xor = true;
            out_batch.flags |= SMCL_UPLOAD_FLAG_XOR;
            stat_output_xor_batches++;
        }
    }

    // 5. Materialize payload (raw or 64-bit word-wise XOR) and commit staging -> committed
    out_batch.payload.resize(total_payload_bytes);
    out_batch.groups.reserve(emits.size());
    size_t p_off = 0;
    for (auto& em : emits) {
        MemShadow& sh = mems_.at(em.mid);
        const uint8_t* stg = sh.staging.data();
        uint8_t* com = sh.committed.data();
        uint8_t* kvp = sh.known_valid.data();
        for (const auto& sp : em.spans) {
            uint8_t* dst = out_batch.payload.data() + p_off;
            const uint8_t* sp_p = stg + sp.dst_off;
            if (use_xor) {
                const uint8_t* cp_p = com + sp.dst_off;
                size_t k = 0;
                for (; k + 8 <= sp.len; k += 8) {
                    uint64_t sv, cv;
                    std::memcpy(&sv, sp_p + k, 8);
                    std::memcpy(&cv, cp_p + k, 8);
                    uint64_t xv = sv ^ cv;
                    std::memcpy(dst + k, &xv, 8);
                }
                for (; k < sp.len; ++k) dst[k] = sp_p[k] ^ cp_p[k];
            } else {
                std::memcpy(dst, sp_p, sp.len);
            }
            p_off += sp.len;
        }
        for (const auto& iv : em.merged_ivs) {
            std::memcpy(com + iv.first, stg + iv.first, static_cast<size_t>(iv.second - iv.first));
            std::memset(kvp + iv.first, sh.valid_tag, static_cast<size_t>(iv.second - iv.first));
        }
        if (!em.merged_ivs.empty()) mark_has_valid(em.mid, sh);
        stat_output_spans += em.spans.size();
        SmUploadMemGroup grp;
        grp.mem_id = em.mid;
        grp.spans = std::move(em.spans);
        out_batch.groups.push_back(std::move(grp));
    }

    if (!all_4b_aligned) {
        out_batch.flags &= ~SMCL_UPLOAD_FLAG_DISJOINT_ALIGNED;
    }
    if (byte_shuffle_ && all_4b_aligned && total_payload_bytes >= 256u && (total_payload_bytes & 3u) == 0u) {
        const size_t sample_n = (std::min<size_t>(total_payload_bytes, 16384u) & ~size_t(3u));
        const uint8_t* p = out_batch.payload.data();
        size_t raw_eq = 0u, shuf_eq = 0u;
        for (size_t i = 1u; i < sample_n; ++i) {
            if (p[i] == p[i - 1u]) raw_eq++;
        }
        for (size_t i = 4u; i < sample_n; ++i) {
            if (p[i] == p[i - 4u]) shuf_eq++;
        }
        if (shuf_eq > raw_eq + (sample_n / 16u)) {
            std::vector<uint8_t> shuf(total_payload_bytes);
            sm_shuffle4(out_batch.payload.data(), shuf.data(), total_payload_bytes);
            out_batch.payload.swap(shuf);
            out_batch.flags |= SMCL_UPLOAD_FLAG_SHUFFLE4;
            stat_output_shuffle_batches++;
        }
    }
    stat_output_batches++;
    stat_output_bytes += out_batch.payload.size();
    return true;
}

// ============================================================================
// Pass 2: SmDescStateTracker
// ============================================================================

void SmDescStateTracker::on_handle_event(uint8_t kind, uint64_t handle_id) {
    if (handle_id == 0) return;
    handle_gens_[make_handle_key(kind, handle_id)]++;
}

uint64_t SmDescStateTracker::handle_gen(uint8_t kind, uint64_t handle_id) const {
    if (handle_id == 0) return 0;
    auto it = handle_gens_.find(make_handle_key(kind, handle_id));
    return (it != handle_gens_.end()) ? it->second : 0ull;
}

void SmDescStateTracker::on_alloc_ds(uint64_t ds_id) {
    committed_.erase(ds_id);
}

void SmDescStateTracker::on_destroy_ds(uint64_t ds_id) {
    committed_.erase(ds_id);
}

void SmDescStateTracker::begin_frame() {
    frame_mutated_.clear();
    frame_touched_.clear();
}

uint64_t SmDescStateTracker::get_or_init_committed(uint64_t ds_id, uint64_t be) {
    auto& inner = committed_[ds_id];
    auto it = inner.find(be);
    if (it != inner.end()) return it->second;
    const uint64_t fresh = next_val_id_++;
    inner.emplace(be, fresh);
    return fresh;
}

uint64_t SmDescStateTracker::intern_write_payload(const uint8_t* data, size_t len) {
    std::string key(reinterpret_cast<const char*>(data), len);
    auto it = payload_intern_.find(key);
    if (it != payload_intern_.end()) return it->second;
    const uint64_t id = next_val_id_++;
    // Cap intern table memory in pathological traces (still 100% sound: fresh IDs only mean conservative emit)
    if (payload_intern_.size() < 2000000u) {
        payload_intern_.emplace(std::move(key), id);
    }
    return id;
}

bool SmDescStateTracker::record_write_slot(uint64_t ds_id, uint32_t binding, uint32_t elem,
                                           const uint8_t* canon_payload, size_t canon_len) {
    stat_write_slots_in++;
    const uint64_t be = pack_be(binding, elem);
    const uint64_t fp = slot_fingerprint(ds_id, binding, elem);
    frame_touched_.insert(fp);

    const uint64_t new_val = intern_write_payload(canon_payload, canon_len);
    auto& inner = committed_[ds_id];
    auto it = inner.find(be);
    if (it != inner.end() && it->second == new_val) {
        stat_write_slots_noop++;
        return false;
    }
    inner[be] = new_val;
    frame_mutated_.insert(fp);
    return true;
}

void SmDescStateTracker::record_copy(const SmCopyDsEntry& entry,
                                     std::vector<std::vector<SmCopyDsEntry>>& out_flushed_batches) {
    stat_copy_entries_in++;
    for (uint32_t k = 0; k < entry.count; ++k) {
        stat_copy_slots_in++;
        const uint32_t se = entry.src_elem + k;
        const uint32_t de = entry.dst_elem + k;
        const uint64_t sbe = pack_be(entry.src_binding, se);
        const uint64_t dbe = pack_be(entry.dst_binding, de);

        frame_touched_.insert(slot_fingerprint(entry.dst_set, entry.dst_binding, de));

        // Self-copy is trivially a no-op
        if (entry.src_set == entry.dst_set && sbe == dbe) {
            stat_copy_slots_noop++;
            continue;
        }

        // Check intra-epoch RAW hazard (reading a slot written in pending_dsts_)
        // or WAR hazard (writing a slot read in pending_srcs_)
        bool hazard = false;
        auto dit_src = pending_dsts_.find(entry.src_set);
        if (dit_src != pending_dsts_.end() && dit_src->second.count(sbe) != 0) {
            hazard = true;
        }
        if (!hazard) {
            auto sit_dst = pending_srcs_.find(entry.dst_set);
            if (sit_dst != pending_srcs_.end() && sit_dst->second.count(dbe) != 0) {
                hazard = true;
            }
        }
        if (hazard) {
            flush_copies(out_flushed_batches);
        }

        const uint64_t src_val = get_or_init_committed(entry.src_set, sbe);
        auto& dst_map = pending_dsts_[entry.dst_set];
        auto prev_it = dst_map.find(dbe);
        if (prev_it != dst_map.end()) {
            // Overwrites an earlier pending copy to the same dst slot in this sub-batch
            stat_copy_slots_overwritten++;
            pending_list_[prev_it->second] = {
                entry.src_set, entry.src_binding, se,
                entry.dst_set, entry.dst_binding, de,
                src_val
            };
        } else {
            const size_t idx = pending_list_.size();
            pending_list_.push_back({
                entry.src_set, entry.src_binding, se,
                entry.dst_set, entry.dst_binding, de,
                src_val
            });
            dst_map.emplace(dbe, idx);
        }
        pending_srcs_[entry.src_set].insert(sbe);
    }
}

void SmDescStateTracker::flush_copies(std::vector<std::vector<SmCopyDsEntry>>& out_flushed_batches) {
    if (pending_list_.empty()) return;

    std::vector<PendingCopy> kept;
    kept.reserve(pending_list_.size());

    for (const auto& pc : pending_list_) {
        const uint64_t dbe = pack_be(pc.dst_binding, pc.dst_elem);
        auto& dst_com = committed_[pc.dst_set];
        auto it = dst_com.find(dbe);
        if (it != dst_com.end() && it->second == pc.src_val_id) {
            stat_copy_slots_noop++;
            continue;
        }
        dst_com[dbe] = pc.src_val_id;
        frame_mutated_.insert(slot_fingerprint(pc.dst_set, pc.dst_binding, pc.dst_elem));
        kept.push_back(pc);
    }

    pending_list_.clear();
    pending_dsts_.clear();
    pending_srcs_.clear();

    if (kept.empty()) return;

    // Sort by (src_set, src_binding, dst_set, dst_binding, dst_elem, src_elem) to maximize contiguous runs
    std::sort(kept.begin(), kept.end(), [](const PendingCopy& a, const PendingCopy& b) {
        if (a.src_set != b.src_set) return a.src_set < b.src_set;
        if (a.src_binding != b.src_binding) return a.src_binding < b.src_binding;
        if (a.dst_set != b.dst_set) return a.dst_set < b.dst_set;
        if (a.dst_binding != b.dst_binding) return a.dst_binding < b.dst_binding;
        if (a.dst_elem != b.dst_elem) return a.dst_elem < b.dst_elem;
        return a.src_elem < b.src_elem;
    });

    std::vector<SmCopyDsEntry> merged;
    merged.reserve(kept.size());
    for (const auto& pc : kept) {
        if (!merged.empty()) {
            auto& bk = merged.back();
            if (bk.src_set == pc.src_set && bk.src_binding == pc.src_binding &&
                bk.dst_set == pc.dst_set && bk.dst_binding == pc.dst_binding &&
                bk.src_elem + bk.count == pc.src_elem &&
                bk.dst_elem + bk.count == pc.dst_elem) {
                bk.count++;
                continue;
            }
        }
        merged.push_back({pc.src_set, pc.src_binding, pc.src_elem,
                          pc.dst_set, pc.dst_binding, pc.dst_elem, 1u});
    }

    stat_copy_batches_out++;
    stat_copy_entries_out += merged.size();
    stat_copy_slots_out += kept.size();
    out_flushed_batches.push_back(std::move(merged));
}

// ============================================================================
// Pass 3: SmCrossFrameHazardTracker
// ============================================================================

SmFramePipelineHint SmCrossFrameHazardTracker::finish_frame(
    const std::unordered_set<uint64_t>& mutated_slots,
    const std::unordered_set<uint64_t>& touched_slots,
    bool has_lifecycle_op) {
    SmFramePipelineHint hint{};
    if (has_lifecycle_op) hint.flags |= SMCL_PIPE_HINT_LIFECYCLE_OP;

    uint16_t safe_depth = max_depth_;
    if (has_lifecycle_op) {
        safe_depth = 1u;
    } else {
        // Check overlap between this frame's mutated_slots and prior frames' touched_slots
        // history_[0] is F-1 (distance 1), history_[1] is F-2 (distance 2), ...
        for (size_t dist = 1; dist <= history_.size() && dist < safe_depth; ++dist) {
            const auto& prev_touched = history_[dist - 1];
            bool conflict = false;
            const auto& smaller = (mutated_slots.size() <= prev_touched.size()) ? mutated_slots : prev_touched;
            const auto& larger = (mutated_slots.size() <= prev_touched.size()) ? prev_touched : mutated_slots;
            for (uint64_t fp : smaller) {
                if (larger.count(fp) != 0) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) {
                if (dist == 1) hint.flags |= SMCL_PIPE_HINT_DS_HAZARD_PREV1;
                safe_depth = static_cast<uint16_t>(dist);
                break;
            }
        }
    }
    hint.safe_depth = std::max<uint16_t>(1u, safe_depth);

    // Shift history ring (keep at most max_depth_ entries)
    if (max_depth_ > 0) {
        if (history_.size() >= max_depth_) history_.pop_back();
        history_.insert(history_.begin(), touched_slots);
    }
    return hint;
}

// ============================================================================
// Binary Serialization Helpers
// ============================================================================

void sm_encode_upload_batch(const SmUploadBatch& batch, std::vector<uint8_t>& out) {
    if (batch.groups.empty() || batch.payload.empty()) return;
    push_u8(out, SMCL_OP_UPLOAD_BATCH_CODE);
    push_u8(out, batch.flags);
    push_u8(out, batch.war_lane_mask);
    push_u8(out, 0u);
    push_u32(out, static_cast<uint32_t>(batch.groups.size()));
    push_u32(out, static_cast<uint32_t>(batch.payload.size()));
    for (const auto& g : batch.groups) {
        push_u64(out, g.mem_id);
        push_u32(out, static_cast<uint32_t>(g.spans.size()));
        for (const auto& sp : g.spans) {
            push_u64(out, sp.dst_off);
            push_u32(out, sp.len);
        }
    }
    const size_t off = out.size();
    out.resize(off + batch.payload.size());
    std::memcpy(out.data() + off, batch.payload.data(), batch.payload.size());
}

void sm_encode_pipeline_hint(const SmFramePipelineHint& hint, std::vector<uint8_t>& out) {
    push_u8(out, SMCL_OP_FRAME_PIPELINE_HINT_CODE);
    push_u8(out, hint.flags);
    push_u8(out, 0u);
    push_u16(out, hint.safe_depth);
    push_u32(out, 0u);
}

// ============================================================================
// Pass 5: SmDescPingPongBank (Exact 2-Bank Bindless Descriptor Renamer)
// ============================================================================

void SmDescPingPongBank::register_pingpong_set(uint64_t orig_ds_id, uint64_t clone_ds_id) {
    if (orig_ds_id == 0 || clone_ds_id == 0 || orig_ds_id == clone_ds_id) return;
    orig_to_clone_[orig_ds_id] = clone_ds_id;
}

bool SmDescPingPongBank::is_pingpong_set(uint64_t orig_ds_id) const {
    return orig_to_clone_.count(orig_ds_id) != 0;
}

uint64_t SmDescPingPongBank::bank_ds_id(uint64_t orig_ds_id, uint8_t bank) const {
    if ((bank & 1u) == 0u) return orig_ds_id;
    auto it = orig_to_clone_.find(orig_ds_id);
    return (it != orig_to_clone_.end()) ? it->second : orig_ds_id;
}

void SmDescPingPongBank::begin_frame(uint8_t cur_bank) {
    cur_bank_ = cur_bank & 1u;
}

void SmDescPingPongBank::mark_mutated(uint64_t orig_ds_id, uint32_t binding, uint32_t elem) {
    if (!is_pingpong_set(orig_ds_id)) return;
    const uint64_t be = pack_be(binding, elem);
    const uint8_t other = cur_bank_ ^ 1u;
    stale_[other][orig_ds_id].insert(be);
    // If cur_bank_ itself was marked stale for this slot, writing it directly clears its staleness
    auto it = stale_[cur_bank_].find(orig_ds_id);
    if (it != stale_[cur_bank_].end()) it->second.erase(be);
}

void SmDescPingPongBank::on_alloc_ds(uint64_t orig_ds_id) {
    stale_[0].erase(orig_ds_id);
    stale_[1].erase(orig_ds_id);
}

void SmDescPingPongBank::emit_catchup_copies(
    const std::unordered_map<uint64_t, std::unordered_set<uint64_t>>& skip_slots_by_orig_ds,
    std::vector<SmCopyDsEntry>& out_copies) {
    auto& my_stale = stale_[cur_bank_];
    if (my_stale.empty()) return;

    const uint8_t other = cur_bank_ ^ 1u;
    std::vector<uint64_t> orig_ids;
    orig_ids.reserve(my_stale.size());
    for (const auto& kv : my_stale) {
        if (!kv.second.empty()) orig_ids.push_back(kv.first);
    }
    std::sort(orig_ids.begin(), orig_ids.end());

    for (uint64_t orig_id : orig_ids) {
        const uint64_t src_id = bank_ds_id(orig_id, other);
        const uint64_t dst_id = bank_ds_id(orig_id, cur_bank_);
        if (src_id == dst_id) continue;

        auto skip_it = skip_slots_by_orig_ds.find(orig_id);
        const auto* skip_set = (skip_it != skip_slots_by_orig_ds.end()) ? &skip_it->second : nullptr;

        std::vector<uint64_t> slots;
        const auto& st = my_stale[orig_id];
        slots.reserve(st.size());
        for (uint64_t be : st) {
            if (skip_set && skip_set->count(be) != 0) continue;
            slots.push_back(be);
        }
        if (slots.empty()) continue;

        std::sort(slots.begin(), slots.end());
        stat_catchup_slots += slots.size();

        // Coalesce contiguous (binding, elem) ranges into minimal VkCopyDescriptorSet structs
        for (size_t i = 0; i < slots.size(); ) {
            const uint32_t bind = static_cast<uint32_t>(slots[i] >> 32);
            const uint32_t elem0 = static_cast<uint32_t>(slots[i] & 0xFFFFFFFFu);
            uint32_t cnt = 1u;
            while (i + cnt < slots.size()) {
                const uint32_t nb = static_cast<uint32_t>(slots[i + cnt] >> 32);
                const uint32_t ne = static_cast<uint32_t>(slots[i + cnt] & 0xFFFFFFFFu);
                if (nb == bind && ne == elem0 + cnt) cnt++;
                else break;
            }
            out_copies.push_back({src_id, bind, elem0, dst_id, bind, elem0, cnt});
            stat_catchup_entries++;
            i += cnt;
        }
    }
    my_stale.clear();
}

// ============================================================================
// Pure-Logic SmSecCmd Binary CB Scanner & BIND_DS Rewriter
// ============================================================================

bool sm_scan_and_rewrite_cb_blob(
    const uint8_t* cb_data, size_t cb_len,
    std::unordered_set<uint64_t>* out_bound_pipes,
    std::unordered_set<uint64_t>* out_bound_ds,
    const std::unordered_map<uint64_t, uint64_t>* ds_remap,
    std::vector<uint8_t>* out_rewritten) {
    if (!cb_data || cb_len < 4) return false;
    uint32_t n = 0;
    std::memcpy(&n, cb_data, 4);
    size_t pos = 4;
    bool modified = false;

    // First pass: scan and record offsets of BIND_DS handles needing rewrite
    std::vector<std::pair<size_t, uint64_t>> patches;
    constexpr size_t kFixedCmdBytes = 1u + 8u * 4u + 4u * 4u + 4u * 4u + 4u * 8u + 2u * 8u; // 113 bytes
    constexpr size_t kOffU = 1u;
    constexpr size_t kOffH = 1u + 8u * 4u + 4u * 4u + 4u * 4u; // 65 bytes

    for (uint32_t idx = 0; idx < n; ++idx) {
        if (cb_len - pos < kFixedCmdBytes + 8u) return false; // fail-closed on truncated CB blob
        const uint8_t type = cb_data[pos];
        uint32_t blen = 0;
        std::memcpy(&blen, cb_data + pos + kFixedCmdBytes, 4);
        const size_t blob_off = pos + kFixedCmdBytes + 4u;
        if (static_cast<size_t>(blen) > cb_len - blob_off || cb_len - blob_off - static_cast<size_t>(blen) < 4u) {
            return false;
        }
        uint32_t dcnt = 0;
        std::memcpy(&dcnt, cb_data + blob_off + blen, 4);
        const size_t dyn_bytes = static_cast<size_t>(dcnt) * 4u;
        if (static_cast<size_t>(dcnt) > (cb_len - (blob_off + blen + 4u)) / 4u) return false;
        const size_t next_pos = blob_off + blen + 4u + dyn_bytes;

        if (type == 0u) { // SmSecCmd::BIND_PIPE
            if (out_bound_pipes) {
                uint64_t pid = 0;
                std::memcpy(&pid, cb_data + pos + kOffH, 8);
                if (pid) out_bound_pipes->insert(pid);
            }
        } else if (type == 1u) { // SmSecCmd::BIND_DS
            uint32_t cnt = 0;
            std::memcpy(&cnt, cb_data + pos + kOffU + 8u, 4); // u[2]
            if (static_cast<size_t>(cnt) * 8u <= blen) {
                for (uint32_t k = 0; k < cnt; ++k) {
                    const size_t doff = blob_off + static_cast<size_t>(k) * 8u;
                    uint64_t dsid = 0;
                    std::memcpy(&dsid, cb_data + doff, 8);
                    if (out_bound_ds && dsid) out_bound_ds->insert(dsid);
                    if (ds_remap && dsid) {
                        auto rit = ds_remap->find(dsid);
                        if (rit != ds_remap->end() && rit->second != dsid) {
                            patches.push_back({doff, rit->second});
                        }
                    }
                }
            }
        }
        pos = next_pos;
    }

    if (!patches.empty() && out_rewritten) {
        out_rewritten->assign(cb_data, cb_data + cb_len);
        for (const auto& pt : patches) {
            std::memcpy(out_rewritten->data() + pt.first, &pt.second, 8);
        }
        modified = true;
    }
    return modified;
}

// ============================================================================
// Multi-Frame GOP Pack Codec (.smgp / .smgp.zst)
// ============================================================================

void sm_shuffle4(const uint8_t* src, uint8_t* dst, size_t len) noexcept {
    const size_t n4 = len >> 2;
    uint8_t* p0 = dst;
    uint8_t* p1 = dst + n4;
    uint8_t* p2 = dst + n4 * 2u;
    uint8_t* p3 = dst + n4 * 3u;
    for (size_t i = 0u; i < n4; ++i) {
        const size_t s = i << 2;
        p0[i] = src[s + 0u];
        p1[i] = src[s + 1u];
        p2[i] = src[s + 2u];
        p3[i] = src[s + 3u];
    }
    for (size_t i = n4 << 2; i < len; ++i) dst[i] = src[i];
}

void sm_unshuffle4(const uint8_t* src, uint8_t* dst, size_t len) noexcept {
    const size_t n4 = len >> 2;
    const uint8_t* p0 = src;
    const uint8_t* p1 = src + n4;
    const uint8_t* p2 = src + n4 * 2u;
    const uint8_t* p3 = src + n4 * 3u;
    for (size_t i = 0u; i < n4; ++i) {
        const size_t d = i << 2;
        dst[d + 0u] = p0[i];
        dst[d + 1u] = p1[i];
        dst[d + 2u] = p2[i];
        dst[d + 3u] = p3[i];
    }
    for (size_t i = n4 << 2; i < len; ++i) dst[i] = src[i];
}

void sm_encode_gop_pack(const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& frames,
                        std::vector<uint8_t>& out_pack) {
    out_pack.clear();
    const uint32_t n = static_cast<uint32_t>(frames.size());
    size_t total_payload = 0;
    for (const auto& f : frames) total_payload += f.second.size();
    const size_t hdr_bytes = 16u + static_cast<size_t>(n) * sizeof(SmGopFrameEntry);
    out_pack.reserve(hdr_bytes + total_payload);
    push_u64(out_pack, SM_GOP_PACK_MAGIC);
    push_u32(out_pack, SM_GOP_PACK_VERSION);
    push_u32(out_pack, n);
    uint64_t cur_off = hdr_bytes;
    for (const auto& f : frames) {
        SmGopFrameEntry e{};
        e.frame_id = f.first;
        e.raw_off = static_cast<uint32_t>(cur_off);
        e.raw_len = static_cast<uint32_t>(f.second.size());
        const size_t pos = out_pack.size();
        out_pack.resize(pos + sizeof(SmGopFrameEntry));
        std::memcpy(out_pack.data() + pos, &e, sizeof(SmGopFrameEntry));
        cur_off += f.second.size();
    }
    for (const auto& f : frames) {
        if (!f.second.empty()) {
            const size_t pos = out_pack.size();
            out_pack.resize(pos + f.second.size());
            std::memcpy(out_pack.data() + pos, f.second.data(), f.second.size());
        }
    }
}

void sm_encode_gop_pack_v2(const std::vector<std::pair<uint64_t, std::vector<uint8_t>>>& frames,
                           const std::vector<SmGopBlobInput>& blobs,
                           std::vector<uint8_t>& out_pack) {
    if (blobs.empty()) {
        sm_encode_gop_pack(frames, out_pack);
        return;
    }
    out_pack.clear();
    const uint32_t nf = static_cast<uint32_t>(frames.size());
    const uint32_t nb = static_cast<uint32_t>(blobs.size());
    size_t total_frame_bytes = 0u, total_blob_bytes = 0u;
    for (const auto& f : frames) total_frame_bytes += f.second.size();
    for (const auto& b : blobs)  total_blob_bytes  += b.data.size();
    const size_t hdr_bytes = 24u + static_cast<size_t>(nf) * sizeof(SmGopFrameEntry) +
                             static_cast<size_t>(nb) * sizeof(SmGopBlobEntry);
    out_pack.reserve(hdr_bytes + total_frame_bytes + total_blob_bytes);
    push_u64(out_pack, SM_GOP_PACK_MAGIC);
    push_u32(out_pack, SM_GOP_PACK_VERSION_2);
    push_u32(out_pack, nf);
    push_u32(out_pack, nb);
    push_u32(out_pack, 0u);
    uint64_t cur_off = hdr_bytes;
    for (const auto& f : frames) {
        SmGopFrameEntry e{};
        e.frame_id = f.first;
        e.raw_off = static_cast<uint32_t>(cur_off);
        e.raw_len = static_cast<uint32_t>(f.second.size());
        const size_t pos = out_pack.size();
        out_pack.resize(pos + sizeof(SmGopFrameEntry));
        std::memcpy(out_pack.data() + pos, &e, sizeof(SmGopFrameEntry));
        cur_off += f.second.size();
    }
    for (const auto& b : blobs) {
        SmGopBlobEntry be{};
        be.h0 = b.h0;
        be.h1 = b.h1;
        be.raw_off = cur_off;
        be.raw_len = static_cast<uint32_t>(b.data.size());
        be.flags = 0u;
        const size_t pos = out_pack.size();
        out_pack.resize(pos + sizeof(SmGopBlobEntry));
        std::memcpy(out_pack.data() + pos, &be, sizeof(SmGopBlobEntry));
        cur_off += b.data.size();
    }
    for (const auto& f : frames) {
        if (!f.second.empty()) {
            const size_t pos = out_pack.size();
            out_pack.resize(pos + f.second.size());
            std::memcpy(out_pack.data() + pos, f.second.data(), f.second.size());
        }
    }
    for (const auto& b : blobs) {
        if (!b.data.empty()) {
            const size_t pos = out_pack.size();
            out_pack.resize(pos + b.data.size());
            std::memcpy(out_pack.data() + pos, b.data.data(), b.data.size());
        }
    }
}

bool sm_decode_gop_pack_index(const uint8_t* pack_data, size_t pack_len,
                              std::vector<SmGopFrameEntry>& out_entries,
                              std::vector<SmGopBlobEntry>* out_blobs) {
    out_entries.clear();
    if (out_blobs) out_blobs->clear();
    if (!pack_data || pack_len < 16u) return false;
    uint64_t magic = 0;
    uint32_t ver = 0, nf = 0;
    std::memcpy(&magic, pack_data + 0, 8);
    std::memcpy(&ver, pack_data + 8, 4);
    std::memcpy(&nf, pack_data + 12, 4);
    if (magic != SM_GOP_PACK_MAGIC) return false;
    if (ver != SM_GOP_PACK_VERSION && ver != SM_GOP_PACK_VERSION_2) return false;
    uint32_t nb = 0u;
    size_t tbl_off = 16u;
    if (ver == SM_GOP_PACK_VERSION_2) {
        if (pack_len < 24u) return false;
        std::memcpy(&nb, pack_data + 16, 4);
        tbl_off = 24u;
    }
    const size_t ftable_bytes = static_cast<size_t>(nf) * sizeof(SmGopFrameEntry);
    if (nf > (pack_len - tbl_off) / sizeof(SmGopFrameEntry) || tbl_off + ftable_bytes > pack_len) return false;
    const size_t btable_off = tbl_off + ftable_bytes;
    const size_t btable_bytes = static_cast<size_t>(nb) * sizeof(SmGopBlobEntry);
    if (nb > (pack_len - btable_off) / sizeof(SmGopBlobEntry) || btable_off + btable_bytes > pack_len) return false;
    out_entries.resize(nf);
    for (uint32_t i = 0; i < nf; ++i) {
        SmGopFrameEntry e{};
        std::memcpy(&e, pack_data + tbl_off + static_cast<size_t>(i) * sizeof(SmGopFrameEntry), sizeof(SmGopFrameEntry));
        if (static_cast<uint64_t>(e.raw_off) + static_cast<uint64_t>(e.raw_len) > pack_len || e.raw_len < 28u) {
            out_entries.clear();
            return false;
        }
        out_entries[i] = e;
    }
    if (nb > 0u) {
        if (out_blobs) out_blobs->resize(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            SmGopBlobEntry be{};
            std::memcpy(&be, pack_data + btable_off + static_cast<size_t>(i) * sizeof(SmGopBlobEntry), sizeof(SmGopBlobEntry));
            if (be.raw_off > pack_len || static_cast<uint64_t>(be.raw_len) > pack_len - be.raw_off) {
                out_entries.clear();
                if (out_blobs) out_blobs->clear();
                return false;
            }
            if (out_blobs) (*out_blobs)[i] = be;
        }
    }
    return true;
}
