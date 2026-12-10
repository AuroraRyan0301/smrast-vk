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
    sh.committed.clear();
    sh.staging.clear();
    sh.dirty_ivs.clear();
    sh.is_dirty = false;
}

void SmWriteCoalescer::on_free_mem(uint64_t mem_id) {
    auto it = mems_.find(mem_id);
    if (it != mems_.end()) {
        if (it->second.is_dirty) {
            dirty_mems_.erase(std::remove(dirty_mems_.begin(), dirty_mems_.end(), mem_id), dirty_mems_.end());
        }
        mems_.erase(it);
    }
}

void SmWriteCoalescer::record_write(uint64_t mem_id, uint64_t off, const uint8_t* data, size_t len, bool is_xor) {
    if (!data || len == 0) return;
    stat_input_writes++;
    if (is_xor) stat_input_xor_writes++;
    stat_input_bytes += len;

    auto& sh = mems_[mem_id];
    const uint64_t end = off + len;
    if (sh.alloc_size > 0 && end > sh.alloc_size) {
        if (off >= sh.alloc_size) return;
        len = static_cast<size_t>(sh.alloc_size - off);
    }
    const uint64_t clamped_end = off + len;
    if (sh.staging.size() < clamped_end) {
        sh.staging.resize(static_cast<size_t>(clamped_end), 0u);
        sh.committed.resize(static_cast<size_t>(clamped_end), 0u);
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
    auto& sh = mems_[mem_id];
    const uint64_t end = off + len;
    if (sh.alloc_size > 0 && end > sh.alloc_size) {
        if (off >= sh.alloc_size) return;
        len = static_cast<size_t>(sh.alloc_size - off);
    }
    const uint64_t clamped_end = off + len;
    if (sh.staging.size() < clamped_end) {
        sh.staging.resize(static_cast<size_t>(clamped_end), 0u);
        sh.committed.resize(static_cast<size_t>(clamped_end), 0u);
    }
    std::memcpy(sh.committed.data() + off, data, len);
    std::memcpy(sh.staging.data() + off, data, len);
}

bool SmWriteCoalescer::flush_epoch(uint8_t war_lane_mask, SmUploadBatch& out_batch) {
    out_batch.groups.clear();
    out_batch.payload.clear();
    out_batch.war_lane_mask = war_lane_mask;
    out_batch.flags = SMCL_UPLOAD_FLAG_DISJOINT_ALIGNED;

    if (dirty_mems_.empty()) return false;

    std::sort(dirty_mems_.begin(), dirty_mems_.end());
    bool all_4b_aligned = true;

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
        std::vector<std::pair<uint64_t, uint64_t>> changed;
        const uint8_t* stg = sh.staging.data();
        uint8_t* com = sh.committed.data();
        for (const auto& iv : merged) {
            uint64_t pos = iv.first;
            const uint64_t end = iv.second;
            while (pos < end) {
                // Skip identical bytes quickly in 8-byte chunks
                while (pos + 8 <= end) {
                    uint64_t a, b;
                    std::memcpy(&a, stg + pos, 8);
                    std::memcpy(&b, com + pos, 8);
                    if (a != b) break;
                    pos += 8;
                }
                while (pos < end && stg[pos] == com[pos]) pos++;
                if (pos >= end) break;

                const uint64_t diff_start = pos;
                while (pos < end) {
                    // Advance until we find a run of >= 16 identical bytes or reach end
                    while (pos < end && stg[pos] != com[pos]) pos++;
                    uint64_t eq_start = pos;
                    while (pos + 8 <= end) {
                        uint64_t a, b;
                        std::memcpy(&a, stg + pos, 8);
                        std::memcpy(&b, com + pos, 8);
                        if (a != b) break;
                        pos += 8;
                    }
                    while (pos < end && stg[pos] == com[pos]) pos++;
                    // Only split an already-CPU-written interval on large unchanged runs (>= 256 B);
                    // tiny 16-64 B zero paddings inside a struct/UBO stay contiguous to avoid span explosion
                    // while NEVER touching a single byte outside the original CPU-written dirty interval!
                    if (pos - eq_start >= 256 || pos >= end) {
                        changed.push_back({diff_start, eq_start});
                        break;
                    }
                }
            }
            // Commit staging -> committed across the dirty interval to maintain invariant committed == staging
            std::memcpy(com + iv.first, stg + iv.first, static_cast<size_t>(end - iv.first));
        }

        if (changed.empty()) continue;

        // 3. Coalesce nearby changed spans within coalesce_gap_ and align to 4-byte boundaries
        const uint64_t max_bound = (sh.alloc_size > 0) ? sh.alloc_size : static_cast<uint64_t>(sh.committed.size());
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(changed.size());
        for (const auto& ch : changed) {
            uint64_t s = ch.first;
            uint64_t e = ch.second;
            // Align to 4-byte boundary whenever max_bound permits
            uint64_t a_s = s & ~3ull;
            uint64_t a_e = (e + 3ull) & ~3ull;
            if (a_e <= max_bound) {
                s = a_s;
                e = a_e;
            }
            if (!spans.empty() && s <= spans.back().second + static_cast<uint64_t>(coalesce_gap_)) {
                if (e > spans.back().second) spans.back().second = e;
            } else {
                spans.push_back({s, e});
            }
        }

        // Ensure committed buffer covers any 4-byte rounded tails (zero-padded)
        uint64_t max_end = spans.back().second;
        if (sh.committed.size() < max_end) {
            sh.committed.resize(static_cast<size_t>(max_end), 0u);
            sh.staging.resize(static_cast<size_t>(max_end), 0u);
        }

        SmUploadMemGroup grp;
        grp.mem_id = mid;
        grp.spans.reserve(spans.size());
        for (const auto& sp : spans) {
            const uint64_t slen = sp.second - sp.first;
            if (slen == 0) continue;
            // Split if a single span somehow exceeds UINT32_MAX (defensive)
            uint64_t cur = sp.first;
            uint64_t rem = slen;
            while (rem > 0) {
                const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(rem, 0x7FFFFFFCu));
                if ((cur & 3ull) != 0 || (chunk & 3u) != 0) all_4b_aligned = false;
                grp.spans.push_back({cur, chunk});
                const size_t p_off = out_batch.payload.size();
                out_batch.payload.resize(p_off + chunk);
                std::memcpy(out_batch.payload.data() + p_off, sh.committed.data() + cur, chunk);
                cur += chunk;
                rem -= chunk;
            }
        }
        if (!grp.spans.empty()) {
            stat_output_spans += grp.spans.size();
            out_batch.groups.push_back(std::move(grp));
        }
    }
    dirty_mems_.clear();

    if (out_batch.groups.empty()) {
        stat_noop_epochs++;
        return false;
    }

    if (!all_4b_aligned) {
        out_batch.flags &= ~SMCL_UPLOAD_FLAG_DISJOINT_ALIGNED;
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
        if (pos + kFixedCmdBytes + 8u > cb_len) break;
        const uint8_t type = cb_data[pos];
        uint32_t blen = 0;
        std::memcpy(&blen, cb_data + pos + kFixedCmdBytes, 4);
        const size_t blob_off = pos + kFixedCmdBytes + 4u;
        if (blob_off + blen + 4u > cb_len) break;
        uint32_t dcnt = 0;
        std::memcpy(&dcnt, cb_data + blob_off + blen, 4);
        const size_t next_pos = blob_off + blen + 4u + static_cast<size_t>(dcnt) * 4u;
        if (next_pos > cb_len) break;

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
