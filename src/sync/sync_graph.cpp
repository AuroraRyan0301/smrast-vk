#include "smrast/sync/sync_graph.h"

#include <algorithm>
#include <cstdio>
#include <queue>
#include <unordered_set>

namespace smrast::sync {

uint32_t PhysicalQueueTopology::map_physical(uint64_t logical_queue_id, uint8_t compat_slot, NodeKind kind) const noexcept {
    if (num_hw_queues <= 1u) return 0u;
    if (logical_queue_id != 0ull) {
        auto it = logical_to_physical.find(logical_queue_id);
        if (it != logical_to_physical.end()) return it->second % num_hw_queues;
    }
    if (kind == NodeKind::Upload) {
        if (dedicated_upload_queue && num_hw_queues >= 4u) return 3u;
        return 3u % num_hw_queues;
    }
    return static_cast<uint32_t>(compat_slot) % num_hw_queues;
}

void CompletionFrontier::add(uint32_t pq, uint64_t seq) {
    if (seq == 0ull) return;
    for (auto& r : reqs) {
        if (r.physical_queue == pq) {
            if (seq > r.sequence) r.sequence = seq;
            return;
        }
    }
    reqs.push_back({pq, seq});
}

bool CompletionFrontier::is_satisfied(const std::vector<uint64_t>& completed_per_pq) const noexcept {
    for (const auto& r : reqs) {
        if (r.physical_queue >= completed_per_pq.size()) return false;
        if (completed_per_pq[r.physical_queue] < r.sequence) return false;
    }
    return true;
}

void SyncGraph::register_queue(const QueueKey& qk) {
    queues_[qk.queue_id] = qk;
}

ObjectKey SyncGraph::create_semaphore(uint64_t handle, bool is_timeline, uint64_t initial_value) {
    auto& m = sem_meta_[handle];
    m.generation++;
    m.is_timeline = is_timeline;
    m.initial_value = initial_value;
    m.alive = true;
    ObjectKey k{handle, m.generation};
    sem_initial_values_[k] = initial_value;
    sem_is_timeline_by_key_[k] = is_timeline;
    return k;
}

void SyncGraph::destroy_semaphore(uint64_t handle) {
    auto it = sem_meta_.find(handle);
    if (it != sem_meta_.end()) it->second.alive = false;
}

ObjectKey SyncGraph::current_semaphore(uint64_t handle, bool fallback_is_timeline) {
    auto it = sem_meta_.find(handle);
    if (it == sem_meta_.end() || it->second.generation == 0u) {
        return create_semaphore(handle, fallback_is_timeline, 0ull);
    }
    return ObjectKey{handle, it->second.generation};
}

static inline bool is_unscheduled_signal(NodeKind k) noexcept {
    return k == NodeKind::HostSignal || k == NodeKind::AcquireImage;
}

uint64_t SyncGraph::add_node(SubmitNode node) {
    if (node.node_id == 0ull) node.node_id = next_capture_seq_;
    node.capture_seq = next_capture_seq_++;
    if (!is_unscheduled_signal(node.kind)) {
        const uint64_t qk = (node.logical_queue_id != 0ull) ? node.logical_queue_id
                                                            : (0xF000000000000000ull | node.compat_slot);
        node.logical_queue_id = qk;
        node.queue_seq = ++queue_next_seq_[qk];
    }
    submit_id_to_idx_[node.node_id] = nodes_.size();
    nodes_.push_back(std::move(node));
    return nodes_.back().node_id;
}

void SyncGraph::record_submit_commit(uint64_t submit_id, int32_t vk_result) {
    auto it = submit_id_to_idx_.find(submit_id);
    if (it == submit_id_to_idx_.end()) return;
    auto& n = nodes_[it->second];
    n.commit_result = vk_result;
    n.has_explicit_commit = true;
}

SyncPlanResult SyncGraph::solve(const PhysicalQueueTopology& topo) const {
    SyncPlanResult res{};
    const size_t N = nodes_.size();
    if (N == 0u) {
        res.ok = true;
        return res;
    }

    // Active nodes (exclude driver-failed submits)
    std::vector<uint8_t> active(N, 1u);
    std::vector<uint32_t> phys_q(N, 0u);
    std::unordered_map<ObjectKey, uint64_t, ObjectKeyHash> max_sig_val = sem_initial_values_;

    // Also track cross-frame future producer statistics
    struct FirstProducerInfo { uint64_t frame_id = UINT64_MAX; uint64_t capture_seq = UINT64_MAX; };
    std::unordered_map<ObjectKey, std::vector<std::pair<uint64_t, FirstProducerInfo>>, ObjectKeyHash> tl_producers;

    for (size_t i = 0; i < N; ++i) {
        const auto& n = nodes_[i];
        if (n.has_explicit_commit && n.commit_result != 0) {
            active[i] = 0u;
            res.skipped_failed_submits++;
            res.diagnostics.push_back({DiagnosticKind::FailedDriverSubmit, n.node_id, n.frame_id,
                                       n.logical_queue_id, 0u, {}, 0u, 0u,
                                       "Excluded submit with non-zero VkResult commit"});
            continue;
        }
        phys_q[i] = topo.map_physical(n.logical_queue_id, n.compat_slot, n.kind);
        for (const auto& s : n.signals) {
            if (s.is_timeline) {
                res.timeline_ops_seen++;
                auto& mv = max_sig_val[s.sem];
                if (s.value > mv) mv = s.value;
                tl_producers[s.sem].push_back({s.value, {n.frame_id, n.capture_seq}});
            } else {
                res.binary_ops_seen++;
            }
        }
        for (const auto& w : n.waits) {
            if (w.is_timeline) res.timeline_ops_seen++;
            else res.binary_ops_seen++;
        }
    }

    // Check cross-frame future wait statistics in strict O(N log N) using sorted suffix minima
    // (eliminates O(N^2) linear producer scan; P2-02).
    struct ProdSuffix {
        uint64_t val = 0;
        uint64_t min_seq = UINT64_MAX;
        uint64_t min_frame = UINT64_MAX;
    };
    std::unordered_map<ObjectKey, std::vector<ProdSuffix>, ObjectKeyHash> tl_prod_suffix;
    tl_prod_suffix.reserve(tl_producers.size());
    for (auto& kv : tl_producers) {
        auto& v = kv.second;
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second.capture_seq < b.second.capture_seq;
        });
        std::vector<ProdSuffix> suf(v.size());
        uint64_t cur_min_seq = UINT64_MAX;
        uint64_t cur_min_frame = UINT64_MAX;
        for (size_t k = v.size(); k-- > 0u; ) {
            if (v[k].second.capture_seq < cur_min_seq) {
                cur_min_seq = v[k].second.capture_seq;
                cur_min_frame = v[k].second.frame_id;
            }
            suf[k] = {v[k].first, cur_min_seq, cur_min_frame};
        }
        tl_prod_suffix.emplace(kv.first, std::move(suf));
    }
    for (size_t i = 0; i < N; ++i) {
        if (!active[i]) continue;
        const auto& n = nodes_[i];
        for (const auto& w : n.waits) {
            if (!w.is_timeline) continue;
            auto it = sem_initial_values_.find(w.sem);
            if (it != sem_initial_values_.end() && it->second >= w.value) continue;
            auto pit = tl_prod_suffix.find(w.sem);
            if (pit == tl_prod_suffix.end() || pit->second.empty()) continue;
            const auto& suf = pit->second;
            auto lb = std::lower_bound(suf.begin(), suf.end(), w.value,
                                       [](const ProdSuffix& ps, uint64_t target) { return ps.val < target; });
            if (lb == suf.end()) continue;
            const uint64_t min_prod_seq = lb->min_seq;
            const uint64_t min_prod_frame = lb->min_frame;
            if (min_prod_seq > n.capture_seq && min_prod_seq != UINT64_MAX) {
                res.cross_frame_future_waits++;
                if (min_prod_frame > n.frame_id) {
                    const uint64_t d = min_prod_frame - n.frame_id;
                    if (d > res.max_future_frame_delta) res.max_future_frame_delta = d;
                }
            }
        }
    }

    // Incremental O((V + E) log N) ready-queue solver respecting:
    //  1. Per-logical-queue strict FIFO order (each logical queue advances one node at a time)
    //  2. Timeline semaphore waits (counter >= requested_value) with min-heap wakeups
    //  3. Binary semaphore one-shot tokens (signal increments token count to 1, wait consumes 1; double-consume -> error)
    //  4. Tracks last signaling physical queue per semaphore so collapsed single-queue plans emit exact memory barriers!
    std::unordered_map<uint64_t, std::vector<size_t>> lq_nodes;
    for (size_t i = 0; i < N; ++i) {
        if (!active[i]) continue;
        if (!is_unscheduled_signal(nodes_[i].kind)) {
            lq_nodes[nodes_[i].logical_queue_id].push_back(i);
        }
    }
    std::unordered_map<uint64_t, size_t> lq_cursor;

    std::unordered_map<ObjectKey, uint64_t, ObjectKeyHash> tl_cur = sem_initial_values_;
    std::unordered_map<ObjectKey, uint32_t, ObjectKeyHash> bin_tokens;
    std::unordered_map<ObjectKey, uint64_t, ObjectKeyHash> sem_last_sig_lq;

    struct WaitEntry {
        uint64_t req_val = 0;
        size_t   node_idx = 0;
        bool operator>(const WaitEntry& o) const noexcept { return req_val > o.req_val; }
    };
    using WaitMinHeap = std::priority_queue<WaitEntry, std::vector<WaitEntry>, std::greater<WaitEntry>>;
    std::unordered_map<ObjectKey, WaitMinHeap, ObjectKeyHash> tl_waiters;
    std::unordered_map<ObjectKey, std::vector<size_t>, ObjectKeyHash> bin_waiters;

    std::vector<uint32_t> unsatisfied(N, 0u);
    std::vector<uint8_t>  scheduled(N, 0u);
    std::vector<uint8_t>  enqueued(N, 0u);

    // Ready min-heap sorted deterministically by (capture_seq, logical_queue_id, queue_seq, node_id)
    auto ready_cmp = [&](size_t a, size_t b) {
        const auto& na = nodes_[a];
        const auto& nb = nodes_[b];
        if (na.capture_seq != nb.capture_seq) return na.capture_seq > nb.capture_seq;
        if (na.logical_queue_id != nb.logical_queue_id) return na.logical_queue_id > nb.logical_queue_id;
        if (na.queue_seq != nb.queue_seq) return na.queue_seq > nb.queue_seq;
        return na.node_id > nb.node_id;
    };
    std::priority_queue<size_t, std::vector<size_t>, decltype(ready_cmp)> ready(ready_cmp);

    auto arm_node = [&](size_t idx) {
        if (!active[idx] || scheduled[idx] || enqueued[idx]) return;
        const auto& n = nodes_[idx];
        uint32_t rem = 0u;
        for (const auto& w : n.waits) {
            if (w.is_timeline) {
                uint64_t cur = 0ull;
                auto it = tl_cur.find(w.sem);
                if (it != tl_cur.end()) cur = it->second;
                if (cur < w.value) {
                    rem++;
                    tl_waiters[w.sem].push({w.value, idx});
                }
            } else {
                uint32_t tok = 0u;
                auto it = bin_tokens.find(w.sem);
                if (it != bin_tokens.end()) tok = it->second;
                if (tok == 0u) {
                    rem++;
                    bin_waiters[w.sem].push_back(idx);
                }
            }
        }
        unsatisfied[idx] = rem;
        if (rem == 0u) {
            enqueued[idx] = 1u;
            ready.push(idx);
        }
    };

    // Arm head of every logical queue + all HostSignal nodes
    for (const auto& kv : lq_nodes) {
        lq_cursor[kv.first] = 0u;
        if (!kv.second.empty()) arm_node(kv.second[0]);
    }
    for (size_t i = 0; i < N; ++i) {
        if (active[i] && is_unscheduled_signal(nodes_[i].kind)) arm_node(i);
    }

    size_t total_active = 0;
    for (size_t i = 0; i < N; ++i) if (active[i]) total_active++;
    res.schedule.reserve(total_active);

    while (!ready.empty()) {
        size_t idx = ready.top();
        ready.pop();
        if (scheduled[idx]) continue;
        const auto& n = nodes_[idx];

        // Verify binary tokens are still available at consumption time (one-shot semantics!)
        bool bin_shortage = false;
        for (const auto& w : n.waits) {
            if (!w.is_timeline && bin_tokens[w.sem] == 0u) {
                bin_shortage = true;
                break;
            }
        }
        if (bin_shortage) {
            enqueued[idx] = 0u;
            arm_node(idx);
            continue;
        }

        bool need_barrier = false;
        for (const auto& w : n.waits) {
            auto sit = sem_last_sig_lq.find(w.sem);
            if (sit != sem_last_sig_lq.end() && sit->second != n.logical_queue_id) {
                need_barrier = true;
            }
            if (!w.is_timeline) {
                bin_tokens[w.sem]--;
            }
        }

        scheduled[idx] = 1u;
        res.schedule.push_back({n.node_id, phys_q[idx], need_barrier});

        // Advance logical queue head
        if (!is_unscheduled_signal(n.kind)) {
            auto& cur = lq_cursor[n.logical_queue_id];
            cur++;
            const auto& vec = lq_nodes[n.logical_queue_id];
            if (cur < vec.size()) arm_node(vec[cur]);
        }

        // Publish signals & wake waiting nodes
        for (const auto& s : n.signals) {
            sem_last_sig_lq[s.sem] = n.logical_queue_id;
            if (s.is_timeline) {
                auto& cur_v = tl_cur[s.sem];
                if (s.value > cur_v) {
                    cur_v = s.value;
                    auto wit = tl_waiters.find(s.sem);
                    if (wit != tl_waiters.end()) {
                        auto& pq = wit->second;
                        while (!pq.empty() && pq.top().req_val <= cur_v) {
                            size_t widx = pq.top().node_idx;
                            pq.pop();
                            if (!scheduled[widx] && unsatisfied[widx] > 0u) {
                                if (--unsatisfied[widx] == 0u && !enqueued[widx]) {
                                    enqueued[widx] = 1u;
                                    ready.push(widx);
                                }
                            }
                        }
                    }
                }
            } else {
                bin_tokens[s.sem]++;
                auto wit = bin_waiters.find(s.sem);
                if (wit != bin_waiters.end() && !wit->second.empty()) {
                    std::vector<size_t> woken;
                    woken.swap(wit->second);
                    for (size_t widx : woken) {
                        if (!scheduled[widx] && unsatisfied[widx] > 0u) {
                            if (--unsatisfied[widx] == 0u && !enqueued[widx]) {
                                enqueued[widx] = 1u;
                                ready.push(widx);
                            }
                        }
                    }
                }
            }
        }
    }

    if (res.schedule.size() == total_active) {
        res.ok = true;
        return res;
    }

    // Diagnose EVERY unscheduled frontier node with exact cause (MissingProducer / BinaryDoubleConsume / Cycle)
    res.ok = false;
    for (const auto& kv : lq_nodes) {
        size_t pos = lq_cursor[kv.first];
        if (pos >= kv.second.size()) continue;
        size_t idx = kv.second[pos];
        const auto& n = nodes_[idx];
        for (const auto& w : n.waits) {
            if (w.is_timeline) {
                uint64_t cur = tl_cur.count(w.sem) ? tl_cur.at(w.sem) : 0ull;
                if (cur >= w.value) continue;
                uint64_t max_av = max_sig_val.count(w.sem) ? max_sig_val.at(w.sem) : 0ull;
                DiagnosticKind dk = (max_av < w.value) ? DiagnosticKind::MissingProducer : DiagnosticKind::Cycle;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "Blocked on timeline sem=0x%llx(gen=%u) wait=%llu cur=%llu max_signal=%llu",
                              (unsigned long long)w.sem.handle, w.sem.generation,
                              (unsigned long long)w.value, (unsigned long long)cur, (unsigned long long)max_av);
                res.diagnostics.push_back({dk, n.node_id, n.frame_id, n.logical_queue_id, phys_q[idx],
                                           w.sem, w.value, max_av, buf});
            } else {
                if (bin_tokens[w.sem] > 0u) continue;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "Blocked on binary sem=0x%llx(gen=%u) (missing signal or double-consumed)",
                              (unsigned long long)w.sem.handle, w.sem.generation);
                res.diagnostics.push_back({DiagnosticKind::BinaryDoubleConsume, n.node_id, n.frame_id,
                                           n.logical_queue_id, phys_q[idx], w.sem, 0u, 0u, buf});
            }
        }
    }
    return res;
}

std::vector<uint64_t> SyncGraph::closure_for_target_frame(uint64_t max_target_frame) const {
    const size_t N = nodes_.size();
    std::vector<uint8_t> needed(N, 0u);
    std::queue<size_t> q;

    // Build reverse index: semaphore -> producers (timeline value, node_idx)
    std::unordered_map<ObjectKey, std::vector<std::pair<uint64_t, size_t>>, ObjectKeyHash> tl_prods;
    std::unordered_map<ObjectKey, std::vector<size_t>, ObjectKeyHash> bin_prods;
    std::unordered_map<uint64_t, std::vector<size_t>> lq_order;
    std::vector<size_t> pos_in_lq(N, 0u);

    for (size_t i = 0; i < N; ++i) {
        const auto& n = nodes_[i];
        if (n.has_explicit_commit && n.commit_result != 0) continue;
        if (!is_unscheduled_signal(n.kind)) {
            auto& v = lq_order[n.logical_queue_id];
            pos_in_lq[i] = v.size();
            v.push_back(i);
        }
        for (const auto& s : n.signals) {
            if (s.is_timeline) tl_prods[s.sem].push_back({s.value, i});
            else bin_prods[s.sem].push_back(i);
        }
        if (n.frame_id <= max_target_frame) {
            needed[i] = 1u;
            q.push(i);
        }
    }

    auto mark = [&](size_t idx) {
        if (!needed[idx]) {
            needed[idx] = 1u;
            q.push(idx);
        }
    };

    while (!q.empty()) {
        size_t idx = q.front();
        q.pop();
        const auto& n = nodes_[idx];

        // 1. All preceding nodes on the same logical queue
        if (!is_unscheduled_signal(n.kind) && pos_in_lq[idx] > 0u) {
            mark(lq_order[n.logical_queue_id][pos_in_lq[idx] - 1u]);
        }

        // 2. Minimal satisfying producer for every wait (pulls in future-frame producers automatically!)
        for (const auto& w : n.waits) {
            if (w.is_timeline) {
                auto iit = sem_initial_values_.find(w.sem);
                if (iit != sem_initial_values_.end() && iit->second >= w.value) continue;
                auto pit = tl_prods.find(w.sem);
                if (pit == tl_prods.end()) continue;
                size_t best_idx = SIZE_MAX;
                uint64_t best_val = UINT64_MAX;
                for (const auto& pr : pit->second) {
                    if (pr.first >= w.value && pr.first < best_val) {
                        best_val = pr.first;
                        best_idx = pr.second;
                    }
                }
                if (best_idx != SIZE_MAX) mark(best_idx);
            } else {
                auto pit = bin_prods.find(w.sem);
                if (pit != bin_prods.end()) {
                    for (size_t pidx : pit->second) mark(pidx);
                }
            }
        }
    }

    std::vector<uint64_t> out;
    for (size_t i = 0; i < N; ++i) {
        if (needed[i]) out.push_back(nodes_[i].node_id);
    }
    return out;
}

SyncPlanResult SyncGraph::plan_single_queue() const {
    PhysicalQueueTopology sq{};
    sq.num_hw_queues = 1u;
    sq.dedicated_upload_queue = false;
    return solve(sq);
}

std::vector<SyncDiagnostic> SyncGraph::check_capture_order_deadlocks(const PhysicalQueueTopology& topo) const {
    // Simulate strict FIFO per *physical* queue in capture order (modeling naive capture-order replay).
    // Any node that blocks here while the logical graph `solve(topo)` succeeds is a PhysicalAliasDeadlock!
    std::vector<SyncDiagnostic> diags;
    const size_t N = nodes_.size();
    if (N == 0u) return diags;

    std::vector<uint8_t> active(N, 1u);
    std::vector<uint32_t> phys_q(N, 0u);
    std::unordered_map<uint32_t, std::vector<size_t>> pq_nodes;
    size_t total_active = 0u;
    for (size_t i = 0; i < N; ++i) {
        if (nodes_[i].has_explicit_commit && nodes_[i].commit_result != 0) {
            active[i] = 0u;
            continue;
        }
        total_active++;
        phys_q[i] = topo.map_physical(nodes_[i].logical_queue_id, nodes_[i].compat_slot, nodes_[i].kind);
        if (!is_unscheduled_signal(nodes_[i].kind)) {
            pq_nodes[phys_q[i]].push_back(i);
        }
    }

    std::unordered_map<uint32_t, size_t> pq_cur;
    std::unordered_map<ObjectKey, uint64_t, ObjectKeyHash> tl_cur = sem_initial_values_;
    std::unordered_map<ObjectKey, uint32_t, ObjectKeyHash> bin_tok;
    std::vector<uint8_t> done(N, 0u);

    auto can_run = [&](size_t idx) -> bool {
        for (const auto& w : nodes_[idx].waits) {
            if (w.is_timeline) {
                auto it = tl_cur.find(w.sem);
                uint64_t cv = (it != tl_cur.end()) ? it->second : 0ull;
                if (cv < w.value) return false;
            } else {
                auto it = bin_tok.find(w.sem);
                if (it == bin_tok.end() || it->second == 0u) return false;
            }
        }
        return true;
    };

    size_t executed = 0u;
    bool progress = true;
    while (progress) {
        progress = false;
        for (size_t i = 0; i < N; ++i) {
            if (active[i] && !done[i] && is_unscheduled_signal(nodes_[i].kind) && can_run(i)) {
                done[i] = 1u;
                executed++;
                progress = true;
                for (const auto& s : nodes_[i].signals) {
                    if (s.is_timeline) {
                        auto& cv = tl_cur[s.sem];
                        if (s.value > cv) cv = s.value;
                    } else {
                        bin_tok[s.sem]++;
                    }
                }
            }
        }
        for (const auto& kv : pq_nodes) {
            auto& pos = pq_cur[kv.first];
            while (pos < kv.second.size()) {
                size_t idx = kv.second[pos];
                if (!can_run(idx)) break;
                for (const auto& w : nodes_[idx].waits) {
                    if (!w.is_timeline) bin_tok[w.sem]--;
                }
                for (const auto& s : nodes_[idx].signals) {
                    if (s.is_timeline) {
                        auto& cv = tl_cur[s.sem];
                        if (s.value > cv) cv = s.value;
                    } else {
                        bin_tok[s.sem]++;
                    }
                }
                done[idx] = 1u;
                pos++;
                executed++;
                progress = true;
            }
        }
    }

    if (executed < total_active) {
        for (const auto& kv : pq_nodes) {
            size_t pos = pq_cur[kv.first];
            if (pos >= kv.second.size()) continue;
            size_t idx = kv.second[pos];
            const auto& n = nodes_[idx];
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "Capture-order physical queue alias deadlock on pq=%u at node=%llu (lq=0x%llx, frame=%llu)",
                          kv.first, (unsigned long long)n.node_id, (unsigned long long)n.logical_queue_id,
                          (unsigned long long)n.frame_id);
            diags.push_back({DiagnosticKind::PhysicalAliasDeadlock, n.node_id, n.frame_id,
                             n.logical_queue_id, kv.first, {}, 0u, 0u, buf});
        }
    }
    return diags;
}

} // namespace smrast::sync
