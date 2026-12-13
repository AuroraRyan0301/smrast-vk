#include "smrast/sync/retirement_queue.h"

#include <algorithm>
#include <utility>

namespace smrast::sync {

void RetirementQueue::defer(uint64_t ticket, std::function<void()> destroy_fn) {
    if (!destroy_fn) return;
    if (faulted_) {
        quarantined_total_++;
        return;
    }
    entries_.push_back(Entry{ticket, std::move(destroy_fn)});
}

size_t RetirementQueue::retire_up_to(uint64_t completed_ticket) {
    if (faulted_) return 0u;
    size_t count = 0u;
    std::deque<Entry> remaining;
    while (!entries_.empty()) {
        Entry e = std::move(entries_.front());
        entries_.pop_front();
        if (e.ticket <= completed_ticket) {
            if (e.destroy_fn) e.destroy_fn();
            retired_total_++;
            count++;
        } else {
            remaining.push_back(std::move(e));
        }
    }
    entries_ = std::move(remaining);
    return count;
}

void RetirementQueue::quarantine_on_fault() {
    if (!faulted_) {
        faulted_ = true;
        quarantined_total_ += static_cast<uint64_t>(entries_.size());
        entries_.clear();
    }
}

size_t RetirementQueue::retire_all_if_healthy() {
    return retire_up_to(UINT64_MAX);
}

} // namespace smrast::sync
