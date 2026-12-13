#pragma once
// Unified Completion-Frontier Resource Retirement Queue (Section 5.6 — libsmrast_sync).
// Guarantees that deferred Vulkan / host resources are NEVER destroyed before
// their GPU completion ticket has retired, and are permanently quarantined (leaked
// rather than use-after-freed) if a fence/timeline timeout faults the device.

#include <cstdint>
#include <deque>
#include <functional>

namespace smrast::sync {

class RetirementQueue {
public:
    void defer(uint64_t ticket, std::function<void()> destroy_fn);

    // Executes and pops all deferred destructors with entry.ticket <= completed_ticket.
    // No-op if faulted() is true. Returns number of retired entries.
    size_t retire_up_to(uint64_t completed_ticket);

    // Marks the queue permanently faulted (e.g., on VK_TIMEOUT / VK_ERROR_DEVICE_LOST).
    // Pending destructors are quarantined and will NOT be invoked to prevent GPU UAF.
    void quarantine_on_fault();

    bool faulted() const noexcept { return faulted_; }
    size_t pending_count() const noexcept { return entries_.size(); }
    uint64_t retired_total() const noexcept { return retired_total_; }
    uint64_t quarantined_total() const noexcept { return quarantined_total_; }

    // Safe explicit flush when caller guarantees device idle and !faulted().
    size_t retire_all_if_healthy();

private:
    struct Entry {
        uint64_t ticket = 0u;
        std::function<void()> destroy_fn;
    };
    std::deque<Entry> entries_;
    bool faulted_ = false;
    uint64_t retired_total_ = 0u;
    uint64_t quarantined_total_ = 0u;
};

} // namespace smrast::sync
