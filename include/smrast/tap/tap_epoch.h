#pragma once
// Concurrent Dual-Slot TapEpoch State Machine & Ticket Ownership (P0-07 / P2-03 / N01).
// Guarantees:
//   - Strict state transitions: Free -> Recording -> Submitted(ticket) -> Complete -> Free
//   - On WaitSemaphores timeout / VK_ERROR_DEVICE_LOST: transitions permanently to FaultedLeaked;
//     the slot is NEVER cleared, reused, overwritten, or destroyed while GPU work may still reference it.
//   - Dedicated asset ring slots are strictly isolated from present_rb so dump_present_ppm()
//     never perturbs Tap double-buffering slot alternation (0 -> 1 -> 0 -> 1).

#include <cstdint>

namespace smrast::tap {

enum class TapEpochState : uint8_t {
    Free          = 0,
    Recording     = 1,
    Submitted     = 2,
    Complete      = 3,
    FaultedLeaked = 4, // Wait failed/timed out: quarantine backing VkBuffer/VkDeviceMemory!
};

inline bool tap_epoch_is_reusable(TapEpochState s) noexcept {
    return s == TapEpochState::Free;
}

inline bool tap_epoch_is_faulted(TapEpochState s) noexcept {
    return s == TapEpochState::FaultedLeaked;
}

} // namespace smrast::tap
