#pragma once

#include "model/SlotIndex.hpp"

#include <cstdint>
#include <span>

namespace splash::model {

// Decode reads at most one expert ahead. Keep the first on ties, as with the
// stable descending sort used for prefill, without sorting or allocating.
[[nodiscard]] inline uint32_t bestMissingExpert(std::span<const uint32_t> order, std::span<const float> sums,
                                               std::span<const uint32_t> slots) noexcept {
  uint32_t best = kNoSlot;
  for (const uint32_t id : order)
    if (slots[id] == kNoSlot && (best == kNoSlot || sums[id] > sums[best])) best = id;
  return best;
}

} // namespace splash::model
