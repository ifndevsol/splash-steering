// Modified for activation steering. See NOTICE.
#pragma once

#include "metal/MetalBackend.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash {
class SteeringSpec;
}

namespace splash::model {

inline constexpr uint32_t kSvecMaxVectors = 8u;
// A complete 8192-wide F32 source then fits in 32 MiB.
inline constexpr uint32_t kSvecMaxLayers = 1024u;
inline constexpr uint32_t kSvecMaxRank = 1u;

// A site is a semantic boundary, not a particular buffer or a model name. A
// mixer branch is only available before it is added to the residual.
enum class SteeringSite : uint8_t { Residual, Mixer, FfnBranch };
struct SteeringLayout final {
  uint32_t layers = 0, hiddenSize = 0;
  bool mixer = false;
  // Repeated weights: require an explicit full logical depth, not a physical prefix.
  bool logical = false;
  // Only targets that expose the complete FFN contribution before merging it.
  bool ffnBranch = false;
  bool operator==(const SteeringLayout &) const = default;
};

class SteeringBank;

// Transpose the file masks once at load: a site has at most eight bank
// slots, even when the number of logical layers needs several words.
struct SteeringSlots final {
  uint8_t residual = 0, mixer = 0, ffnBranch = 0;

  [[nodiscard]] uint8_t mask(SteeringSite site) const noexcept {
    switch (site) {
    case SteeringSite::Residual: return residual;
    case SteeringSite::Mixer: return mixer;
    case SteeringSite::FfnBranch: return ffnBranch;
    }
    return 0;
  }
};

// The bank outlives each chunk. Only the selected slots are unioned; the
// directions and coefficients remain in request order.
struct SteeringPlan final {
  std::span<const SteeringSlots> slots;
  uint8_t selected = 0;
  bool uniform = true;

  void include(const SteeringBank *bank, const SteeringSpec &spec, const SteeringSpec &first);
  [[nodiscard]] bool active(SteeringSite site, uint32_t layer) const noexcept {
    if (!selected || layer >= slots.size()) return false;
    return selected & slots[layer].mask(site);
  }
};

struct SteeringVector final {
  std::string name;
  uint32_t numLayers = 0;
  uint32_t hiddenSize = 0;
  uint32_t rank = 0;
  std::array<uint8_t, 32> contentDigest{};
  std::vector<metal::MetalBuffer> ffnLayers, attnLayers;
};

// Loads and validates binary SVEC steering vectors into shared Metal
// buffers (at most kSvecMaxVectors, 8, per bank).
class SteeringBank final {
public:
  [[nodiscard]] static std::shared_ptr<const SteeringBank> open(metal::MetalBackend &backend,
                                                                std::span<const std::string> paths,
                                                                SteeringLayout target);
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] SteeringLayout layout() const noexcept { return layout_; }
  uint32_t load(metal::MetalBackend &backend, const std::string &path, SteeringLayout target);

  // Stable across restarts, renames and bank ordering.
  [[nodiscard]] std::array<uint64_t, 2> cacheKey(uint32_t vectorId, float projScale,
                                                 float addScale) const;

  [[nodiscard]] int32_t find(std::string_view name) const noexcept;
  [[nodiscard]] bool empty() const noexcept { return vectors_.empty(); }
  [[nodiscard]] size_t size() const noexcept { return vectors_.size(); }

  [[nodiscard]] metal::MetalBuffer layerBuffer(uint32_t vectorId,
                                               uint32_t layer,
                                               SteeringSite site) const noexcept;

  [[nodiscard]] std::vector<std::string> names() const;

private:
  friend struct SteeringPlan;
  SteeringLayout layout_{};
  uint64_t allocatedBytes_ = 0;
  std::vector<SteeringVector> vectors_;
  std::vector<SteeringSlots> slots_;
};

} // namespace splash::model
