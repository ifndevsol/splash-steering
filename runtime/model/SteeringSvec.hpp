// Modified by the Splash Steering fork (ifndevsol). See NOTICE.
#pragma once

#include "metal/MetalBackend.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

inline constexpr uint32_t kSvecMaxVectors = 8u;
inline constexpr uint32_t kSvecMaxLayers = 64u;
inline constexpr uint32_t kSvecMaxRank = 1u;

struct SteeringVector final {
  std::string name;
  uint32_t numLayers = 0;
  uint32_t hiddenSize = 0;
  uint32_t rank = 0;
  uint64_t ffnMask = 0;
  uint64_t attnMask = 0;
  std::array<uint8_t, 32> contentDigest{};
  std::array<metal::MetalBuffer, kSvecMaxLayers> ffnLayers{};
  std::array<metal::MetalBuffer, kSvecMaxLayers> attnLayers{};
};

// Loads and validates SVEC0001 binary steering vectors into shared Metal
// buffers (at most kSvecMaxVectors, 8, per bank).
class SteeringBank final {
public:
  uint32_t load(metal::MetalBackend &backend, const std::string &path,
                uint32_t targetLayers, uint32_t targetHiddenSize);

  // Stable across restarts, renames and bank ordering.
  [[nodiscard]] std::array<uint64_t, 2> cacheKey(uint32_t vectorId, float projScale,
                                                 float addScale) const;

  [[nodiscard]] int32_t find(std::string_view name) const noexcept;
  [[nodiscard]] bool empty() const noexcept { return vectors_.empty(); }
  [[nodiscard]] size_t size() const noexcept { return vectors_.size(); }

  [[nodiscard]] metal::MetalBuffer layerBuffer(uint32_t vectorId,
                                               uint32_t layer,
                                               bool isAttn) const noexcept;

  [[nodiscard]] std::vector<std::string> names() const;

private:
  std::vector<SteeringVector> vectors_;
};

} // namespace splash::model
