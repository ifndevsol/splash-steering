// Modified by the Splash Steering fork (ifndevsol). See NOTICE.
#include "model/SteeringSvec.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace splash::model {
namespace {

constexpr char kSvecMagic[8] = {'S', 'V', 'E', 'C', '0', '0', '0', '1'};
constexpr uint32_t kSvecVersion = 1u;
constexpr uint32_t kSvecDtypeBf16 = 1u;
constexpr size_t kSvecNameBytes = 64u;

struct SvecHeader {
  char magic[8];
  uint32_t version;
  uint32_t numLayers;
  uint32_t hiddenSize;
  uint32_t rank;
  uint32_t dtype;
  uint32_t flags;
  uint64_t ffnLayerMask;
  uint64_t attnLayerMask;
  char name[kSvecNameBytes];
  uint32_t crc32;
  uint32_t reserved[3];
};

static_assert(sizeof(SvecHeader) == 128u, "SvecHeader must be 128 bytes");

uint32_t popcount64(uint64_t x) noexcept {
  return static_cast<uint32_t>(__builtin_popcountll(x));
}

uint32_t ieeeCrc32(uint32_t crc, const uint8_t *data, size_t len) noexcept {
  crc = ~crc;
  for (size_t i = 0; i < len; ++i) {
    crc ^= static_cast<uint32_t>(data[i]);
    for (int b = 0; b < 8; ++b) {
      const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

} // namespace

uint32_t SteeringBank::load(metal::MetalBackend &backend,
                            const std::string &path, uint32_t targetLayers,
                            uint32_t targetHiddenSize) {
  if (vectors_.size() >= kSvecMaxVectors) {
    throw std::runtime_error("too many steering vectors (limit 8)");
  }
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    throw std::runtime_error("failed to open steering vector: " + path);
  }
  const std::streamoff rawSize = in.tellg();
  if (rawSize < 0 || static_cast<uint64_t>(rawSize) < sizeof(SvecHeader)) {
    throw std::runtime_error("truncated steering vector header: " + path);
  }
  const uint64_t fileSize = static_cast<uint64_t>(rawSize);
  in.seekg(0);

  SvecHeader hdr{};
  if (!in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
    throw std::runtime_error("failed to read steering vector header: " + path);
  }
  if (std::memcmp(hdr.magic, kSvecMagic, sizeof(kSvecMagic)) != 0 ||
      hdr.version != kSvecVersion || hdr.dtype != kSvecDtypeBf16) {
    throw std::runtime_error("unsupported steering vector header: " + path);
  }
  if (!hdr.numLayers || hdr.numLayers > kSvecMaxLayers || !hdr.hiddenSize ||
      hdr.rank != kSvecMaxRank || hdr.hiddenSize != targetHiddenSize || hdr.numLayers > targetLayers) {
    throw std::runtime_error("invalid steering vector dimensions: " + path);
  }

  const uint64_t mask = hdr.ffnLayerMask | hdr.attnLayerMask;
  if (!mask || (hdr.numLayers < 64 && (mask >> hdr.numLayers) != 0)) {
    throw std::runtime_error("invalid steering vector layer masks: " + path);
  }
  const uint64_t ffnCount = popcount64(hdr.ffnLayerMask);
  const uint64_t attnCount = popcount64(hdr.attnLayerMask);
  const size_t layerBytes = size_t{hdr.hiddenSize} * sizeof(uint16_t);
  const uint64_t ffnBytes = ffnCount * layerBytes;
  const uint64_t attnBytes = attnCount * layerBytes;
  if (ffnBytes + attnBytes > UINT32_MAX || fileSize != sizeof(SvecHeader) + ffnBytes + attnBytes) {
    throw std::runtime_error("steering vector byte size mismatch: " + path);
  }

  std::vector<uint8_t> payload(static_cast<size_t>(ffnBytes + attnBytes));
  if (!payload.empty() &&
      !in.read(reinterpret_cast<char *>(payload.data()),
               static_cast<std::streamsize>(payload.size()))) {
    throw std::runtime_error("failed to read steering vector payload: " + path);
  }

  SvecHeader zeroCrc = hdr;
  zeroCrc.crc32 = 0u;
  uint32_t crc =
      ieeeCrc32(0u, reinterpret_cast<const uint8_t *>(&zeroCrc), sizeof(zeroCrc));
  if (!payload.empty()) {
    crc = ieeeCrc32(crc, payload.data(), payload.size());
  }
  if (crc != hdr.crc32) {
    throw std::runtime_error("steering vector CRC32 mismatch: " + path);
  }

  for (size_t i = 0; i < payload.size(); i += 2) {
    uint16_t bits;
    std::memcpy(&bits, payload.data() + i, sizeof(bits));
    if ((bits & 0x7f80u) == 0x7f80u)
      throw std::runtime_error("non-finite BF16 steering vector value: " + path);
  }

  SteeringVector vec;
  size_t nameLen = 0;
  while (nameLen < kSvecNameBytes && hdr.name[nameLen] != '\0') {
    ++nameLen;
  }
  vec.name.assign(hdr.name, nameLen);
  if (find(vec.name) >= 0) {
    throw std::runtime_error("duplicate steering vector name: " + vec.name);
  }
  // Hash the format, geometry, masks and actual BF16 bytes, not the name or its CRC.
  CC_SHA256_CTX hash;
  CC_SHA256_Init(&hash);
  CC_SHA256_Update(&hash, &hdr, offsetof(SvecHeader, name));
  CC_SHA256_Update(&hash, payload.data(), static_cast<CC_LONG>(payload.size()));
  CC_SHA256_Final(vec.contentDigest.data(), &hash);
  vec.numLayers = hdr.numLayers;
  vec.hiddenSize = hdr.hiddenSize;
  vec.rank = hdr.rank;
  vec.ffnMask = hdr.ffnLayerMask;
  vec.attnMask = hdr.attnLayerMask;

  const uint8_t *cursor = payload.data();
  for (uint32_t l = 0; l < hdr.numLayers; ++l) {
    if ((hdr.ffnLayerMask & (1ULL << l)) != 0ULL) {
      metal::MetalBuffer buf = backend.allocateBuffer(
          layerBytes, metal::BufferStorage::Shared, "steering-ffn");
      std::memcpy(buf.contents(), cursor, layerBytes);
      vec.ffnLayers[l] = std::move(buf);
      cursor += layerBytes;
    }
  }
  for (uint32_t l = 0; l < hdr.numLayers; ++l) {
    if ((hdr.attnLayerMask & (1ULL << l)) != 0ULL) {
      metal::MetalBuffer buf = backend.allocateBuffer(
          layerBytes, metal::BufferStorage::Shared, "steering-attn");
      std::memcpy(buf.contents(), cursor, layerBytes);
      vec.attnLayers[l] = std::move(buf);
      cursor += layerBytes;
    }
  }

  const uint32_t id = static_cast<uint32_t>(vectors_.size());
  vectors_.push_back(std::move(vec));
  return id;
}

std::array<uint64_t, 2> SteeringBank::cacheKey(uint32_t vectorId, float projScale,
                                                float addScale) const {
  const auto &digest = vectors_.at(vectorId).contentDigest;
  const auto scaleBits = [](float scale) {
    if (!std::isfinite(scale)) throw std::invalid_argument("steering scales must be finite");
    return std::bit_cast<uint32_t>(scale == 0.0F ? 0.0F : scale);
  };
  const uint32_t scales[] = {scaleBits(projScale), scaleBits(addScale)};
  CC_SHA256_CTX hash;
  CC_SHA256_Init(&hash);
  CC_SHA256_Update(&hash, digest.data(), digest.size());
  CC_SHA256_Update(&hash, scales, sizeof(scales));
  uint8_t bytes[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(bytes, &hash);
  std::array<uint64_t, 2> key;
  std::memcpy(key.data(), bytes, sizeof(key));
  return key;
}

int32_t SteeringBank::find(std::string_view name) const noexcept {
  for (size_t i = 0; i < vectors_.size(); ++i) {
    if (vectors_[i].name == name) {
      return static_cast<int32_t>(i);
    }
  }
  return -1;
}

metal::MetalBuffer SteeringBank::layerBuffer(uint32_t vectorId, uint32_t layer,
                                             bool isAttn) const noexcept {
  if (vectorId >= vectors_.size() || layer >= kSvecMaxLayers) {
    return {};
  }
  const SteeringVector &v = vectors_[vectorId];
  if (layer >= v.numLayers) {
    return {};
  }
  return isAttn ? v.attnLayers[layer] : v.ffnLayers[layer];
}

std::vector<std::string> SteeringBank::names() const {
  std::vector<std::string> out;
  out.reserve(vectors_.size());
  for (const auto &v : vectors_) {
    out.push_back(v.name);
  }
  return out;
}

} // namespace splash::model
