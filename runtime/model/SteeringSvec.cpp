// Modified for activation steering. See NOTICE.
#include "model/SteeringSvec.hpp"

#include "model/Model.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <CoreFoundation/CFCharacterSet.h>
#include <CoreFoundation/CFString.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace splash::model {
namespace {

struct MaskPair {
  uint64_t ffn, attn;
};
static_assert(sizeof(MaskPair) == 16);
constexpr uint32_t kSvecDtypeBf16 = 1u;
constexpr uint32_t kSvecFfnBranch = 1u;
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

// Match the converter and HTTP layer: Unicode L, M, N, P, S and internal ASCII spaces.
// A name accepted only by the native loader cannot be selected through the API.
bool printableName(CFStringRef name) {
  const CFIndex n = CFStringGetLength(name);
  for (CFIndex i = 0; i < n; ++i) {
    const UniChar c = CFStringGetCharacterAtIndex(name, i);
    if (c == ' ') continue;
    UTF32Char scalar = c;
    if (CFStringIsSurrogateHighCharacter(c)) {
      if (++i == n) return false;
      scalar = CFStringGetLongCharacterForSurrogatePair(c, CFStringGetCharacterAtIndex(name, i));
    }
    const auto member = [&](CFCharacterSetPredefinedSet set) {
      return CFCharacterSetIsLongCharacterMember(CFCharacterSetGetPredefined(set), scalar);
    };
    if (!member(kCFCharacterSetAlphaNumeric) && !member(kCFCharacterSetPunctuation) && !member(kCFCharacterSetSymbol))
      return false;
  }
  return true;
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

void SteeringPlan::include(const SteeringBank *bank, const SteeringSpec &spec, const SteeringSpec &first) {
  if (!spec.active() && !first.active()) return;
  uniform = uniform && spec == first;
  for (const SteeringOp &op : spec.operations()) {
    if (!bank || static_cast<uint32_t>(op.vectorId) >= bank->size() ||
        !std::isfinite(op.projScale) || !std::isfinite(op.addScale))
      throw std::invalid_argument("invalid steering operation");
    if (selected && slots.data() != bank->slots_.data())
      throw std::invalid_argument("mixed steering banks");
    slots = bank->slots_;
    selected |= 1u << op.vectorId;
  }
}

std::shared_ptr<const SteeringBank> SteeringBank::open(metal::MetalBackend &backend,
                                                        std::span<const std::string> paths, SteeringLayout target) {
  if (paths.empty()) return {};
  if (!target.layers || target.layers > kSvecMaxLayers)
    throw std::invalid_argument("no supported steering layout for this logical depth");
  if (paths.size() > kSvecMaxVectors) throw std::invalid_argument("too many steering vectors (limit 8)");
  auto bank = std::make_shared<SteeringBank>();
  for (const auto &path : paths) bank->load(backend, path, target);
  return bank;
}

uint32_t SteeringBank::load(metal::MetalBackend &backend, const std::string &path, SteeringLayout target) {
  if ((!empty() && layout_ != target) || target.layers > kSvecMaxLayers)
    throw std::runtime_error("inconsistent steering layout");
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
  // Legacy files always name the post-merge residual. Require v2 when
  // changing that boundary, even if a single mask pair fits in the header.
  const bool branch = hdr.flags == kSvecFfnBranch;
  const bool extended = hdr.numLayers > 64 || branch;
  if (std::memcmp(hdr.magic, extended ? "SVEC0002" : "SVEC0001", sizeof(hdr.magic)) != 0 ||
      hdr.version != (extended ? 2u : 1u) || hdr.dtype != kSvecDtypeBf16 || (hdr.flags & ~kSvecFfnBranch) ||
      std::ranges::any_of(hdr.reserved, [](uint32_t value) { return value != 0; })) {
    throw std::runtime_error("unsupported steering vector header: " + path);
  }
  if (!hdr.numLayers || hdr.numLayers > kSvecMaxLayers || !hdr.hiddenSize ||
      hdr.rank != kSvecMaxRank || hdr.hiddenSize != target.hiddenSize || hdr.numLayers > target.layers ||
      (target.logical && hdr.numLayers != target.layers)) {
    throw std::runtime_error("invalid steering vector dimensions: " + path);
  }

  // Word 0 stays in the compatible 128-byte header. Further pairs, in
  // logical order, precede the BF16 rows. Both CRC and cache key cover them.
  std::array<MaskPair, (kSvecMaxLayers + 63) / 64> masks{};
  masks[0] = {hdr.ffnLayerMask, hdr.attnLayerMask};
  const uint32_t words = (hdr.numLayers + 63) / 64;
  const size_t extra = (words - 1) * sizeof(MaskPair);
  if (extra && !in.read(reinterpret_cast<char *>(masks.data() + 1), static_cast<std::streamsize>(extra)))
    throw std::runtime_error("truncated steering vector masks: " + path);
  const auto &last = masks[words - 1];
  const uint32_t used = hdr.numLayers % 64;
  if (used && (last.ffn | last.attn) >> used)
    throw std::runtime_error("invalid steering vector layer masks: " + path);
  uint32_t rows = 0;
  bool hasFfn = false;
  for (uint32_t i = 0; i < words; ++i) {
    if (masks[i].attn && !target.mixer)
      throw std::runtime_error("this target has no separate steering mixer branch: " + path);
    hasFfn |= masks[i].ffn != 0;
    rows += std::popcount(masks[i].ffn) + std::popcount(masks[i].attn);
  }
  if (branch && (!target.ffnBranch || !hasFfn))
    throw std::runtime_error("FFN branch steering needs a pre-merge target and FFN rows: " + path);
  const size_t layerBytes = size_t{hdr.hiddenSize} * sizeof(uint16_t);
  const size_t bytes = rows * layerBytes;
  if (!rows || bytes > (32u << 20) || fileSize != sizeof(SvecHeader) + extra + bytes)
    throw std::runtime_error("steering vector byte size mismatch: " + path);
  std::vector<uint8_t> payload(bytes);
  if (!in.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(bytes)))
    throw std::runtime_error("failed to read steering vector payload: " + path);

  SvecHeader zeroCrc = hdr;
  zeroCrc.crc32 = 0u;
  uint32_t crc =
      ieeeCrc32(0u, reinterpret_cast<const uint8_t *>(&zeroCrc), sizeof(zeroCrc));
  if (extra) crc = ieeeCrc32(crc, reinterpret_cast<const uint8_t *>(masks.data() + 1), extra);
  crc = ieeeCrc32(crc, payload.data(), payload.size());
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
  if (!nameLen || nameLen == kSvecNameBytes || hdr.name[0] == ' ' || hdr.name[nameLen - 1] == ' ' ||
      std::any_of(hdr.name + nameLen, hdr.name + kSvecNameBytes, [](char c) { return c != 0; }))
    throw std::runtime_error("invalid steering name or padding: " + path);
  const auto name = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8 *>(hdr.name), nameLen,
                                            kCFStringEncodingUTF8, false);
  if (!name) throw std::runtime_error("invalid UTF-8 steering name: " + path);
  const bool printable = printableName(name);
  CFRelease(name);
  if (!printable) throw std::runtime_error("non-printable steering name: " + path);
  vec.name.assign(hdr.name, nameLen);
  if (find(vec.name) >= 0) {
    throw std::runtime_error("duplicate steering vector name: " + vec.name);
  }
  // Hash the format, geometry, masks and actual BF16 bytes, not the name or its CRC.
  CC_SHA256_CTX hash;
  CC_SHA256_Init(&hash);
  CC_SHA256_Update(&hash, &hdr, offsetof(SvecHeader, name));
  if (extra) CC_SHA256_Update(&hash, masks.data() + 1, static_cast<CC_LONG>(extra));
  CC_SHA256_Update(&hash, payload.data(), static_cast<CC_LONG>(payload.size()));
  CC_SHA256_Final(vec.contentDigest.data(), &hash);
  vec.numLayers = hdr.numLayers;
  vec.hiddenSize = hdr.hiddenSize;
  vec.rank = hdr.rank;

  // One allocation per file, not one page-rounded buffer per layer. Build
  // suffix views once: MetalBuffer::from itself allocates on the host.
  auto buffer = backend.allocateBuffer(payload.size(), metal::BufferStorage::Shared, "steering");
  std::memcpy(buffer.contents(), payload.data(), payload.size());
  size_t offset = 0;
  const auto bind = [&](auto &layers, uint64_t MaskPair::*field) {
    layers.resize(hdr.numLayers);
    for (uint32_t layer = 0; layer < hdr.numLayers; ++layer) {
      if (!((masks[layer / 64].*field) & (uint64_t{1} << (layer % 64)))) continue;
      layers[layer] = buffer.from(offset);
      offset += layerBytes;
    }
  };
  bind(vec.ffnLayers, &MaskPair::ffn);
  bind(vec.attnLayers, &MaskPair::attn);

  static_assert(kSvecMaxVectors <= 8);
  const uint32_t id = static_cast<uint32_t>(vectors_.size());
  if (vectors_.empty()) slots_.resize(target.layers);
  vectors_.push_back(std::move(vec));
  for (uint32_t i = 0; i < hdr.numLayers; ++i) {
    if (vectors_.back().ffnLayers[i]) {
      auto &slots = branch ? slots_[i].ffnBranch : slots_[i].residual;
      slots |= 1u << id;
    }
    if (vectors_.back().attnLayers[i]) slots_[i].mixer |= 1u << id;
  }
  allocatedBytes_ += buffer.allocatedBytes();
  layout_ = target;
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
                                             SteeringSite site) const noexcept {
  if (vectorId >= vectors_.size() || layer >= slots_.size() || !(slots_[layer].mask(site) & (1u << vectorId)))
    return {};
  // A set bit also proves the row exists in this file, possibly shorter
  // than the target. An FFN row belongs to exactly one of the two sites.
  const SteeringVector &v = vectors_[vectorId];
  return site == SteeringSite::Mixer ? v.attnLayers[layer] : v.ffnLayers[layer];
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
