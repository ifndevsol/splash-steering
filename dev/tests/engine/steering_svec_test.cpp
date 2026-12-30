// Standalone: pass the path to splash.metallib.
#include "TestFiles.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/SteeringSvec.hpp"

#include <bit>
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <zlib.h>

using namespace splash;

int main(int argc, char **argv) {
  using enum model::SteeringSite;
  assert(argc == 2);
  model::ModelDescriptor descriptor{};
  for (const model::TargetLayout &target : std::array<model::TargetLayout, 4>{
           model::Qwen3_8Layout{}, model::Qwen3_6MoeLayout{}, model::kQwen3_5_122BLayout, model::FlintLayout{}}) {
    descriptor.target = target;
    if (!descriptor.supportsSteering()) {
      std::fprintf(stderr, "missing residual site: %s\n", std::string(descriptor.family()).c_str());
      return 1;
    }
    std::visit([&](const auto &layout) {
      const auto profile = descriptor.steeringLayout();
      assert(profile.layers == layout.layers && profile.hiddenSize == layout.hiddenSize);
      assert(profile.mixer && !profile.logical && !profile.ffnBranch);
    }, target);
  }
  descriptor.target = model::kQwen4_35BLayout;
  assert(descriptor.supportsSteering());
  assert(descriptor.steeringLayout().mixer && descriptor.steeringLayout().ffnBranch);
  descriptor.target = model::Qwen4ExpLayout{};
  assert(descriptor.supportsSteering());
  assert(descriptor.steeringLayout().mixer && descriptor.steeringLayout().ffnBranch);
  std::get<model::Qwen4ExpLayout>(descriptor.target).loopPasses = 2;
  assert(!descriptor.supportsSteering());
  descriptor.target = model::kQwen4_35BLayout.withLoop(12, 28, 2, 1ULL << 15);
  const auto loop = descriptor.steeringLayout();
  if (!loop.logical || !loop.mixer || !loop.ffnBranch || loop.layers != 56)
    throw std::runtime_error("missing Qwen4 logical steering site");
  descriptor.target = model::kQwen4_35BLayout.withLoop(12, 28, 3, 1ULL << 15);
  if (!descriptor.steeringLayout().logical || descriptor.steeringLayout().layers != 72) {
    std::fprintf(stderr, "missing 72-application steering layout\n");
    return 1;
  }
  descriptor.target = model::kQwen4_35BLayout.withLoop(12, 28, 2, 1ULL << 10);
  assert(!descriptor.supportsSteering());
  descriptor.target = model::Inkling2LoopLayout{};
  assert(descriptor.steeringLayout().logical && descriptor.steeringLayout().mixer &&
         !descriptor.steeringLayout().ffnBranch);
  for (const model::TargetLayout &target : {model::TargetLayout{model::MuseGlimmerLayout{}},
                                             model::TargetLayout{model::NemoChonkLayout{}}}) {
    descriptor.target = target;
    assert(descriptor.steeringLayout().mixer && !descriptor.steeringLayout().logical &&
           !descriptor.steeringLayout().ffnBranch);
  }
  metal::MetalBackend backend(argv[1]);
  model::SteeringBank bank;
  test::TemporaryDirectory root("steering-svec");
  const auto tmp = (root.path() / "direction.svec").string();

  auto load = [&](model::SteeringBank &dst, uint32_t rank, uint64_t ffn, uint64_t attn,
                  uint16_t value, uint32_t layers = 2, std::string_view name = "x",
                  uint32_t targetLayers = 64, uint32_t targetWidth = 1,
                  bool mixer = true, bool logical = false, uint32_t flags = 0, uint32_t reserved = 0,
                  uint32_t version = 1) {
    std::string bytes(version == 1 ? "SVEC0001" : "SVEC0002");
    auto append = [&](auto x) { bytes.append(reinterpret_cast<const char *>(&x), sizeof(x)); };
    for (auto x : {version, layers, 1u, rank, 1u, flags}) append(x);
    append(ffn);
    append(attn);
    bytes += name;
    bytes.resize(128);
    bytes.replace(116, sizeof(reserved), reinterpret_cast<const char *>(&reserved), sizeof(reserved));
    for (unsigned i = 0; i < rank * (std::popcount(ffn) + std::popcount(attn)); ++i) append(value);
    const uint32_t crc = crc32(0, reinterpret_cast<const Bytef *>(bytes.data()), bytes.size());
    bytes.replace(112, sizeof(crc), reinterpret_cast<const char *>(&crc), sizeof(crc));
    test::writeFile(tmp, bytes);
    return dst.load(backend, tmp, {targetLayers, targetWidth, mixer, logical, true});
  };
  auto reject = [&](auto... args) {
    try {
      load(bank, args...);
    } catch (const std::runtime_error &) {
      assert(bank.empty());
      return;
    }
    throw std::runtime_error("accepted invalid SVEC");
  };
  model::SteeringBank branches;
  try {
    load(branches, 1, 1, 1, 0x3f80, 40, "both", 40, 1, true, false, 1, 0, 2);
  } catch (const std::runtime_error &error) {
    std::fprintf(stderr, "missing Qwen4 pre-merge sites: %s\n", error.what());
    return 1;
  }
  assert(branches.layerBuffer(0, 0, Mixer) && branches.layerBuffer(0, 0, FfnBranch));
  load(branches, 1, 1, 0, 0x3f80, 40, "legacy", 40);
  assert(!branches.layerBuffer(0, 0, Residual) && branches.layerBuffer(1, 0, Residual));
  assert(!branches.layerBuffer(1, 0, FfnBranch));
  model::SteeringPlan mixed;
  mixed.include(&branches, {1, 0, 1}, {1, 0, 1});
  assert(mixed.active(Residual, 0) && !mixed.active(FfnBranch, 0) && !mixed.active(Mixer, 0));
  mixed.include(&branches, {0, 0, 1}, {1, 0, 1});
  assert(!mixed.uniform && mixed.active(Residual, 0) && mixed.active(FfnBranch, 0) && mixed.active(Mixer, 0));
  reject(1, 0, 1, 0, 40, "no-ffn", 40, 1, true, false, 1, 0, 2);
  reject(1, 1, 1, 0, 40, "no-flag", 40, 1, true, false, 0, 0, 2);
  reject(1, 1, 1, 0, 40, "unknown", 40, 1, true, false, 3, 0, 2);
  reject(2, 1, 0, 0);
  reject(0, 1, 0, 0);
  reject(1, 0, 0, 0);
  reject(1, 4, 0, 0);
  reject(1, 1, 4, 0);
  reject(1, 1, 0, 0x7f80);
  reject(1, 0, 1, 0xff80);
  reject(1, 1, 1, 0x7fc1);
  reject(1, 1, 0, 0, 65);
  reject(1, 1, 0, 0, 72, "x", 72, 1, true, true);  // Impossible depth in an old file.
  reject(1, 1, 0, 0, 2, "x", 1);
  reject(1, 1, 0, 0, 2, "x", 2, 2);
  reject(1, 1, 1, 0, 2, "x", 2, 1, false);  // Never partially apply a two-site file.
  reject(1, 1, 0, 0, 2, "x", 3, 1, false, true);  // Ambiguous loop extent.
  reject(1, 1, 0, 0, 2, "x", 2, 1, true, false, 1);
  reject(1, 1, 0, 0, 2, "x", 2, 1, true, false, 0, 1);
  for (const auto invalid : {"", "\n", " ", " leading", "trailing ", "\xff", "a\u00a0b", "a\u2028b", "a\ue000b"})
    reject(1, 1, 0, 0, 2, invalid);
  reject(1, 1, 0, 0, 2, std::string("a\0b", 3));
  reject(1, 1, 0, 0, 2, std::string(64, 'a'));
  // Change only otherwise valid bytes. These failures must not publish an
  // entry, retain an allocation, or disturb a bank in use.
  model::SteeringBank full;
  load(full, 1, 1, 0, 0x3f80, 2, "first");
  const auto original = full.cacheKey(0, 0, 1);
  auto rejectFile = [&](const std::vector<uint8_t> &bytes) {
    test::writeFile(tmp, bytes);
    const auto names = full.names();
    const auto allocated = full.allocatedBytes();
    try {
      full.load(backend, tmp, full.layout());
    } catch (const std::runtime_error &) {
      assert(full.names() == names && full.allocatedBytes() == allocated);
      assert(full.cacheKey(0, 0, 1) == original);
      return;
    }
    throw std::runtime_error("unexpectedly appended a steering vector");
  };
  rejectFile(test::readFile(tmp));  // Duplicate name.
  model::SteeringBank source;
  load(source, 1, 1, 0, 0x3f80, 2, "next");
  const auto valid = test::readFile(tmp);
  for (size_t offset : {48u, 112u, 128u}) {
    auto damaged = valid;
    damaged.at(offset) ^= 1;  // Name, checksum or a finite BF16 mantissa.
    rejectFile(damaged);
  }
  for (size_t length : {127u, 129u, 131u}) {
    auto resized = valid;
    resized.resize(length);
    rejectFile(resized);
  }
  for (unsigned i = 1; i < model::kSvecMaxVectors; ++i)
    load(full, 1, 1, 0, 0x3f80, 2, std::to_string(i));
  assert(full.size() == 8 && full.cacheKey(7, 0, 1) == original);
  rejectFile(valid);  // Ninth distinct name.

  model::SteeringBank unicode;
  load(unicode, 1, 1, 0, 0, 2, "方向 1 🧭");
  assert(unicode.find("方向 1 🧭") == 0);
  load(unicode, 1, 1, 0, 0, 2, std::string(63, 'a'));
  assert(unicode.find(std::string(63, 'a')) == 1);
  model::SteeringBank logical;
  load(logical, 1, 1ULL << 47, 0, 0x3f80, 48, "x", 48, 1, false, true);
  assert(logical.layerBuffer(0, 47, Residual).contents());
  assert(!logical.layerBuffer(0, 23, Residual).contents());
  constexpr auto top = 1ULL << 63;
  load(bank, 1, top, 1, 0x3f80, 64);
  const auto last = bank.layerBuffer(0, 63, Residual), mixer = bank.layerBuffer(0, 0, Mixer);
  assert(last.contents() && mixer.contents());
  assert(last.sizeBytes() == 4 && mixer.sizeBytes() == 2 && mixer.sameView(last.from(2)));
  assert(!last.overlaps(mixer, 2));
  assert(bank.allocatedBytes() == last.allocatedBytes() && bank.allocatedBytes() > 0);
  assert(!bank.layerBuffer(0, 64, Residual).contents());
  assert(!bank.layerBuffer(1, 0, Mixer).contents());

  model::SteeringPlan plan;
  const SteeringSpec spec{0, 1, 0};
  plan.include(nullptr, {}, {});
  assert(plan.uniform && !plan.active(Residual, 0) && !plan.active(Mixer, 0));
  plan.include(&bank, spec, spec);
  assert(plan.uniform && plan.active(Residual, 63) && !plan.active(Residual, 64));
  assert(plan.active(Mixer, 0) && !plan.active(Residual, 0) && !plan.active(Mixer, 63));
  plan.include(&bank, {}, spec);
  assert(!plan.uniform && plan.active(Residual, 63));
  for (const auto *source : {static_cast<model::SteeringBank *>(nullptr), &bank}) {
    try {
      plan.include(source, SteeringSpec{source ? 1 : 0, 0, 1}, {});
      assert(false);
    } catch (const std::invalid_argument &) {
    }
  }
  // The number of mask pairs follows the logical depth. Layer 64 must
  // never select layer 0. Keep the payload fixed when changing only a mask.
  const auto extended = [](uint32_t depth, uint64_t second, uint64_t third, uint32_t flags = 0) {
    std::string bytes("SVEC0002");
    const auto append = [&](auto value) { bytes.append(reinterpret_cast<const char *>(&value), sizeof(value)); };
    for (auto v : {2u, depth, 1u, 1u, 1u, flags}) append(v);
    append(uint64_t{1} << 63);
    append(uint64_t{1});
    bytes += "deep";
    bytes.resize(128);
    append(second);
    append(uint64_t{1} << 63);
    append(third);
    append(uint64_t{0});
    for (uint16_t v : {0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0}) append(v);
    const uint32_t crc = crc32(0, reinterpret_cast<const Bytef *>(bytes.data()), bytes.size());
    bytes.replace(112, sizeof(crc), reinterpret_cast<const char *>(&crc), sizeof(crc));
    return bytes;
  };
  const model::SteeringLayout layout{129, 1, true, true};
  model::SteeringBank deep, shifted;
  const auto good = extended(129, 1, 1);
  test::writeFile(tmp, good);
  deep.load(backend, tmp, layout);
  model::SteeringPlan pages;
  pages.include(&deep, spec, spec);
  for (uint32_t i = 0; i <= 130; ++i) {
    assert(pages.active(Residual, i) == (i == 63 || i == 64 || i == 128));
    assert(pages.active(Mixer, i) == (i == 0 || i == 127));
  }
  const auto first = deep.layerBuffer(0, 63, Residual);
  assert(first.sizeBytes() == 10 && deep.allocatedBytes() == first.allocatedBytes());
  assert(deep.layerBuffer(0, 64, Residual).sameView(first.from(2)));
  assert(deep.layerBuffer(0, 128, Residual).sameView(first.from(4)));
  assert(deep.layerBuffer(0, 0, Mixer).sameView(first.from(6)));
  assert(deep.layerBuffer(0, 127, Mixer).sameView(first.from(8)));
  assert(!deep.layerBuffer(0, 129, Mixer).contents());
  test::writeFile(tmp, extended(129, 2, 1));
  shifted.load(backend, tmp, layout);
  assert(shifted.cacheKey(0, 1, 0) != deep.cacheKey(0, 1, 0));
  const auto rejectExtended = [&](const std::string &bytes, model::SteeringLayout target) {
    model::SteeringBank empty;
    test::writeFile(tmp, bytes);
    try {
      empty.load(backend, tmp, target);
    } catch (const std::runtime_error &) {
      assert(empty.empty() && !empty.allocatedBytes());
      return;
    }
    throw std::runtime_error("accepted invalid extended mask");
  };
  // Only bit 0 changes. This must change the cache key and the selected
  // FFN site without hiding the mixer rows or leaking to a legacy slot.
  const auto branchMasks = extended(129, 1, 1, 1);
  rejectExtended(branchMasks, layout);
  auto both = layout;
  both.ffnBranch = true;
  model::SteeringBank branched;
  test::writeFile(tmp, branchMasks);
  branched.load(backend, tmp, both);
  assert(branched.cacheKey(0, 1, 0) != deep.cacheKey(0, 1, 0));
  model::SteeringPlan selected;
  selected.include(&branched, spec, spec);
  assert(selected.active(FfnBranch, 64) && !selected.active(Residual, 64) && selected.active(Mixer, 127));
  assert(branched.layerBuffer(0, 64, FfnBranch) && !branched.layerBuffer(0, 64, Residual));
  auto corrupt = good;
  corrupt[128] = 2;  // A different valid bit, same population, stale CRC.
  rejectExtended(corrupt, layout);
  rejectExtended(extended(129, 1, 2), layout);  // Bit past the final application.
  rejectExtended(good.substr(0, 159), layout);
  rejectExtended(good + "!", layout);
  rejectExtended(good, {129, 1, false, true});
  rejectExtended(good, {130, 1, true, true});
  rejectExtended(good, {129, 2, true, true});

  const auto key = bank.cacheKey(0, 1, 0);
  model::SteeringBank reordered;
  load(reordered, 1, top, 1, 0x4000, 64);
  load(reordered, 1, top, 1, 0x3f80, 64, "y");
  load(reordered, 1, 1, top, 0x3f80, 64, "z");
  assert(key != reordered.cacheKey(0, 1, 0));
  assert(key == reordered.cacheKey(1, 1, -0.0f));
  assert(key != reordered.cacheKey(2, 1, 0));
  assert(key != bank.cacheKey(0, 0, 1));
  assert(key != bank.cacheKey(0, 1, 1));
  for (float value : {std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity()}) {
    try {
      (void)bank.cacheKey(0, value, 0);
      assert(false);
    } catch (const std::invalid_argument &) {
    }
  }
  try {
    (void)bank.cacheKey(UINT32_MAX, 1, 0);
    assert(false);
  } catch (const std::out_of_range &) {
  }
}
