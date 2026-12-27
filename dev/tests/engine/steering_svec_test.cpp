// Standalone: pass the path to splash.metallib.
#include "model/SteeringSvec.hpp"

#include <bit>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unistd.h>
#include <zlib.h>

using namespace splash;

int main(int argc, char **argv) {
  assert(argc == 2);
  metal::MetalBackend backend(argv[1]);
  model::SteeringBank bank;
  char tmp[] = "svec-test-XXXXXX";
  const int fd = mkstemp(tmp);
  if (fd < 0) throw std::runtime_error("mkstemp");
  close(fd);
  struct Cleanup {
    const char *path;
    ~Cleanup() { std::filesystem::remove(path); }
  } cleanup{tmp};

  auto load = [&](model::SteeringBank &dst, uint32_t rank, uint64_t ffn, uint64_t attn,
                  uint16_t value, uint32_t layers = 2, char name = 'x',
                  uint32_t targetLayers = 64, uint32_t targetWidth = 1) {
    std::string bytes("SVEC0001");
    auto append = [&](auto x) { bytes.append(reinterpret_cast<const char *>(&x), sizeof(x)); };
    for (auto x : {1u, layers, 1u, rank, 1u, 0u}) append(x);
    append(ffn);
    append(attn);
    append(name);
    bytes.resize(128);
    for (unsigned i = 0; i < rank * (std::popcount(ffn) + std::popcount(attn)); ++i) append(value);
    const uint32_t crc = crc32(0, reinterpret_cast<const Bytef *>(bytes.data()), bytes.size());
    bytes.replace(112, sizeof(crc), reinterpret_cast<const char *>(&crc), sizeof(crc));
    std::ofstream(tmp, std::ios::binary).write(bytes.data(), bytes.size());
    return dst.load(backend, tmp, targetLayers, targetWidth);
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
  reject(2, 1, 0, 0);
  reject(0, 1, 0, 0);
  reject(1, 0, 0, 0);
  reject(1, 4, 0, 0);
  reject(1, 1, 4, 0);
  reject(1, 1, 0, 0x7f80);
  reject(1, 0, 1, 0xff80);
  reject(1, 1, 1, 0x7fc1);
  reject(1, 1, 0, 0, 65);
  reject(1, 1, 0, 0, 2, 'x', 1);
  reject(1, 1, 0, 0, 2, 'x', 2, 2);
  constexpr auto top = 1ULL << 63;
  load(bank, 1, top, 1, 0x3f80, 64);
  assert(bank.layerBuffer(0, 63, false).contents());
  assert(!bank.layerBuffer(0, 64, false).contents());
  assert(!bank.layerBuffer(1, 0, true).contents());

  const auto key = bank.cacheKey(0, 1, 0);
  model::SteeringBank reordered;
  load(reordered, 1, top, 1, 0x4000, 64);
  load(reordered, 1, top, 1, 0x3f80, 64, 'y');
  load(reordered, 1, 1, top, 0x3f80, 64, 'z');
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
