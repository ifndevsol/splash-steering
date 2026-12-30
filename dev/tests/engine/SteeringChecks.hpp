#pragma once

// Exercise the real prefill and verification graph with a small deterministic
// model, including its compact final prompt rows and a lane without steering.
#include "TargetHarness.hpp"
#include "TestFiles.hpp"
#include "model/SteeringSvec.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <zlib.h>

namespace splash::test {

inline std::string writeDirection(const std::filesystem::path &root, model::SteeringLayout layout,
                                  std::string_view name, std::initializer_list<uint32_t> indices,
                                  model::SteeringSite site = model::SteeringSite::Residual) {
  const bool mixer = site == model::SteeringSite::Mixer;
  const uint32_t flags = site == model::SteeringSite::FfnBranch ? 1 : 0;
  const uint32_t version = layout.layers > 64 || flags ? 2 : 1;
  std::string bytes(version == 1 ? "SVEC0001" : "SVEC0002");
  const auto append = [&](auto value) { bytes.append(reinterpret_cast<const char *>(&value), sizeof(value)); };
  for (auto x : {version, layout.layers, layout.hiddenSize, 1u, 1u, flags}) append(x);
  for (uint32_t base = 0; base < layout.layers; base += 64) {
    uint64_t bits = 0;
    for (const auto i : indices) {
      require(i < layout.layers, "steering fixture index exceeds depth");
      if (base <= i && i < base + 64) bits |= uint64_t{1} << (i - base);
    }
    append(mixer ? uint64_t{0} : bits);
    append(mixer ? bits : uint64_t{0});
    if (!base) {
      bytes += name;
      bytes.resize(128);
    }
  }
  for (uint32_t row = 0; row < indices.size(); ++row)
    for (uint32_t i = 0; i < layout.hiddenSize; ++i) append(uint16_t((i + row) & 1 ? 0x3f80 : 0xbf80));
  const uint32_t crc = crc32(0, reinterpret_cast<const Bytef *>(bytes.data()), bytes.size());
  bytes.replace(112, sizeof(crc), reinterpret_cast<const char *>(&crc), sizeof(crc));
  const auto path = root / (std::string(name) + ".svec");
  writeFile(path, bytes);
  return path.string();
}

class SteeringChecks final : TargetHarness {
public:
  SteeringChecks(metal::MetalBackend &backend, model::LoadedModel &model,
                 kv::Format format = kv::Format::BFloat16, ops::Int8Activations int8 = ops::Int8Activations::Off)
      : TargetHarness(backend, model, 2, 16, format, int8) {}

  void check(uint32_t first = 0, bool isolate = true) {
    const auto layout = model_.descriptor.steeringLayout();
    require(first + 1 < layout.layers && layout.layers <= model::kSvecMaxLayers, "missing steering layout");
    TemporaryDirectory root("steering-target");
    auto bank = std::make_shared<model::SteeringBank>();
    const auto probe = [&](model::SteeringSite site, std::string_view early, std::string_view late) {
      bank->load(backend_, writeDirection(root.path(), layout, early, {first}, site), layout);
      bank->load(backend_, writeDirection(root.path(), layout, late, {layout.layers - 1}, site), layout);
    };
    probe(model::SteeringSite::Residual, "first", "last");
    if (layout.mixer) probe(model::SteeringSite::Mixer, "branch", "tail");
    if (layout.ffnBranch) probe(model::SteeringSite::FfnBranch, "ffn-first", "ffn-last");
    const auto original = model_.steeringBank;
    model_.steeringBank.reset();
    const auto baseline = plain();
    model_.steeringBank = bank;
    if (isolate) exercise(baseline, true);
    else serving(baseline);
    model_.steeringBank = original;
    std::printf("%s: steering, zero and reuse passed (%s)\n", model_.descriptor.family().data(),
                isolate ? "lane isolation" : "fixed batches");
  }

  // Use only supplied files; the baseline does not attach a bank to the target.
  void checkLoaded(bool isolate, bool project) {
    const auto original = model_.steeringBank;
    require(original && !original->empty(), "no steering vectors");
    model_.steeringBank.reset();
    const auto baseline = plain();
    model_.steeringBank = original;
    if (isolate) exercise(baseline, false, project);
    else serving(baseline, project);
  }

private:
  using Logits = std::vector<LaneLogits>;

  // AUTO changes the decode shape as it learns from past requests. Hold it
  // fixed so a different neighbour is the only experimental variable.
  model::RuntimeContext fixedContext() {
    auto plan = context();
    plan.lanes = 2;
    plan.verifyRows = model::VerifyRows::All;
    return plan;
  }

  Logits plain() {
    model::Runtime executor(fixedContext());
    return run(executor, {}, {});
  }

  // In serving mode, changing a neighbour's input (even without a steering
  // bank) can select a different expert tile. Compare like with like: exact
  // repeatability with a fixed batch. Report rather than hide neighbour drift.
  void serving(const Logits &baseline, bool project = false) {
    model::Runtime executor(fixedContext());
    const auto disabled = run(executor, {0, 0, 0}, {});
    require(same(disabled[0], baseline[0]) && same(disabled[1], baseline[1]), "zero changed logits");
    const auto control = run(executor, {}, {}, 42);
    const auto repeat = run(executor, {}, {});
    require(same(repeat[0], baseline[0]) && same(repeat[1], baseline[1]),
            "input control did not return to baseline");
    const auto difference = [](const auto &x, const auto &y) {
      float peak = 0;
      for (size_t i = 0; i < x.size(); ++i)
        if (x[i] != y[i]) peak = std::max(peak, std::abs(x[i] - y[i]));
      return peak;
    };
    const auto report = [&](const char *name, const LaneLogits &off) {
      std::printf("neighbour=%s prompt_max_abs=%g decode_max_abs=%g first_token_changed=%d\n", name,
                  difference(off.prompt, baseline[0].prompt), difference(off.step, baseline[0].step),
                  off.firstToken != baseline[0].firstToken);
    };
    report("changed-input", control[0]);
    SteeringSpec stack;
    for (const auto &name : model_.steeringBank->names()) {
      stack.append(operation(model_.steeringBank->find(name), project));
      const auto a = run(executor, {}, stack);
      const auto b = run(executor, {}, stack);
      require(same(a[0], b[0]) && same(a[1], b[1]), "identical requests were not repeatable");
      require(a[1].prompt != baseline[1].prompt && a[1].step != baseline[1].step, "no effect on active request");
      report(name.c_str(), a[0]);
    }
    const auto reused = run(executor, {}, {});
    require(same(reused[0], baseline[0]) && same(reused[1], baseline[1]), "reused requests kept steering");
  }

  static SteeringOp operation(int32_t slot, bool project) {
    return project ? SteeringOp{slot, 0.5F, 0} : SteeringOp{slot, 0, 0.5F};
  }

  void exercise(const Logits &baseline, bool generated, bool project = false) {
    model::Runtime executor(fixedContext());
    const auto trial = [&](SteeringSpec a, SteeringSpec b) { return run(executor, a, b); };
    const auto disabled = trial({0, 0, 0}, {});
    require(same(disabled[0], baseline[0]) && same(disabled[1], baseline[1]),
            "loading vectors or selecting zero changed logits");
    const auto disjoint = generated ? trial({0, 0, 0.5F}, {1, 0, 0.5F}) : Logits{};
    const auto names = model_.steeringBank->names();
    SteeringSpec stack;
    for (int32_t slot = 0; slot < static_cast<int32_t>(names.size()); ++slot) {
      SteeringSpec active;
      active.append(operation(slot, project));
      const auto both = trial(active, active);
      const auto mixed = trial({}, active);
      const auto swapped = trial(active, {});
      for (size_t lane = 0; lane < 2; ++lane) {
        const auto &on = lane ? mixed[lane] : swapped[lane];
        const auto &off = lane ? swapped[lane] : mixed[lane];
        require(on.prompt != baseline[lane].prompt && on.step != baseline[lane].step,
                names[slot] + ": steering did not change both prompt and decode logits");
        require(equal(off.prompt, baseline[lane].prompt), names[slot] + ": steering leaked into the other prompt");
        require(off.firstToken == baseline[lane].firstToken, names[slot] + ": steering changed the other first token");
        require(equal(off.step, baseline[lane].step), names[slot] + ": steering leaked into the other decode step");
        require(same(on, both[lane]), names[slot] + ": mixed and uniform steering disagree");
        if (generated && slot == int32_t(lane))
          require(same(disjoint[lane], on), "a disjoint layer mask changed the other lane");
      }
      stack.append(operation(slot, project));
      if (slot) {
        const auto uniform = trial(stack, stack);
        const auto mixedStack = trial({}, stack);
        require(same(mixedStack[0], baseline[0]) && same(mixedStack[1], uniform[1]), "stack routing mismatch");
        require(uniform[1].prompt != baseline[1].prompt && uniform[1].step != baseline[1].step,
                "stack did not change both prompt and decode logits");
      }
      std::printf("vector=%s prefix=%d prompt=changed decode=changed inactive=exact mixed=exact\n",
                  names[slot].c_str(), slot + 1);
    }
    const auto reused = trial({}, {});
    require(same(reused[0], baseline[0]) && same(reused[1], baseline[1]), "reused requests kept steering");
  }

  static bool equal(const std::vector<float> &x, const std::vector<float> &y) {
    if (x.size() != y.size()) return false;
    if (!std::memcmp(x.data(), y.data(), x.size() * sizeof(float))) return true;
    size_t different = 0;
    float worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
      different += x[i] != y[i];
      if (x[i] != y[i]) worst = std::max(worst, std::abs(x[i] - y[i]));
    }
    std::fprintf(stderr, "mismatch: %zu/%zu logits, max absolute error %g\n", different, x.size(), worst);
    return false;
  }

  static bool same(const LaneLogits &a, const LaneLogits &b) {
    return a.firstToken == b.firstToken && equal(a.prompt, b.prompt) && equal(a.step, b.step);
  }

  Logits run(model::Runtime &executor, SteeringSpec first, SteeringSpec second, uint32_t neighbour = 6) {
    model::RuntimeInstrumentation::captureTargetLogits(executor, true);
    const std::array specs{first, second};
    const auto result = runLanes(executor, {{4, 8, 7}, {neighbour, 9, 5, 3, 8}}, RequestIgnoreEndOfSequence, specs);
    const auto tokens = std::visit([](const auto &layout) { return layout.tokens(); }, model_.descriptor.target);
    for (const auto &lane : result)
      for (const auto *row : {&lane.prompt, &lane.step}) {
        require(tokens && row->size() >= tokens, "missing logits");
        for (size_t i = 0; i < row->size(); ++i)
          require(i < tokens ? std::isfinite((*row)[i]) : (*row)[i] == -std::numeric_limits<float>::infinity(),
                  "invalid steering logits or vocabulary padding");
      }
    return result;
  }
};

} // namespace splash::test
