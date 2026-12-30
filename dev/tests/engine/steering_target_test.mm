#include "SteeringChecks.hpp"
#include "SyntheticModels.hpp"

#include "metal/BackendInstrumentation.hpp"
#include "model/SsdReaders.hpp"
#include "tools/LoadOptions.hpp"

#include <cstdio>
#include <iostream>

namespace {

using namespace splash;

// Keep each family's projection geometry, including the 3072-wide GDN
// variant and Flint's sinks and dense-to-sparse transition. Only depth,
// vocabulary and the expert bank are reduced for a weight-free test.
template <class Layout> void checkMoe(metal::MetalBackend &backend, Layout target) {
  test::TemporaryDirectory root("steering-moe");
  target.layers = 4;
  target.experts = 16;
  target.vocabularySize = 1024;
  target.stopTokens = {1022, 1023};
  target.maskToken = 1000;
  target.draftVocabulary = {};
  target.narrowDraftVocabulary = {};
  constexpr std::array<uint32_t, 2> reads{1, 3};
  const auto draft = model::draftLayout(target.hiddenSize, target.vocabularySize, 2, 1024, target.rotaryTheta,
                                        reads, {}, target.rmsEpsilon);
  test::writeSyntheticCheckpoints(root.path(), target, draft, test::SyntheticFill::Hashed);
  auto descriptor = model::makeModelDescriptor("steering-moe", target, draft, {.outputHiddenSize = target.hiddenSize},
                                               model::TargetSource::Safetensors, model::VisionSource::None);
  descriptor.sourceIdentity = "synthetic";
  auto loaded = model::loadModel(backend, root.path(), descriptor);
  test::SteeringChecks(backend, loaded).check();
}

void checkHyperConnections(metal::MetalBackend &backend, const char *library, model::Qwen4ExpLayout target) {
  test::TemporaryDirectory root("steering-flash");
  const auto config = test::flashNextConfig(library, root.path(), gguf_fixtures::kPleTableRows,
                                            test::SyntheticFill::Hashed, target);
  {
    auto loaded = model::loadModel(backend, root.path(), config.model);
    test::SteeringChecks(backend, loaded).check();
  }
  const auto &layout = std::get<model::Qwen4ExpLayout>(config.model.target);
  test::writeFlashNextLoop(root.path(), layout, test::SyntheticFill::Hashed);
  auto looped = model::withLoopAdapter(config.model, root.path() / "loop");
  auto loaded = model::loadModel(backend, root.path(), looped);
  test::SteeringChecks(backend, loaded).check(4);  // Second visit to weight layer 2.
}

void real(int argc, char **argv) {
  const std::filesystem::path root(argv[2]);
  model::ModelLoadOptions options;
  options.lanes = 2;
  options.verifyRows = model::VerifyRows::All;
  std::vector<std::string> paths;
  tools::StreamedSettings streamed;
  kv::Format format = kv::Format::BFloat16;
  uint64_t memory = 0;
  bool isolate = true, project = false;
  std::filesystem::path loop;
  for (int i = 3; i < argc; i += 2) {
    const std::string_view flag(argv[i]);
    test::require(i + 1 < argc, "missing option value");
    const std::string_view value(argv[i + 1]);
    if (flag == "--memory") {
      memory = tools::parseBytes(value);
      test::require(memory, "--memory needs a positive byte limit");
    } else if (flag == "--kv-format") {
      const auto parsed = kv::parseFormat(value);
      test::require(parsed.has_value(), "invalid KV format");
      format = *parsed;
    } else if (flag == "--tiles") {
      test::require(value == "isolated" || value == "serving", "--tiles takes isolated or serving");
      isolate = value == "isolated";
    } else if (flag == "--loop-adapter") {
      test::require(loop.empty() && !value.empty(), "expected one non-empty loop adapter path");
      loop = value;
    } else if (flag == "--operation") {
      test::require(value == "add" || value == "project", "--operation takes add or project");
      project = value == "project";
    } else if (flag == "--steering-vec") {
      paths.emplace_back(value);
    } else if (!tools::takeLoadOption(flag, value, options, &streamed)) {
      throw std::invalid_argument("unknown option: " + std::string(flag));
    }
  }
  metal::MetalBackend backend(argv[1]);
  // Like model-runtime-oracle --siblings-only: exclude changes in expert
  // rounding due to other rows on the same column tile from the exact test.
  if (isolate) metal::BackendInstrumentation::stageExpertTiles(backend);
  const auto &device = backend.capabilities();
  if (const auto why = device.validationError()) throw std::runtime_error(*why);
  test::require(!project || !paths.empty(), "--operation project requires unit directions");
  auto descriptor = model::inspectModelRoot(root);
  if (!loop.empty()) descriptor = model::withLoopAdapter(std::move(descriptor), loop);
  descriptor = model::servedFor(std::move(descriptor), 4096);
  if (const auto why = model::kvFormatRefusal(descriptor, format)) throw std::runtime_error(*why);
  const auto layout = descriptor.steeringLayout();
  test::require(layout.layers != 0, "no compatible steering sites or logical depth");
  const auto budget = engine::EngineMemoryPolicy::hardBudgetBytes(device.recommendedMaxWorkingSetBytes, memory,
                                                                 device.physicalMemoryBytes);
  options.steeringBank = tools::openSteeringBank(backend, paths, layout, budget);
  options.readers = std::make_shared<model::SsdReaders>(model::kSsdReaders);
  const auto activations = descriptor.activations();
  ops::ExecutionPlans ops(device, activations);
  tools::planStreamedParts(backend, root, descriptor, ops, format, ops::GdnStateFormat::Float32, memory, streamed,
                           options, 4096);
  const uint64_t bankBytes = options.steeringBank ? options.steeringBank->allocatedBytes() : 0;
  const uint64_t weightBytes = tools::weightBytes(root, descriptor, options);
  std::cout << "tiles=" << (isolate ? "isolated" : "serving") << " family=" << descriptor.family()
            << " layers=" << layout.layers << " width=" << layout.hiddenSize
            << " operation=" << (project ? "project" : "add")
            << " bank=" << bankBytes << " budget=" << budget << " weights=" << weightBytes
            << " experts=" << options.expertMemoryBytes << " table=" << options.streamedTableBytes << std::endl;
  // The plan counts the bank as weights, but the live probes already see it.
  if (options.steeringBank) backend.checkOperation(weightBytes - bankBytes);
  auto loaded = tools::loadModel(backend, root, descriptor, options, budget);
  test::SteeringChecks checks(backend, loaded, format, activations);
  if (!options.steeringBank) {
    // For loops, exercise the second visit to an actual physical weight.
    const auto first = std::visit([](const auto &t) -> uint32_t {
      if constexpr (requires { t.loopPasses; })
        if (t.loopPasses > 1) return t.loopEndLayer;
      return 0;
    }, descriptor.target);
    checks.check(first, isolate);
  } else {
    checks.checkLoaded(isolate, project);
  }
  const auto stats = backend.memoryStats();
  std::cout << "PASS steering-target family=" << descriptor.family() << " buffers_peak=" << stats.peakAllocatedBytes
            << " sampled_device_peak=" << stats.devicePeakAllocatedBytes << '\n';
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    using namespace splash;
    try {
      test::require(argc >= 2, "usage: steering-target METALLIB [MODEL_ROOT [--tiles isolated|serving] [--memory SIZE] "
                              "[--kv-format FORMAT] [--loop-adapter DIR] [--operation add|project] "
                              "[--expert-memory SIZE] [--ple-memory SIZE] [--steering-vec SVEC]...]");
      if (argc > 2) {
        real(argc, argv);
        return 0;
      }
      test::TemporaryDirectory root("steering-dense");
      auto config = test::loadableConfig(argv[1], root.path(), "dense", {}, test::SyntheticFill::Hashed);
      metal::MetalBackend backend(argv[1]);
      metal::BackendInstrumentation::stageExpertTiles(backend);
      const auto plain = engine::readModelFiles(backend, config, {});
      config.steeringVecPaths.push_back(test::writeDirection(root.path(), config.model.steeringLayout(), "memory", {0, 1}));
      const auto with = engine::readModelFiles(backend, config, {});
      test::require(!plain.steeringBank && with.steeringBank && with.steeringBank->allocatedBytes() > 0 &&
                        with.weights.loadedBytes == plain.weights.loadedBytes + with.steeringBank->allocatedBytes(),
                    "steering was omitted from the load budget");
      // One byte short, both for the bank alone and beside weights the oracle has still to load.
      // A late refusal can leave no live buffer but still raise the peak.
      for (const uint64_t pending : {uint64_t{0}, engine::kMiB}) {
        backend.restartPeaks();
        const auto held = backend.memoryStats();
        const auto limit = held.deviceCurrentAllocatedBytes + pending + with.steeringBank->allocatedBytes() - 1;
        test::rejects([&] {
          (void)tools::openSteeringBank(backend, config.steeringVecPaths, config.model.steeringLayout(),
                                        limit, pending);
        }, "Metal memory limit", "a tool admitted a steering vector over budget");
        backend.setOperationGuard({});
        test::require(backend.memoryStats().peakAllocatedBytes == held.allocatedBytes,
                      "a tool allocated a steering vector before admission");
      }
      auto loaded = model::loadModel(backend, root.path(), config.model);
      {
        const auto directed = model::loadModel(backend, root.path(), config.model, {.steeringBank = with.steeringBank});
        test::require(directed.steeringBank == with.steeringBank &&
                          directed.targetActualAllocatedBytes() ==
                              loaded.targetActualAllocatedBytes() + with.steeringBank->allocatedBytes(),
                      "the load did not reuse and count the planned bank");
      }
      test::SteeringChecks(backend, loaded).check();
      checkMoe(backend, model::Qwen3_6MoeLayout{});
      checkMoe(backend, model::kQwen3_5_122BLayout);
      model::FlintLayout flint;
      flint.firstDraftMaskToken = 1000;
      flint.lastDraftMaskToken = 1015;
      flint.slidingLayers = 0b0110;
      flint.unrotatedLayers = 0b1001;
      checkMoe(backend, flint);
      checkHyperConnections(backend, argv[1], model::Qwen4ExpLayout{});
      checkHyperConnections(backend, argv[1], model::kQwen4_35BLayout);
      return 0;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "steering-target: %s\n", error.what());
      return 1;
    }
  }
}
