// Modified for activation steering. See NOTICE.
#include "model/MuseGlimmerTarget.hpp"

#include "ops/AneFfn.hpp"
#include "ops/Normalization.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace splash::model {

MuseGlimmerTarget::MuseGlimmerTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                     metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : QwenTarget(weights, geometry, backend, operators), weights_(weights) {
  static_assert(MuseGlimmerLayout{}.relativeAttention().empty(),
                "the layout states the attention its target's layers run");
  requireLayers(weights.layers.size(), weights.layers.size());
  requireSharedAttention();
  requireDraftRows(DraftReads::LayerOutputs, false);
}

std::vector<metal::MetalBuffer> MuseGlimmerTarget::addPrefill(metal::CommandGraph &graph,
                                                              std::span<const QwenTargetPrefillChunk> chunks,
                                                              const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                              QwenPrefillLayers layers, ops::AneFfn *aneFfn) {
  std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
  for (PrefillStep &step : steps) {
    planAttention(step);
    if (layers.first) step.normalized = ops::PreparedInput{step.buffers.normalized, ops::LinearInput::Plain};
  }
  return addPrefillLayers(std::span(steps), *this, layers);
}

void MuseGlimmerTarget::addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden,
                                     metal::MetalBuffer finalHidden, metal::MetalBuffer logits, uint32_t rows,
                                     ops::LinearScratch scratch) const {
  addNormalizedHead(graph, operators_.linear(), weights_.finalNorm, std::move(hidden), std::move(finalHidden),
                    std::move(logits), rows, scratch);
}

void MuseGlimmerTarget::addPrefillBegin(PrefillStep &step) const {
  const ops::NormRows rows{step.buffers.hidden[0], geometry_.residualElement()};
  ops::Normalization::addRms(step.graph, rows, weights_.tokenNorm, rows, geometry_.hiddenSize, step.rows);
}

// x += post(attention(norm(x))), then x += post(ffn(norm(x))), in place on the fp32 stream in buffers.hidden[0].
// Each post norm also writes the next sublayer's norm; the chunks of a group share scratch, so that norm is plain.
void MuseGlimmerTarget::addPrefillLayer(PrefillStep &step, uint32_t index) const {
  const MuseGlimmerLayerWeights &layer = weights_.layers[index];
  const QwenTargetPrefillBuffers &b = step.buffers;
  const ops::Linear &linear = this->linear(step);
  const uint32_t width = geometry_.hiddenSize;
  const metal::MetalBuffer &stream = b.hidden[0];
  // Each sublayer's projected rows before its post norm.
  const metal::MetalBuffer &sublayerOutput = b.attentionOutput;
  planOutputRows(step, index);

  std::optional<ops::PreparedInput> normalized = std::exchange(step.normalized, std::nullopt);
  if (!normalized)
    normalized = ops::Normalization::addRms(step.graph, {stream, geometry_.residualElement()}, layer.inputNorm,
                                            b.normalized, width, step.rows, b.linearScratch,
                                            linear.plan(layer.mixer.inputProjection, step.rows).input());
  addPrefillMixer(step, layer.mixer, *normalized, BlockOutput{sublayerOutput, {}});
  addSteering(step, index, SteeringSite::Mixer, sublayerOutput, ops::FloatOutput::BFloat16);
  const metal::MetalBuffer output = addReadResidual(step, stream, b.hidden[1]);
  const ops::PreparedInput ffnInput = ops::Normalization::addRmsResidualRms(
      step.graph, sublayerOutput, layer.attentionPostNorm, output, layer.ffnNorm, b.normalized, width,
      step.outputRows(), b.linearScratch, denseFfnInput(step, layer.ffn.projections()));
  ops::PostNorm ffnPostNorm{layer.ffnPostNorm, sublayerOutput};
  if (!step.steering.active(SteeringSite::Residual, index)) ffnPostNorm.next = nextNorm(step, index);
  step.normalized = addPrefillPostNormedFfn(step, index, layer.ffn.projections(), ffnInput, output, ffnPostNorm);
}

std::optional<ops::NextNorm> MuseGlimmerTarget::nextNorm(const PrefillStep &step, uint32_t index) const {
  const auto &b = step.buffers;
  if (index + 1 < geometry_.layers) {
    const auto &next = weights_.layers[index + 1];
    const auto input = step.decode ? linear(step).plan(next.mixer.inputProjection, step.rows).input()
                                   : ops::LinearInput::Plain;
    return ops::NextNorm{next.inputNorm, b.normalized, b.linearScratch, input};
  }
  if (step.decode)
    return ops::NextNorm{weights_.finalNorm, step.decode->finalHidden, b.linearScratch,
                         linear(step).plan(vocabularyProjection(), step.rows).input()};
  return std::nullopt;
}

void MuseGlimmerTarget::addPrefillLayerEnd(PrefillStep &step, uint32_t index) const {
  const QwenTargetPrefillBuffers &b = step.buffers;
  if (step.steering.active(SteeringSite::Residual, index)) {
    // The usual fused post norm would prepare the next input from the old stream.
    // A split FFN joins here and leaves that input to the next layer as usual.
    const auto &output = b.hidden[step.readRows.empty() ? 0 : 1];
    addSteering(step, index, SteeringSite::Residual, output, geometry_.residualElement());
    if (!step.splitsFfn()) {
      if (const auto next = nextNorm(step, index))
        step.normalized = ops::Normalization::addRms(step.graph, {output, geometry_.residualElement()}, next->weights,
                                                      next->output, geometry_.hiddenSize, step.outputRows(),
                                                      next->scratch, next->layout);
    }
  }
  addReadRows(step, b.hidden[1], b.hidden[0]);
  addDraftCapture(step, index, b.hidden[0]);
}

// A decode step's last layer has prepared the input of the head.
metal::MetalBuffer MuseGlimmerTarget::addPrefillEnd(PrefillStep &step) const {
  if (const QwenTargetDecodeBuffers *d = step.decode) {
    const std::optional<ops::PreparedInput> finalNorm = std::exchange(step.normalized, std::nullopt);
    if (!finalNorm) throw std::logic_error("a Muse Glimmer decode step's last layer wrote no final norm");
    addHead(step.graph, linear(step), d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, *finalNorm,
            d->ranks);
  }
  return step.buffers.hidden[0];
}

std::unique_ptr<QwenTarget> makeQwenTarget(const MuseGlimmerWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t) {
  return std::make_unique<MuseGlimmerTarget>(weights, geometry, backend, operators);
}

} // namespace splash::model
