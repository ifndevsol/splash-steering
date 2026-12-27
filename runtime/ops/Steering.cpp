// Modified by the Splash Steering fork (ifndevsol). See NOTICE.
#include "ops/Steering.hpp"

#include "metal/abi/Steering.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

// M5 Pro: small decode grids need more SIMD groups per row; larger
// prompts already occupy the GPU, so keep their reductions short.
constexpr uint32_t kMaxSteeringThreads = 512;
constexpr uint32_t steeringThreads(uint32_t rows) { return rows <= 64 ? kMaxSteeringThreads : 128u; }

// The scalar Metal loop increments its last column in uint, even on exit.
constexpr bool validWidth(uint32_t hidden) {
  return hidden && hidden <= UINT32_MAX - (kMaxSteeringThreads - 1);
}

} // namespace

void Steering::add(metal::CommandGraph &graph, metal::MetalBuffer activations,
                   metal::MetalBuffer direction, uint32_t rows, uint32_t hidden,
                   float projScale, float addScale, bool fp32) {
  if (!rows || !validWidth(hidden) || uint64_t{rows} * hidden > UINT64_MAX / (fp32 ? 4u : 2u))
    throw std::invalid_argument("invalid steering dimensions");
  if (projScale == 0.0f && addScale == 0.0f)
    return;
  const uint32_t elemBytes = fp32 ? 4u : 2u;
  requireBytes(activations, rowBytes(rows, hidden, hidden, elemBytes),
               "steering activations");
  requireBytes(direction, uint64_t{hidden} * 2, "steering direction");
  const SteeringParams params{rows, hidden, projScale, addScale};
  graph.add(fp32 ? "steer_f32_rows" : "steer_bf16_rows",
            {std::move(activations), std::move(direction)},
            params, {rows, 1, 1}, {steeringThreads(rows), 1, 1});
}

void Steering::addLane(metal::CommandGraph &graph, metal::MetalBuffer activations,
                       metal::MetalBuffer direction, metal::MetalBuffer laneRows,
                       uint32_t lane, uint32_t laneCap, uint32_t hidden,
                       float projScale, float addScale, uint32_t streams,
                       bool fp32) {
  if (!laneCap || !validWidth(hidden) || !streams)
    throw std::invalid_argument("invalid steering lane dimensions");
  if (projScale == 0.0f && addScale == 0.0f)
    return;
  requireBytes(direction, uint64_t{hidden} * 2, "steering direction");
  requireBytes(laneRows, (uint64_t{lane} + 1) * 8, "steering lane rows");
  const uint64_t stride = uint64_t{hidden} * (fp32 ? 4u : 2u);
  const uint64_t capacity = activations.sizeBytes() / stride / streams;
  if (!capacity || capacity > UINT32_MAX || laneCap > UINT32_MAX / streams)
    throw std::invalid_argument("invalid steering lane extent");
  const SteeringLaneParams params{lane, laneCap, hidden, projScale, addScale, streams,
                                  static_cast<uint32_t>(capacity)};
  const uint32_t groups = laneCap * streams;
  graph.add(fp32 ? "steer_f32_lane_rows" : "steer_bf16_lane_rows",
            {std::move(activations), std::move(direction), std::move(laneRows)},
            params, {groups, 1, 1}, {steeringThreads(groups), 1, 1});
}

void Steering::addSequence(metal::CommandGraph &graph, metal::MetalBuffer activations,
                           std::span<const Direction> directions, uint32_t rows, uint32_t hidden,
                           bool fp32, std::optional<Lane> lane) {
  if (directions.size() < 2 || directions.size() > kSteeringDirections || hidden > kSteeringColumns) {
    for (const auto &op : directions) {
      if (lane)
        addLane(graph, activations, op.buffer, lane->layout, lane->index, rows, hidden,
                op.proj, op.add, lane->streams, fp32);
      else
        add(graph, activations, op.buffer, rows, hidden, op.proj, op.add, fp32);
    }
    return;
  }
  if (!rows || !hidden) throw std::invalid_argument("invalid steering dimensions");
  SteeringSequenceParams p{};
  p.hidden = hidden;
  p.rows = rows;
  metal::BufferList buffers{activations};
  for (const auto &op : directions) {
    if (op.proj == 0 && op.add == 0) continue;
    requireBytes(op.buffer, uint64_t{hidden} * 2, "steering direction");
    p.proj[p.count] = op.proj;
    p.add[p.count++] = op.add;
    buffers.push_back(op.buffer);
  }
  if (!p.count) return;
  const uint32_t bytes = fp32 ? 4u : 2u;
  if (lane) {
    requireBytes(lane->layout, (uint64_t{lane->index} + 1) * 8, "steering lane rows");
    if (!lane->streams || rows > UINT32_MAX / lane->streams)
      throw std::invalid_argument("invalid steering lane dimensions");
    const uint64_t capacity = activations.sizeBytes() / (uint64_t{hidden} * bytes) / lane->streams;
    if (!capacity || capacity > UINT32_MAX) throw std::invalid_argument("invalid steering lane extent");
    p.lane = lane->index;
    p.capacity = static_cast<uint32_t>(capacity);
    p.streams = lane->streams;
    p.rows *= p.streams;
  } else {
    requireBytes(activations, rowBytes(rows, hidden, hidden, bytes), "steering activations");
  }
  // Fixed Metal slots: unused read-only bindings alias the first direction.
  while (buffers.size() <= kSteeringDirections) buffers.push_back(buffers[1]);
  buffers.push_back(lane ? lane->layout : buffers[1]);
  graph.add(fp32 ? "steer_f32_sequence" : "steer_bf16_sequence", std::move(buffers), p,
            {p.rows, 1, 1}, {steeringThreads(p.rows), 1, 1});
}

} // namespace splash::ops
