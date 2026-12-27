// Modified by the Splash Steering fork (ifndevsol). See NOTICE.
#pragma once

// Parameter layout shared by host steering dispatch and steering.metal.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Applies additive and/or orthonormal projection steering to `rows` bf16 rows
// of `hidden` values in place (ops::Steering).
struct SteeringParams {
  uint32_t rows;
  uint32_t hidden;
  float proj_scale;
  float add_scale;
};

static_assert(sizeof(SteeringParams) == 16,
              "Steering parameters are 16 bytes on both sides");

// Same steering op over one decode lane's rows in SplashLaneRows (ops::Steering::addLane).
struct SteeringLaneParams {
  uint32_t lane;
  uint32_t lane_cap;
  uint32_t hidden;
  float proj_scale;
  float add_scale;
  uint32_t streams;
  uint32_t capacity;
};

static_assert(sizeof(SteeringLaneParams) == 28,
              "Steering lane parameters are 28 bytes on both sides");

enum : uint32_t { kSteeringDirections = 8, kSteeringColumns = 4096 };

struct SteeringSequenceParams {
  uint32_t rows, hidden, count;
  uint32_t lane, streams, capacity; // streams == 0 for contiguous rows
  float proj[kSteeringDirections];
  float add[kSteeringDirections];
};
static_assert(sizeof(SteeringSequenceParams) == 88);
