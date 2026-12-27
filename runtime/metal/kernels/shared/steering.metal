// Modified by the Splash Steering fork (ifndevsol). See NOTICE.
#include "metal/abi/KernelABI.h"


// One threadgroup per row: optionally removes `proj_scale * dot(x, u) * u` and
// adds `add_scale * u` in place on bf16 or fp32 activations (ops::Steering).
template <uint threads, typename T, typename Row>
inline void steer_one_row(Row x, device const bfloat *direction,
                          threadgroup float *warp_dots,
                          uint hidden, float proj_scale, float add_scale,
                          uint tid, uint simd_lane, uint simd_id,
                          device const bfloat *tail = nullptr, float tail_scale = 0.0f) {
  float total_dot = 0.0f;
  if (proj_scale != 0.0f) {
    float partial = 0.0f;
    for (uint col = tid; col < hidden; col += threads) {
      partial += float(x[col]) * float(direction[col]);
    }
    const float warp_sum = simd_sum(partial);
    if (simd_lane == 0u) {
      warp_dots[simd_id] = warp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      float acc = 0.0f;
      for (uint w = 0u; w < threads / 32u; ++w) {
        acc += warp_dots[w];
      }
      warp_dots[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total_dot = warp_dots[0];
  }

  for (uint col = tid; col < hidden; col += threads) {
    const float u = float(direction[col]);
    const float v = float(x[col]) - proj_scale * total_dot * u + add_scale * u;
    const T rounded = T(v);
    x[col] = tail ? T(float(rounded) + tail_scale * float(tail[col])) : rounded;
  }
}

// Host selects only these two threadgroup sizes. Keep both loop strides
// compile-time constants and size the reduction for the larger group.
template <typename T, typename Row>
inline void steer_dispatch(Row x, device const bfloat *direction,
                           threadgroup float *dots, uint hidden, float proj, float add,
                           uint tid, uint lane, uint simd, uint threads) {
  if (threads == 512u)
    steer_one_row<512u, T>(x, direction, dots, hidden, proj, add, tid, lane, simd);
  else if (threads == 128u)
    steer_one_row<128u, T>(x, direction, dots, hidden, proj, add, tid, lane, simd);
}

kernel void steer_bf16_rows(device bfloat *activations [[buffer(0)]],
                            device const bfloat *direction [[buffer(1)]],
                            constant SteeringParams &p [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float warp_dots[16];
  steer_dispatch<bfloat>(activations + ulong(row) * p.hidden, direction, warp_dots,
                p.hidden, p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

kernel void steer_f32_rows(device float *activations [[buffer(0)]],
                           device const bfloat *direction [[buffer(1)]],
                           constant SteeringParams &p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint simd_lane [[thread_index_in_simdgroup]],
                           uint threads [[threads_per_threadgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  threadgroup float warp_dots[16];
  steer_dispatch<float>(activations + ulong(row) * p.hidden, direction, warp_dots,
                p.hidden, p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

kernel void steer_bf16_lane_rows(device bfloat *activations [[buffer(0)]],
                                 device const bfloat *direction [[buffer(1)]],
                                 device const SplashLaneRows *lane_rows [[buffer(2)]],
                                 constant SteeringLaneParams &p [[buffer(3)]],
                                 uint row_in_stream [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint simd_lane [[thread_index_in_simdgroup]],
                                 uint threads [[threads_per_threadgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint token = row_in_stream / p.streams;
  const SplashLaneRows lr = lane_rows[p.lane];
  if (token >= p.lane_cap || token >= lr.rows || lr.first >= p.capacity || token >= p.capacity - lr.first)
    return;
  threadgroup float warp_dots[16];
  const ulong row = ulong(lr.first) * p.streams + row_in_stream;
  steer_dispatch<bfloat>(activations + row * p.hidden, direction, warp_dots,
                p.hidden, p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

kernel void steer_f32_lane_rows(device float *activations [[buffer(0)]],
                                device const bfloat *direction [[buffer(1)]],
                                device const SplashLaneRows *lane_rows [[buffer(2)]],
                                constant SteeringLaneParams &p [[buffer(3)]],
                                uint row_in_stream [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint simd_lane [[thread_index_in_simdgroup]],
                                uint threads [[threads_per_threadgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
  const uint token = row_in_stream / p.streams;
  const SplashLaneRows lr = lane_rows[p.lane];
  if (token >= p.lane_cap || token >= lr.rows || lr.first >= p.capacity || token >= p.capacity - lr.first)
    return;
  threadgroup float warp_dots[16];
  const ulong row = ulong(lr.first) * p.streams + row_in_stream;
  steer_dispatch<float>(activations + row * p.hidden, direction, warp_dots,
                p.hidden, p.proj_scale, p.add_scale, tid, simd_lane, simd_id, threads);
}

// Qwen4-35B: each thread owns a fixed subset of the 2048 columns for the
// entire stack. Only the reduction crosses threads. Preserve the dtype of
// each intermediate and the same summation order as steer_one_row.
template <uint threads, typename T>
inline void steer_private(device T *x, device const bfloat *thread *directions,
                          constant SteeringSequenceParams &p, threadgroup float *dots,
                          uint tid, uint lane, uint simd) {
  constexpr uint cols = 2048u / threads;
  T values[cols];
  for (uint j = 0; j < cols; ++j) values[j] = x[tid + j * threads];
  for (uint i = 0; i < p.count; ++i) {
    device const bfloat *dir = directions[i];
    const float proj = p.proj[i];
    float dot = 0.f;
    if (proj != 0.f) {
      float part = 0.f;
      for (uint j = 0; j < cols; ++j) part += float(values[j]) * float(dir[tid + j * threads]);
      const float warp = simd_sum(part);
      // Do not reuse dots until the previous broadcast has been consumed.
      if (i) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!lane) dots[simd] = warp;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!tid) {
        float sum = 0.f;
        for (uint w = 0; w < threads / 32u; ++w) sum += dots[w];
        dots[0] = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      dot = dots[0];
    }
    for (uint j = 0; j < cols; ++j) {
      const float u = float(dir[tid + j * threads]);
      values[j] = T(float(values[j]) - proj * dot * u + p.add[i] * u);
    }
  }
  for (uint j = 0; j < cols; ++j) x[tid + j * threads] = values[j];
}

template <typename T>
kernel void steer_sequence(device T *activations [[buffer(0)]],
                           device const bfloat *d0 [[buffer(1)]],
                           device const bfloat *d1 [[buffer(2)]],
                           device const bfloat *d2 [[buffer(3)]],
                           device const bfloat *d3 [[buffer(4)]],
                           device const bfloat *d4 [[buffer(5)]],
                           device const bfloat *d5 [[buffer(6)]],
                           device const bfloat *d6 [[buffer(7)]],
                           device const bfloat *d7 [[buffer(8)]],
                           device const SplashLaneRows *layout [[buffer(9)]],
                           constant SteeringSequenceParams &p [[buffer(10)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint threads [[threads_per_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]]) {
  if (group >= p.rows) return;
  ulong row = group;
  if (p.streams) {
    const SplashLaneRows lr = layout[p.lane];
    const uint token = group / p.streams;
    if (token >= lr.rows || lr.first >= p.capacity || token >= p.capacity - lr.first) return;
    row += ulong(lr.first) * p.streams;
  }
  // Each thread owns the same columns throughout. T rounds every update as
  // in separate dispatches; only the shared reduction needs synchronization.
  device const bfloat *directions[kSteeringDirections] = {d0, d1, d2, d3, d4, d5, d6, d7};
  threadgroup T values[kSteeringColumns];
  threadgroup float dots[16];
  device T *x = activations + row * p.hidden;
  if (p.hidden == 2048u) {
    if (threads == 512u)
      steer_private<512u>(x, directions, p, dots, tid, lane, simd);
    else
      steer_private<128u>(x, directions, p, dots, tid, lane, simd);
    return;
  }
  // An additive tail needs no second reduction. Keep the rounded intermediate
  // in registers rather than staging a whole row in threadgroup memory.
  if (p.count == 2 && p.proj[1] == 0.0f) {
    if (threads == 512u)
      steer_one_row<512u, T>(x, d0, dots, p.hidden, p.proj[0], p.add[0], tid, lane, simd, d1, p.add[1]);
    else
      steer_one_row<128u, T>(x, d0, dots, p.hidden, p.proj[0], p.add[0], tid, lane, simd, d1, p.add[1]);
    return;
  }
  for (uint col = tid; col < p.hidden; col += threads) values[col] = x[col];
  for (uint i = 0; i < p.count; ++i) {
    if (i) threadgroup_barrier(mem_flags::mem_threadgroup);
    steer_dispatch<T>(values, directions[i], dots, p.hidden, p.proj[i], p.add[i], tid, lane, simd, threads);
  }
  for (uint col = tid; col < p.hidden; col += threads) x[col] = values[col];
}

template [[host_name("steer_bf16_sequence")]] kernel decltype(steer_sequence<bfloat>) steer_sequence<bfloat>;
template [[host_name("steer_f32_sequence")]] kernel decltype(steer_sequence<float>) steer_sequence<float>;
