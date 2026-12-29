#include <algorithm>
#include <stdexcept>

#include "common/cuda_check.hpp"
#include "kernels/fp6_gemv.hpp"
#include "kernels/fp8_gemv.cuh"
#include "kernels/mma_tile.cuh"
#include "kernels/pdl.cuh"
#include "loaders/fp6_quant.hpp"

namespace dgpp {
namespace {

namespace fq = fp6_quant;

constexpr int kWarps = 8;
constexpr int kInFlight = 2;                   // windows of weights requested ahead
constexpr int kStageStride = fq::kWindow + 8;  // staggers the rows over the shared-memory banks
constexpr size_t stage_elems(int tiles) {
  return static_cast<size_t>(tiles) * 16 * kStageStride;
}
constexpr int smem_bytes(int tiles) {
  return static_cast<int>(2 * stage_elems(tiles) * sizeof(uint16_t));
}

// Sixteen codes as E4M3 bytes: an E2M3 code read as E4M3 is its value x 2^-6,
// subnormals included. The scale carries the factor back.
__device__ __forceinline__ uint4 to_e4m3(uint32_t low01, uint32_t low23, uint32_t rest) {
  constexpr uint32_t kLow = 0x0F0F0F0Fu, kTop = 0x90909090u;
  return make_uint4(
      (low01 & kLow) | (rest & kTop), ((low01 >> 4) & kLow) | ((rest << 1) & kTop),
      (low23 & kLow) | ((rest << 2) & kTop),
      ((low23 >> 4) & kLow) | ((rest << 4) & 0x10101010u) | ((rest << 6) & 0x80808080u));
}
__device__ __forceinline__ float scale_of(uint32_t byte) {
  return __uint_as_float((byte << 20) +
                         (static_cast<uint32_t>(127 + 6 - fq::kScaleExponent) << 23));
}
__device__ __forceinline__ uint32_t word_of(const uint4& u, int i) {
  return i == 0 ? u.x : i == 1 ? u.y : i == 2 ? u.z : u.w;
}

template <int kTiles, typename OutT>
__global__ __launch_bounds__(kWarps * 32) void fp6_gemv_kernel(const uint16_t* __restrict__ act,
                                                               size_t act_stride,
                                                               const uint8_t* __restrict__ packed,
                                                               OutT* __restrict__ out, int m, int n,
                                                               int k, size_t out_stride) {
  dgpp_pdl_preamble();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, t = lane % 4;
  const int tile = static_cast<int>(blockIdx.x) * kWarps + warp;
  const int supers = (k + fq::kCols - 1) / fq::kCols, windows = k / fq::kWindow;
  const bool live = tile * fq::kRows < n;  // every lane of a warp alike
  const uint4* w = reinterpret_cast<const uint4*>(packed) +
                   (live ? static_cast<size_t>(tile) * supers * fq::kSuperUnits : 0);
  uint4 ring[kInFlight][3], scales = make_uint4(0u, 0u, 0u, 0u), next_scales = scales;
#pragma unroll
  for (int i = 0; i < kInFlight; ++i)
    ring[i][0] = ring[i][1] = ring[i][2] = make_uint4(0u, 0u, 0u, 0u);
  const auto request = [&](int window, uint4(&u)[3]) {
    if (window >= windows || !live) return;
    const uint4* p =
        w + static_cast<size_t>(window / 4) * fq::kSuperUnits + (window % 4) * 96 + lane;
    u[0] = p[0];
    u[1] = p[32];
    u[2] = p[64];
  };
  const auto request_scales = [&](int super) {
    if (super < supers && live)
      next_scales =
          w[static_cast<size_t>(super) * fq::kSuperUnits + fq::kCodeUnits + 2 * r + t / 2];
  };
#pragma unroll
  for (int i = 0; i < kInFlight; ++i) request(i, ring[i]);
  request_scales(0);
  dgpp_pdl_wait();

  extern __shared__ __align__(16) uint16_t staged[];
  uint16_t* stage[2] = {staged, staged + stage_elems(kTiles)};
  const int units = kTiles * 16 * 32, live_units = m * 32;  // of 8 activations
  const auto at = [](uint16_t* s, int unit) {
    return s + (unit / 32) * kStageStride + (unit % 32) * 8;
  };
  const auto stage_window = [&](int window) {
    if (window >= windows) return;
    for (int i = threadIdx.x; i < live_units; i += kWarps * 32)
      mma_tile::copy_async(
          at(stage[window & 1], i),
          act + static_cast<size_t>(i / 32) * act_stride + window * fq::kWindow + (i % 32) * 8);
  };
  for (int i = threadIdx.x; i < units; i += kWarps * 32)
    if (i >= live_units)
      for (int b = 0; b < 2; ++b)
        *reinterpret_cast<uint4*>(at(stage[b], i)) = make_uint4(0u, 0u, 0u, 0u);
  stage_window(0);
  mma_tile::requests_landed();
  __syncthreads();

  float c[kTiles][4];
#pragma unroll
  for (int tt = 0; tt < kTiles; ++tt) c[tt][0] = c[tt][1] = c[tt][2] = c[tt][3] = 0.f;
  for (int first = 0; first < windows; first += kInFlight) {
#pragma unroll
    for (int q = 0; q < kInFlight; ++q) {
      const int window = first + q;
      if (window >= windows) break;
      if (window % 4 == 0) {
        scales = next_scales;
        request_scales(window / 4 + 1);
      }
      stage_window(window + 1);
      const uint32_t window_scales = word_of(scales, window % 4);
      const uint16_t* a = stage[window & 1];
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4& low = ring[q][g / 2];
        const uint4 codes =
            to_e4m3(g % 2 ? low.z : low.x, g % 2 ? low.w : low.y, word_of(ring[q][2], g));
        const float s = scale_of(window_scales >> (8 * g) & 0xFFu);
        uint32_t b[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t word = word_of(codes, i);
          b[2 * i] = fp8_gemv::dequant_bf16x2(
              fp8_gemv::e4m3x2_to_float2(static_cast<uint16_t>(word & 0xFFFFu)), s);
          b[2 * i + 1] = fp8_gemv::dequant_bf16x2(
              fp8_gemv::e4m3x2_to_float2(static_cast<uint16_t>(word >> 16)), s);
        }
#pragma unroll
        for (int tt = 0; tt < kTiles; ++tt) {
          const uint4* a0 =
              reinterpret_cast<const uint4*>(a + (tt * 16 + r) * kStageStride + 64 * g + 16 * t);
          const uint4* a8 = reinterpret_cast<const uint4*>(a + (tt * 16 + 8 + r) * kStageStride +
                                                           64 * g + 16 * t);
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const uint4 x = a0[j], y = a8[j];
            mma_tile::mma_bf16(c[tt], x.x, y.x, x.y, y.y, b[4 * j], b[4 * j + 1]);
            mma_tile::mma_bf16(c[tt], x.z, y.z, x.w, y.w, b[4 * j + 2], b[4 * j + 3]);
          }
        }
      }
      request(window + kInFlight, ring[q]);
      mma_tile::requests_landed();
      __syncthreads();
    }
  }
  if (!live) return;
  const int col = tile * fq::kRows + 2 * t;
#pragma unroll
  for (int tt = 0; tt < kTiles; ++tt) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = tt * 16 + 8 * half + r;
      if (row >= m) continue;
      OutT* o = out + static_cast<size_t>(row) * out_stride;
      if (col < n) fp8_gemv::store_dot(o + col, c[tt][2 * half]);
      if (col + 1 < n) fp8_gemv::store_dot(o + col + 1, c[tt][2 * half + 1]);
    }
  }
}

template <int kTiles, typename OutT>
void launch(const uint16_t* act, size_t act_stride, const uint8_t* packed, OutT* out, int m, int n,
            int k, size_t out_stride, cudaStream_t stream) {
  static const bool opted_in = [] {
    DGPP_CUDA_OK(cudaFuncSetAttribute(fp6_gemv_kernel<kTiles, OutT>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      smem_bytes(kTiles)));
    return true;
  }();
  (void)opted_in;
  constexpr int kRowsPerBlock = kWarps * fq::kRows;
  fp6_gemv_kernel<kTiles, OutT>
      <<<(n + kRowsPerBlock - 1) / kRowsPerBlock, kWarps * 32, smem_bytes(kTiles), stream>>>(
          act, act_stride, packed, out, m, n, k, out_stride);
}

template <typename OutT>
void launch_rows(const uint16_t* act, size_t act_stride, const uint8_t* packed, OutT* out, int m,
                 int n, int k, size_t out_stride, cudaStream_t stream) {
  if (packed == nullptr || !fp6_gemv_accepts(act, act_stride, m, k) || n < 1 ||
      out_stride < static_cast<size_t>(n))
    throw std::invalid_argument("launch_fp6_gemv: unsupported shape");
  for (int first = 0; first < m; first += kFp6GemvLaunchRows) {
    const int rows = std::min(m - first, kFp6GemvLaunchRows);
    const uint16_t* x = act + static_cast<size_t>(first) * act_stride;
    OutT* y = out + static_cast<size_t>(first) * out_stride;
    if (rows <= 16)
      launch<1>(x, act_stride, packed, y, rows, n, k, out_stride, stream);
    else if (rows <= 32)
      launch<2>(x, act_stride, packed, y, rows, n, k, out_stride, stream);
    else
      launch<4>(x, act_stride, packed, y, rows, n, k, out_stride, stream);
  }
}

}  // namespace

bool fp6_gemv_accepts(const uint16_t* act, size_t act_stride, int m, int k) {
  return m >= 1 && m <= kFp6GemvMaxRows && k > 0 && k % fq::kWindow == 0 && act_stride % 8 == 0 &&
         reinterpret_cast<uintptr_t>(act) % 16 == 0;
}
void launch_fp6_gemv_bf16(const uint16_t* act, size_t act_stride, const uint8_t* packed,
                          uint16_t* out, int m, int n, int k, size_t out_stride,
                          cudaStream_t stream) {
  launch_rows(act, act_stride, packed, out, m, n, k, out_stride, stream);
}
void launch_fp6_gemv_f32(const uint16_t* act, size_t act_stride, const uint8_t* packed, float* out,
                         int m, int n, int k, size_t out_stride, cudaStream_t stream) {
  launch_rows(act, act_stride, packed, out, m, n, k, out_stride, stream);
}

}  // namespace dgpp
