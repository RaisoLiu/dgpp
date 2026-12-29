#pragma once
// Building blocks for decode projections that read an FP8 matrix once for up
// to eight activation rows. They serve matrices of a few megabytes, where a
// launch is over in about one memory round trip and the GEMV cores
// (fp8_gemv.cuh) spend more time on arithmetic than on the weights.
//
// A warp owns eight weight rows over a short column span and requests all of
// it at once with cp.async. That needs nothing a kernel of the pass writes,
// so it stands before dgpp_pdl_wait() (the preamble rule of pdl.cuh). Each
// lane then folds 16 columns at a time into every activation row with
// mma.m16n8k16.
//
// The layout is mma_gemv.cu's: lane 4 r + q holds columns 64 g + 16 q ..+15 of
// weight row r and of activation row r, and its result fragment is activation
// row r at weight rows 2 q and 2 q + 1. No value crosses lanes, and no row
// meets another: a row's sums are the same alone and in a batch.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "common/dtypes.hpp"
#include "kernels/fp8_gemv.cuh"

namespace dgpp::mma_tile {

constexpr int kRows = 8;        // weight rows a warp, activation rows a block
constexpr int kGroupCols = 64;  // columns a quad of lanes folds per step

// The staged weight rows' stride. Neighbouring rows start half a bank line
// apart, so the eight quads' reads do not collide in shared memory.
__host__ __device__ constexpr int row_stride(int bytes) {
  return bytes % 128 == 0 ? bytes + 64 : bytes;
}

// The staged activation rows' stride in elements, shifted by 16 bytes a row
// for the same reason.
__host__ __device__ constexpr int act_stride(int cols) {
  return cols + 8;
}

__device__ __forceinline__ uint4 zero_unit() {
  return make_uint4(0u, 0u, 0u, 0u);
}

// Requests 16 bytes into shared memory.
__device__ __forceinline__ void copy_async(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                   static_cast<unsigned>(__cvta_generic_to_shared(dst))),
               "l"(src));
}

// Requests `rows` rows of 16 * units bytes into shared memory. The lanes of
// the warp take consecutive 16-byte units: contiguous reads, 512 bytes an
// instruction.
__device__ __forceinline__ void request_rows(uint8_t* dst, int dst_stride, const uint8_t* src,
                                             size_t src_stride, int rows, int units) {
  const int lane = threadIdx.x % 32;
  for (int v = lane; v < rows * units; v += 32) {
    const int row = v / units, u = v - row * units;
    copy_async(dst + row * dst_stride + u * 16,
               src + static_cast<size_t>(row) * src_stride + u * 16);
  }
}
__device__ __forceinline__ void requests_issued() {
  asm volatile("cp.async.commit_group;\n" ::);
}
// The calling lane's requests have landed. Follow it with a warp or block
// barrier before reading what other lanes requested.
__device__ __forceinline__ void requests_landed() {
  asm volatile("cp.async.wait_all;\n" ::);
}

// a0 and a2 are the lane's words of the tile's activation row r, a1 and a3
// those of row r + 8.
__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One lane's 16 weight columns (packed bf16 pairs) into its accumulators.
// `lo` and `hi` are the same columns of its activation row. The tile's
// rows 8..15 stay zero. All 32 lanes run it, whatever the count of live
// activation rows: a lane holds a weight row too.
__device__ __forceinline__ void fold(float (&c)[4], const uint32_t (&w)[8], const uint4& lo,
                                     const uint4& hi) {
  mma_bf16(c, lo.x, 0u, lo.y, 0u, w[0], w[1]);
  mma_bf16(c, lo.z, 0u, lo.w, 0u, w[2], w[3]);
  mma_bf16(c, hi.x, 0u, hi.y, 0u, w[4], w[5]);
  mma_bf16(c, hi.z, 0u, hi.w, 0u, w[6], w[7]);
}

// The same with FP8 weights: the dequant bridge's values, bf16(w * scale).
__device__ __forceinline__ void fold_fp8(float (&c)[4], const uint4& weights, float scale,
                                         const uint4& lo, const uint4& hi) {
  const uint32_t words[4] = {weights.x, weights.y, weights.z, weights.w};
  uint32_t w[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint16_t first = static_cast<uint16_t>(words[i] & 0xFFFFu);
    const uint16_t second = static_cast<uint16_t>(words[i] >> 16);
    w[2 * i] = fp8_gemv::dequant_bf16x2(fp8_gemv::e4m3x2_to_float2(first), scale);
    w[2 * i + 1] = fp8_gemv::dequant_bf16x2(fp8_gemv::e4m3x2_to_float2(second), scale);
  }
  fold(c, w, lo, hi);
}

__device__ __forceinline__ uint32_t pack_bf16(float first, float second) {
  return static_cast<uint32_t>(float_to_bf16_bits(first)) |
         (static_cast<uint32_t>(float_to_bf16_bits(second)) << 16);
}
__device__ __forceinline__ float2 unpack_bf16(uint32_t v) {
  return make_float2(bf16_bits_to_float(static_cast<uint16_t>(v & 0xFFFFu)),
                     bf16_bits_to_float(static_cast<uint16_t>(v >> 16)));
}

// Shared memory one block may use on this architecture, opted in.
constexpr size_t kMaxBlockSmem = 99 * 1024;

}  // namespace dgpp::mma_tile
