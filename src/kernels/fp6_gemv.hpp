#pragma once
// The streaming tensor-core decode GEMM over a matrix's 6-bit copy
// (loaders/fp6_quant.hpp): out[m, n] = act[m, k] x W[n, k]^T, the weights
// read once per 64 rows. The twin of launch_mma_gemv_fp8_* (mma_gemv.hpp) at
// 6.25 bits a weight: 58 us against 76 for an [8192 x 2048] matrix on a GB10,
// each at the memory's rate.
//
// A block is eight warps and a warp eight weight rows. Its first weights are
// requested before the block waits for the activations, two windows of 256
// columns stay in flight, and the activations are staged one window ahead.
//
// NUMERICS: the weights are the copy's values exactly (four significant bits
// times four fit BF16) and the sums FP32 in ascending column order, the same
// order at every row count, so a batched row is bit for bit the row alone.
// The values are not the FP8 matrix's: both are roundings of the same source.
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace dgpp {

constexpr int kFp6GemvMaxRows = 128;    // the decode batch bound (mma_gemv.hpp)
constexpr int kFp6GemvLaunchRows = 64;  // rows that share one read of the weights

// 1..kFp6GemvMaxRows rows, k a multiple of 256, act 16-byte aligned with a
// stride of whole 16-byte units.
bool fp6_gemv_accepts(const uint16_t* act, size_t act_stride, int m, int k);
void launch_fp6_gemv_bf16(const uint16_t* act, size_t act_stride, const uint8_t* packed,
                          uint16_t* out, int m, int n, int k, size_t out_stride,
                          cudaStream_t stream);
void launch_fp6_gemv_f32(const uint16_t* act, size_t act_stride, const uint8_t* packed, float* out,
                         int m, int n, int k, size_t out_stride, cudaStream_t stream);

}  // namespace dgpp
