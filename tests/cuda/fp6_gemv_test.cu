// The decode GEMM over a matrix's 6-bit copy (kernels/fp6_gemv.hpp) and the
// host encoder of the copy (loaders/fp6_quant.hpp): the copy's rounding error
// beside block FP8's on the same matrix, the products against a double oracle
// over the copy's own values, every row bit for bit the row alone, and the
// BF16 output the rounding of the FP32 one.
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common/cuda_check.hpp"
#include "common/dtypes.hpp"
#include "common/test.hpp"
#include "kernels/fp6_gemv.hpp"
#include "loaders/fp6_quant.hpp"
#include "loaders/fp8_quant.hpp"

namespace {

namespace fq = dgpp::fp6_quant;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}

std::vector<uint16_t> normal_bf16(size_t count, float sigma, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> d(0.f, sigma);
  std::vector<uint16_t> v(count);
  for (uint16_t& x : v) x = dgpp::float_to_bf16_bits(d(rng));
  return v;
}

template <typename T>
class Device {
 public:
  explicit Device(size_t count) : count_(count) {
    DGPP_CUDA_OK(cudaMalloc(&p_, count * sizeof(T)));
  }
  explicit Device(const std::vector<T>& h) : Device(h.size()) {
    DGPP_CUDA_OK(cudaMemcpy(p_, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(p_); }
  T* get() const { return p_; }
  std::vector<T> host() const {
    DGPP_CUDA_OK(cudaDeviceSynchronize());
    std::vector<T> h(count_);
    DGPP_CUDA_OK(cudaMemcpy(h.data(), p_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }

 private:
  T* p_ = nullptr;
  size_t count_;
};

struct Shape {
  int n, k;
};
// Whole and partial tiles of rows, whole and partial super-blocks.
constexpr Shape kShapes[] = {{192, 2048}, {77, 4096}, {64, 6144}, {9, 1280}, {200, 256}};

}  // namespace

DGPP_TEST(fp6_copy_rounds_like_block_fp8) {
  for (const Shape s : kShapes) {
    const auto src = normal_bf16(static_cast<size_t>(s.n) * s.k, 0.02f, 11);
    std::vector<uint8_t> packed(fq::bytes(s.n, s.k)), codes(src.size());
    std::vector<float> scales(
        static_cast<size_t>(dgpp::fp8_quant::scale_rows(s.n) * dgpp::fp8_quant::scale_cols(s.k)));
    fq::encode(src.data(), s.k, s.n, s.k, packed.data());
    dgpp::fp8_quant::encode_block128(src.data(), s.k, s.n, s.k, codes.data(), scales.data());
    double power = 0, error6 = 0, error8 = 0;
    for (int r = 0; r < s.n; ++r)
      for (int c = 0; c < s.k; ++c) {
        const double w = dgpp::bf16_bits_to_float(src[static_cast<size_t>(r) * s.k + c]);
        const double w6 = fq::decode(packed.data(), s.k, r, c);
        const double w8 =
            dgpp::fp8_e4m3_bits_to_float(codes[static_cast<size_t>(r) * s.k + c]) *
            scales[static_cast<size_t>(r / 128) * dgpp::fp8_quant::scale_cols(s.k) + c / 128];
        power += w * w;
        error6 += (w6 - w) * (w6 - w);
        error8 += (w8 - w) * (w8 - w);
      }
    const double rms6 = std::sqrt(error6 / power), rms8 = std::sqrt(error8 / power);
    require(rms6 < 0.029 && rms6 < 1.1 * rms8, "the 6-bit copy rounds by " + std::to_string(rms6) +
                                                   ", block FP8 by " + std::to_string(rms8));
  }
}

DGPP_TEST(fp6_codes_hold_zeros_signs_and_the_widest_values) {
  std::vector<uint16_t> src(256, 0);
  const float values[] = {7.5f, -7.5f, 0.125f, -0.125f, 1.875f, -2.25f, 3.75f, -4.5f};
  for (int i = 0; i < 8; ++i) src[32 + 3 * i] = dgpp::float_to_bf16_bits(values[i] * 0.0625f);
  std::vector<uint8_t> packed(fq::bytes(1, 256));
  fq::encode(src.data(), 256, 1, 256, packed.data());
  for (int c = 0; c < 256; ++c)
    require(fq::decode(packed.data(), 256, 0, c) == dgpp::bf16_bits_to_float(src[c]),
            "column " + std::to_string(c) + " changed");
}

DGPP_TEST(fp6_products_match_the_copy_and_keep_every_row) {
  constexpr int kRows = 100, kPad = 16;
  for (const Shape s : kShapes) {
    const size_t stride = static_cast<size_t>(s.k) + kPad;
    const auto src = normal_bf16(static_cast<size_t>(s.n) * s.k, 0.02f, 23),
               act = normal_bf16(kRows * stride, 1.f, 29);
    std::vector<uint8_t> packed(fq::bytes(s.n, s.k));
    fq::encode(src.data(), s.k, s.n, s.k, packed.data());
    const Device<uint8_t> w(packed);
    const Device<uint16_t> x(act);
    std::vector<float> weights(src.size());
    for (int r = 0; r < s.n; ++r)
      for (int c = 0; c < s.k; ++c)
        weights[static_cast<size_t>(r) * s.k + c] = fq::decode(packed.data(), s.k, r, c);
    const Device<float> alone(static_cast<size_t>(kRows) * s.n);
    for (int r = 0; r < kRows; ++r)
      dgpp::launch_fp6_gemv_f32(x.get() + r * stride, stride, w.get(),
                                alone.get() + static_cast<size_t>(r) * s.n, 1, s.n, s.k, s.n,
                                nullptr);
    const std::vector<float> want = alone.host();
    for (int r = 0; r < kRows; r += 33)
      for (int n = 0; n < s.n; ++n) {
        double sum = 0, size = 0;
        for (int c = 0; c < s.k; ++c) {
          const double v = static_cast<double>(dgpp::bf16_bits_to_float(act[r * stride + c])) *
                           weights[static_cast<size_t>(n) * s.k + c];
          sum += v;
          size += std::fabs(v);
        }
        require(std::fabs(want[static_cast<size_t>(r) * s.n + n] - sum) <= 2e-6 * size,
                "product " + std::to_string(n) + " of row " + std::to_string(r) +
                    " is off at k = " + std::to_string(s.k));
      }
    for (const int m : {3, 16, 17, 40, 100}) {
      const Device<float> f32(static_cast<size_t>(m) * s.n);
      const Device<uint16_t> bf16(static_cast<size_t>(m) * s.n);
      dgpp::launch_fp6_gemv_f32(x.get(), stride, w.get(), f32.get(), m, s.n, s.k, s.n, nullptr);
      dgpp::launch_fp6_gemv_bf16(x.get(), stride, w.get(), bf16.get(), m, s.n, s.k, s.n, nullptr);
      const auto a = f32.host();
      const auto b = bf16.host();
      require(std::memcmp(a.data(), want.data(), a.size() * sizeof(float)) == 0,
              "a row of " + std::to_string(m) +
                  " differs from the row alone at k = " + std::to_string(s.k));
      size_t off = 0;
      for (size_t i = 0; i < a.size(); ++i) off += b[i] != dgpp::float_to_bf16_bits(a[i]);
      require(off == 0, "the BF16 output is not the rounded FP32 one");
    }
  }
}

int main() {
  return dgpp::test::run_all();
}
