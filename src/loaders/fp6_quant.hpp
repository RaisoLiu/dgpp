#pragma once
// The host E2M3 encoder: a BF16 [rows, cols] matrix (row stride in elements)
// as 6-bit codes with one scale byte a row and 32 columns, for the decode
// launch that reads it (kernels/fp6_gemv.hpp).
//
//   weight = e2m3(code) x scale      e2m3: 0 .. 7.5, three mantissa bits
//   scale  = 2^(e - 28) (1 + m / 8)  a byte, e in its high five bits
//
// Both factors have four significant bits, so the product is exact in BF16.
// The codes keep the mantissa of block FP8's; the finer scale grid stands in
// for the exponent bits they lose. On Qwen4-35B-A3B's dense matrices the two
// forms round alike (relative RMS error 2.6 to 2.7 % each), at 6.25 bits a
// weight here against 8. The scale is the one of least squared error among
// those near the group's maximum over 7.5.
//
// LAYOUT, cut for one reader: a warp takes eight rows, 1024 columns at a
// time. Such a super-block is 6400 bytes, in units of 16:
//   [4 windows of 256 columns][3][32 lanes]   the codes
//   [8 rows][2]                               the scales
// Lane 4 r + t holds row r's columns [64 g + 16 t, + 16) of the window for
// g = 0..3. Unit 0 has the low four bits of the codes of g = 0 and 1 (two
// words each: element i in byte i % 4 of word i / 8, the high nibble when
// i / 4 is odd), unit 1 those of g = 2 and 3, unit 2 one word a g with their
// high two bits (magnitude at bit 4, 3, 2, 0 and sign at 7, 6, 5, 1 of byte
// i % 4 for i / 4 = 0, 1, 2, 3). Scale unit [r][p] holds a word a window and
// a byte a g for the columns [64 g + 32 p, + 32). Missing rows and columns
// are zero codes.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "common/dtypes.hpp"

namespace dgpp::fp6_quant {

constexpr int kRows = 8;            // weight rows a super-block
constexpr int kCols = 1024;         // and columns
constexpr int kWindow = 256;        // columns a window
constexpr int kGroup = 32;          // columns a scale
constexpr int kCodeUnits = 384;     // 16-byte units of codes a super-block
constexpr int kSuperUnits = 400;    // and with the scales
constexpr int kScaleExponent = 28;  // the scale byte's exponent bias

inline bool shape_ok(int64_t rows, int64_t cols) {
  return rows > 0 && cols > 0 && cols % kWindow == 0;
}
inline size_t bytes(int64_t rows, int64_t cols) {
  return static_cast<size_t>((rows + kRows - 1) / kRows) *
         static_cast<size_t>((cols + kCols - 1) / kCols) * kSuperUnits * 16;
}

inline float scale_of(int byte) {
  return std::ldexp(1.0f + static_cast<float>(byte & 7) / 8.0f, (byte >> 3) - kScaleExponent);
}

// |x| in units of the scale to the nearest e2m3 magnitude, ties to even.
inline float nearest(float x) {
  const float step = x < 2.0f ? 0.125f : x < 4.0f ? 0.25f : 0.5f;
  return std::min(std::rint(x / step) * step, 7.5f);
}

inline int choose_scale(const float (&mag)[kGroup]) {
  constexpr int kTries = 6;
  const float top = *std::max_element(mag, mag + kGroup);
  if (!(top > 0.0f)) return 0;
  int exponent = 0;
  const float fraction = std::frexp(top / 7.5f, &exponent);  // [0.5, 1)
  const int nearest_byte = ((exponent - 1 + kScaleExponent) << 3) +
                           static_cast<int>(std::rint((2.0f * fraction - 1.0f) * 8.0f));
  int best = 0;
  float least = INFINITY;
  for (int t = -1; t < kTries - 1; ++t) {
    const int byte = std::clamp(nearest_byte - t, 0, 255);
    const float s = scale_of(byte), inverse = 1.0f / s;
    float error = 0.0f;
    for (int i = 0; i < kGroup; ++i) {
      const float d = nearest(mag[i] * inverse) * s - mag[i];
      error += d * d;
    }
    if (error < least) least = error, best = byte;
  }
  return best;
}

// The 5-bit magnitude code of a value `nearest` returned.
inline uint32_t magnitude_code(float v) {
  return v < 2.0f   ? static_cast<uint32_t>(v * 8.0f)
         : v < 4.0f ? 16u + static_cast<uint32_t>((v - 2.0f) * 4.0f)
                    : 24u + static_cast<uint32_t>((v - 4.0f) * 2.0f);
}
inline float magnitude_of(uint32_t code) {
  const uint32_t e = code >> 3, m = code & 7u;
  return e == 0 ? static_cast<float>(m) / 8.0f
                : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 1);
}

constexpr int kHighBit[4] = {4, 3, 2, 0};
constexpr int kSignBit[4] = {7, 6, 5, 1};

inline void encode_group(const uint16_t* src, int row, int group, uint32_t* super) {
  float mag[kGroup];
  for (int i = 0; i < kGroup; ++i) mag[i] = std::fabs(bf16_bits_to_float(src[i]));
  const int byte = choose_scale(mag);
  const float inverse = 1.0f / scale_of(byte);
  const int window = group / 8, g = (group % 8) / 2, p = group % 2;
  super[(kCodeUnits + 2 * row + p) * 4 + window] |= static_cast<uint32_t>(byte) << (8 * g);
  uint32_t* codes = super + window * 96 * 4;
  for (int i = 0; i < kGroup; ++i) {
    const int lane = 4 * row + 2 * p + i / 16, e = i % 16, j = e / 4, at = 8 * (e % 4);
    const uint32_t code = magnitude_code(nearest(mag[i] * inverse)), sign = src[i] >> 15;
    codes[((g / 2) * 32 + lane) * 4 + (g % 2) * 2 + j / 2] |= (code & 15u) << (at + 4 * (j % 2));
    codes[(64 + lane) * 4 + g] |= (code >> 4) << (at + kHighBit[j]) | sign << (at + kSignBit[j]);
  }
}

inline void encode(const uint16_t* src, size_t src_stride, int64_t rows, int64_t cols, uint8_t* dst,
                   int threads = 0) {
  std::memset(dst, 0, bytes(rows, cols));
  const int64_t tiles = (rows + kRows - 1) / kRows, supers = (cols + kCols - 1) / kCols;
  if (threads <= 0)
    threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
  threads = static_cast<int>(std::min<int64_t>(threads, tiles));
  const auto work = [&](int64_t first, int64_t last) {
    for (int64_t row = first * kRows; row < std::min(last * kRows, rows); ++row)
      for (int64_t group = 0; group < cols / kGroup; ++group)
        encode_group(src + static_cast<size_t>(row) * src_stride + group * kGroup,
                     static_cast<int>(row % kRows), static_cast<int>(group % (kCols / kGroup)),
                     reinterpret_cast<uint32_t*>(dst + (static_cast<size_t>(row / kRows) * supers +
                                                        group / (kCols / kGroup)) *
                                                           kSuperUnits * 16));
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; ++t)
    pool.emplace_back(work, tiles * t / threads, tiles * (t + 1) / threads);
  work(0, tiles / threads);
  for (std::thread& t : pool) t.join();
}

// The value the kernel multiplies by at [row, col].
inline float decode(const uint8_t* packed, int64_t cols, int64_t row, int64_t col) {
  const int64_t supers = (cols + kCols - 1) / kCols;
  const uint32_t* super = reinterpret_cast<const uint32_t*>(
      packed + (static_cast<size_t>(row / kRows) * supers + col / kCols) * kSuperUnits * 16);
  const int r = static_cast<int>(row % kRows), c = static_cast<int>(col % kWindow),
            window = static_cast<int>(col % kCols) / kWindow;
  const int g = c / 64, t = (c % 64) / 16, e = c % 16, j = e / 4, at = 8 * (e % 4),
            lane = 4 * r + t;
  const uint32_t* codes = super + window * 96 * 4;
  const uint32_t low =
      codes[((g / 2) * 32 + lane) * 4 + (g % 2) * 2 + j / 2] >> (at + 4 * (j % 2)) & 15u;
  const uint32_t rest = codes[(64 + lane) * 4 + g] >> at;
  const float mag = magnitude_of(low | (rest >> kHighBit[j] & 1u) << 4);
  const float s = scale_of(
      static_cast<int>(super[(kCodeUnits + 2 * r + t / 2) * 4 + window] >> (8 * g) & 0xFFu));
  return (rest >> kSignBit[j] & 1u) != 0 ? -mag * s : mag * s;
}

}  // namespace dgpp::fp6_quant
