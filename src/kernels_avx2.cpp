// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// AVX2 + FMA kernels. This file alone is compiled with -mavx2 -mfma (or
// /arch:AVX2), and is only called after a CPUID check, so the rest of the
// binary stays runnable on any x86-64 CPU.

#include <immintrin.h>

#include "kernels.h"

namespace nawat {

static inline float hsum(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 sh = _mm_movehdup_ps(lo);
  __m128 s = _mm_add_ps(lo, sh);
  sh = _mm_movehl_ps(sh, s);
  s = _mm_add_ss(s, sh);
  return _mm_cvtss_f32(s);
}

static float dot_f32_avx2(const float* a, const float* b, int n) {
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
  float sum = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

// 32 signed int8 products summed into 8 int32 lanes. maddubs needs an
// unsigned operand, so we move the sign of w onto x: |w| * (x * sign(w)).
// With |values| <= 127 the int16 pair sums cannot saturate.
static inline __m256i dot32_i8(__m256i w, __m256i x) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i aw = _mm256_sign_epi8(w, w);
  __m256i sx = _mm256_sign_epi8(x, w);
  return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
}

static float dot_q8_avx2(const int8_t* w, const float* ws, const int8_t* x, const float* xs, int n,
                         int group) {
  __m256 acc = _mm256_setzero_ps();
  for (int g = 0, base = 0; base < n; ++g, base += group) {
    __m256i isum = _mm256_setzero_si256();
    for (int b = 0; b < group; b += 32) {
      __m256i wv = _mm256_loadu_si256((const __m256i*)(w + base + b));
      __m256i xv = _mm256_loadu_si256((const __m256i*)(x + base + b));
      isum = _mm256_add_epi32(isum, dot32_i8(wv, xv));
    }
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_set1_ps(ws[g] * xs[g]), acc);
  }
  return hsum(acc);
}

static float dot_q4_avx2(const uint8_t* w, const float* ws, const int8_t* x, const float* xs, int n,
                         int group) {
  const __m128i m4 = _mm_set1_epi8(0x0F);
  const __m256i eight = _mm256_set1_epi8(8);
  __m256 acc = _mm256_setzero_ps();
  for (int g = 0, base = 0; base < n; ++g, base += group) {
    __m256i isum = _mm256_setzero_si256();
    for (int b = 0; b < group; b += 32) {
      __m128i raw = _mm_loadu_si128((const __m128i*)(w + (base + b) / 2));
      __m128i lo = _mm_and_si128(raw, m4);
      __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
      __m256i wv = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
      wv = _mm256_sub_epi8(wv, eight);
      __m256i xv = _mm256_loadu_si256((const __m256i*)(x + base + b));
      isum = _mm256_add_epi32(isum, dot32_i8(wv, xv));
    }
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_set1_ps(ws[g] * xs[g]), acc);
  }
  return hsum(acc);
}

static const Kernels kAvx2 = {"avx2", dot_f32_avx2, dot_q8_avx2, dot_q4_avx2};

const Kernels* avx2_kernel_table() { return &kAvx2; }

}  // namespace nawat
