// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// Scalar kernels, activation quantization and run-time backend selection.

#include "kernels.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define NAWAT_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace nawat {

#ifdef NAWAT_HAVE_AVX2
const Kernels* avx2_kernel_table();  // defined in kernels_avx2.cpp
#endif

// ------------------------------------------------------------------ scalar

static float dot_f32_scalar(const float* a, const float* b, int n) {
  // Four partial sums keep the dependency chain short and mirror the
  // structure of the SIMD version.
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  for (; i < n; ++i) s0 += a[i] * b[i];
  return (s0 + s1) + (s2 + s3);
}

static float dot_q8_scalar(const int8_t* w, const float* ws, const int8_t* x, const float* xs, int n,
                           int group) {
  float sum = 0.0f;
  for (int g = 0, base = 0; base < n; ++g, base += group) {
    int32_t acc = 0;
    for (int i = 0; i < group; ++i) acc += (int32_t)w[base + i] * (int32_t)x[base + i];
    sum += (float)acc * (ws[g] * xs[g]);
  }
  return sum;
}

static float dot_q4_scalar(const uint8_t* w, const float* ws, const int8_t* x, const float* xs, int n,
                           int group) {
  float sum = 0.0f;
  for (int g = 0, base = 0; base < n; ++g, base += group) {
    int32_t acc = 0;
    for (int b = 0; b < group; b += 32) {
      const uint8_t* p = w + (base + b) / 2;
      const int8_t* xv = x + base + b;
      for (int j = 0; j < 16; ++j) {
        acc += ((int32_t)(p[j] & 0x0F) - 8) * xv[j];
        acc += ((int32_t)(p[j] >> 4) - 8) * xv[j + 16];
      }
    }
    sum += (float)acc * (ws[g] * xs[g]);
  }
  return sum;
}

static const Kernels kScalar = {"scalar", dot_f32_scalar, dot_q8_scalar, dot_q4_scalar};

// ------------------------------------------------------------------ quantize

void quantize_row_q8(const float* x, int8_t* xq, float* xs, int n, int group) {
  for (int g = 0, base = 0; base < n; ++g, base += group) {
    float amax = 0.0f;
    for (int i = 0; i < group; ++i) amax = std::fmax(amax, std::fabs(x[base + i]));
    float d = amax / 127.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    xs[g] = d;
    for (int i = 0; i < group; ++i) {
      float v = std::nearbyint(x[base + i] * id);
      v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
      xq[base + i] = (int8_t)v;
    }
  }
}

// ------------------------------------------------------------------ dispatch

bool avx2_available() {
#if defined(NAWAT_HAVE_AVX2) && defined(NAWAT_X86)
  unsigned r[4];
#if defined(_MSC_VER) && !defined(__clang__)
  int ri[4];
  __cpuidex(ri, 0, 0);
  if (ri[0] < 7) return false;
  __cpuidex(ri, 1, 0);
  r[2] = (unsigned)ri[2];
#else
  if (__get_cpuid_max(0, nullptr) < 7) return false;
  __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
#endif
  const bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, fma = (r[2] >> 12) & 1;
  if (!(osxsave && avx && fma)) return false;
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long long xcr0 = _xgetbv(0);
  __cpuidex(ri, 7, 0);
  r[1] = (unsigned)ri[1];
#else
  unsigned eax, edx;
  __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
  unsigned long long xcr0 = ((unsigned long long)edx << 32) | eax;
  __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
  if ((xcr0 & 6) != 6) return false;  // OS saves XMM and YMM state
  return (r[1] >> 5) & 1;             // AVX2
#else
  return false;
#endif
}

const Kernels& scalar_kernels() { return kScalar; }

const Kernels* avx2_kernels() {
#ifdef NAWAT_HAVE_AVX2
  return avx2_kernel_table();
#else
  return nullptr;
#endif
}

static const Kernels* pick_default() {
  const char* env = std::getenv("NAWAT_BACKEND");
  if (env && std::strcmp(env, "scalar") == 0) return &kScalar;
  if (avx2_available()) return avx2_kernels();
  return &kScalar;
}

static std::atomic<const Kernels*> g_active{nullptr};

const Kernels& kernels() {
  const Kernels* k = g_active.load(std::memory_order_acquire);
  if (!k) {
    k = pick_default();
    g_active.store(k, std::memory_order_release);
  }
  return *k;
}

bool set_backend(Backend b) {
  switch (b) {
    case Backend::Auto:
      g_active = pick_default();
      return true;
    case Backend::Scalar:
      g_active = &kScalar;
      return true;
    case Backend::Avx2:
      if (!avx2_available()) return false;
      g_active = avx2_kernels();
      return true;
  }
  return false;
}

}  // namespace nawat
