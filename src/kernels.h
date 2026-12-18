// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// Dot-product kernels. Every matrix multiply in the model reduces to one of
// three dot products between a weight row and an activation vector:
//
//   f32: sum_i w[i] * x[i]
//   q8 : sum_g (ws[g] * xs[g]) * sum_{i in g} wq[i] * xq[i]      (int8 x int8)
//   q4 : the same with 4-bit weights unpacked to int8 on the fly
//
// A scalar implementation is always compiled. An AVX2/FMA implementation is
// compiled in a separate translation unit and selected at run time when the
// CPU supports it, so one binary runs everywhere.

#pragma once

#include <cstddef>
#include <cstdint>

namespace nawat {

enum class DType : uint32_t { F32 = 0, Q8 = 1, Q4 = 2 };

struct Kernels {
  const char* name;
  float (*dot_f32)(const float* a, const float* b, int n);
  // n is a multiple of group, group is a multiple of 32.
  float (*dot_q8)(const int8_t* w, const float* ws, const int8_t* x, const float* xs, int n, int group);
  // w holds n/2 bytes, packed in blocks of 32 values (see "File format" in README.md).
  float (*dot_q4)(const uint8_t* w, const float* ws, const int8_t* x, const float* xs, int n, int group);
};

enum class Backend { Auto, Scalar, Avx2 };

// The kernels currently in use.
const Kernels& kernels();
// Select a backend. Returns false if it is not available on this CPU/build.
bool set_backend(Backend b);
bool avx2_available();
const Kernels& scalar_kernels();
// Null when the AVX2 translation unit is not part of the build.
const Kernels* avx2_kernels();

// Quantize activations to int8 with one float scale per group:
// xs[g] = max|x| / 127, xq[i] = round(x[i] / xs[g]).
void quantize_row_q8(const float* x, int8_t* xq, float* xs, int n, int group);

}  // namespace nawat
