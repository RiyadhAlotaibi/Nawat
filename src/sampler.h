// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// Turning logits into the next token: repetition penalty, temperature,
// top-k, top-p (nucleus) and a seeded PCG32 generator, so the same seed gives
// the same text on every platform.

#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace nawat {

class Pcg32 {
 public:
  explicit Pcg32(uint64_t seed = 0x853c49e6748fea9bULL);
  uint32_t next_u32();
  float next_float();  // uniform in [0, 1)

 private:
  uint64_t state_;
  uint64_t inc_;
};

struct SamplerConfig {
  float temperature = 0.7f;  // 0 means greedy (argmax)
  float top_p = 0.9f;        // 1 disables
  int top_k = 40;            // 0 disables
  float repeat_penalty = 1.1f;
  int repeat_last_n = 64;
  uint64_t seed = 0;
};

class Sampler {
 public:
  explicit Sampler(const SamplerConfig& cfg);

  // Pick the next token. logits is modified in place. Only the first
  // n_valid entries are considered (the rest are vocabulary padding).
  int sample(float* logits, int n_valid, const std::vector<int>& history);

  const SamplerConfig& config() const { return cfg_; }

 private:
  SamplerConfig cfg_;
  Pcg32 rng_;
  std::vector<std::pair<float, int>> cand_;
};

int argmax(const float* x, int n);

}  // namespace nawat
