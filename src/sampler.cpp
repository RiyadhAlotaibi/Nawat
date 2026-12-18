// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.

#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace nawat {

// PCG32 (O'Neill), XSH-RR variant.
Pcg32::Pcg32(uint64_t seed) : state_(0), inc_((seed << 1u) | 1u) {
  next_u32();
  state_ += seed ^ 0xda3e39cb94b95bdbULL;
  next_u32();
}

uint32_t Pcg32::next_u32() {
  uint64_t old = state_;
  state_ = old * 6364136223846793005ULL + inc_;
  uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
  uint32_t rot = (uint32_t)(old >> 59u);
  return (xorshifted >> rot) | (xorshifted << ((32u - rot) & 31u));
}

float Pcg32::next_float() { return (next_u32() >> 8) * (1.0f / 16777216.0f); }

int argmax(const float* x, int n) {
  int best = 0;
  for (int i = 1; i < n; ++i)
    if (x[i] > x[best]) best = i;
  return best;
}

Sampler::Sampler(const SamplerConfig& cfg) : cfg_(cfg), rng_(cfg.seed) {}

int Sampler::sample(float* logits, int n, const std::vector<int>& history) {
  // Repetition penalty (as in Hugging Face / CTRL): shrink the logits of
  // recently generated tokens, dividing positive and multiplying negative ones.
  if (cfg_.repeat_penalty != 1.0f && cfg_.repeat_last_n != 0) {
    const size_t span = cfg_.repeat_last_n < 0 ? history.size()
                                               : std::min(history.size(), (size_t)cfg_.repeat_last_n);
    std::unordered_set<int> seen;
    for (size_t i = history.size() - span; i < history.size(); ++i) {
      const int id = history[i];
      if (id < 0 || id >= n || !seen.insert(id).second) continue;
      logits[id] = logits[id] > 0 ? logits[id] / cfg_.repeat_penalty : logits[id] * cfg_.repeat_penalty;
    }
  }
  if (cfg_.temperature <= 0.0f) return argmax(logits, n);

  // Candidates sorted by logit (ties broken by id, so the order is total and
  // the result does not depend on the sort implementation).
  const int k = (cfg_.top_k > 0 && cfg_.top_k < n) ? cfg_.top_k : n;
  cand_.resize(n);
  for (int i = 0; i < n; ++i) cand_[i] = {logits[i], i};
  auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  };
  std::partial_sort(cand_.begin(), cand_.begin() + k, cand_.end(), better);
  cand_.resize(k);

  // Softmax with temperature over the top-k.
  const float inv_t = 1.0f / cfg_.temperature;
  const float mx = cand_[0].first;
  double sum = 0.0;
  for (auto& c : cand_) {
    c.first = std::exp((c.first - mx) * inv_t);
    sum += c.first;
  }
  for (auto& c : cand_) c.first = (float)(c.first / sum);

  // Nucleus: keep the smallest prefix whose probability reaches top_p.
  size_t keep = cand_.size();
  if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
    double cum = 0.0;
    for (size_t i = 0; i < cand_.size(); ++i) {
      cum += cand_[i].first;
      if (cum >= cfg_.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  double total = 0.0;
  for (size_t i = 0; i < keep; ++i) total += cand_[i].first;
  const double r = rng_.next_float() * total;
  double acc = 0.0;
  for (size_t i = 0; i < keep; ++i) {
    acc += cand_[i].first;
    if (r < acc) return cand_[i].second;
  }
  return cand_[keep - 1].second;
}

}  // namespace nawat
