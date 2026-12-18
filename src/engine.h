// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// The transformer forward pass. An Engine owns the mutable state of one
// conversation (KV cache, scratch buffers, thread pool) on top of an
// immutable, memory-mapped Model.

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "model.h"
#include "threadpool.h"

namespace nawat {

class Engine {
 public:
  // Tokens processed per batch during prefill. Each weight row is read once
  // per batch instead of once per token.
  static constexpr int kMaxBatch = 32;

  Engine(const Model& model, int context_length, int n_threads);

  // Append tokens at the current position and run them through the model.
  // If all_logits is false, logits receives vocab_size floats for the last
  // token; otherwise n * vocab_size floats, one row per token.
  // Returns false if the context would overflow.
  bool forward(const int* tokens, int n, float* logits, bool all_logits = false);

  void reset() { pos_ = 0; }
  int position() const { return pos_; }
  int context_length() const { return ctx_; }
  int threads() const { return pool_.size(); }
  size_t kv_cache_bytes() const { return key_cache_.size() * sizeof(float) * 2; }
  size_t scratch_bytes() const;

 private:
  void forward_batch(const int* tokens, int n, float* logits, bool all_logits);
  void matmul(float* out, const float* x, int n, const Weight& w);
  void attention(int layer, int n);
  void rope(float* v, int n_heads, int pos) const;

  const Model& model_;
  const Config& cfg_;
  int ctx_;
  int pos_ = 0;
  ThreadPool pool_;

  std::vector<float> key_cache_;    // [layer][pos][kv_dim]
  std::vector<float> value_cache_;  // [layer][pos][kv_dim]
  std::vector<float> rope_cos_, rope_sin_;  // [pos][head_dim / 2]

  // Scratch, sized for kMaxBatch tokens.
  std::vector<float> x_, xb_, q_, k_, v_, att_out_, hb_, hb2_;
  std::vector<int8_t> xq_;
  std::vector<float> xs_;
  std::vector<float> scores_;  // [thread][ctx]
};

}  // namespace nawat
