// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// One decoder layer, for every token t at absolute position p:
//
//   h      = RMSNorm(x) * attn_norm
//   q,k,v  = h Wq (+bq), h Wk (+bk), h Wv (+bv)         grouped-query attention
//   q,k    = RoPE(q, p), RoPE(k, p)                      rotate_half convention
//   cache[p] = k, v
//   a      = softmax(q . K[0..p] / sqrt(d)) V[0..p]      causal, per head
//   x      = x + a Wo
//   h      = RMSNorm(x) * ffn_norm
//   x      = x + (SiLU(h W1) * (h W3)) W2                SwiGLU MLP
//
// and finally logits = RMSNorm(x) * norm . Wout (Wout = embeddings if tied).

#include "engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nawat {

static void rmsnorm(float* out, const float* x, const float* w, int n, float eps) {
  double ss = 0.0;
  for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
  const float inv = (float)(1.0 / std::sqrt(ss / n + eps));
  for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
}

static void softmax(float* x, int n) {
  float mx = x[0];
  for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - mx);
    sum += x[i];
  }
  const float inv = (float)(1.0 / sum);
  for (int i = 0; i < n; ++i) x[i] *= inv;
}

Engine::Engine(const Model& model, int context_length, int n_threads)
    : model_(model), cfg_(model.config()), pool_(n_threads) {
  (void)kernels();  // resolve the backend once, before any worker runs
  ctx_ = std::max(1, context_length);
  if (cfg_.max_seq_len > 0) ctx_ = std::min(ctx_, cfg_.max_seq_len);

  const size_t kv = (size_t)cfg_.n_layers * ctx_ * cfg_.kv_dim();
  key_cache_.assign(kv, 0.0f);
  value_cache_.assign(kv, 0.0f);

  const int half = cfg_.head_dim / 2;
  rope_cos_.resize((size_t)ctx_ * half);
  rope_sin_.resize((size_t)ctx_ * half);
  for (int p = 0; p < ctx_; ++p) {
    for (int i = 0; i < half; ++i) {
      double inv_freq = std::pow((double)cfg_.rope_theta, -2.0 * i / cfg_.head_dim);
      double a = p * inv_freq;
      rope_cos_[(size_t)p * half + i] = (float)std::cos(a);
      rope_sin_[(size_t)p * half + i] = (float)std::sin(a);
    }
  }

  const size_t B = kMaxBatch;
  const int widest = std::max({cfg_.dim, cfg_.q_dim(), cfg_.hidden_dim});
  x_.resize(B * cfg_.dim);
  xb_.resize(B * cfg_.dim);
  q_.resize(B * cfg_.q_dim());
  k_.resize(B * cfg_.kv_dim());
  v_.resize(B * cfg_.kv_dim());
  att_out_.resize(B * cfg_.q_dim());
  hb_.resize(B * cfg_.hidden_dim);
  hb2_.resize(B * cfg_.hidden_dim);
  xq_.resize(B * widest);
  xs_.resize(B * widest / 32 + 1);
  scores_.resize((size_t)pool_.size() * ctx_);
}

size_t Engine::scratch_bytes() const {
  size_t f = x_.size() + xb_.size() + q_.size() + k_.size() + v_.size() + att_out_.size() + hb_.size() +
             hb2_.size() + xs_.size() + scores_.size() + rope_cos_.size() + rope_sin_.size();
  return f * sizeof(float) + xq_.size();
}

void Engine::matmul(float* out, const float* x, int n, const Weight& w) {
  const Kernels& K = kernels();
  const int rows = w.rows, cols = w.cols;
  const int grain = std::max(1, rows / (pool_.size() * 16));
  if (w.type == DType::F32) {
    pool_.parallel_for(rows, grain, [&](int r0, int r1, int) {
      for (int r = r0; r < r1; ++r) {
        const float* wr = w.f32 + (size_t)r * cols;
        for (int t = 0; t < n; ++t) out[(size_t)t * rows + r] = K.dot_f32(wr, x + (size_t)t * cols, cols);
      }
    });
    return;
  }
  // Quantize the activations once, then every output is an integer dot
  // product per group plus one float multiply-add per group.
  const int g = w.group;
  const int gpr = cols / g;  // groups per row
  for (int t = 0; t < n; ++t)
    quantize_row_q8(x + (size_t)t * cols, xq_.data() + (size_t)t * cols, xs_.data() + (size_t)t * gpr, cols, g);
  const int8_t* xq = xq_.data();
  const float* xs = xs_.data();
  if (w.type == DType::Q8) {
    const int8_t* wq = static_cast<const int8_t*>(w.quants);
    pool_.parallel_for(rows, grain, [&](int r0, int r1, int) {
      for (int r = r0; r < r1; ++r) {
        const int8_t* wr = wq + (size_t)r * cols;
        const float* ws = w.scales + (size_t)r * gpr;
        for (int t = 0; t < n; ++t)
          out[(size_t)t * rows + r] = K.dot_q8(wr, ws, xq + (size_t)t * cols, xs + (size_t)t * gpr, cols, g);
      }
    });
  } else {
    const uint8_t* wq = static_cast<const uint8_t*>(w.quants);
    pool_.parallel_for(rows, grain, [&](int r0, int r1, int) {
      for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = wq + (size_t)r * cols / 2;
        const float* ws = w.scales + (size_t)r * gpr;
        for (int t = 0; t < n; ++t)
          out[(size_t)t * rows + r] = K.dot_q4(wr, ws, xq + (size_t)t * cols, xs + (size_t)t * gpr, cols, g);
      }
    });
  }
}

void Engine::rope(float* v, int n_heads, int pos) const {
  const int hd = cfg_.head_dim, half = hd / 2;
  const float* c = rope_cos_.data() + (size_t)pos * half;
  const float* s = rope_sin_.data() + (size_t)pos * half;
  for (int h = 0; h < n_heads; ++h) {
    float* x = v + (size_t)h * hd;
    for (int i = 0; i < half; ++i) {
      const float x0 = x[i], x1 = x[i + half];
      x[i] = x0 * c[i] - x1 * s[i];
      x[i + half] = x1 * c[i] + x0 * s[i];
    }
  }
}

void Engine::attention(int layer, int n) {
  const Kernels& K = kernels();
  const int H = cfg_.n_heads, hd = cfg_.head_dim, KV = cfg_.kv_dim(), QD = cfg_.q_dim();
  const int group = H / cfg_.n_kv_heads;  // query heads per key/value head
  const float scale = 1.0f / std::sqrt((float)hd);
  const float* kc = key_cache_.data() + (size_t)layer * ctx_ * KV;
  const float* vc = value_cache_.data() + (size_t)layer * ctx_ * KV;
  pool_.parallel_for(n * H, 1, [&](int i0, int i1, int tid) {
    float* sc = scores_.data() + (size_t)tid * ctx_;
    for (int i = i0; i < i1; ++i) {
      const int t = i / H, h = i % H;
      const int p = pos_ + t;
      const int off = (h / group) * hd;
      const float* q = q_.data() + (size_t)t * QD + (size_t)h * hd;
      for (int s = 0; s <= p; ++s) sc[s] = K.dot_f32(q, kc + (size_t)s * KV + off, hd) * scale;
      softmax(sc, p + 1);
      float* out = att_out_.data() + (size_t)t * QD + (size_t)h * hd;
      std::fill(out, out + hd, 0.0f);
      for (int s = 0; s <= p; ++s) {
        const float a = sc[s];
        const float* vr = vc + (size_t)s * KV + off;
        for (int d = 0; d < hd; ++d) out[d] += a * vr[d];
      }
    }
  });
}

bool Engine::forward(const int* tokens, int n, float* logits, bool all_logits) {
  if (n <= 0) return true;
  if (pos_ + n > ctx_) return false;
  const int V = cfg_.vocab_size;
  for (int i = 0; i < n; i += kMaxBatch) {
    const int m = std::min(kMaxBatch, n - i);
    const bool last = i + m == n;
    float* out = all_logits ? logits + (size_t)i * V : (last ? logits : nullptr);
    forward_batch(tokens + i, m, out, all_logits);
  }
  return true;
}

void Engine::forward_batch(const int* tokens, int n, float* logits, bool all_logits) {
  const int D = cfg_.dim, QD = cfg_.q_dim(), KV = cfg_.kv_dim(), H = cfg_.hidden_dim;
  const float eps = cfg_.norm_eps;
  float* x = x_.data();
  float* xb = xb_.data();

  for (int t = 0; t < n; ++t) {
    const int id = std::clamp(tokens[t], 0, cfg_.vocab_size - 1);
    model_.embeddings().dequantize_row(id, x + (size_t)t * D);
  }

  for (int l = 0; l < cfg_.n_layers; ++l) {
    const LayerWeights& L = model_.layer(l);

    // Attention block.
    for (int t = 0; t < n; ++t) rmsnorm(xb + (size_t)t * D, x + (size_t)t * D, L.attn_norm, D, eps);
    matmul(q_.data(), xb, n, L.wq);
    matmul(k_.data(), xb, n, L.wk);
    matmul(v_.data(), xb, n, L.wv);
    for (int t = 0; t < n; ++t) {
      float* q = q_.data() + (size_t)t * QD;
      float* k = k_.data() + (size_t)t * KV;
      float* v = v_.data() + (size_t)t * KV;
      if (L.bq) {
        for (int i = 0; i < QD; ++i) q[i] += L.bq[i];
        for (int i = 0; i < KV; ++i) k[i] += L.bk[i];
        for (int i = 0; i < KV; ++i) v[i] += L.bv[i];
      }
      rope(q, cfg_.n_heads, pos_ + t);
      rope(k, cfg_.n_kv_heads, pos_ + t);
      const size_t slot = ((size_t)l * ctx_ + pos_ + t) * KV;
      std::memcpy(key_cache_.data() + slot, k, sizeof(float) * KV);
      std::memcpy(value_cache_.data() + slot, v, sizeof(float) * KV);
    }
    attention(l, n);
    matmul(xb, att_out_.data(), n, L.wo);
    for (size_t i = 0; i < (size_t)n * D; ++i) x[i] += xb[i];

    // Feed-forward block (SwiGLU).
    for (int t = 0; t < n; ++t) rmsnorm(xb + (size_t)t * D, x + (size_t)t * D, L.ffn_norm, D, eps);
    matmul(hb_.data(), xb, n, L.w1);
    matmul(hb2_.data(), xb, n, L.w3);
    for (size_t i = 0; i < (size_t)n * H; ++i) {
      const float g = hb_[i];
      hb_[i] = g / (1.0f + std::exp(-g)) * hb2_[i];
    }
    matmul(xb, hb_.data(), n, L.w2);
    for (size_t i = 0; i < (size_t)n * D; ++i) x[i] += xb[i];
  }

  if (logits) {
    if (all_logits) {
      for (int t = 0; t < n; ++t) rmsnorm(xb + (size_t)t * D, x + (size_t)t * D, model_.final_norm(), D, eps);
      matmul(logits, xb, n, model_.output());
    } else {
      rmsnorm(xb, x + (size_t)(n - 1) * D, model_.final_norm(), D, eps);
      matmul(logits, xb, 1, model_.output());
    }
  }
  pos_ += n;
}

}  // namespace nawat
