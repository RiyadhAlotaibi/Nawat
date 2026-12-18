// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// C++ unit tests: kernels (AVX2 against scalar), quantization, sampling,
// UTF-8 streaming, Unicode classes and the thread pool. The end-to-end tests
// against the NumPy reference live in tests/run_tests.py.

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "kernels.h"
#include "sampler.h"
#include "threadpool.h"
#include "tokenizer.h"

using namespace nawat;

namespace {

int g_checks = 0;
int g_failures = 0;
std::vector<std::pair<const char*, std::function<void()>>>& registry() {
  static std::vector<std::pair<const char*, std::function<void()>>> r;
  return r;
}

struct Register {
  Register(const char* name, std::function<void()> fn) { registry().emplace_back(name, std::move(fn)); }
};

#define TEST(name)                                  \
  static void name();                               \
  static Register reg_##name(#name, name);          \
  static void name()

#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::printf("    check failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
    }                                                                        \
  } while (0)

std::vector<float> random_floats(Pcg32& rng, int n, float scale = 1.0f) {
  std::vector<float> v(n);
  for (float& x : v) x = (rng.next_float() * 2.0f - 1.0f) * scale;
  return v;
}

bool approx_equal(double a, double b, double rel, double abs_tol = 1e-6) {
  return std::fabs(a - b) <= abs_tol + rel * std::max(std::fabs(a), std::fabs(b));
}

// Quantize weights row-wise the same way tools/nawat_format.py does.
void quantize_q4_ref(const std::vector<float>& w, int group, std::vector<uint8_t>& packed,
                     std::vector<float>& scales) {
  const int n = (int)w.size();
  std::vector<int> q(n);
  scales.assign(n / group, 0.0f);
  for (int g = 0; g < n / group; ++g) {
    float amax = 0;
    for (int i = 0; i < group; ++i) amax = std::fmax(amax, std::fabs(w[g * group + i]));
    float d = amax / 7.0f;
    scales[g] = d;
    for (int i = 0; i < group; ++i) {
      float v = d > 0 ? std::nearbyint(w[g * group + i] / d) : 0.0f;
      q[g * group + i] = (int)std::fmax(-7.0f, std::fmin(7.0f, v));
    }
  }
  packed.assign(n / 2, 0);
  for (int b = 0; b < n; b += 32)
    for (int j = 0; j < 16; ++j) packed[b / 2 + j] = (uint8_t)((q[b + j] + 8) | ((q[b + j + 16] + 8) << 4));
}

// ------------------------------------------------------------------ kernels

TEST(dot_f32_avx2_matches_scalar) {
  const Kernels* avx = avx2_kernels();
  if (!avx || !avx2_available()) {
    std::printf("    (skipped: AVX2 not available)\n");
    return;
  }
  Pcg32 rng(1);
  for (int n : {1, 7, 8, 31, 32, 33, 64, 100, 896, 4864}) {
    auto a = random_floats(rng, n), b = random_floats(rng, n);
    double ref = 0;
    for (int i = 0; i < n; ++i) ref += (double)a[i] * b[i];
    float s = scalar_kernels().dot_f32(a.data(), b.data(), n);
    float v = avx->dot_f32(a.data(), b.data(), n);
    CHECK(approx_equal(s, ref, 1e-5, 1e-5));
    CHECK(approx_equal(v, ref, 1e-5, 1e-5));
    CHECK(approx_equal(v, s, 1e-5, 1e-5));
  }
}

TEST(dot_q8_avx2_matches_scalar_and_exact) {
  Pcg32 rng(2);
  for (int group : {32, 64, 128}) {
    for (int n : {group, 2 * group, 896 / 32 * 32 / group * group, 4864 / group * group}) {
      if (n <= 0) continue;
      auto w = random_floats(rng, n), x = random_floats(rng, n, 3.0f);
      std::vector<int8_t> wq(n), xq(n);
      std::vector<float> ws(n / group), xs(n / group);
      quantize_row_q8(w.data(), wq.data(), ws.data(), n, group);
      quantize_row_q8(x.data(), xq.data(), xs.data(), n, group);
      double exact = 0;  // dot product of the dequantized vectors
      for (int i = 0; i < n; ++i) exact += (double)wq[i] * ws[i / group] * xq[i] * xs[i / group];
      float s = scalar_kernels().dot_q8(wq.data(), ws.data(), xq.data(), xs.data(), n, group);
      CHECK(approx_equal(s, exact, 1e-5, 1e-5));
      if (avx2_available()) {
        float v = avx2_kernels()->dot_q8(wq.data(), ws.data(), xq.data(), xs.data(), n, group);
        CHECK(approx_equal(v, s, 1e-5, 1e-5));
      }
    }
  }
}

TEST(dot_q4_avx2_matches_scalar_and_exact) {
  Pcg32 rng(3);
  for (int group : {32, 64}) {
    for (int n : {group, 4 * group, 896 / group * group}) {
      auto w = random_floats(rng, n), x = random_floats(rng, n, 2.0f);
      std::vector<uint8_t> wq;
      std::vector<float> ws;
      quantize_q4_ref(w, group, wq, ws);
      std::vector<int8_t> xq(n);
      std::vector<float> xs(n / group);
      quantize_row_q8(x.data(), xq.data(), xs.data(), n, group);
      double exact = 0;
      for (int b = 0; b < n; b += 32) {
        for (int j = 0; j < 16; ++j) {
          int lo = (wq[b / 2 + j] & 15) - 8, hi = (wq[b / 2 + j] >> 4) - 8;
          exact += (double)lo * ws[(b + j) / group] * xq[b + j] * xs[(b + j) / group];
          exact += (double)hi * ws[(b + j + 16) / group] * xq[b + j + 16] * xs[(b + j + 16) / group];
        }
      }
      float s = scalar_kernels().dot_q4(wq.data(), ws.data(), xq.data(), xs.data(), n, group);
      CHECK(approx_equal(s, exact, 1e-5, 1e-5));
      if (avx2_available()) {
        float v = avx2_kernels()->dot_q4(wq.data(), ws.data(), xq.data(), xs.data(), n, group);
        CHECK(approx_equal(v, s, 1e-5, 1e-5));
      }
    }
  }
}

TEST(quantize_q8_error_bound) {
  Pcg32 rng(4);
  const int n = 256, group = 64;
  auto x = random_floats(rng, n, 5.0f);
  x[3] = 0.0f;
  std::vector<int8_t> q(n);
  std::vector<float> s(n / group);
  quantize_row_q8(x.data(), q.data(), s.data(), n, group);
  for (int i = 0; i < n; ++i) CHECK(std::fabs(q[i] * s[i / group] - x[i]) <= s[i / group] * 0.5f + 1e-6f);
  // An all-zero group must not divide by zero.
  std::vector<float> z(64, 0.0f);
  std::vector<int8_t> zq(64);
  float zs;
  quantize_row_q8(z.data(), zq.data(), &zs, 64, 64);
  CHECK(zs == 0.0f && zq[0] == 0 && zq[63] == 0);
}

// ------------------------------------------------------------------ sampler

TEST(sampler_seed_is_deterministic) {
  Pcg32 rng(5);
  auto base = random_floats(rng, 500, 4.0f);
  SamplerConfig cfg;
  cfg.temperature = 0.9f;
  cfg.top_p = 0.95f;
  cfg.top_k = 50;
  cfg.seed = 1234;
  auto draw = [&](uint64_t seed) {
    SamplerConfig c = cfg;
    c.seed = seed;
    Sampler s(c);
    std::vector<int> hist, picks;
    for (int i = 0; i < 64; ++i) {
      auto l = base;
      int t = s.sample(l.data(), (int)l.size(), hist);
      hist.push_back(t);
      picks.push_back(t);
    }
    return picks;
  };
  CHECK(draw(1234) == draw(1234));
  CHECK(draw(1234) != draw(4321));
}

TEST(sampler_greedy_and_top_k_one) {
  Pcg32 rng(6);
  auto l = random_floats(rng, 1000, 3.0f);
  const int best = argmax(l.data(), (int)l.size());
  SamplerConfig g;
  g.temperature = 0.0f;
  g.repeat_penalty = 1.0f;
  auto a = l;
  CHECK(Sampler(g).sample(a.data(), (int)a.size(), {}) == best);
  SamplerConfig k1;
  k1.top_k = 1;
  k1.repeat_penalty = 1.0f;
  k1.seed = 9;
  auto b = l;
  CHECK(Sampler(k1).sample(b.data(), (int)b.size(), {}) == best);
}

TEST(sampler_respects_n_valid_and_penalty) {
  std::vector<float> l = {1.0f, 5.0f, 2.0f, 100.0f};
  SamplerConfig g;
  g.temperature = 0.0f;
  g.repeat_penalty = 1.0f;
  auto a = l;
  CHECK(Sampler(g).sample(a.data(), 3, {}) == 1);  // index 3 is padding
  g.repeat_penalty = 3.0f;
  auto b = l;
  CHECK(Sampler(g).sample(b.data(), 3, {1}) == 2);  // 5/3 < 2
}

TEST(sampler_matches_distribution) {
  // Two tokens with probabilities 0.75 / 0.25 at temperature 1.
  std::vector<float> l = {std::log(3.0f), 0.0f};
  SamplerConfig c;
  c.temperature = 1.0f;
  c.top_p = 1.0f;
  c.top_k = 0;
  c.repeat_penalty = 1.0f;
  c.seed = 77;
  Sampler s(c);
  int zeros = 0;
  const int N = 20000;
  for (int i = 0; i < N; ++i) {
    auto x = l;
    zeros += s.sample(x.data(), 2, {}) == 0;
  }
  CHECK(std::fabs(zeros / (double)N - 0.75) < 0.02);
}

// ------------------------------------------------------------------ text

TEST(utf8_stream_joins_split_code_points) {
  const std::string s = "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7";  // "marhaba" in Arabic letters
  Utf8Stream u;
  std::string out;
  for (char c : s) out += u.push(std::string(1, c));
  out += u.flush();
  CHECK(out == s);
  Utf8Stream v;
  CHECK(v.push("\xd9").empty());
  CHECK(v.push("\x85") == "\xd9\x85");
  CHECK(v.push("ab") == "ab");
}

TEST(unicode_classes) {
  CHECK(is_letter('a') && is_letter('Z') && !is_letter('1') && !is_letter(' '));
  CHECK(is_letter(0x0645));    // Arabic letter meem
  CHECK(!is_letter(0x064E));   // Arabic fatha is a mark, not a letter
  CHECK(is_number(0x0662));    // Arabic-Indic digit two
  CHECK(is_number('7') && !is_number('x'));
  CHECK(is_space(0x3000) && is_space('\t') && is_space(0x00A0) && !is_space(0x200B));
  CHECK(!is_letter(0x060C) && !is_number(0x060C) && !is_space(0x060C));  // Arabic comma
}

// ------------------------------------------------------------------ threads

TEST(thread_pool_covers_every_index_once) {
  ThreadPool pool(4);
  for (int n : {1, 3, 17, 1000, 4096}) {
    for (int grain : {1, 7, 64}) {
      std::vector<std::atomic<int>> hits(n);
      for (auto& h : hits) h = 0;
      std::atomic<int> max_tid{0};
      pool.parallel_for(n, grain, [&](int b, int e, int tid) {
        for (int i = b; i < e; ++i) hits[i]++;
        int m = max_tid.load();
        while (tid > m && !max_tid.compare_exchange_weak(m, tid)) {
        }
      });
      bool ok = true;
      for (auto& h : hits) ok &= h.load() == 1;
      CHECK(ok);
      CHECK(max_tid.load() < pool.size());
    }
  }
  // Many tiny jobs in a row, as in a forward pass.
  std::atomic<long> sum{0};
  for (int r = 0; r < 2000; ++r)
    pool.parallel_for(64, 4, [&](int b, int e, int) { sum += e - b; });
  CHECK(sum.load() == 2000L * 64);
}

}  // namespace

int main() {
  std::printf("nawat unit tests (kernels: %s, avx2 %s)\n", kernels().name,
              avx2_available() ? "available" : "not available");
  int failed_tests = 0;
  for (auto& [name, fn] : registry()) {
    int before = g_failures;
    fn();
    bool ok = g_failures == before;
    failed_tests += !ok;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", name);
  }
  std::printf("%zu tests, %d checks, %d failed\n", registry().size(), g_checks, failed_tests);
  return failed_tests ? 1 : 0;
}
