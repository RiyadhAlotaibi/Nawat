// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// The nawat command line: run, chat, bench, info (plus tokenize and logits,
// which the test suite uses to compare against the Python reference).

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "engine.h"
#include "kernels.h"
#include "model.h"
#include "platform.h"
#include "sampler.h"
#include "tokenizer.h"

using namespace nawat;

namespace {

constexpr const char* kVersion = "0.1.0";

// ------------------------------------------------------------------ output

struct Palette {
  std::string lime, teal, dim, bold, red, reset;
};

Palette g_pal;

void setup_colors(bool enabled) {
  if (!enabled) {
    g_pal = Palette{};
    return;
  }
  g_pal.lime = "\x1b[38;2;200;245;138m";  // #C8F58A
  g_pal.teal = "\x1b[38;2;34;201;160m";   // #22C9A0
  g_pal.dim = "\x1b[38;2;120;140;128m";
  g_pal.bold = "\x1b[1m";
  g_pal.red = "\x1b[38;2;255;110;110m";
  g_pal.reset = "\x1b[0m";
}

std::string fmt(const char* f, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof(buf), f, ap);
  va_end(ap);
  return buf;
}

void out(const std::string& s) { write_stdout(s); }
void err(const std::string& s) { write_stderr(s); }

void fail(const std::string& msg) { err(g_pal.red + "error: " + g_pal.reset + msg + "\n"); }

std::string mib(size_t bytes) { return fmt("%.1f MiB", bytes / 1048576.0); }

std::string human_count(uint64_t n) {
  if (n >= 1000000000ULL) return fmt("%.2fB", n / 1e9);
  if (n >= 1000000ULL) return fmt("%.1fM", n / 1e6);
  if (n >= 1000ULL) return fmt("%.1fK", n / 1e3);
  return fmt("%llu", (unsigned long long)n);
}

// ------------------------------------------------------------------ args

struct Args {
  std::string command;
  std::string model;
  std::map<std::string, std::string> opt;
  std::set<std::string> flags;

  bool has(const std::string& k) const { return flags.count(k) || opt.count(k); }
  std::string str(const std::string& k, const std::string& def = "") const {
    auto it = opt.find(k);
    return it == opt.end() ? def : it->second;
  }
  int num(const std::string& k, int def) const {
    auto it = opt.find(k);
    return it == opt.end() ? def : std::atoi(it->second.c_str());
  }
  float real(const std::string& k, float def) const {
    auto it = opt.find(k);
    return it == opt.end() ? def : (float)std::atof(it->second.c_str());
  }
};

const std::map<std::string, std::string> kAliases = {
    {"-p", "--prompt"}, {"-f", "--file"},    {"-n", "--n-predict"}, {"-t", "--threads"},
    {"-s", "--seed"},   {"-c", "--ctx"},     {"-h", "--help"},      {"-q", "--quiet"},
};

const std::set<std::string> kValueOptions = {
    "--prompt", "--file",       "--n-predict",   "--threads",    "--seed",      "--ctx",
    "--temp",   "--top-p",      "--top-k",       "--repeat-penalty", "--repeat-last-n", "--system",
    "--backend", "--prompt-len", "--gen-len",    "--reps",       "--tokens",    "--chunks",
    "--out",
};

bool parse_args(const std::vector<std::string>& argv, Args& a, std::string& error) {
  for (size_t i = 1; i < argv.size(); ++i) {
    std::string s = argv[i];
    if (auto it = kAliases.find(s); it != kAliases.end()) s = it->second;
    if (s.rfind("--", 0) == 0) {
      std::string key = s, value;
      bool inline_value = false;
      if (auto eq = s.find('='); eq != std::string::npos) {
        key = s.substr(0, eq);
        value = s.substr(eq + 1);
        inline_value = true;
      }
      if (kValueOptions.count(key)) {
        if (!inline_value) {
          if (i + 1 >= argv.size()) {
            error = "option " + key + " needs a value";
            return false;
          }
          value = argv[++i];
        }
        a.opt[key] = value;
      } else {
        a.flags.insert(key);
      }
    } else if (a.command.empty()) {
      a.command = s;
    } else if (a.model.empty()) {
      a.model = s;
    } else {
      error = "unexpected argument: " + s;
      return false;
    }
  }
  return true;
}

void print_usage() {
  const Palette& p = g_pal;
  out(p.lime + p.bold + "nawat" + p.reset + " " + kVersion +
      " - a from-scratch LLM inference engine\n\n" + p.teal + "usage" + p.reset +
      "\n  nawat <command> <model.nawat> [options]\n\n" + p.teal + "commands" + p.reset +
      "\n"
      "  run       generate text from a prompt\n"
      "  chat      interactive chat (ChatML template)\n"
      "  bench     measure prefill and decode speed\n"
      "  info      show model metadata\n"
      "  tokenize  print token ids for a text (testing)\n"
      "  logits    dump raw logits for token ids (testing)\n\n" +
      p.teal + "generation" + p.reset +
      "\n"
      "  -p, --prompt TEXT       prompt text\n"
      "  -f, --file PATH         read the prompt from a UTF-8 file\n"
      "  -n, --n-predict N       tokens to generate (default 256)\n"
      "      --chat              wrap the prompt in the chat template (run)\n"
      "      --system TEXT       system prompt for chat templates\n"
      "      --temp T            temperature, 0 = greedy (default 0.7)\n"
      "      --top-p P           nucleus sampling (default 0.9)\n"
      "      --top-k K           top-k sampling, 0 = off (default 40)\n"
      "      --repeat-penalty R  repetition penalty (default 1.1)\n"
      "      --repeat-last-n N   window for the penalty (default 64)\n"
      "  -s, --seed S            random seed (default: time)\n\n" +
      p.teal + "runtime" + p.reset +
      "\n"
      "  -t, --threads N         worker threads (default: physical cores)\n"
      "  -c, --ctx N             context length (default 2048)\n"
      "      --backend NAME      auto, avx2 or scalar\n"
      "  -q, --quiet             print only the generated text\n"
      "      --no-color          disable colours (also NO_COLOR=1)\n\n" +
      p.teal + "bench" + p.reset +
      "\n"
      "      --prompt-len N      prompt tokens (default 128)\n"
      "      --gen-len N         generated tokens (default 64)\n"
      "      --reps N            repetitions (default 3)\n"
      "  -t, --threads A,B,C     thread counts to compare\n");
}

// ------------------------------------------------------------------ helpers

std::unique_ptr<Model> load_model(const Args& a) {
  if (a.model.empty()) {
    fail("missing model path, e.g. nawat " + a.command + " models/model.nawat");
    return nullptr;
  }
  std::string error;
  auto m = Model::load(a.model, error);
  if (!m) fail(a.model + ": " + error);
  return m;
}

bool get_prompt(const Args& a, std::string& prompt) {
  if (a.opt.count("--file")) {
    if (!read_file(a.str("--file"), prompt)) {
      fail("cannot read " + a.str("--file"));
      return false;
    }
    return true;
  }
  if (a.opt.count("--prompt")) {
    prompt = a.str("--prompt");
    return true;
  }
  fail("give a prompt with -p TEXT or -f FILE");
  return false;
}

int thread_count(const Args& a) {
  int t = a.num("--threads", 0);
  return t > 0 ? t : physical_core_guess();
}

SamplerConfig sampler_config(const Args& a) {
  SamplerConfig s;
  s.temperature = a.real("--temp", 0.7f);
  s.top_p = a.real("--top-p", 0.9f);
  s.top_k = a.num("--top-k", 40);
  s.repeat_penalty = a.real("--repeat-penalty", 1.1f);
  s.repeat_last_n = a.num("--repeat-last-n", 64);
  s.seed = a.opt.count("--seed") ? std::strtoull(a.str("--seed").c_str(), nullptr, 10)
                                 : (uint64_t)std::time(nullptr);
  return s;
}

// Number of logits that correspond to real tokens (the embedding matrix is
// often padded past the tokenizer, e.g. 151936 rows for 151665 tokens).
int valid_vocab(const Model& m) { return std::min(m.config().vocab_size, m.tokenizer().size()); }

std::set<int> stop_tokens(const Model& m) {
  std::set<int> s;
  if (m.config().eos_id >= 0) s.insert(m.config().eos_id);
  for (const char* t : {"<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"}) {
    int id = m.tokenizer().find(t);
    if (id >= 0) s.insert(id);
  }
  return s;
}

void print_banner(const Model& m, const Engine& e) {
  const Config& c = m.config();
  const Palette& p = g_pal;
  out(p.lime + p.bold + "nawat" + p.reset + " " + p.dim + kVersion + p.reset + "  " + p.teal + "model " +
      p.reset + (c.name.empty() ? std::string("?") : c.name) + p.dim + " (" + arch_name(c.arch) + ", " +
      dtype_name(c.weight_type) + ", " + human_count(m.parameter_count()) + " params)" + p.reset + "\n");
  out(std::string(8 + std::string(kVersion).size(), ' ') + p.teal + "backend " + p.reset + kernels().name +
      p.dim + fmt(", %d threads, context %d", e.threads(), e.context_length()) + p.reset + "\n\n");
}

struct GenStats {
  int prompt_tokens = 0;
  double prefill_s = 0;
  int gen_tokens = 0;
  double decode_s = 0;
};

void print_stats(const GenStats& s, const Model& m, const Engine& e, uint64_t seed, bool show_seed) {
  const Palette& p = g_pal;
  auto rate = [](int n, double t) { return t > 0 ? n / t : 0.0; };
  std::string line = "\n" + p.dim + "-- " + p.reset + p.teal + "prefill " + p.reset +
                     fmt("%d tok, %.1f tok/s", s.prompt_tokens, rate(s.prompt_tokens, s.prefill_s)) + p.dim +
                     " | " + p.reset + p.teal + "decode " + p.reset +
                     fmt("%d tok, %.1f tok/s", s.gen_tokens, rate(s.gen_tokens, s.decode_s)) + p.dim + " | " +
                     p.reset + p.teal + "memory " + p.reset + "model " + mib(m.file_size()) + ", kv " +
                     mib(e.kv_cache_bytes()) + ", peak rss " + mib(peak_rss_bytes());
  if (show_seed) line += p.dim + fmt(" | seed %llu", (unsigned long long)seed) + p.reset;
  out(line + "\n");
}

// Generate up to max_new tokens after the engine has consumed the prompt.
// last_logits holds the logits for the last prompt token on entry.
int generate(const Model& m, Engine& e, Sampler& sampler, std::vector<float>& logits, std::vector<int>& history,
             int max_new, const std::set<int>& stops, bool* hit_stop, double* decode_s) {
  const Tokenizer& tok = m.tokenizer();
  Utf8Stream utf8;
  const int nv = valid_vocab(m);
  int produced = 0;
  *hit_stop = false;
  double t0 = now_seconds();
  for (; produced < max_new; ++produced) {
    int next = sampler.sample(logits.data(), nv, history);
    if (stops.count(next)) {
      *hit_stop = true;
      break;
    }
    history.push_back(next);
    if (!tok.is_special(next)) out(utf8.push(tok.piece(next)));
    if (!e.forward(&next, 1, logits.data())) {
      ++produced;
      break;
    }
  }
  out(utf8.flush());
  *decode_s = now_seconds() - t0;
  return produced;
}

// ------------------------------------------------------------------ run

int cmd_run(const Args& a) {
  auto m = load_model(a);
  if (!m) return 1;
  std::string prompt;
  if (!get_prompt(a, prompt)) return 1;
  const bool quiet = a.has("--quiet");
  Engine e(*m, a.num("--ctx", 2048), thread_count(a));
  const Tokenizer& tok = m->tokenizer();

  const bool chat = a.has("--chat");
  std::string text = prompt;
  if (chat) {
    if (tok.find("<|im_start|>") < 0) {
      fail("this tokenizer has no <|im_start|> token, run without --chat");
      return 1;
    }
    text = "<|im_start|>system\n" + a.str("--system", "You are a helpful assistant.") +
           "<|im_end|>\n<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
  }
  std::vector<int> ids;
  if (tok.add_bos() && tok.bos_id() >= 0) ids.push_back(tok.bos_id());
  for (int id : tok.encode(text, !a.has("--raw"))) ids.push_back(id);
  if (ids.empty()) {
    fail("the prompt encodes to zero tokens");
    return 1;
  }
  if ((int)ids.size() >= e.context_length()) {
    fail(fmt("prompt is %d tokens but the context is %d", (int)ids.size(), e.context_length()));
    return 1;
  }

  if (!quiet) {
    print_banner(*m, e);
    if (!chat) out(g_pal.dim + prompt + g_pal.reset);
  }
  SamplerConfig sc = sampler_config(a);
  Sampler sampler(sc);
  std::vector<float> logits(m->config().vocab_size);
  GenStats st;
  st.prompt_tokens = (int)ids.size();
  double t0 = now_seconds();
  e.forward(ids.data(), (int)ids.size(), logits.data());
  st.prefill_s = now_seconds() - t0;

  std::vector<int> history = ids;
  const int budget = std::min(a.num("--n-predict", 256), e.context_length() - e.position());
  bool hit_stop;
  st.gen_tokens = generate(*m, e, sampler, logits, history, budget, stop_tokens(*m), &hit_stop, &st.decode_s);
  if (quiet) {
    out("\n");
  } else {
    print_stats(st, *m, e, sc.seed, sc.temperature > 0);
  }
  return 0;
}

// ------------------------------------------------------------------ chat

int cmd_chat(const Args& a) {
  auto m = load_model(a);
  if (!m) return 1;
  Engine e(*m, a.num("--ctx", 4096), thread_count(a));
  const Tokenizer& tok = m->tokenizer();
  const int im_start = tok.find("<|im_start|>");
  const int im_end = tok.find("<|im_end|>");
  if (im_start < 0 || im_end < 0) {
    fail("chat needs a ChatML model (<|im_start|> and <|im_end|> tokens), use run instead");
    return 1;
  }
  const Palette& p = g_pal;
  print_banner(*m, e);
  out(p.dim + "type a message, /reset to start over, /exit to quit" + p.reset + "\n\n");

  SamplerConfig sc = sampler_config(a);
  Sampler sampler(sc);
  const std::string system = a.str("--system", "You are a helpful assistant.");
  const int max_reply = a.num("--n-predict", 1024);
  const auto stops = stop_tokens(*m);
  std::vector<float> logits(m->config().vocab_size);
  std::vector<int> history;
  std::vector<int> carry;  // tokens that close the previous assistant turn

  auto begin_conversation = [&] {
    e.reset();
    history.clear();
    carry.clear();
    if (tok.add_bos() && tok.bos_id() >= 0) carry.push_back(tok.bos_id());
    for (int id : tok.encode("<|im_start|>system\n" + system + "<|im_end|>\n")) carry.push_back(id);
  };
  begin_conversation();

  std::string line;
  for (;;) {
    out(p.lime + p.bold + "> " + p.reset);
    if (!read_line(line)) {
      out("\n");
      break;
    }
    if (!stdin_is_terminal()) out(line + "\n");  // echo piped input so transcripts read well
    if (line == "/exit" || line == "/quit") break;
    if (line == "/reset") {
      begin_conversation();
      out(p.dim + "conversation cleared" + p.reset + "\n\n");
      continue;
    }
    if (line.empty()) continue;

    std::vector<int> ids = carry;
    for (int id : tok.encode("<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n"))
      ids.push_back(id);
    if (e.position() + (int)ids.size() + 16 >= e.context_length()) {
      out(p.dim + "context is full, starting a new conversation" + p.reset + "\n");
      begin_conversation();
      ids = carry;
      for (int id : tok.encode("<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n"))
        ids.push_back(id);
      if ((int)ids.size() + 16 >= e.context_length()) {
        fail("message is too long for the context window");
        begin_conversation();
        continue;
      }
    }
    GenStats st;
    st.prompt_tokens = (int)ids.size();
    double t0 = now_seconds();
    e.forward(ids.data(), (int)ids.size(), logits.data());
    st.prefill_s = now_seconds() - t0;
    history.insert(history.end(), ids.begin(), ids.end());

    out(p.teal);
    const int budget = std::min(max_reply, e.context_length() - e.position() - 1);
    bool hit_stop;
    st.gen_tokens = generate(*m, e, sampler, logits, history, budget, stops, &hit_stop, &st.decode_s);
    out(p.reset + "\n");
    double rate = st.decode_s > 0 ? st.gen_tokens / st.decode_s : 0.0;
    out(p.dim + fmt("   %d tok, %.1f tok/s", st.gen_tokens, rate) + p.reset + "\n\n");
    carry.clear();
    carry.push_back(im_end);
    for (int id : tok.encode("\n")) carry.push_back(id);
  }
  return 0;
}

// ------------------------------------------------------------------ bench

std::vector<int> parse_int_list(const std::string& s) {
  std::vector<int> v;
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    if (j > i) v.push_back(std::atoi(s.substr(i, j - i).c_str()));
    i = j + 1;
  }
  return v;
}

int cmd_bench(const Args& a) {
  auto m = load_model(a);
  if (!m) return 1;
  const int plen = std::max(1, a.num("--prompt-len", 128));
  const int glen = std::max(1, a.num("--gen-len", 64));
  const int reps = std::max(1, a.num("--reps", 3));
  std::vector<int> thread_list = parse_int_list(a.str("--threads", ""));
  if (thread_list.empty()) thread_list.push_back(physical_core_guess());

  const Palette& p = g_pal;
  const Config& c = m->config();
  out(p.lime + p.bold + "nawat bench" + p.reset + "  " + (c.name.empty() ? std::string("?") : c.name) + p.dim +
      " (" + arch_name(c.arch) + ", " + dtype_name(c.weight_type) + ", " + human_count(m->parameter_count()) +
      " params, " + mib(m->file_size()) + ")" + p.reset + "\n");
  out(p.dim + fmt("backend %s, prompt %d tokens, generate %d tokens, %d reps", kernels().name, plen, glen, reps) +
      p.reset + "\n\n");
  out(p.teal + fmt("  %-8s %-10s %10s %14s", "threads", "test", "tokens", "tok/s") + p.reset + "\n");

  Pcg32 rng(42);
  const int nv = valid_vocab(*m);
  for (int threads : thread_list) {
    Engine e(*m, plen + glen + 1, std::max(1, threads));
    std::vector<float> logits(c.vocab_size);
    std::vector<double> pre, dec;
    for (int r = 0; r < reps; ++r) {
      std::vector<int> prompt(plen);
      for (int& t : prompt) t = (int)(rng.next_u32() % (uint32_t)nv);
      e.reset();
      double t0 = now_seconds();
      e.forward(prompt.data(), plen, logits.data());
      double t1 = now_seconds();
      for (int i = 0; i < glen; ++i) {
        int next = argmax(logits.data(), nv);
        e.forward(&next, 1, logits.data());
      }
      double t2 = now_seconds();
      pre.push_back(plen / (t1 - t0));
      dec.push_back(glen / (t2 - t1));
    }
    auto stat = [](const std::vector<double>& v) {
      double mean = 0, var = 0;
      for (double x : v) mean += x;
      mean /= v.size();
      for (double x : v) var += (x - mean) * (x - mean);
      return std::make_pair(mean, v.size() > 1 ? std::sqrt(var / (v.size() - 1)) : 0.0);
    };
    auto [pm, ps] = stat(pre);
    auto [dm, ds] = stat(dec);
    out(fmt("  %-8d %-10s %10d %8.1f", e.threads(), "prefill", plen, pm) + p.dim + fmt(" +- %4.1f", ps) +
        p.reset + "\n");
    out(fmt("  %-8d %-10s %10d %8.1f", e.threads(), "decode", glen, dm) + p.dim + fmt(" +- %4.1f", ds) +
        p.reset + "\n");
  }
  out("\n" + p.dim + "-- " + p.reset + p.teal + "memory " + p.reset + "model " + mib(m->file_size()) +
      ", peak rss " + mib(peak_rss_bytes()) + "\n");
  return 0;
}

// ------------------------------------------------------------------ info

int cmd_info(const Args& a) {
  auto m = load_model(a);
  if (!m) return 1;
  const Config& c = m->config();
  const Tokenizer& t = m->tokenizer();
  const Palette& p = g_pal;
  auto row = [&](const std::string& k, const std::string& v) {
    out("  " + p.teal + fmt("%-18s", k.c_str()) + p.reset + v + "\n");
  };
  out(p.lime + p.bold + "nawat info" + p.reset + "  " + a.model + "\n\n");
  row("name", c.name.empty() ? "?" : c.name);
  row("architecture", arch_name(c.arch));
  row("weights", std::string(dtype_name(c.weight_type)) +
                     (c.weight_type != DType::F32 ? fmt(" (group %d)", c.group_size) : std::string()));
  row("parameters", human_count(m->parameter_count()));
  row("file size", mib(m->file_size()));
  row("dim", std::to_string(c.dim));
  row("hidden dim", std::to_string(c.hidden_dim));
  row("layers", std::to_string(c.n_layers));
  row("heads", fmt("%d query, %d key/value (head dim %d)", c.n_heads, c.n_kv_heads, c.head_dim));
  row("vocab", fmt("%d logits, %d tokens", c.vocab_size, t.size()));
  row("max context", std::to_string(c.max_seq_len));
  row("rope theta", fmt("%g", c.rope_theta));
  row("norm eps", fmt("%g", c.norm_eps));
  row("embeddings", c.tied_embeddings ? "tied (output head = embeddings)" : "untied");
  row("qkv bias", c.qkv_bias ? "yes" : "no");
  row("bos / eos", fmt("%d / %d", c.bos_id, c.eos_id));
  row("tokenizer", fmt("byte-level BPE, %s pre-tokenizer, %zu merges%s", pretok_name(t.mode()), t.merge_count(),
                       t.add_bos() ? ", adds BOS" : ""));
  std::map<std::string, std::pair<int, uint64_t>> by_type;
  for (const auto& [name, info] : m->tensors()) {
    auto& e = by_type[dtype_name(info.type)];
    e.first++;
    e.second += info.bytes;
  }
  std::string ts;
  for (const auto& [k, v] : by_type) ts += fmt("%s%s x%d (%s)", ts.empty() ? "" : ", ", k.c_str(), v.first,
                                               mib(v.second).c_str());
  row("tensors", ts);
  row("cpu backend", std::string(kernels().name) + (avx2_available() ? " (avx2 available)" : ""));
  return 0;
}

// ------------------------------------------------------------------ testing

std::string json_escape(const std::string& s) {
  std::string o;
  for (unsigned char ch : s) {
    if (ch == '"' || ch == '\\') {
      o += '\\';
      o += (char)ch;
    } else if (ch < 0x20) {
      o += fmt("\\u%04x", ch);
    } else {
      o += (char)ch;
    }
  }
  return o;
}

int cmd_tokenize(const Args& a) {
  auto m = load_model(a);
  if (!m) return 1;
  std::string text;
  if (!get_prompt(a, text)) return 1;
  std::vector<int> ids = m->tokenizer().encode(text, !a.has("--no-special"));
  std::string decoded = m->tokenizer().decode(ids);
  std::string j = "{\"ids\":[";
  for (size_t i = 0; i < ids.size(); ++i) j += (i ? "," : "") + std::to_string(ids[i]);
  j += "],\"decoded\":\"" + json_escape(decoded) + "\"}\n";
  if (a.opt.count("--out")) {
    if (!write_file(a.str("--out"), j.data(), j.size())) {
      fail("cannot write " + a.str("--out"));
      return 1;
    }
  } else {
    out(j);
  }
  return 0;
}

int cmd_logits(const Args& a) {
  auto m = load_model(a);
  if (!m) return 1;
  std::vector<int> ids = parse_int_list(a.str("--tokens"));
  std::vector<int> chunks = parse_int_list(a.str("--chunks", std::to_string(ids.size())));
  if (ids.empty() || !a.opt.count("--out")) {
    fail("usage: nawat logits model.nawat --tokens 1,2,3 [--chunks 2,1] --out file.bin");
    return 1;
  }
  Engine e(*m, a.num("--ctx", (int)ids.size() + 1), thread_count(a));
  const int V = m->config().vocab_size;
  std::vector<float> all((size_t)ids.size() * V);
  size_t done = 0;
  for (int c : chunks) {
    if (c <= 0 || done + c > ids.size()) break;
    e.forward(ids.data() + done, c, all.data() + done * V, true);
    done += c;
  }
  if (done != ids.size()) {
    fail("--chunks must add up to the number of tokens");
    return 1;
  }
  if (!write_file(a.str("--out"), all.data(), all.size() * sizeof(float))) {
    fail("cannot write " + a.str("--out"));
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  init_console();
  Args a;
  std::string error;
  const bool parsed = parse_args(utf8_args(argc, argv), a, error);
  const char* no_color = std::getenv("NO_COLOR");
  setup_colors(stdout_is_terminal() && !(no_color && *no_color) && !a.has("--no-color"));
  if (!parsed) {
    fail(error);
    return 2;
  }
  if (a.command.empty() || a.command == "help" || a.has("--help")) {
    print_usage();
    return a.command.empty() && !a.has("--help") ? 2 : 0;
  }
  if (a.command == "version" || a.has("--version")) {
    out(std::string("nawat ") + kVersion + "\n");
    return 0;
  }
  if (a.opt.count("--backend")) {
    const std::string b = a.str("--backend");
    Backend be = b == "scalar" ? Backend::Scalar : b == "avx2" ? Backend::Avx2 : Backend::Auto;
    if (b != "scalar" && b != "avx2" && b != "auto") {
      fail("unknown backend " + b + " (auto, avx2, scalar)");
      return 2;
    }
    if (!set_backend(be)) {
      fail("backend " + b + " is not available on this CPU or build");
      return 2;
    }
  }
  if (a.command == "run") return cmd_run(a);
  if (a.command == "chat") return cmd_chat(a);
  if (a.command == "bench") return cmd_bench(a);
  if (a.command == "info") return cmd_info(a);
  if (a.command == "tokenize") return cmd_tokenize(a);
  if (a.command == "logits") return cmd_logits(a);
  fail("unknown command " + a.command + " (try nawat help)");
  return 2;
}
