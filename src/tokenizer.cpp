// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.

#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <queue>

namespace nawat {

#include "unicode_tables.inc"

// ------------------------------------------------------------------ unicode

template <size_t N>
static bool in_ranges(const uint32_t (&ranges)[N][2], uint32_t cp) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    size_t mid = (lo + hi) / 2;
    if (cp < ranges[mid][0]) {
      hi = mid;
    } else if (cp > ranges[mid][1]) {
      lo = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

bool is_letter(uint32_t cp) {
  if (cp < 0x80) return (cp | 0x20) >= 'a' && (cp | 0x20) <= 'z';
  return in_ranges(kLetterRanges, cp);
}

bool is_number(uint32_t cp) {
  if (cp < 0x80) return cp >= '0' && cp <= '9';
  return in_ranges(kNumberRanges, cp);
}

bool is_space(uint32_t cp) {
  if (cp < 0x80) return cp == ' ' || (cp >= 0x09 && cp <= 0x0D);
  return in_ranges(kSpaceRanges, cp);
}

const char* pretok_name(PretokMode m) {
  switch (m) {
    case PretokMode::Gpt2:
      return "gpt2";
    case PretokMode::Qwen2:
      return "qwen2";
    case PretokMode::Llama3:
      return "llama3";
  }
  return "?";
}

namespace {

constexpr uint32_t kInvalid = 0xFFFFFFFFu;

enum Cat : uint8_t { kLetter, kNumber, kSpace, kOther };

// A UTF-8 string decoded into code points with their byte offsets.
struct Decoded {
  std::vector<uint32_t> cp;
  std::vector<uint8_t> cat;
  std::vector<size_t> off;  // off[i] = byte offset of cp[i]; off[n] = size

  explicit Decoded(std::string_view s) {
    size_t i = 0;
    while (i < s.size()) {
      unsigned char c = (unsigned char)s[i];
      uint32_t v = kInvalid;
      size_t len = 1;
      if (c < 0x80) {
        v = c;
      } else if ((c >> 5) == 6 && i + 1 < s.size()) {
        len = 2;
        v = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3F);
      } else if ((c >> 4) == 14 && i + 2 < s.size()) {
        len = 3;
        v = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3F);
      } else if ((c >> 3) == 30 && i + 3 < s.size()) {
        len = 4;
        v = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) |
            (s[i + 3] & 0x3F);
      }
      if (len > 1) {
        for (size_t k = 1; k < len; ++k) {
          if (((unsigned char)s[i + k] & 0xC0) != 0x80) {
            v = kInvalid;
            len = 1;
            break;
          }
        }
      }
      cp.push_back(v);
      off.push_back(i);
      i += len;
    }
    off.push_back(s.size());
    cat.resize(cp.size());
    for (size_t k = 0; k < cp.size(); ++k) {
      uint32_t v = cp[k];
      if (v == kInvalid) {
        cat[k] = kOther;
      } else if (is_letter(v)) {
        cat[k] = kLetter;
      } else if (is_number(v)) {
        cat[k] = kNumber;
      } else if (is_space(v)) {
        cat[k] = kSpace;
      } else {
        cat[k] = kOther;
      }
    }
  }
  size_t size() const { return cp.size(); }
};

inline bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }

inline uint32_t ascii_lower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// 's 't 're 've 'm 'll 'd ; returns match length in code points or 0.
size_t match_contraction(const Decoded& d, size_t i, size_t end, bool ignore_case) {
  if (d.cp[i] != '\'') return 0;
  auto at = [&](size_t k) -> uint32_t {
    if (k >= end) return 0;
    return ignore_case ? ascii_lower(d.cp[k]) : d.cp[k];
  };
  uint32_t a = at(i + 1), b = at(i + 2);
  if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
  if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
  return 0;
}

size_t run_of(const Decoded& d, size_t i, size_t end, uint8_t cat) {
  while (i < end && d.cat[i] == cat) ++i;
  return i;
}

// Qwen2 / Llama 3:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,D}
//   | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// with D = 1 for Qwen2 and D = 3 for Llama 3.
size_t next_qwen(const Decoded& d, size_t i, size_t end, size_t max_digits) {
  if (size_t m = match_contraction(d, i, end, true)) return i + m;
  const uint8_t c = d.cat[i];
  // [^\r\n\p{L}\p{N}]?\p{L}+
  if (c == kLetter) return run_of(d, i, end, kLetter);
  if (c != kNumber && !is_crlf(d.cp[i]) && i + 1 < end && d.cat[i + 1] == kLetter)
    return run_of(d, i + 1, end, kLetter);
  // \p{N}{1,D}
  if (c == kNumber) {
    size_t j = i + 1;
    while (j < end && j - i < max_digits && d.cat[j] == kNumber) ++j;
    return j;
  }
  // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
  size_t start = SIZE_MAX;
  if (d.cp[i] == ' ' && i + 1 < end && d.cat[i + 1] == kOther) {
    start = i + 1;
  } else if (c == kOther) {
    start = i;
  }
  if (start != SIZE_MAX) {
    size_t j = run_of(d, start, end, kOther);
    while (j < end && is_crlf(d.cp[j])) ++j;
    return j;
  }
  // Only whitespace is left.
  size_t j = run_of(d, i, end, kSpace);
  // \s*[\r\n]+ : ends right after the last line break of the run.
  for (size_t k = j; k > i; --k) {
    if (is_crlf(d.cp[k - 1])) return k;
  }
  // \s+(?!\S) : leave the last space for the next word unless at the end.
  if (j == end || j - i == 1) return j;
  return j - 1;
}

// GPT-2: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
size_t next_gpt2(const Decoded& d, size_t i, size_t end) {
  if (size_t m = match_contraction(d, i, end, false)) return i + m;
  const uint8_t c = d.cat[i];
  if (c != kSpace) return run_of(d, i, end, c);
  if (d.cp[i] == ' ' && i + 1 < end && d.cat[i + 1] != kSpace)
    return run_of(d, i + 1, end, d.cat[i + 1]);
  size_t j = run_of(d, i, end, kSpace);
  if (j == end || j - i == 1) return j;
  return j - 1;
}

}  // namespace

// ------------------------------------------------------------------ loading

static bool read_u32(const uint8_t*& p, const uint8_t* end, uint32_t& v) {
  if (end - p < 4) return false;
  std::memcpy(&v, p, 4);
  p += 4;
  return true;
}

bool Tokenizer::load(const uint8_t* data, size_t size, std::string& error) {
  const uint8_t* p = data;
  const uint8_t* end = data + size;
  if (size < 32 + 1024 || std::memcmp(p, "NTOK", 4) != 0) {
    error = "tokenizer section is missing or corrupt";
    return false;
  }
  p += 4;
  uint32_t version, n_tokens, n_merges, mode, flags, bos, reserved;
  read_u32(p, end, version);
  read_u32(p, end, n_tokens);
  read_u32(p, end, n_merges);
  read_u32(p, end, mode);
  read_u32(p, end, flags);
  read_u32(p, end, bos);
  read_u32(p, end, reserved);
  if (version != 1 || mode > 2) {
    error = "unsupported tokenizer version or mode";
    return false;
  }
  mode_ = (PretokMode)mode;
  add_prefix_space_ = flags & 1;
  individual_digits_ = flags & 2;
  ignore_merges_ = flags & 4;
  add_bos_ = flags & 8;
  bos_id_ = (int32_t)bos;
  for (int b = 0; b < 256; ++b) {
    uint32_t id;
    read_u32(p, end, id);
    if (id >= n_tokens) {
      error = "tokenizer byte table is corrupt";
      return false;
    }
    byte_ids_[b] = (int)id;
  }
  pieces_.resize(n_tokens);
  kinds_.resize(n_tokens);
  for (uint32_t i = 0; i < n_tokens; ++i) {
    if (end - p < 3) {
      error = "tokenizer vocabulary is truncated";
      return false;
    }
    uint8_t kind = p[0];
    uint16_t len;
    std::memcpy(&len, p + 1, 2);
    p += 3;
    if (end - p < len || kind > 3) {
      error = "tokenizer vocabulary is truncated";
      return false;
    }
    pieces_[i].assign((const char*)p, len);
    kinds_[i] = (TokenKind)kind;
    p += len;
    if (kinds_[i] == TokenKind::Normal) {
      normal_ids_.emplace(pieces_[i], (int)i);
    } else if (kinds_[i] != TokenKind::Absent && len > 0) {
      added_.emplace_back(pieces_[i], (int)i);
    }
  }
  if ((size_t)(end - p) < (size_t)n_merges * 12) {
    error = "tokenizer merges are truncated";
    return false;
  }
  merges_.reserve(n_merges);
  for (uint32_t r = 0; r < n_merges; ++r) {
    uint32_t a, b, m;
    read_u32(p, end, a);
    read_u32(p, end, b);
    read_u32(p, end, m);
    if (a >= n_tokens || b >= n_tokens || m >= n_tokens) {
      error = "tokenizer merge refers to an unknown token";
      return false;
    }
    merges_.emplace(((uint64_t)a << 32) | b, std::make_pair((int)r, (int)m));
  }
  std::stable_sort(added_.begin(), added_.end(),
                   [](const auto& x, const auto& y) { return x.first.size() > y.first.size(); });
  return true;
}

const std::string& Tokenizer::piece(int id) const {
  static const std::string empty;
  if (id < 0 || id >= (int)pieces_.size()) return empty;
  return pieces_[id];
}

TokenKind Tokenizer::kind(int id) const {
  if (id < 0 || id >= (int)kinds_.size()) return TokenKind::Absent;
  return kinds_[id];
}

int Tokenizer::find(std::string_view text) const {
  for (const auto& [s, id] : added_)
    if (s == text) return id;
  auto it = normal_ids_.find(std::string(text));
  return it == normal_ids_.end() ? -1 : it->second;
}

// ------------------------------------------------------------------ encode

std::vector<std::string_view> Tokenizer::pretokenize(std::string_view text) const {
  std::vector<std::string_view> chunks;
  if (text.empty()) return chunks;
  Decoded d(text);
  const size_t n = d.size();
  auto emit_segment = [&](size_t a, size_t b) {
    size_t i = a;
    while (i < b) {
      size_t j;
      if (mode_ == PretokMode::Gpt2) {
        j = next_gpt2(d, i, b);
      } else {
        j = next_qwen(d, i, b, mode_ == PretokMode::Llama3 ? 3 : 1);
      }
      chunks.emplace_back(text.substr(d.off[i], d.off[j] - d.off[i]));
      i = j;
    }
  };
  if (!individual_digits_) {
    emit_segment(0, n);
    return chunks;
  }
  // Digits(individual_digits=true) runs first: every number becomes its own
  // piece and the regex is applied to the text between them.
  size_t a = 0;
  for (size_t i = 0; i < n; ++i) {
    if (d.cat[i] == kNumber) {
      emit_segment(a, i);
      chunks.emplace_back(text.substr(d.off[i], d.off[i + 1] - d.off[i]));
      a = i + 1;
    }
  }
  emit_segment(a, n);
  return chunks;
}

void Tokenizer::bpe(std::string_view chunk, std::vector<int>& out) const {
  const size_t n = chunk.size();
  if (n == 0) return;
  if (ignore_merges_) {
    auto it = normal_ids_.find(std::string(chunk));
    if (it != normal_ids_.end()) {
      out.push_back(it->second);
      return;
    }
  }
  if (n == 1) {
    out.push_back(byte_ids_[(uint8_t)chunk[0]]);
    return;
  }
  std::vector<int> sym(n), next(n), prev(n);
  for (size_t i = 0; i < n; ++i) {
    sym[i] = byte_ids_[(uint8_t)chunk[i]];
    prev[i] = (int)i - 1;
    next[i] = i + 1 < n ? (int)i + 1 : -1;
  }
  // Candidate merges ordered by (rank, position): lowest rank first, and the
  // leftmost one among equal ranks, exactly like Hugging Face's BPE.
  struct Cand {
    int rank, pos, left, right, merged;
    bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
  };
  std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> heap;
  auto push = [&](int a) {
    if (a < 0) return;
    int b = next[a];
    if (b < 0) return;
    auto it = merges_.find(((uint64_t)(uint32_t)sym[a] << 32) | (uint32_t)sym[b]);
    if (it != merges_.end()) heap.push({it->second.first, a, sym[a], sym[b], it->second.second});
  };
  for (size_t i = 0; i + 1 < n; ++i) push((int)i);
  while (!heap.empty()) {
    Cand c = heap.top();
    heap.pop();
    int b = next[c.pos];
    if (sym[c.pos] != c.left || b < 0 || sym[b] != c.right) continue;  // stale
    sym[c.pos] = c.merged;
    sym[b] = -1;
    next[c.pos] = next[b];
    if (next[b] >= 0) prev[next[b]] = c.pos;
    push(prev[c.pos]);
    push(c.pos);
  }
  for (int i = 0; i >= 0; i = next[i]) out.push_back(sym[i]);
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<int>& out) const {
  if (text.empty()) return;
  std::string prefixed;
  if (add_prefix_space_ && text[0] != ' ') {
    prefixed = " " + std::string(text);
    text = prefixed;
  }
  for (std::string_view chunk : pretokenize(text)) bpe(chunk, out);
}

std::vector<int> Tokenizer::encode(std::string_view text, bool parse_special) const {
  std::vector<int> out;
  if (!parse_special || added_.empty()) {
    encode_ordinary(text, out);
    return out;
  }
  bool first_byte[256] = {};
  for (const auto& a : added_) first_byte[(uint8_t)a.first[0]] = true;
  size_t start = 0, i = 0;
  while (i < text.size()) {
    int match = -1;
    size_t len = 0;
    if (first_byte[(uint8_t)text[i]]) {
      for (const auto& [s, id] : added_) {
        if (text.compare(i, s.size(), s) == 0) {
          match = id;
          len = s.size();
          break;
        }
      }
    }
    if (match < 0) {
      ++i;
      continue;
    }
    encode_ordinary(text.substr(start, i - start), out);
    out.push_back(match);
    i += len;
    start = i;
  }
  encode_ordinary(text.substr(start), out);
  return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string s;
  for (int id : ids) {
    if (skip_special && is_special(id)) continue;
    s += piece(id);
  }
  return s;
}

// ------------------------------------------------------------------ utf-8

std::string Utf8Stream::push(std::string_view bytes) {
  pending_.append(bytes);
  size_t n = pending_.size();
  size_t cut = n;
  for (size_t k = 1; k <= 4 && k <= n; ++k) {
    unsigned char c = (unsigned char)pending_[n - k];
    if ((c & 0xC0) == 0x80) continue;  // continuation byte, keep looking
    size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    if (need > k) cut = n - k;
    break;
  }
  std::string ready = pending_.substr(0, cut);
  pending_.erase(0, cut);
  return ready;
}

std::string Utf8Stream::flush() {
  std::string rest;
  rest.swap(pending_);
  return rest;
}

}  // namespace nawat
