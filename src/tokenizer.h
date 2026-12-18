// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// Byte-level BPE tokenizer compatible with Hugging Face tokenizer.json files
// (GPT-2, SmolLM2, Qwen2/2.5 and Llama 3 style). Encoding runs in three steps:
//
//   1. split out added/special tokens such as <|im_start|>
//   2. pre-tokenize the rest with a hand-written equivalent of the model's
//      regex (Unicode letter, number and whitespace classes included)
//   3. run BPE on the UTF-8 bytes of each chunk, always applying the merge
//      with the lowest rank first
//
// Token pieces are stored as raw bytes, so decoding is plain concatenation.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nawat {

enum class PretokMode : uint32_t { Gpt2 = 0, Qwen2 = 1, Llama3 = 2 };
enum class TokenKind : uint8_t { Absent = 0, Normal = 1, Added = 2, Special = 3 };

const char* pretok_name(PretokMode m);

class Tokenizer {
 public:
  // Parse the NTOK section of a .nawat file.
  bool load(const uint8_t* data, size_t size, std::string& error);

  std::vector<int> encode(std::string_view text, bool parse_special = true) const;
  std::string decode(const std::vector<int>& ids, bool skip_special = false) const;

  // Split text (without special tokens) into pre-tokenization chunks.
  std::vector<std::string_view> pretokenize(std::string_view text) const;

  int size() const { return (int)pieces_.size(); }
  const std::string& piece(int id) const;
  TokenKind kind(int id) const;
  bool is_special(int id) const { return kind(id) == TokenKind::Special; }
  // Id of an added token (exact content) or a vocabulary piece, or -1.
  int find(std::string_view text) const;
  bool add_bos() const { return add_bos_; }
  int bos_id() const { return bos_id_; }
  PretokMode mode() const { return mode_; }
  size_t merge_count() const { return merges_.size(); }

 private:
  void bpe(std::string_view chunk, std::vector<int>& out) const;
  void encode_ordinary(std::string_view text, std::vector<int>& out) const;

  PretokMode mode_ = PretokMode::Gpt2;
  bool add_prefix_space_ = false;
  bool individual_digits_ = false;
  bool ignore_merges_ = false;
  bool add_bos_ = false;
  int bos_id_ = -1;
  int byte_ids_[256] = {};
  std::vector<std::string> pieces_;
  std::vector<TokenKind> kinds_;
  // (left id << 32 | right id) -> (rank, merged id)
  std::unordered_map<uint64_t, std::pair<int, int>> merges_;
  std::unordered_map<std::string, int> normal_ids_;
  std::vector<std::pair<std::string, int>> added_;  // longest first
};

// Collects decoded bytes and releases only complete UTF-8 sequences, so a
// multi-byte Arabic letter split across two tokens is printed in one piece.
class Utf8Stream {
 public:
  std::string push(std::string_view bytes);
  std::string flush();

 private:
  std::string pending_;
};

// Unicode classes used by the pre-tokenizer (exposed for tests).
bool is_letter(uint32_t cp);
bool is_number(uint32_t cp);
bool is_space(uint32_t cp);

}  // namespace nawat
