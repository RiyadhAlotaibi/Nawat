// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.
//
// The .nawat file: a 256-byte header, 64-byte aligned tensor data, a tensor
// table and an embedded tokenizer. The file is memory-mapped and every weight
// pointer below points straight into the mapping (no copies, no parsing of
// tensor data at load time). See "File format" in README.md for the byte-level layout.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels.h"
#include "platform.h"
#include "tokenizer.h"

namespace nawat {

constexpr uint32_t kFormatVersion = 1;

enum class Arch : uint32_t { Llama = 1, Qwen2 = 2 };

const char* arch_name(Arch a);
const char* dtype_name(DType t);

struct Config {
  Arch arch = Arch::Llama;
  DType weight_type = DType::F32;
  int group_size = 0;
  int dim = 0;
  int hidden_dim = 0;
  int n_layers = 0;
  int n_heads = 0;
  int n_kv_heads = 0;
  int head_dim = 0;
  int vocab_size = 0;
  int max_seq_len = 0;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-5f;
  bool tied_embeddings = false;
  bool qkv_bias = false;
  int bos_id = -1;
  int eos_id = -1;
  std::string name;

  int q_dim() const { return n_heads * head_dim; }
  int kv_dim() const { return n_kv_heads * head_dim; }
};

// A 2-D weight matrix [rows, cols] in one of the supported encodings.
struct Weight {
  DType type = DType::F32;
  int rows = 0;
  int cols = 0;
  int group = 0;
  const float* f32 = nullptr;     // F32 data
  const void* quants = nullptr;   // int8 (Q8) or packed nibbles (Q4)
  const float* scales = nullptr;  // one per group, row-major
  size_t bytes = 0;

  // Write row r as float32 into out[cols].
  void dequantize_row(int r, float* out) const;
};

struct LayerWeights {
  const float* attn_norm = nullptr;
  Weight wq, wk, wv, wo;
  const float* bq = nullptr;
  const float* bk = nullptr;
  const float* bv = nullptr;
  const float* ffn_norm = nullptr;
  Weight w1, w2, w3;  // gate, down, up
};

struct TensorInfo {
  DType type;
  std::vector<int> shape;
  uint64_t offset;
  uint64_t bytes;
};

class Model {
 public:
  // Load and validate a .nawat file. Returns null and sets error on failure.
  static std::unique_ptr<Model> load(const std::string& path, std::string& error);

  const Config& config() const { return cfg_; }
  const Tokenizer& tokenizer() const { return tok_; }
  const Weight& embeddings() const { return tok_embeddings_; }
  const Weight& output() const { return cfg_.tied_embeddings ? tok_embeddings_ : output_; }
  const LayerWeights& layer(int i) const { return layers_[i]; }
  const float* final_norm() const { return norm_; }
  const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }
  size_t file_size() const { return file_.size(); }
  uint64_t parameter_count() const;

 private:
  bool parse(std::string& error);
  bool get_weight(const std::string& name, int rows, int cols, Weight& out, std::string& error);
  bool get_vector(const std::string& name, int n, const float*& out, std::string& error);

  MappedFile file_;
  Config cfg_;
  Tokenizer tok_;
  std::unordered_map<std::string, TensorInfo> tensors_;
  Weight tok_embeddings_;
  Weight output_;
  std::vector<LayerWeights> layers_;
  const float* norm_ = nullptr;
};

}  // namespace nawat
