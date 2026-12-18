// Nawat - a from-scratch LLM inference engine
// Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
// Licensed under the MIT License. See LICENSE in the project root.

#include "model.h"

#include <cstring>

namespace nawat {

const char* arch_name(Arch a) {
  switch (a) {
    case Arch::Llama:
      return "llama";
    case Arch::Qwen2:
      return "qwen2";
  }
  return "?";
}

const char* dtype_name(DType t) {
  switch (t) {
    case DType::F32:
      return "f32";
    case DType::Q8:
      return "q8";
    case DType::Q4:
      return "q4";
  }
  return "?";
}

static size_t align64(size_t n) { return (n + 63) / 64 * 64; }

void Weight::dequantize_row(int r, float* out) const {
  const size_t base = (size_t)r * cols;
  if (type == DType::F32) {
    std::memcpy(out, f32 + base, sizeof(float) * cols);
    return;
  }
  const float* s = scales + base / group;
  if (type == DType::Q8) {
    const int8_t* q = static_cast<const int8_t*>(quants) + base;
    for (int i = 0; i < cols; ++i) out[i] = q[i] * s[i / group];
    return;
  }
  const uint8_t* q = static_cast<const uint8_t*>(quants) + base / 2;
  for (int b = 0; b < cols; b += 32) {
    for (int j = 0; j < 16; ++j) {
      out[b + j] = ((int)(q[b / 2 + j] & 0x0F) - 8) * s[b / group];
      out[b + j + 16] = ((int)(q[b / 2 + j] >> 4) - 8) * s[b / group];
    }
  }
}

namespace {

// Little-endian cursor over the mapped file with bounds checks.
struct Reader {
  const uint8_t* base;
  size_t size;
  size_t pos;
  bool ok = true;

  template <typename T>
  T get() {
    T v{};
    if (pos + sizeof(T) > size) {
      ok = false;
      return v;
    }
    std::memcpy(&v, base + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
};

}  // namespace

std::unique_ptr<Model> Model::load(const std::string& path, std::string& error) {
  auto m = std::unique_ptr<Model>(new Model());
  if (!m->file_.open(path, error)) return nullptr;
  if (!m->parse(error)) return nullptr;
  return m;
}

bool Model::parse(std::string& error) {
  const uint8_t* data = file_.data();
  const size_t size = file_.size();
  if (size < 256 || std::memcmp(data, "NAWT", 4) != 0) {
    error = "not a .nawat file (bad magic)";
    return false;
  }
  Reader r{data, size, 4};
  uint32_t version = r.get<uint32_t>();
  if (version != kFormatVersion) {
    error = "unsupported .nawat version " + std::to_string(version) + " (expected " +
            std::to_string(kFormatVersion) + "), please re-run tools/convert.py";
    return false;
  }
  uint32_t arch = r.get<uint32_t>();
  uint32_t wtype = r.get<uint32_t>();
  cfg_.group_size = (int)r.get<uint32_t>();
  cfg_.dim = (int)r.get<uint32_t>();
  cfg_.hidden_dim = (int)r.get<uint32_t>();
  cfg_.n_layers = (int)r.get<uint32_t>();
  cfg_.n_heads = (int)r.get<uint32_t>();
  cfg_.n_kv_heads = (int)r.get<uint32_t>();
  cfg_.head_dim = (int)r.get<uint32_t>();
  cfg_.vocab_size = (int)r.get<uint32_t>();
  cfg_.max_seq_len = (int)r.get<uint32_t>();
  cfg_.rope_theta = r.get<float>();
  cfg_.norm_eps = r.get<float>();
  uint32_t flags = r.get<uint32_t>();
  cfg_.bos_id = r.get<int32_t>();
  cfg_.eos_id = r.get<int32_t>();
  uint32_t n_tensors = r.get<uint32_t>();
  (void)r.get<uint32_t>();
  uint64_t table_offset = r.get<uint64_t>();
  uint64_t tok_offset = r.get<uint64_t>();
  uint64_t tok_size = r.get<uint64_t>();
  char name[65] = {};
  std::memcpy(name, data + r.pos, 64);
  cfg_.name = name;

  if (arch != 1 && arch != 2) {
    error = "unknown architecture id " + std::to_string(arch);
    return false;
  }
  if (wtype > 2) {
    error = "unknown weight type " + std::to_string(wtype);
    return false;
  }
  cfg_.arch = (Arch)arch;
  cfg_.weight_type = (DType)wtype;
  cfg_.tied_embeddings = flags & 1;
  cfg_.qkv_bias = flags & 2;
  if (cfg_.dim <= 0 || cfg_.n_layers <= 0 || cfg_.n_heads <= 0 || cfg_.n_kv_heads <= 0 ||
      cfg_.head_dim <= 0 || cfg_.head_dim % 2 || cfg_.n_heads % cfg_.n_kv_heads || cfg_.vocab_size <= 0 ||
      cfg_.hidden_dim <= 0) {
    error = "invalid hyperparameters in header";
    return false;
  }

  // Tensor table.
  Reader t{data, size, (size_t)table_offset};
  for (uint32_t i = 0; i < n_tensors && t.ok; ++i) {
    uint32_t nlen = t.get<uint32_t>();
    if (!t.ok || t.pos + nlen > size) {
      t.ok = false;
      break;
    }
    std::string tname((const char*)data + t.pos, nlen);
    t.pos += nlen;
    TensorInfo info;
    uint32_t dt = t.get<uint32_t>();
    uint32_t ndim = t.get<uint32_t>();
    if (dt > 2 || ndim < 1 || ndim > 2) {
      t.ok = false;
      break;
    }
    info.type = (DType)dt;
    for (uint32_t k = 0; k < ndim; ++k) info.shape.push_back((int)t.get<uint32_t>());
    info.offset = t.get<uint64_t>();
    info.bytes = t.get<uint64_t>();
    if (info.offset % 64 || info.offset + info.bytes > size) {
      t.ok = false;
      break;
    }
    tensors_.emplace(std::move(tname), std::move(info));
  }
  if (!t.ok) {
    error = "tensor table is corrupt";
    return false;
  }
  if (tok_offset + tok_size > size || !tok_.load(data + tok_offset, (size_t)tok_size, error)) {
    if (error.empty()) error = "tokenizer section out of range";
    return false;
  }

  const int D = cfg_.dim, H = cfg_.hidden_dim, QD = cfg_.q_dim(), KV = cfg_.kv_dim();
  if (!get_weight("tok_embeddings", cfg_.vocab_size, D, tok_embeddings_, error)) return false;
  layers_.resize(cfg_.n_layers);
  for (int l = 0; l < cfg_.n_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    LayerWeights& L = layers_[l];
    if (!get_vector(p + "attn_norm", D, L.attn_norm, error) || !get_weight(p + "wq", QD, D, L.wq, error) ||
        !get_weight(p + "wk", KV, D, L.wk, error) || !get_weight(p + "wv", KV, D, L.wv, error) ||
        !get_weight(p + "wo", D, QD, L.wo, error) || !get_vector(p + "ffn_norm", D, L.ffn_norm, error) ||
        !get_weight(p + "w1", H, D, L.w1, error) || !get_weight(p + "w2", D, H, L.w2, error) ||
        !get_weight(p + "w3", H, D, L.w3, error))
      return false;
    if (cfg_.qkv_bias) {
      if (!get_vector(p + "bq", QD, L.bq, error) || !get_vector(p + "bk", KV, L.bk, error) ||
          !get_vector(p + "bv", KV, L.bv, error))
        return false;
    }
  }
  if (!get_vector("norm", D, norm_, error)) return false;
  if (!cfg_.tied_embeddings && !get_weight("output", cfg_.vocab_size, D, output_, error)) return false;
  return true;
}

bool Model::get_vector(const std::string& name, int n, const float*& out, std::string& error) {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    error = "missing tensor " + name;
    return false;
  }
  const TensorInfo& info = it->second;
  if (info.type != DType::F32 || info.shape.size() != 1 || info.shape[0] != n || info.bytes != 4ull * n) {
    error = "tensor " + name + " has an unexpected shape or type";
    return false;
  }
  out = reinterpret_cast<const float*>(file_.data() + info.offset);
  return true;
}

bool Model::get_weight(const std::string& name, int rows, int cols, Weight& w, std::string& error) {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) {
    error = "missing tensor " + name;
    return false;
  }
  const TensorInfo& info = it->second;
  if (info.shape.size() != 2 || info.shape[0] != rows || info.shape[1] != cols) {
    error = "tensor " + name + " has shape mismatch";
    return false;
  }
  const uint8_t* p = file_.data() + info.offset;
  w.type = info.type;
  w.rows = rows;
  w.cols = cols;
  w.bytes = info.bytes;
  const size_t n = (size_t)rows * cols;
  if (info.type == DType::F32) {
    if (info.bytes != n * 4) {
      error = "tensor " + name + " has the wrong size";
      return false;
    }
    w.f32 = reinterpret_cast<const float*>(p);
    return true;
  }
  const int g = cfg_.group_size;
  if (g <= 0 || g % 32 || cols % g) {
    error = "tensor " + name + " is not divisible by the quantization group";
    return false;
  }
  const size_t qbytes = info.type == DType::Q8 ? n : n / 2;
  if (info.bytes != align64(qbytes) + 4 * (n / g)) {
    error = "tensor " + name + " has the wrong size";
    return false;
  }
  w.group = g;
  w.quants = p;
  w.scales = reinterpret_cast<const float*>(p + align64(qbytes));
  return true;
}

uint64_t Model::parameter_count() const {
  uint64_t n = 0;
  for (const auto& [name, info] : tensors_) {
    uint64_t k = 1;
    for (int d : info.shape) k *= (uint64_t)d;
    n += k;
  }
  return n;
}

}  // namespace nawat
