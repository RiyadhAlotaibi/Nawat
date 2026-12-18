# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
"""Create tiny random models in Hugging Face layout for testing.

No downloads: every file (config.json, *.safetensors, tokenizer.json) is
written by hand. The tokenizers are real byte-level BPE vocabularies trained
here on a small English and Arabic corpus, so tokenization tests exercise
merges, Unicode classes and special tokens.

    python tools/make_tiny.py --out-dir build/tiny

Models produced:
  tiny-llama   Llama style, SmolLM2 tokenizer rules (digits split, GPT-2 regex),
               untied output head, float32 weights.
  tiny-qwen    Qwen2 style, q/k/v biases, tied embeddings, rope_theta 1e6,
               padded vocabulary, ChatML special tokens, bfloat16 weights.
  tiny-llama3  Llama style with the Llama 3 regex, ignore_merges and a BOS
               post-processor.

With --qwen05-shape it instead writes random weights with the exact shapes of
Qwen2.5-0.5B, which is useful for speed measurements without a download.
"""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import regex

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hf_io  # noqa: E402
import nawat_format as nf  # noqa: E402

CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello world! This is Nawat, a tiny inference engine written from scratch.",
    "We'll test the tokenizer: it's simple, isn't it? They're here and you've seen it.",
    "Numbers like 12345, 3.14159 and 2026 should be split the same way every time.",
    "Large language models predict the next token given all of the previous tokens.",
    "Attention, normalization, rotary embeddings and a feed-forward network.",
    "Riyadh is the capital of Saudi Arabia.",
    "def main():\n    print('hello')\n    return 0\n",
    "    indented line\n\n\ttabbed line\r\n",
    "مرحبا بالعالم، هذا محرك استدلال صغير مكتوب من الصفر.",
    "الرياض هي عاصمة المملكة العربية السعودية.",
    "النماذج اللغوية الكبيرة تتنبأ بالكلمة التالية.",
    "اللغة العربية جميلة، وهي لغة القرآن الكريم.",
    "كم عمرك؟ عمري ٢٥ سنة. ونحن في عام 2026.",
    "الذكاء الاصطناعي يغير العالم بسرعة كبيرة جدا.",
    "مُحَمَّد يكتب الشِّعر في المساء.",
    "Mixed text: مرحبا Hello العالم World 123 ٤٥٦.",
    "the the the and and of of to to in in is is it it",
    "و في من على إلى أن هذا هذه التي الذي كان",
]

ADDED_QWEN = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
ADDED_LLAMA3 = ["<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>"]
ADDED_LLAMA = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def pretokenizer(mode, digits):
    pattern = regex.compile(
        {nf.PRETOK_GPT2: nf.GPT2_PATTERN, nf.PRETOK_QWEN2: nf.QWEN2_PATTERN,
         nf.PRETOK_LLAMA3: nf.LLAMA3_PATTERN}[mode]
    )

    def run(text):
        pieces = [p for p in regex.split(r"(\p{N})", text) if p] if digits else [text]
        for p in pieces:
            for m in pattern.finditer(p):
                yield m.group(0)

    return run


def train_bpe(pretok, n_merges):
    enc = nf.bytes_to_unicode()
    words = Counter()
    for line in CORPUS:
        for piece in pretok(line):
            words[tuple(enc[b] for b in piece.encode("utf-8"))] += 1
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        best = max(pairs, key=lambda p: (pairs[p], p))
        merges.append(best)
        merged = Counter()
        for w, c in words.items():
            out = []
            i = 0
            while i < len(w):
                if i + 1 < len(w) and (w[i], w[i + 1]) == best:
                    out.append(w[i] + w[i + 1])
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            merged[tuple(out)] += c
        words = merged
    return merges


def make_tokenizer(mode, digits, n_merges, added, nfc=False, bos=None, ignore_merges=False):
    enc = nf.bytes_to_unicode()
    vocab = {}
    for b in sorted(enc, key=lambda b: (b < 33 or 126 < b < 161 or b == 173, b)):
        vocab[enc[b]] = len(vocab)
    merges = train_bpe(pretokenizer(mode, digits), n_merges)
    for a, b in merges:
        if a + b not in vocab:
            vocab[a + b] = len(vocab)
    added_tokens = []
    for content in added:
        added_tokens.append({
            "id": len(vocab) + len(added_tokens), "content": content, "single_word": False,
            "lstrip": False, "rstrip": False, "normalized": False, "special": True,
        })
    steps = []
    if digits:
        steps.append({"type": "Digits", "individual_digits": True})
    if mode == nf.PRETOK_GPT2:
        steps.append({"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True,
                      "use_regex": True})
    else:
        pat = nf.QWEN2_PATTERN if mode == nf.PRETOK_QWEN2 else nf.LLAMA3_PATTERN
        steps.append({"type": "Split", "pattern": {"Regex": pat}, "behavior": "Isolated",
                      "invert": False})
        steps.append({"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                      "use_regex": False})
    byte_level = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                  "use_regex": False}
    post = byte_level
    if bos is not None:
        bos_id = next(a["id"] for a in added_tokens if a["content"] == bos)
        post = {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": bos, "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": bos, "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": bos, "type_id": 1}},
                     {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {bos: {"id": bos, "ids": [bos_id], "tokens": [bos]}},
        }
    tj = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"} if nfc else None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": steps},
        "post_processor": post,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
            "ignore_merges": ignore_merges, "vocab": vocab,
            "merges": [f"{a} {b}" for a, b in merges],
        },
    }
    n_tokens = len(vocab) + len(added_tokens)
    ids = {a["content"]: a["id"] for a in added_tokens}
    return tj, n_tokens, ids


def random_weights(rng, cfg, tied, bias):
    dim, hid = cfg["hidden_size"], cfg["intermediate_size"]
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = dim // nh
    vocab = cfg["vocab_size"]

    def normal(shape, scale):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)

    def mat(rows, cols):
        return normal((rows, cols), 1.0 / np.sqrt(cols))

    def norm(n):
        return 1.0 + normal(n, 0.1)

    w = {"model.embed_tokens.weight": normal((vocab, dim), 0.5)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        w[p + "input_layernorm.weight"] = norm(dim)
        w[p + "self_attn.q_proj.weight"] = mat(nh * hd, dim)
        w[p + "self_attn.k_proj.weight"] = mat(nkv * hd, dim)
        w[p + "self_attn.v_proj.weight"] = mat(nkv * hd, dim)
        if bias:
            w[p + "self_attn.q_proj.bias"] = normal(nh * hd, 0.1)
            w[p + "self_attn.k_proj.bias"] = normal(nkv * hd, 0.1)
            w[p + "self_attn.v_proj.bias"] = normal(nkv * hd, 0.1)
        w[p + "self_attn.o_proj.weight"] = mat(dim, nh * hd)
        w[p + "post_attention_layernorm.weight"] = norm(dim)
        w[p + "mlp.gate_proj.weight"] = mat(hid, dim)
        w[p + "mlp.up_proj.weight"] = mat(hid, dim)
        w[p + "mlp.down_proj.weight"] = mat(dim, hid)
    w["model.norm.weight"] = norm(dim)
    if not tied:
        w["lm_head.weight"] = mat(vocab, dim)
    return w


def write_model(out_dir, name, cfg, tj, weights, dtype, gen=None):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(d, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False, indent=1)
    if gen:
        with open(os.path.join(d, "generation_config.json"), "w", encoding="utf-8") as f:
            json.dump(gen, f, indent=2)
    hf_io.write_safetensors(os.path.join(d, "model.safetensors"), weights, dtype=dtype)
    return d


def make_all(out_dir, seed=1234):
    rng = np.random.default_rng(seed)
    made = []

    tj, n_tok, ids = make_tokenizer(nf.PRETOK_GPT2, True, 300, ADDED_LLAMA)
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64,
        "intermediate_size": 192, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "vocab_size": n_tok, "max_position_embeddings": 256,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-5, "tie_word_embeddings": False,
        "hidden_act": "silu", "bos_token_id": ids["<|endoftext|>"],
        "eos_token_id": ids["<|endoftext|>"],
    }
    made.append(write_model(out_dir, "tiny-llama", cfg, tj, random_weights(rng, cfg, False, False), "F32"))

    tj, n_tok, ids = make_tokenizer(nf.PRETOK_QWEN2, False, 400, ADDED_QWEN, nfc=True)
    cfg = {
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": 128,
        "intermediate_size": 256, "num_hidden_layers": 3, "num_attention_heads": 8,
        "num_key_value_heads": 2, "vocab_size": (n_tok + 63) // 64 * 64,
        "max_position_embeddings": 512, "rope_theta": 1000000.0, "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True, "hidden_act": "silu", "bos_token_id": ids["<|endoftext|>"],
        "eos_token_id": ids["<|endoftext|>"],
    }
    gen = {"eos_token_id": [ids["<|im_end|>"], ids["<|endoftext|>"]]}
    made.append(write_model(out_dir, "tiny-qwen", cfg, tj, random_weights(rng, cfg, True, True), "BF16", gen))

    tj, n_tok, ids = make_tokenizer(nf.PRETOK_LLAMA3, False, 300, ADDED_LLAMA3,
                                    bos="<|begin_of_text|>", ignore_merges=True)
    cfg = {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64,
        "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "vocab_size": n_tok, "max_position_embeddings": 256,
        "rope_theta": 500000.0, "rms_norm_eps": 1e-5, "tie_word_embeddings": True,
        "hidden_act": "silu", "bos_token_id": ids["<|begin_of_text|>"],
        "eos_token_id": ids["<|eot_id|>"],
    }
    made.append(write_model(out_dir, "tiny-llama3", cfg, tj, random_weights(rng, cfg, True, False), "F16"))
    return made


def make_qwen05_shape(out_dir, seed=1234):
    """Random weights with the exact shapes of Qwen2.5-0.5B (for benchmarks).

    Speed depends on shapes, not on weight values, so this measures the real
    cost of a 0.5B model without downloading it. The text it produces is noise.
    """
    rng = np.random.default_rng(seed)
    tj, n_tok, ids = make_tokenizer(nf.PRETOK_QWEN2, False, 400, ADDED_QWEN, nfc=True)
    cfg = {
        "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": 896,
        "intermediate_size": 4864, "num_hidden_layers": 24, "num_attention_heads": 14,
        "num_key_value_heads": 2, "vocab_size": 151936, "max_position_embeddings": 32768,
        "rope_theta": 1000000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True,
        "hidden_act": "silu", "bos_token_id": ids["<|endoftext|>"], "eos_token_id": ids["<|endoftext|>"],
    }
    gen = {"eos_token_id": [ids["<|im_end|>"], ids["<|endoftext|>"]]}
    return write_model(out_dir, "random-qwen2.5-0.5b-shape", cfg, tj, random_weights(rng, cfg, True, True),
                       "BF16", gen)


def main():
    ap = argparse.ArgumentParser(description="Create tiny random test models")
    ap.add_argument("--out-dir", default="build/tiny")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--qwen05-shape", action="store_true",
                    help="instead, write a random model with Qwen2.5-0.5B shapes (about 1 GB)")
    args = ap.parse_args()
    if args.qwen05_shape:
        print(f"wrote {make_qwen05_shape(args.out_dir, args.seed)}")
        return 0
    for d in make_all(args.out_dir, args.seed):
        print(f"wrote {d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
