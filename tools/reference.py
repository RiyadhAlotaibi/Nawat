# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
"""Pure-NumPy reference forward pass for Llama and Qwen2 models.

It processes the whole sequence at once with a causal mask (no KV cache), in
float64, so it is an independent check of the C++ engine. Weights can come
straight from a Hugging Face directory or from a .nawat file (dequantized).

    python tools/reference.py path/to/hf_dir --tokens 1,2,3
    python tools/reference.py model.nawat --tokens 1,2,3
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hf_io  # noqa: E402
import nawat_format as nf  # noqa: E402
from convert import LAYER_MAP, hyperparameters  # noqa: E402


def load_weights(path):
    """Return (hp, weights) with nawat tensor names and float64 arrays."""
    if path.endswith(".nawat"):
        hp, w = nf.load_dequantized(path)
        _, raw, _ = nf.read_nawat(path)
        hp["tied"] = bool(hp["flags"] & nf.FLAG_TIED_EMBEDDINGS)
        hp["quantized"] = {name for name, (dtype, _, _) in raw.items() if dtype != nf.DT_F32}
        return hp, {k: v.astype(np.float64) for k, v in w.items()}
    config, tensors = hf_io.load_hf_dir(path)
    hp = hyperparameters(config, hf_io.load_generation_config(path), nf.DT_F32, 0)
    w = {"tok_embeddings": tensors["model.embed_tokens.weight"], "norm": tensors["model.norm.weight"]}
    for i in range(hp["n_layers"]):
        for hf_name, short in LAYER_MAP:
            full = f"model.layers.{i}.{hf_name}"
            if full in tensors:
                w[f"layers.{i}.{short}"] = tensors[full]
    hp["tied"] = bool(config.get("tie_word_embeddings", False)) or "lm_head.weight" not in tensors
    hp["quantized"] = set()
    if not hp["tied"]:
        w["output"] = tensors["lm_head.weight"]
    return hp, {k: v.astype(np.float64) for k, v in w.items()}


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, positions, theta):
    """x: [seq, heads, head_dim]; Hugging Face rotate_half convention."""
    hd = x.shape[-1]
    half = hd // 2
    inv_freq = theta ** (-np.arange(0, half, dtype=np.float64) * 2.0 / hd)
    ang = positions[:, None].astype(np.float64) * inv_freq[None, :]
    cos = np.cos(ang)[:, None, :]
    sin = np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


def quantize_activations(x, group):
    """Round-trip activations through int8 exactly as the engine does
    (float32 math, one scale per group of `group` values)."""
    x32 = x.astype(np.float32).reshape(x.shape[0], -1, group)
    d = (np.abs(x32).max(axis=-1, keepdims=True) / np.float32(127.0)).astype(np.float32)
    inv = np.where(d > 0, np.float32(1.0) / np.where(d > 0, d, np.float32(1.0)), np.float32(0.0))
    q = np.clip(np.rint(x32 * inv.astype(np.float32)), -127, 127)
    return (q.astype(np.float64) * d.astype(np.float64)).reshape(x.shape)


def forward(hp, w, tokens, simulate_int8=False):
    """Return logits [len(tokens), vocab] for the full causal sequence.

    With simulate_int8, the inputs of quantized matrices are also rounded to
    int8 groups, reproducing the engine's integer dot products exactly up to
    float rounding. Without it, activations stay in float64.
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    quantized = hp.get("quantized", set()) if simulate_int8 else set()

    def mm(x, name):
        if name in quantized:
            x = quantize_activations(x, hp["group_size"])
        return x @ w[name].T

    n = len(tokens)
    nh, nkv, hd = hp["n_heads"], hp["n_kv_heads"], hp["head_dim"]
    eps, theta = hp["norm_eps"], hp["rope_theta"]
    pos = np.arange(n)
    x = w["tok_embeddings"][tokens]
    mask = np.triu(np.full((n, n), -np.inf), k=1)
    for i in range(hp["n_layers"]):
        p = f"layers.{i}."
        h = rmsnorm(x, w[p + "attn_norm"], eps)
        q = mm(h, p + "wq")
        k = mm(h, p + "wk")
        v = mm(h, p + "wv")
        if p + "bq" in w:
            q = q + w[p + "bq"]
            k = k + w[p + "bk"]
            v = v + w[p + "bv"]
        q = rope(q.reshape(n, nh, hd), pos, theta)
        k = rope(k.reshape(n, nkv, hd), pos, theta)
        v = v.reshape(n, nkv, hd)
        rep = nh // nkv
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        att = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(hd) + mask
        att = np.exp(att - att.max(axis=-1, keepdims=True))
        att /= att.sum(axis=-1, keepdims=True)
        o = np.einsum("hqk,khd->qhd", att, v).reshape(n, nh * hd)
        x = x + mm(o, p + "wo")
        h = rmsnorm(x, w[p + "ffn_norm"], eps)
        x = x + mm(silu(mm(h, p + "w1")) * mm(h, p + "w3"), p + "w2")
    x = rmsnorm(x, w["norm"], eps)
    return mm(x, "tok_embeddings" if hp["tied"] else "output")


def main():
    ap = argparse.ArgumentParser(description="NumPy reference forward pass")
    ap.add_argument("model", help="Hugging Face directory or .nawat file")
    ap.add_argument("--tokens", required=True, help="comma separated token ids")
    ap.add_argument("--out", help="write float32 logits [n, vocab] to this file")
    args = ap.parse_args()
    hp, w = load_weights(args.model)
    toks = [int(t) for t in args.tokens.split(",")]
    logits = forward(hp, w, toks)
    if args.out:
        logits.astype("<f4").tofile(args.out)
    for i, row in enumerate(logits):
        top = np.argsort(-row)[:5]
        print(json.dumps({"pos": i, "top5": top.tolist(), "max": float(row.max())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
