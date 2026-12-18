# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
"""Convert a Hugging Face model directory into a single .nawat file.

    python tools/convert.py path/to/Qwen2.5-0.5B-Instruct -o qwen.nawat --type q8

Supported: Llama-style (LlamaForCausalLM, e.g. SmolLM2) and Qwen2/Qwen2.5
(Qwen2ForCausalLM). Weights are read from *.safetensors with NumPy only
(F32, F16 and BF16), and the byte-level BPE tokenizer from tokenizer.json is
embedded in the output file.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hf_io  # noqa: E402
import nawat_format as nf  # noqa: E402

LAYER_MAP = [
    ("input_layernorm.weight", "attn_norm"),
    ("self_attn.q_proj.weight", "wq"),
    ("self_attn.q_proj.bias", "bq"),
    ("self_attn.k_proj.weight", "wk"),
    ("self_attn.k_proj.bias", "bk"),
    ("self_attn.v_proj.weight", "wv"),
    ("self_attn.v_proj.bias", "bv"),
    ("self_attn.o_proj.weight", "wo"),
    ("post_attention_layernorm.weight", "ffn_norm"),
    ("mlp.gate_proj.weight", "w1"),
    ("mlp.down_proj.weight", "w2"),
    ("mlp.up_proj.weight", "w3"),
]


def hyperparameters(config, gen_config, weight_type, group):
    mt = config.get("model_type", "")
    if mt == "qwen2":
        arch = nf.ARCH_QWEN2
    elif mt in ("llama", "mistral"):
        arch = nf.ARCH_LLAMA
        if config.get("sliding_window"):
            print("warning: sliding-window attention is ignored", file=sys.stderr)
    else:
        raise ValueError(f"unsupported model_type {mt!r} (expected llama or qwen2)")
    scaling = config.get("rope_scaling")
    if scaling and scaling.get("rope_type", scaling.get("type")) not in (None, "default"):
        raise ValueError(f"rope_scaling {scaling} is not supported")
    if config.get("hidden_act", "silu") != "silu":
        raise ValueError("only SiLU (SwiGLU) MLPs are supported")

    dim = config["hidden_size"]
    n_heads = config["num_attention_heads"]
    head_dim = config.get("head_dim") or dim // n_heads

    def first_id(v):
        if isinstance(v, list):
            return v[0] if v else -1
        return -1 if v is None else v

    eos = first_id(gen_config.get("eos_token_id", config.get("eos_token_id")))
    bos = first_id(config.get("bos_token_id"))
    return {
        "arch": arch,
        "weight_type": weight_type,
        "group_size": group,
        "dim": dim,
        "hidden_dim": config["intermediate_size"],
        "n_layers": config["num_hidden_layers"],
        "n_heads": n_heads,
        "n_kv_heads": config.get("num_key_value_heads", n_heads),
        "head_dim": head_dim,
        "vocab_size": config["vocab_size"],
        "max_seq_len": config.get("max_position_embeddings", 2048),
        "rope_theta": float(config.get("rope_theta", 10000.0)),
        "norm_eps": float(config.get("rms_norm_eps", 1e-6)),
        "bos_id": bos,
        "eos_id": eos,
        "flags": 0,
    }


def collect_tensors(config, tensors, hp, weight_type, group, log):
    """Yield (nawat name, float32 array, dtype) in file order."""
    tied = bool(config.get("tie_word_embeddings", False)) or "lm_head.weight" not in tensors

    def pick(arr):
        if arr.ndim == 2 and weight_type != nf.DT_F32:
            if arr.shape[1] % group == 0 and arr.shape[1] % 32 == 0:
                return weight_type
            log(f"  note: {arr.shape} not divisible by group {group}, kept as f32")
        return nf.DT_F32

    emb = tensors["model.embed_tokens.weight"]
    yield "tok_embeddings", emb, pick(emb)
    for i in range(hp["n_layers"]):
        prefix = f"model.layers.{i}."
        for hf_name, short in LAYER_MAP:
            full = prefix + hf_name
            if full not in tensors:
                if short.startswith("b"):
                    continue
                raise KeyError(f"missing tensor {full}")
            if short == "bq":
                hp["flags"] |= nf.FLAG_QKV_BIAS
            arr = tensors[full]
            yield f"layers.{i}.{short}", arr, pick(arr)
    yield "norm", tensors["model.norm.weight"], nf.DT_F32
    if tied:
        hp["flags"] |= nf.FLAG_TIED_EMBEDDINGS
    else:
        out = tensors["lm_head.weight"]
        yield "output", out, pick(out)


def convert(model_dir, out_path, type_name="q8", group=64, quiet=False):
    def log(msg):
        if not quiet:
            print(msg)

    weight_type = nf.DTYPE_BY_NAME[type_name]
    if weight_type == nf.DT_Q4 and group % 32:
        raise ValueError("q4 needs a group size that is a multiple of 32")
    if weight_type == nf.DT_Q8 and group % 32:
        raise ValueError("q8 needs a group size that is a multiple of 32")
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    with open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8") as f:
        tj = json.load(f)
    gen = hf_io.load_generation_config(model_dir)
    hp = hyperparameters(config, gen, weight_type, group)
    hp["name"] = os.path.basename(os.path.normpath(model_dir))
    tensors = hf_io.LazyTensors(model_dir)

    t0 = time.time()
    log(f"converting {model_dir} -> {out_path} ({type_name}, group {group})")
    tok_blob = nf.build_tokenizer_blob(tj)
    if weight_type == nf.DT_F32:
        hp["group_size"] = 0
    stream = collect_tensors(config, tensors, hp, weight_type, group, log)
    table = nf.write_nawat(out_path, hp, stream, tok_blob)
    size = os.path.getsize(out_path)
    n_params = sum(int(np.prod(shape)) for _, _, shape, _, _ in table)
    log(
        f"done: {len(table)} tensors, {n_params / 1e6:.2f}M params, "
        f"{size / 2**20:.1f} MiB in {time.time() - t0:.1f}s"
    )
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Convert a Hugging Face model to .nawat")
    ap.add_argument("model_dir", help="directory with config.json, tokenizer.json, *.safetensors")
    ap.add_argument("-o", "--output", required=True, help="output .nawat path")
    ap.add_argument("-t", "--type", default="q8", choices=["f32", "q8", "q4"], help="weight type")
    ap.add_argument("-g", "--group", type=int, default=None, help="quantization group size")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()
    group = args.group or (32 if args.type == "q4" else 64)
    try:
        convert(args.model_dir, args.output, args.type, group, args.quiet)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
