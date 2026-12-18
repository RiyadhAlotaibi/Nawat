# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
"""End-to-end tests: the C++ engine against the Python/NumPy reference.

    python tests/run_tests.py --nawat build/nawat [--work-dir build/test-work]

Steps:
  1. build tiny random models in Hugging Face layout (tools/make_tiny.py)
  2. convert them to .nawat as f32, q8 and q4, and check the round trip
  3. compare engine logits with tools/reference.py over several positions,
     with different prefill chunkings (exercises the KV cache)
  4. compare tokenization with tools/ref_tokenizer.py and, if installed,
     the Hugging Face `tokenizers` library
  5. check seeded sampling, greedy decoding and the CLI commands

Needs numpy and regex (pip install numpy regex; tokenizers is optional).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import unicodedata

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import convert  # noqa: E402
import hf_io  # noqa: E402
import make_tiny  # noqa: E402
import nawat_format as nf  # noqa: E402
import reference  # noqa: E402
from ref_tokenizer import RefTokenizer  # noqa: E402

try:
    import tokenizers as hf_tokenizers
except ImportError:  # optional
    hf_tokenizers = None

MODELS = ["tiny-llama", "tiny-qwen", "tiny-llama3"]
TYPES = [("f32", 0), ("q8", 32), ("q8", 64), ("q4", 32)]

# Relative tolerances, measured against max |logit| of the reference.
TOL_F32 = 1e-5
TOL_QUANT = 0.05

TEXTS = [
    "Hello world! This is a test.",
    "It's 2026, isn't it? We'LL SEE what they've DONE and I'd say I'm fine.",
    "Numbers: 1234567890, 3.14159, -42, 1e10 and 007.",
    "    indented\n\n\n\ttabbed\r\nwindows line\r\n  trailing spaces   ",
    "def f(x):\n    return x * 2  # comment\n",
    "https://github.com/RiyadhAlotaibi?tab=repositories&q=nawat",
    "مرحبا بالعالم، هذا محرك استدلال صغير مكتوب من الصفر.",
    "الرياض هي عاصمة المملكة العربية السعودية؟ نعم!",
    "كم عمرك؟ عمري ٢٥ سنة، ونحن في عام 2026.",
    "مُحَمَّد يكتب الشِّعر في المساء.",
    "Mixed text: مرحبا Hello العالم World 123 ٤٥٦ (قوسين) [brackets] «اقتباس»",
    "<|im_start|>user\nما هي عاصمة السعودية؟<|im_end|>\n<|im_start|>assistant\n",
    "<|begin_of_text|>Hello<|eot_id|> and <|endoftext|> markers",
    "a  b   c    d e　f",
    "",
    "x",
    "\n",
    "ﷺ ﻻ ـــــ تطويل",
]


class Runner:
    def __init__(self):
        self.passed = 0
        self.failed = []
        self.notes = {}

    def check(self, name, fn):
        t0 = time.time()
        try:
            detail = fn()
            self.passed += 1
            extra = f" ({detail})" if detail else ""
            print(f"  [PASS] {name}{extra}  {time.time() - t0:.2f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            self.failed.append(name)
            print(f"  [FAIL] {name}: {e}", flush=True)
            if not isinstance(e, AssertionError):
                traceback.print_exc()


def run_cli(nawat, *args, ok=True):
    proc = subprocess.run([nawat, *args], capture_output=True, env={**os.environ, "NO_COLOR": "1"})
    if ok and proc.returncode != 0:
        raise AssertionError(f"nawat {' '.join(args)} failed ({proc.returncode}): "
                             f"{proc.stderr.decode('utf-8', 'replace')}")
    return proc


def engine_logits(nawat, model, tokens, chunks=None, backend=None, threads=None):
    out = model + ".logits.bin"
    args = ["logits", model, "--tokens", ",".join(map(str, tokens)), "--out", out]
    if chunks:
        args += ["--chunks", ",".join(map(str, chunks))]
    if backend:
        args += ["--backend", backend]
    if threads:
        args += ["--threads", str(threads)]
    run_cli(nawat, *args)
    data = np.fromfile(out, dtype="<f4")
    os.remove(out)
    return data.reshape(len(tokens), -1)


def rel_err(a, b):
    return float(np.abs(a - b).max() / max(1.0, float(np.abs(b).max())))


def cosine(a, b):
    a = a.reshape(len(a), -1)
    b = b.reshape(len(b), -1)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return float((num / den).min())


def hf_encode(path, text):
    tok = hf_tokenizers.Tokenizer.from_file(path)
    if hasattr(tok, "encode"):
        return tok.encode(text, add_special_tokens=False).ids
    return tok.compile().encode(text, add_special_tokens=False).ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nawat", required=True, help="path to the nawat executable")
    ap.add_argument("--work-dir", default=os.path.join(ROOT, "build", "test-work"))
    args = ap.parse_args()
    nawat = os.path.abspath(args.nawat)
    work = os.path.abspath(args.work_dir)
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    r = Runner()
    t_start = time.time()

    print("nawat end-to-end tests")
    def shown(path):
        try:
            return os.path.relpath(path, ROOT)
        except ValueError:  # different drive on Windows
            return path

    print(f"  engine    {shown(nawat)}")
    print(f"  work dir  {shown(work)}")
    print(f"  hf tokenizers library: {'yes' if hf_tokenizers else 'not installed (skipped)'}\n")

    # 1. tiny models ---------------------------------------------------------
    print("models")
    hf_dirs = {}

    def build_models():
        for d in make_tiny.make_all(os.path.join(work, "hf")):
            hf_dirs[os.path.basename(d)] = d
        return ", ".join(sorted(hf_dirs))

    r.check("make_tiny", build_models)

    # 2. conversion -----------------------------------------------------------
    print("\nconverter")
    files = {}
    for m in MODELS:
        for t, g in TYPES:
            key = f"{m}-{t}" + (f"-g{g}" if g else "")
            path = os.path.join(work, key + ".nawat")
            files[(m, t, g)] = path

            def do_convert(m=m, t=t, g=g, path=path):
                convert.convert(hf_dirs[m], path, t, g or 64, quiet=True)
                return f"{os.path.getsize(path) / 1024:.0f} KiB"

            r.check(f"convert {key}", do_convert)

    def roundtrip(m, t, g):
        path = files[(m, t, g)]
        config, tensors = hf_io.load_hf_dir(hf_dirs[m])
        hp, raw, tok_blob = nf.read_nawat(path)
        assert hp["dim"] == config["hidden_size"] and hp["n_layers"] == config["num_hidden_layers"]
        assert hp["n_kv_heads"] == config["num_key_value_heads"]
        assert hp["vocab_size"] == config["vocab_size"]
        assert abs(hp["rope_theta"] - config["rope_theta"]) < 1e-3 * config["rope_theta"]
        assert bool(hp["flags"] & nf.FLAG_TIED_EMBEDDINGS) == config["tie_word_embeddings"]
        _, deq = nf.load_dequantized(path)
        names = {"tok_embeddings": "model.embed_tokens.weight", "norm": "model.norm.weight"}
        for i in range(config["num_hidden_layers"]):
            for hf_name, short in convert.LAYER_MAP:
                names[f"layers.{i}.{short}"] = f"model.layers.{i}.{hf_name}"
        if not config["tie_word_embeddings"]:
            names["output"] = "lm_head.weight"
        names = {k: v for k, v in names.items() if v in tensors}
        assert set(names) == set(deq), f"tensor sets differ: {set(names) ^ set(deq)}"
        worst = 0.0
        for ours, theirs in names.items():
            a, b = deq[ours], tensors[theirs]
            assert a.shape == b.shape, ours
            dtype = raw[ours][0]
            if dtype == nf.DT_F32:
                assert np.array_equal(a, b), f"{ours} differs"
            else:
                levels = 127.0 if dtype == nf.DT_Q8 else 7.0
                rows, cols = b.shape
                amax = np.abs(b.reshape(rows, cols // g, g)).max(axis=2, keepdims=True)
                bound = (amax / levels * 0.5001 + 1e-7).repeat(g, axis=2).reshape(rows, cols)
                assert np.all(np.abs(a - b) <= bound), f"{ours} exceeds the quantization bound"
                worst = max(worst, float(np.abs(a - b).max()))
        tok = nf.parse_tokenizer_blob(tok_blob)
        with open(os.path.join(hf_dirs[m], "tokenizer.json"), encoding="utf-8") as f:
            tj = json.load(f)
        dec = {c: b for b, c in nf.bytes_to_unicode().items()}
        for s, i in tj["model"]["vocab"].items():
            assert tok["pieces"][i] == bytes(dec[ch] for ch in s)
        assert len(tok["merges"]) == len(tj["model"]["merges"])
        return f"{len(deq)} tensors" + (f", max quant error {worst:.3g}" if worst else ", bit exact")

    for (m, t, g) in files:
        r.check(f"roundtrip {os.path.basename(files[(m, t, g)])}", lambda m=m, t=t, g=g: roundtrip(m, t, g))

    # 3. logits against the NumPy reference -------------------------------------
    print("\nforward pass vs NumPy reference")
    rng = np.random.default_rng(2026)
    worst = {"f32": 0.0, "q8": 0.0, "q4": 0.0}  # max abs logit error
    worst_rel = {"f32": 0.0, "q8": 0.0, "q4": 0.0}  # relative to max |logit|
    for m in MODELS:
        hp_hf, w_hf = reference.load_weights(hf_dirs[m])
        n_tok = min(hp_hf["vocab_size"], 600)
        tokens = rng.integers(0, n_tok, 14).tolist()
        ref_hf = reference.forward(hp_hf, w_hf, tokens)
        for t, g in TYPES:
            path = files[(m, t, g)]
            name = os.path.basename(path)

            def logits_test(path=path, t=t, tokens=tokens, ref_hf=ref_hf):
                got = engine_logits(nawat, path, tokens, chunks=[5, 1, 1, 4, 3])
                if t == "f32":
                    e = rel_err(got, ref_hf)
                    assert e < TOL_F32, f"relative error {e:.2e} > {TOL_F32}"
                    worst["f32"] = max(worst["f32"], float(np.abs(got - ref_hf).max()))
                    worst_rel["f32"] = max(worst_rel["f32"], e)
                    return f"max abs err {np.abs(got - ref_hf).max():.2e}, rel {e:.1e}"
                hq, wq = reference.load_weights(path)
                ref_q = reference.forward(hq, wq, tokens, simulate_int8=True)
                e = rel_err(got, ref_q)
                c = cosine(got, ref_q)
                assert e < TOL_QUANT and c > 0.999, f"relative error {e:.2e}, cosine {c:.5f}"
                worst[t] = max(worst[t], float(np.abs(got - ref_q).max()))
                worst_rel[t] = max(worst_rel[t], e)
                e_hf = rel_err(got, ref_hf)
                return (f"vs int8 reference: max abs {np.abs(got - ref_q).max():.2e}, rel {e:.1e}; "
                        f"vs f32 model: rel {e_hf:.1e}")

            r.check(f"logits {name}", logits_test)

        f32_path = files[(m, "f32", 0)]
        q8_path = files[(m, "q8", 32)]

        def chunking(path=q8_path, tokens=tokens):
            a = engine_logits(nawat, path, tokens, chunks=[len(tokens)])
            b = engine_logits(nawat, path, tokens, chunks=[1] * len(tokens))
            c = engine_logits(nawat, path, tokens, chunks=[3, 7, 4])
            e = max(rel_err(a, b), rel_err(a, c))
            assert e < 1e-5, f"batched vs incremental differ by {e:.2e}"
            return f"rel diff {e:.1e}"

        r.check(f"kv cache: batched == incremental ({m})", chunking)

        def backends(f32_path=f32_path, q8_path=q8_path, tokens=tokens):
            probe = run_cli(nawat, "info", f32_path).stdout.decode("utf-8", "replace")
            if "avx2 available" not in probe:
                return "skipped, no AVX2 on this CPU"
            errs = []
            for p in (f32_path, q8_path, files[(m, "q4", 32)]):
                a = engine_logits(nawat, p, tokens, backend="avx2")
                b = engine_logits(nawat, p, tokens, backend="scalar")
                errs.append(rel_err(a, b))
            assert max(errs) < 1e-5, f"avx2 vs scalar differ: {errs}"
            return "f32/q8/q4 rel diff " + "/".join(f"{e:.1e}" for e in errs)

        r.check(f"avx2 == scalar end to end ({m})", backends)

        def threads(path=q8_path, tokens=tokens):
            a = engine_logits(nawat, path, tokens, threads=1)
            b = engine_logits(nawat, path, tokens, threads=4)
            assert np.array_equal(a, b), "results depend on the thread count"
            return "bit identical"

        r.check(f"1 thread == 4 threads ({m})", threads)

    # 4. tokenizer -------------------------------------------------------------
    print("\ntokenizer vs reference")
    texts = [unicodedata.normalize("NFC", t) for t in TEXTS]
    for m in MODELS:
        tj_path = os.path.join(hf_dirs[m], "tokenizer.json")
        ref = RefTokenizer(tj_path)
        model = files[(m, "f32", 0)]

        def tok_test(ref=ref, model=model, tj_path=tj_path, special=True):
            n_ids = 0
            for i, text in enumerate(texts):
                src = os.path.join(work, f"text{i}.txt")
                dst = os.path.join(work, f"text{i}.json")
                with open(src, "wb") as f:
                    f.write(text.encode("utf-8"))
                extra = [] if special else ["--no-special"]
                run_cli(nawat, "tokenize", model, "-f", src, "--out", dst, *extra)
                with open(dst, encoding="utf-8") as f:
                    got = json.load(f)
                want = ref.encode(text, allow_special=special)
                assert got["ids"] == want, f"text {i} {text!r}: engine {got['ids']} != reference {want}"
                if hf_tokenizers is not None and special:
                    hf = hf_encode(tj_path, text)
                    assert hf == want, f"text {i}: reference {want} != tokenizers {hf}"
                assert got["decoded"] == text, f"text {i} does not round-trip: {got['decoded']!r}"
                n_ids += len(want)
            src = "reference" + (" and HF tokenizers" if hf_tokenizers is not None and special else "")
            return f"{len(texts)} texts, {n_ids} tokens identical to {src}, round trip ok"

        r.check(f"encode/decode ({m}, {nf.PRETOK_NAMES[ref.mode]} rules)", tok_test)
        r.check(f"encode without special parsing ({m})", lambda f=tok_test: f(special=False))

    # 5. sampling and CLI -------------------------------------------------------
    print("\nsampling and CLI")
    qwen = files[("tiny-qwen", "f32", 0)]
    gen_args = ["run", qwen, "-p", "Hello مرحبا", "-n", "24", "--quiet", "--top-k", "20"]

    def seeded():
        hot = ["--temp", "1.5", "--top-k", "0", "--top-p", "1"]
        a = run_cli(nawat, *gen_args, *hot, "--seed", "7").stdout
        b = run_cli(nawat, *gen_args, *hot, "--seed", "7").stdout
        c = run_cli(nawat, *gen_args, *hot, "--seed", "8").stdout
        assert a == b, "same seed gave different text"
        assert a != c, "different seeds gave the same text"
        return f"{len(a)} bytes reproduced"

    r.check("seeded sampling is deterministic", seeded)

    def greedy_matches_reference():
        ref = RefTokenizer(os.path.join(hf_dirs["tiny-qwen"], "tokenizer.json"))
        hp, w = reference.load_weights(hf_dirs["tiny-qwen"])
        ids = ref.encode("Hello مرحبا")
        n_valid = min(hp["vocab_size"], len(ref.vocab) + len(ref.added))
        stops = {ref.added["<|im_end|>"], ref.added["<|endoftext|>"]}
        gen = []
        for _ in range(24):
            nxt = int(np.argmax(reference.forward(hp, w, ids + gen)[-1][:n_valid]))
            if nxt in stops:
                break
            gen.append(nxt)
        want = ref.decode_bytes(gen, skip_special=True).replace(b"\r\n", b"\n")
        got = run_cli(nawat, *gen_args, "--temp", "0", "--repeat-penalty", "1").stdout
        got = got.replace(b"\r\n", b"\n")
        assert got == want + b"\n", f"engine {got!r} != reference {want!r}"
        return f"{len(gen)} greedy tokens identical"

    r.check("greedy decoding matches reference", greedy_matches_reference)

    def cli_commands():
        info = run_cli(nawat, "info", qwen).stdout.decode("utf-8", "replace")
        assert "qwen2" in info and "tied" in info
        bench = run_cli(nawat, "bench", files[("tiny-qwen", "q8", 32)], "--prompt-len", "16", "--gen-len", "8",
                        "--reps", "1", "--threads", "1,2").stdout.decode("utf-8", "replace")
        assert "prefill" in bench and "decode" in bench
        chat = run_cli(nawat, "run", qwen, "--chat", "-p", "ما هي عاصمة السعودية؟", "-n", "8").stdout
        assert b"tok/s" in chat
        assert run_cli(nawat, "nonsense", ok=False).returncode == 2
        assert run_cli(nawat, "info", os.path.join(work, "missing.nawat"), ok=False).returncode == 1
        bad = os.path.join(work, "truncated.nawat")
        with open(qwen, "rb") as f:
            data = f.read()
        with open(bad, "wb") as f:
            f.write(data[: len(data) // 2])
        p = run_cli(nawat, "info", bad, ok=False)
        assert p.returncode == 1 and b"error" in p.stderr
        return "info, bench, run --chat, error paths"

    r.check("cli commands", cli_commands)

    # summary -----------------------------------------------------------------
    total = r.passed + len(r.failed)
    print("\nworst logit error vs reference (absolute / relative to max |logit|):")
    for t in ("f32", "q8", "q4"):
        print(f"  {t:4s} {worst[t]:.2e} / {worst_rel[t]:.1e}")
    print(f"{r.passed}/{total} passed in {time.time() - t_start:.1f}s")
    if r.failed:
        print("failed: " + ", ".join(r.failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
