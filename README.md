<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:040705,55:0F3B2C,100:C8F58A&height=210&section=header&text=Nawat&fontSize=66&fontColor=C8F58A&fontAlignY=36&desc=A%20from-scratch%20LLM%20inference%20engine%20in%20modern%20C%2B%2B&descSize=16&descAlignY=58" alt="Nawat" width="100%" />

<p>
  <a href="https://github.com/RiyadhAlotaibi/Nawat/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/RiyadhAlotaibi/Nawat/ci.yml?branch=main&label=ci&color=C8F58A&labelColor=0C120E&style=flat-square" alt="CI" /></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="C++20" />
  <img src="https://img.shields.io/badge/dependencies-none-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="No dependencies" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="AVX2 and FMA" />
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="Windows and Linux" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-C8F58A?color=C8F58A&labelColor=0C120E&style=flat-square" alt="MIT license" /></a>
</p>

</div>

**Nawat** (Arabic نواة, "core" or "kernel") runs Llama-family language models on the CPU with nothing but standard C++20: no PyTorch, no ggml, no BLAS, no third-party code at all. It reads Hugging Face checkpoints through a small NumPy converter, runs the full transformer forward pass with hand-written AVX2 kernels and int8/int4 quantization, and speaks Arabic out of the box with Qwen2.5. Every number it produces is checked against an independent NumPy reference.

<p align="center">
  <img src="docs/chat.jpg" width="94%" alt="Nawat answering in Arabic with the real Qwen2.5-0.5B-Instruct weights"/>
</p>

<p align="center">
  <img src="docs/tests.jpg" width="94%" alt="Nawat end-to-end tests against a NumPy reference"/>
</p>

<p align="center">
  <img src="docs/bench.jpg" width="70%" alt="nawat bench on the real Qwen2.5-0.5B-Instruct weights"/>
</p>

## What and why

Most people meet large language models through an API or a framework that hides the interesting part. Nawat is the opposite: about 2,900 lines of readable C++ (including the generated Unicode tables) in which every step of inference is visible, from the bytes of the model file to the sampled token.

- **Understand every line.** Tokenizer, embedding lookup, RMSNorm, rotary embeddings, grouped-query attention with a KV cache, the SwiGLU MLP, quantized matrix multiplication and sampling are each a short function you can read in one sitting.
- **Runs offline.** One self-contained binary and one model file. Nothing is downloaded at run time and nothing leaves the machine.
- **Arabic-capable models.** The flagship target is Qwen2.5-0.5B-Instruct, a small model that handles Arabic well. The tokenizer reproduces Hugging Face's byte-level BPE exactly, including Unicode letter and digit classes, so Arabic text, Arabic-Indic digits and mixed Arabic and English round-trip byte for byte.

## Features

- **Architectures:** Llama style (SmolLM2, Llama 3 without rope scaling) and Qwen2/Qwen2.5 (q/k/v biases, grouped-query attention, rope theta 1e6, tied embeddings).
- **Weights:** f32, int8 group-wise (`q8`) and 4-bit group-wise (`q4`), with per-group float scales.
- **Kernels:** AVX2 + FMA float and integer dot products, compiled in a separate unit and picked at run time through CPUID, with a portable scalar fallback in the same binary.
- **Threads:** a small fork-join pool splits matrix rows and attention heads across cores; results are bit-identical for any thread count.
- **Batched prefill:** the prompt is processed 32 tokens at a time, so each weight row is read once per batch instead of once per token.
- **Memory-mapped model file:** weights are used in place from the mapping, no copies at load time.
- **Tokenizer:** byte-level BPE compatible with `tokenizer.json` (GPT-2, SmolLM2, Qwen2 and Llama 3 pre-tokenization rules), special tokens such as `<|im_start|>`, streaming UTF-8 output.
- **Sampling:** greedy, temperature, top-k, top-p, repetition penalty and a seeded PCG32 generator, so the same seed gives the same text on every platform.
- **CLI:** `run`, `chat` (ChatML template), `bench`, `info`, in a green terminal theme with a stats line after every generation.
- **Tests:** 66 automated tests (C++ unit tests plus an end-to-end Python suite), and a GitHub Actions workflow that builds and tests on Linux (GCC) and Windows (MSVC).

## Quick start

**1. Build** (CMake 3.20+, any C++20 compiler: GCC, Clang or MSVC)

```bash
git clone https://github.com/RiyadhAlotaibi/Nawat.git
cd Nawat
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

The binary is `build/nawat` (or `build\Release\nawat.exe` with the Visual Studio generator).

**2. Get a model.** The scripts download Qwen2.5-0.5B-Instruct (about 1 GB) from Hugging Face and convert it. They need Python 3 with NumPy.

```bash
pip install numpy
./scripts/get-model.sh                 # Linux and macOS
.\scripts\get-model.ps1                # Windows PowerShell
```

If PowerShell blocks the script, run it as `powershell -ExecutionPolicy Bypass -File scripts\get-model.ps1`.

This writes `models/qwen2.5-0.5b-instruct-q8.nawat`. Pass a type to get another encoding, for example `./scripts/get-model.sh Qwen/Qwen2.5-0.5B-Instruct q4`.

**3. Run it**

```bash
./build/nawat run models/qwen2.5-0.5b-instruct-q8.nawat --chat -p "اكتب فقرة قصيرة عن مدينة الرياض"
./build/nawat chat models/qwen2.5-0.5b-instruct-q8.nawat
./build/nawat bench models/qwen2.5-0.5b-instruct-q8.nawat
```

To convert any other supported checkpoint by hand:

```bash
python tools/convert.py path/to/hf-model-dir -o model.nawat --type q8
```

## CLI usage

```
nawat <command> <model.nawat> [options]
```

| Command | What it does |
| --- | --- |
| `run` | Generate text from `-p PROMPT` or `-f FILE`. Add `--chat` to wrap the prompt in the ChatML template of instruct models. |
| `chat` | Interactive multi-turn chat with a persistent KV cache. `/reset` clears the conversation, `/exit` quits. |
| `bench` | Prefill and decode speed in tokens per second, mean and standard deviation over several runs. |
| `info` | Architecture, shapes, quantization, tokenizer and the CPU backend in use. |
| `tokenize` | Token ids and the decoded text as JSON (used by the tests). |
| `logits` | Raw logits for a list of token ids, with a chosen prefill chunking (used by the tests). |

| Option | Default | Meaning |
| --- | --- | --- |
| `-p, --prompt TEXT` | | Prompt text (UTF-8, Arabic works on every platform) |
| `-f, --file PATH` | | Read the prompt from a file |
| `-n, --n-predict N` | 256 | Maximum tokens to generate |
| `--chat` | off | Apply the chat template in `run` |
| `--system TEXT` | "You are a helpful assistant." | System prompt for chat templates |
| `--temp T` | 0.7 | Temperature, `0` means greedy decoding |
| `--top-p P` | 0.9 | Nucleus sampling threshold, `1` disables |
| `--top-k K` | 40 | Keep the K most likely tokens, `0` disables |
| `--repeat-penalty R` | 1.1 | Penalty for recently used tokens, `1` disables |
| `--repeat-last-n N` | 64 | How many recent tokens the penalty looks at |
| `-s, --seed S` | time | Random seed, printed in the stats line |
| `-t, --threads N` | physical cores | Worker threads (`bench` also accepts a list such as `1,2,4,8`) |
| `-c, --ctx N` | 2048 (chat 4096) | Context length, capped by the model |
| `--backend NAME` | auto | `auto`, `avx2` or `scalar` (also `NAWAT_BACKEND=scalar`) |
| `-q, --quiet` | off | Print only the generated text |
| `--no-color` | off | Plain output (also honoured: `NO_COLOR=1`) |
| `--prompt-len N`, `--gen-len N`, `--reps N` | 128, 64, 3 | Benchmark sizes |

## How it works

```
  text ──> tokenizer (byte-level BPE) ──> token ids
                                              │
                                              v
                         embedding row (dequantized from the mapped file)
                                              │
        ┌─────────────────────────── repeated for every layer ───────────────────────────┐
        │  RMSNorm ──> Q, K, V projections (+ bias for Qwen2)                              │
        │  RoPE on Q and K ──> append K, V to the KV cache                                 │
        │  grouped-query attention over all cached positions (causal softmax)              │
        │  output projection ──> residual add                                              │
        │  RMSNorm ──> SwiGLU MLP: down( SiLU(gate(x)) * up(x) ) ──> residual add          │
        └──────────────────────────────────────────────────────────────────────────────────┘
                                              │
                                              v
                 final RMSNorm ──> output head (tied to the embeddings) ──> logits
                                              │
                                              v
        sampler: repetition penalty, temperature, top-k, top-p, seeded PCG32 ──> next token
```

| File | Role |
| --- | --- |
| `src/model.cpp` | Maps the `.nawat` file, validates the header and tensor table, points every weight into the mapping |
| `src/engine.cpp` | The forward pass, KV cache, RoPE tables, batched matmul driver |
| `src/kernels.cpp`, `src/kernels_avx2.cpp` | Scalar and AVX2 dot products (f32, q8, q4), activation quantization, CPUID dispatch |
| `src/threadpool.cpp` | Fork-join pool used for matmul rows and attention heads |
| `src/tokenizer.cpp` | Pre-tokenizer, BPE merge loop, special tokens, UTF-8 streaming |
| `src/sampler.cpp` | Penalty, temperature, top-k, top-p, PCG32 |
| `src/platform.cpp` | mmap and Windows file mapping, UTF-8 command line and console, timers, memory stats |
| `src/main.cpp` | The command line |
| `tools/convert.py` | Hugging Face directory to `.nawat` (safetensors parsed by hand with NumPy) |
| `tools/reference.py`, `tools/ref_tokenizer.py` | Independent NumPy forward pass and Python tokenizer used by the tests |

### The forward pass, one token at a time

For a token at position `p` with hidden state `x` (dimension `d`, 896 for Qwen2.5-0.5B):

1. **Embedding.** `x` is row `token` of the embedding matrix, dequantized to float.
2. **Attention block.** `h = x / rms(x) * g`, with `rms(x) = sqrt(mean(x^2) + eps)`. Then `q = h Wq + bq`, `k = h Wk + bk`, `v = h Wv + bv`. Qwen2.5-0.5B has 14 query heads but only 2 key/value heads of size 64, so the cache is 7 times smaller than full multi-head attention; each group of 7 query heads reads the same cached key and value.
3. **RoPE.** Each head vector is split into halves `(a, b)` and rotated by angle `p * theta^(-2i/64)`: `a' = a cos - b sin`, `b' = b cos + a sin` (the Hugging Face "rotate half" convention, theta = 1,000,000 for Qwen2).
4. **KV cache.** `k` and `v` are written to slot `p`, so earlier tokens are never recomputed.
5. **Attention.** For each head, `softmax(q . k_s / sqrt(64))` over `s = 0..p`, then the weighted sum of `v_s`, projected by `Wo` and added back to `x`.
6. **MLP.** `h = rms_norm(x)`, then `x += (SiLU(h W1) * (h W3)) W2` with `SiLU(z) = z / (1 + e^-z)` and an inner size of 4864.
7. **Logits.** After the last layer, a final RMSNorm and a product with the output head give one score per vocabulary entry (151,936 for Qwen2.5). With tied embeddings the head is the embedding matrix itself.

During prefill the same steps run for up to 32 tokens at once: every matrix row is loaded once and multiplied with all 32 activations while it sits in cache, and the causal mask comes from each token only looking at cache slots up to its own position.

### Quantization

Weights are split into groups of `G` consecutive values along each row (64 by default for q8, 32 for q4). Each group stores one float scale:

```
q8:  s = max|w_i| / 127      q_i = round(w_i / s)  in [-127, 127]     w_i ~ s * q_i
q4:  s = max|w_i| / 7        q_i = round(w_i / s)  in [-7, 7]         stored as q_i + 8 in 4 bits
```

At run time the activation vector `x` is quantized the same way to int8, so a dot product becomes integer arithmetic plus one float multiply per group:

```
w . x  ~  sum over groups g of  (s_g^w * s_g^x) * sum_{i in g} q_i^w * q_i^x
```

The inner sum is exact 32-bit integer math. On AVX2 it is 32 int8 products per instruction (`_mm256_maddubs_epi16`, with the sign of `w` moved onto `x` because that instruction needs one unsigned operand). Storage cost is 8.5 bits per weight for q8 (G = 64) and 5 bits for q4 (G = 32), compared with 32 for f32, and because decoding is limited by memory bandwidth the smaller files are also faster.

## File format

A `.nawat` file is little-endian and has four parts: a 256-byte header, the tensor data (each tensor 64-byte aligned), a tensor table and the tokenizer.

**Header**

| Offset | Type | Field |
| --- | --- | --- |
| 0 | char[4] | magic `NAWT` |
| 4 | u32 | format version (1) |
| 8 | u32 | architecture: 1 = llama, 2 = qwen2 |
| 12 | u32 | main weight type: 0 = f32, 1 = q8, 2 = q4 |
| 16 | u32 | quantization group size (0 for f32) |
| 20 | u32 x 8 | dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim, vocab_size, max_seq_len |
| 52 | f32 | rope_theta |
| 56 | f32 | rms_norm_eps |
| 60 | u32 | flags: bit 0 tied embeddings, bit 1 q/k/v bias |
| 64 | i32 x 2 | bos_id, eos_id (-1 if none) |
| 72 | u32 | number of tensors |
| 76 | u32 | reserved |
| 80 | u64 | offset of the tensor table |
| 88 | u64 | offset of the tokenizer section |
| 96 | u64 | size of the tokenizer section |
| 104 | char[64] | model name, UTF-8, zero padded |

**Tensor table entry:** `u32 name_len, name, u32 dtype, u32 ndim, u32 dims[ndim], u64 offset, u64 size`. Names are `tok_embeddings`, `layers.N.{attn_norm, wq, bq, wk, bk, wv, bv, wo, ffn_norm, w1, w2, w3}`, `norm` and `output` (only when the head is not tied). Matrices are `[out_features, in_features]`, row-major.

**Tensor data:** f32 tensors are raw floats. A quantized `[rows, cols]` tensor stores its quants (`rows * cols` int8 values for q8, `rows * cols / 2` bytes for q4), zero padding up to a multiple of 64 bytes, then `rows * cols / G` f32 scales in row-major group order. q4 packs every block of 32 values into 16 bytes: byte `j` holds value `j` in the low nibble and value `j + 16` in the high nibble, both as `q + 8`.

**Tokenizer section:** `NTOK`, then `u32 version, n_tokens, n_merges, pretokenizer (0 = gpt2, 1 = qwen2, 2 = llama3), flags, i32 bos, u32 reserved`, a 256-entry table mapping each byte to its base token, every token as `u8 kind (0 absent, 1 normal, 2 added, 3 special), u16 length, raw bytes`, and finally the merges as `u32 left, u32 right, u32 merged` in rank order. Tokens are stored as raw bytes rather than GPT-2's printable remapping, so decoding is plain concatenation.

## Testing

Correctness comes first, and it is checked against implementations that share no code with the engine. The test suite downloads no real weights: `tools/make_tiny.py` writes three tiny random models in exact Hugging Face layout (`config.json`, hand-written safetensors in f32, f16 and bf16, and a `tokenizer.json` with a real BPE vocabulary trained on English and Arabic text).

| Model | Covers |
| --- | --- |
| `tiny-llama` | Llama, untied output head, SmolLM2 tokenizer rules (GPT-2 regex, digits split) |
| `tiny-qwen` | Qwen2, q/k/v biases, tied embeddings, rope theta 1e6, padded vocabulary, ChatML tokens, bf16 source |
| `tiny-llama3` | Llama 3 regex, `ignore_merges`, BOS post-processor, single key/value head, f16 source |

`tools/reference.py` is a plain NumPy forward pass in float64 that processes the whole sequence at once with a causal mask (no KV cache), and `tools/ref_tokenizer.py` tokenizes with the `regex` module and the exact pattern from `tokenizer.json`. The suite then checks:

- **Converter round trip:** every tensor read back from the `.nawat` file equals the source (bit exact for f32, within half a quantization step for q8 and q4), and every vocabulary entry and merge survives.
- **Logits:** for 14 tokens fed in uneven prefill chunks (5, 1, 1, 4, 3) the engine matches the reference at every position. f32 must agree within 1e-5 of the logit scale; quantized models are compared with a reference that performs the same int8 activation rounding and must agree within 5%.
- **KV cache:** one 14-token batch, 14 single tokens and other chunkings give identical logits.
- **AVX2 and scalar** kernels agree end to end, and 1 thread and 4 threads give bit-identical results.
- **Tokenizer:** 18 texts (English, Arabic with diacritics and Arabic-Indic digits, mixed scripts, code, URLs, CRLF and runs of whitespace, special tokens) encode to exactly the same ids as the Python reference and the Hugging Face `tokenizers` library, and decode back to the original bytes.
- **Sampling:** a fixed seed reproduces the same text, a different seed does not, and greedy decoding matches greedy decoding with the reference.

Results on the development machine (all passing):

| Suite | Result |
| --- | --- |
| C++ unit tests (`nawat_tests`) | 11 tests, 372 checks |
| End-to-end (`tests/run_tests.py`) | 55 tests |
| Worst f32 logit error vs NumPy | 7.8e-6 absolute, 3.1e-7 relative to the largest logit |
| Quantized vs int8-aware reference | usually around 1e-6; worst 1.5% (q8) and 1.3% (q4) relative |

The quantized results usually match the int8-aware reference to about 1e-6. The occasional larger difference happens when one activation lands within rounding distance of a `.5` boundary, so float32 and float64 round it to neighbouring int8 values; the change then flows through the rest of the sequence, which is why the tolerance is looser.

As an additional check at full size, a model with the exact shapes of Qwen2.5-0.5B (494M random parameters, 151,936-entry vocabulary) agreed with a float32 NumPy forward pass within 7.2e-5 over six positions, with the same top token everywhere.

**On the real Qwen2.5-0.5B-Instruct weights**, for an Arabic prompt of 7 tokens:

| Check | Result |
| --- | --- |
| Engine f32 vs NumPy forward pass on the original Hugging Face weights | max error 8.4e-5 (4.1e-6 relative), same top token at 7 of 7 positions |
| Engine q8 vs NumPy emulation of its int8 arithmetic | 3.9e-2 relative, same top token at 7 of 7 positions |

And over a 76-token Arabic and English passage, teacher forced, compared with the engine's own f32 output:

| Type | Perplexity | Same top token as f32 | Mean KL from f32 |
| --- | --- | --- | --- |
| f32 | 12.11 | 100% | 0 |
| q8 | 12.40 | 93.4% | 0.009 |
| q4 | 15.95 | 80.3% | 0.362 |

q8 is close to full quality. q4 is smaller and faster but loses noticeably more, so q8 stays the default.

Run everything with:

```bash
pip install numpy regex tokenizers   # tokenizers is optional, it adds a third comparison
ctest --test-dir build -C Release --output-on-failure
```

## Benchmarks

Measured on an Intel Core i5-12400F (6 cores, 12 threads, AVX2) under Windows 11 with the **real Qwen2.5-0.5B-Instruct weights**, prompt 128 tokens, 64 generated tokens, mean of 3 runs:

| Model | Type | File size | Threads | Prefill tok/s | Decode tok/s | Peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | q8 | 504 MiB | 6 | 261 | 67.8 | 545 MiB |
| Qwen2.5-0.5B-Instruct | q4 | 298 MiB | 6 | 186 | 88.9 | 339 MiB |
| Qwen2.5-0.5B-Instruct | f32 | 1888 MiB | 6 | 186 | 20.9 | 1929 MiB |

Measure your own machine with:

```bash
./build/nawat bench models/qwen2.5-0.5b-instruct-q8.nawat --threads 1,2,4,8
```

Earlier measurements on the same machine and settings (full output in [`docs/demo-output.txt`](docs/demo-output.txt)):

*Synthetic model with the exact shapes of Qwen2.5-0.5B but random weights* (`python tools/make_tiny.py --qwen05-shape`). Speed depends on shapes, not on weight values, so this is a reasonable preview, but it is not a measurement of the real model.

| Type | File size | Threads | Prefill tok/s | Decode tok/s |
| --- | --- | --- | --- | --- |
| q8 | 501 MiB | 6 | 264 | 68.5 |
| q4 | 295 MiB | 6 | 185 | 96.3 |
| f32 | 1885 MiB | 6 | 171 | 20.3 |

*Tiny test model* (`tiny-qwen`, 0.5M parameters, q8), which mostly measures per-token overhead rather than arithmetic:

| Model | Threads | Prefill tok/s | Decode tok/s |
| --- | --- | --- | --- |
| tiny-qwen q8 | 6 | about 28,900 | about 7,700 |

## Limitations

- **CPU only, x86 SIMD only.** The fast kernels are AVX2 + FMA. ARM (Apple Silicon, Raspberry Pi) builds and runs on the scalar kernels, which are much slower.
- **One sequence at a time.** No batching of independent requests and no server mode.
- **Model coverage.** Llama-style and Qwen2 decoders with byte-level BPE tokenizers. Not supported yet: SentencePiece tokenizers (Llama 2, TinyLlama, Mistral v0.1), rope scaling (Llama 3.1 and 3.2), sliding-window attention, mixture of experts, and checkpoints whose tensors need other layouts.
- **Tokenizer normalization.** Qwen2's tokenizer applies Unicode NFC normalization before encoding; Nawat does not. Text that is already NFC (almost all typed Arabic and English) is unaffected, but a decomposed sequence can tokenize differently.
- **Simple quantization.** q8 and q4 are symmetric per-group schemes without outlier handling or importance weighting, so q4 costs more quality than modern k-quant formats (perplexity 15.95 vs 12.11 for f32 on Qwen2.5-0.5B, see Correctness).
- **KV cache in f32.** Long contexts use more memory than necessary (Qwen2.5-0.5B needs 24 KiB per token).
- **Converter memory.** `tools/convert.py` converts one tensor at a time in float32, and the download scripts expect a single `model.safetensors` file.

## Roadmap

- ARM NEON and AVX-512 VNNI kernels
- KV cache in f16 or int8
- Better 4-bit formats (asymmetric, super-block scales)
- NFC normalization and SentencePiece tokenizers
- Rope scaling for Llama 3.1 and 3.2
- Measured numbers for SmolLM2 weights
- A small OpenAI-compatible HTTP server mode

## Author

**Riyadh Alotaibi**, IT expert, AI specialist and database engineer based in Riyadh, Saudi Arabia.

GitHub: [github.com/RiyadhAlotaibi](https://github.com/RiyadhAlotaibi)

## License

Released under the [MIT License](LICENSE). Model weights you download are covered by their own licenses (Qwen2.5-0.5B-Instruct is Apache 2.0).
