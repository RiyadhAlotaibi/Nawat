# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
"""Reader and writer for the .nawat model format (see "File format" in README.md).

Everything is little-endian. A file is laid out as:

    [256-byte header][tensor data, each 64-byte aligned][tensor table][tokenizer]
"""

import struct

import numpy as np

MAGIC = b"NAWT"
VERSION = 1
HEADER_SIZE = 256
ALIGN = 64

ARCH_LLAMA = 1
ARCH_QWEN2 = 2
ARCH_NAMES = {ARCH_LLAMA: "llama", ARCH_QWEN2: "qwen2"}

DT_F32 = 0
DT_Q8 = 1
DT_Q4 = 2
DTYPE_NAMES = {DT_F32: "f32", DT_Q8: "q8", DT_Q4: "q4"}
DTYPE_BY_NAME = {v: k for k, v in DTYPE_NAMES.items()}

FLAG_TIED_EMBEDDINGS = 1
FLAG_QKV_BIAS = 2

# <magic, 12 x u32, 2 x f32, u32 flags, 2 x i32, 2 x u32, 3 x u64, 64-byte name>
_HEADER_FMT = "<4s12I2fI2i2I3Q64s"
assert struct.calcsize(_HEADER_FMT) == 168

TOK_MAGIC = b"NTOK"
TOK_VERSION = 1
PRETOK_GPT2 = 0
PRETOK_QWEN2 = 1
PRETOK_LLAMA3 = 2
PRETOK_NAMES = {PRETOK_GPT2: "gpt2", PRETOK_QWEN2: "qwen2", PRETOK_LLAMA3: "llama3"}
TOKF_ADD_PREFIX_SPACE = 1
TOKF_INDIVIDUAL_DIGITS = 2
TOKF_IGNORE_MERGES = 4
TOKF_ADD_BOS = 8
TOKEN_ABSENT, TOKEN_NORMAL, TOKEN_ADDED, TOKEN_SPECIAL = 0, 1, 2, 3


def align_up(n, a=ALIGN):
    return (n + a - 1) // a * a


# ---------------------------------------------------------------- quantization


def quantize_q8(w, group):
    """Symmetric int8 per group: w ~= q * scale, scale = max|w| / 127."""
    rows, cols = w.shape
    g = w.astype(np.float32).reshape(rows, cols // group, group)
    amax = np.abs(g).max(axis=2)
    scale = (amax / 127.0).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.where(scale > 0, scale, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.round(g * inv[:, :, None]), -127, 127).astype(np.int8)
    return q.reshape(rows, cols), scale.reshape(-1)


def quantize_q4(w, group):
    """Symmetric 4-bit per group: q in [-7, 7], scale = max|w| / 7.

    Packing: every block of 32 values uses 16 bytes, byte j holds value j in
    the low nibble and value j + 16 in the high nibble, both stored as q + 8.
    """
    rows, cols = w.shape
    g = w.astype(np.float32).reshape(rows, cols // group, group)
    amax = np.abs(g).max(axis=2)
    scale = (amax / 7.0).astype(np.float32)
    inv = np.where(scale > 0, 1.0 / np.where(scale > 0, scale, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.round(g * inv[:, :, None]), -7, 7).astype(np.int8) + 8
    blocks = q.reshape(-1, 32).astype(np.uint8)
    packed = blocks[:, :16] | (blocks[:, 16:] << 4)
    return packed.reshape(-1), scale.reshape(-1)


def dequantize(dtype, shape, raw, group):
    if dtype == DT_F32:
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
    rows, cols = shape
    n = rows * cols
    if dtype == DT_Q8:
        qbytes = n
        q = np.frombuffer(raw[:qbytes], dtype=np.int8).astype(np.float32)
    elif dtype == DT_Q4:
        qbytes = n // 2
        packed = np.frombuffer(raw[:qbytes], dtype=np.uint8).reshape(-1, 16)
        lo = (packed & 0x0F).astype(np.int8) - 8
        hi = (packed >> 4).astype(np.int8) - 8
        q = np.concatenate([lo, hi], axis=1).reshape(-1).astype(np.float32)
    else:
        raise ValueError(f"unknown dtype {dtype}")
    soff = align_up(qbytes)
    scales = np.frombuffer(raw[soff : soff + 4 * (n // group)], dtype="<f4")
    return (q.reshape(-1, group) * scales[:, None]).reshape(shape)


def encode_tensor(arr, dtype, group):
    """Return the raw bytes of one tensor in the given dtype."""
    if dtype == DT_F32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if dtype == DT_Q8:
        q, s = quantize_q8(arr, group)
        qb = q.tobytes()
    elif dtype == DT_Q4:
        q, s = quantize_q4(arr, group)
        qb = q.tobytes()
    else:
        raise ValueError(dtype)
    return qb + b"\0" * (align_up(len(qb)) - len(qb)) + s.astype("<f4").tobytes()


# ---------------------------------------------------------------- file writer


def write_nawat(path, hp, tensors, tokenizer_blob):
    """hp: dict of hyperparameters. tensors: iterable of (name, array, dtype).

    The header is written last, so a generator may still update hp (flags).
    """
    table = []
    with open(path, "wb") as f:
        f.write(b"\0" * HEADER_SIZE)
        for name, arr, dtype in tensors:
            pos = f.tell()
            pad = align_up(pos) - pos
            f.write(b"\0" * pad)
            offset = f.tell()
            data = encode_tensor(arr, dtype, hp["group_size"])
            f.write(data)
            table.append((name, dtype, arr.shape, offset, len(data)))
        table_offset = align_up(f.tell())
        f.write(b"\0" * (table_offset - f.tell()))
        for name, dtype, shape, offset, size in table:
            nb = name.encode("utf-8")
            f.write(struct.pack("<I", len(nb)) + nb)
            f.write(struct.pack("<II", dtype, len(shape)))
            f.write(struct.pack(f"<{len(shape)}I", *shape))
            f.write(struct.pack("<QQ", offset, size))
        tok_offset = align_up(f.tell())
        f.write(b"\0" * (tok_offset - f.tell()))
        f.write(tokenizer_blob)
        header = struct.pack(
            _HEADER_FMT,
            MAGIC,
            VERSION,
            hp["arch"],
            hp["weight_type"],
            hp["group_size"],
            hp["dim"],
            hp["hidden_dim"],
            hp["n_layers"],
            hp["n_heads"],
            hp["n_kv_heads"],
            hp["head_dim"],
            hp["vocab_size"],
            hp["max_seq_len"],
            hp["rope_theta"],
            hp["norm_eps"],
            hp["flags"],
            hp["bos_id"],
            hp["eos_id"],
            len(table),
            0,
            table_offset,
            tok_offset,
            len(tokenizer_blob),
            hp.get("name", "").encode("utf-8")[:63],
        )
        f.seek(0)
        f.write(header)
    return table


# ---------------------------------------------------------------- file reader


def read_nawat(path):
    """Return (hp dict, {name: (dtype, shape, raw bytes)}, tokenizer blob)."""
    with open(path, "rb") as f:
        data = f.read()
    fields = struct.unpack_from(_HEADER_FMT, data, 0)
    keys = [
        "magic", "version", "arch", "weight_type", "group_size", "dim", "hidden_dim", "n_layers",
        "n_heads", "n_kv_heads", "head_dim", "vocab_size", "max_seq_len", "rope_theta", "norm_eps",
        "flags", "bos_id", "eos_id", "n_tensors", "reserved", "table_offset", "tok_offset",
        "tok_size", "name",
    ]
    hp = dict(zip(keys, fields))
    if hp["magic"] != MAGIC:
        raise ValueError(f"{path}: not a .nawat file")
    if hp["version"] != VERSION:
        raise ValueError(f"{path}: unsupported version {hp['version']}")
    hp["name"] = hp["name"].rstrip(b"\0").decode("utf-8", "replace")
    tensors = {}
    p = hp["table_offset"]
    for _ in range(hp["n_tensors"]):
        (nlen,) = struct.unpack_from("<I", data, p)
        p += 4
        name = data[p : p + nlen].decode("utf-8")
        p += nlen
        dtype, ndim = struct.unpack_from("<II", data, p)
        p += 8
        shape = struct.unpack_from(f"<{ndim}I", data, p)
        p += 4 * ndim
        offset, size = struct.unpack_from("<QQ", data, p)
        p += 16
        tensors[name] = (dtype, tuple(shape), data[offset : offset + size])
    tok = data[hp["tok_offset"] : hp["tok_offset"] + hp["tok_size"]]
    return hp, tensors, tok


def load_dequantized(path):
    """Read a .nawat file and return (hp, {name: float32 array})."""
    hp, tensors, _ = read_nawat(path)
    out = {}
    for name, (dtype, shape, raw) in tensors.items():
        out[name] = dequantize(dtype, shape, raw, hp["group_size"])
    return hp, out


# ---------------------------------------------------------------- tokenizer

QWEN2_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
LLAMA3_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)
GPT2_PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"


def bytes_to_unicode():
    """The GPT-2 reversible byte to printable-unicode mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def describe_pretokenizer(tj):
    """Map a tokenizer.json pre_tokenizer to (mode, flags). Raises if unsupported."""
    pt = tj.get("pre_tokenizer")
    if pt is None:
        raise ValueError("tokenizer.json has no pre_tokenizer; only byte-level BPE is supported")
    items = pt["pretokenizers"] if pt.get("type") == "Sequence" else [pt]
    mode = None
    flags = 0
    for p in items:
        t = p.get("type")
        if t == "Split":
            pat = p.get("pattern", {}).get("Regex")
            if pat == QWEN2_PATTERN:
                mode = PRETOK_QWEN2
            elif pat == LLAMA3_PATTERN:
                mode = PRETOK_LLAMA3
            else:
                raise ValueError(f"unsupported Split pattern: {pat!r}")
        elif t == "ByteLevel":
            if p.get("add_prefix_space"):
                flags |= TOKF_ADD_PREFIX_SPACE
            if p.get("use_regex", True):
                if mode is not None:
                    raise ValueError("Split followed by a regex ByteLevel step is not supported")
                mode = PRETOK_GPT2
        elif t == "Digits":
            if not p.get("individual_digits"):
                raise ValueError("Digits pre-tokenizer without individual_digits is not supported")
            flags |= TOKF_INDIVIDUAL_DIGITS
        else:
            raise ValueError(f"unsupported pre-tokenizer step: {t}")
    if mode is None:
        raise ValueError("could not determine the pre-tokenization regex")
    return mode, flags


def _find_bos(post, added_by_content):
    if not post:
        return None
    if post.get("type") == "Sequence":
        for p in post.get("processors", []):
            r = _find_bos(p, added_by_content)
            if r is not None:
                return r
        return None
    if post.get("type") == "TemplateProcessing":
        single = post.get("single", [])
        if single and "SpecialToken" in single[0]:
            content = single[0]["SpecialToken"]["id"]
            return added_by_content.get(content)
    return None


def build_tokenizer_blob(tj):
    """Serialise a byte-level BPE tokenizer.json into the compact NTOK section."""
    model = tj["model"]
    if model.get("type") != "BPE":
        raise ValueError(f"unsupported tokenizer model {model.get('type')}")
    mode, flags = describe_pretokenizer(tj)
    if model.get("ignore_merges"):
        flags |= TOKF_IGNORE_MERGES
    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}

    vocab = model["vocab"]
    added = tj.get("added_tokens", [])
    n_tokens = max(list(vocab.values()) + [a["id"] for a in added]) + 1
    kinds = [TOKEN_ABSENT] * n_tokens
    pieces = [b""] * n_tokens
    for s, i in vocab.items():
        try:
            pieces[i] = bytes(byte_decoder[ch] for ch in s)
        except KeyError:
            raise ValueError(f"token {s!r} is not byte-level encoded")
        kinds[i] = TOKEN_NORMAL
    added_by_content = {}
    for a in added:
        pieces[a["id"]] = a["content"].encode("utf-8")
        kinds[a["id"]] = TOKEN_SPECIAL if a.get("special") else TOKEN_ADDED
        added_by_content[a["content"]] = a["id"]

    bos = _find_bos(tj.get("post_processor"), added_by_content)
    if bos is not None:
        flags |= TOKF_ADD_BOS

    byte_ids = []
    for b in range(256):
        s = bytes_to_unicode()[b]
        if s not in vocab:
            raise ValueError(f"byte {b} has no base token; not a byte-level vocabulary")
        byte_ids.append(vocab[s])

    merges = []
    for m in model.get("merges", []):
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        merges.append((vocab[a], vocab[b], vocab[a + b]))

    out = bytearray()
    out += TOK_MAGIC + struct.pack("<IIIIIiI", TOK_VERSION, n_tokens, len(merges), mode, flags,
                                   -1 if bos is None else bos, 0)
    out += struct.pack("<256I", *byte_ids)
    for i in range(n_tokens):
        out += struct.pack("<BH", kinds[i], len(pieces[i])) + pieces[i]
    out += np.asarray(merges, dtype="<u4").reshape(-1).tobytes()
    return bytes(out)


def parse_tokenizer_blob(blob):
    """Inverse of build_tokenizer_blob, used by tests."""
    assert blob[:4] == TOK_MAGIC
    version, n_tokens, n_merges, mode, flags, bos, _ = struct.unpack_from("<IIIIIiI", blob, 4)
    p = 4 + 28
    byte_ids = struct.unpack_from("<256I", blob, p)
    p += 1024
    kinds, pieces = [], []
    for _ in range(n_tokens):
        k, n = struct.unpack_from("<BH", blob, p)
        p += 3
        kinds.append(k)
        pieces.append(blob[p : p + n])
        p += n
    merges = np.frombuffer(blob[p : p + 12 * n_merges], dtype="<u4").reshape(-1, 3)
    return {
        "version": version, "mode": mode, "flags": flags, "bos": bos, "byte_ids": byte_ids,
        "kinds": kinds, "pieces": pieces, "merges": merges,
    }
