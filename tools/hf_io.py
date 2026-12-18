# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
"""Minimal Hugging Face model directory I/O with NumPy only.

safetensors layout: an 8-byte little-endian header length N, then N bytes of
JSON mapping tensor names to {"dtype", "shape", "data_offsets"}, then the raw
tensor bytes. Offsets are relative to the end of the header.
"""

import glob
import json
import os
import struct

import numpy as np

_NP_DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "F64": np.float64,
    "I64": np.int64,
    "I32": np.int32,
    "I8": np.int8,
    "U8": np.uint8,
}


def read_safetensors(path, names=None):
    """Read a .safetensors file into a dict of float32 NumPy arrays."""
    out = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n).decode("utf-8"))
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if names is not None and name not in names:
            continue
        start, end = info["data_offsets"]
        raw = mm[base + start : base + end]
        shape = tuple(info["shape"])
        dtype = info["dtype"]
        if dtype == "BF16":
            u16 = np.frombuffer(raw.tobytes(), dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype in _NP_DTYPES:
            arr = np.frombuffer(raw.tobytes(), dtype=np.dtype(_NP_DTYPES[dtype]).newbyteorder("<"))
        else:
            raise ValueError(f"{path}: unsupported dtype {dtype} for {name}")
        out[name] = arr.reshape(shape).astype(np.float32)
    del mm
    return out


def write_safetensors(path, tensors, dtype="F32"):
    """Write a dict of arrays as .safetensors (F32, F16 or BF16)."""
    header = {}
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if dtype == "BF16":
            u32 = arr.view(np.uint32)
            # round to nearest even, as torch does
            rounded = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype("<u2")
            data = rounded.tobytes()
        elif dtype == "F16":
            data = arr.astype("<f2").tobytes()
        else:
            data = arr.astype("<f4").tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hbytes += b" " * ((8 - len(hbytes) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def load_hf_dir(model_dir):
    """Return (config dict, tensors dict) for a Hugging Face model directory."""
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {model_dir}")
    tensors = {}
    for p in files:
        tensors.update(read_safetensors(p))
    return config, tensors


class LazyTensors:
    """Dict-like access to the tensors of a model directory, loaded on demand."""

    def __init__(self, model_dir):
        self.index = {}
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {model_dir}")
        for p in files:
            with open(p, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n).decode("utf-8"))
            for name in header:
                if name != "__metadata__":
                    self.index[name] = p

    def __contains__(self, name):
        return name in self.index

    def __getitem__(self, name):
        return read_safetensors(self.index[name], names={name})[name]

    def keys(self):
        return self.index.keys()


def load_generation_config(model_dir):
    path = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}
