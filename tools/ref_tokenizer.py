# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
"""Pure-Python reference of the byte-level BPE tokenizer.

It reads tokenizer.json directly and uses the `regex` module with the exact
pre-tokenization pattern, so it is an independent check of the hand-written
C++ pre-tokenizer and BPE merge loop.

    python tools/ref_tokenizer.py path/to/tokenizer.json "some text"
"""

import json
import sys
import unicodedata

import regex

import nawat_format as nf


class RefTokenizer:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            tj = json.load(f)
        model = tj["model"]
        self.vocab = model["vocab"]
        self.ranks = {}
        for i, m in enumerate(model.get("merges", [])):
            a, b = m.split(" ", 1) if isinstance(m, str) else m
            self.ranks[(a, b)] = i
        self.ignore_merges = bool(model.get("ignore_merges"))
        self.byte_encoder = nf.bytes_to_unicode()
        self.byte_decoder = {c: b for b, c in self.byte_encoder.items()}
        self.added = {a["content"]: a["id"] for a in tj.get("added_tokens", [])}
        self.special_ids = {a["id"] for a in tj.get("added_tokens", []) if a.get("special")}
        self.id_to_piece = {i: s for s, i in self.vocab.items()}
        mode, flags = nf.describe_pretokenizer(tj)
        self.mode = mode
        self.flags = flags
        pattern = {
            nf.PRETOK_GPT2: nf.GPT2_PATTERN,
            nf.PRETOK_QWEN2: nf.QWEN2_PATTERN,
            nf.PRETOK_LLAMA3: nf.LLAMA3_PATTERN,
        }[mode]
        self.pattern = regex.compile(pattern)
        norm = tj.get("normalizer") or {}
        self.nfc = norm.get("type") == "NFC"

    # -- pre-tokenization -------------------------------------------------
    def pretokenize(self, text):
        if self.flags & nf.TOKF_ADD_PREFIX_SPACE and not text.startswith(" "):
            text = " " + text
        pieces = [text]
        if self.flags & nf.TOKF_INDIVIDUAL_DIGITS:
            pieces = [p for p in regex.split(r"(\p{N})", text) if p]
        out = []
        for p in pieces:
            out.extend(m.group(0) for m in self.pattern.finditer(p))
        return out

    # -- BPE --------------------------------------------------------------
    def bpe(self, word):
        if self.ignore_merges and word in self.vocab:
            return [word]
        parts = list(word)
        while len(parts) > 1:
            best, best_i = None, -1
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            parts[best_i : best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        return parts

    def encode_ordinary(self, text):
        if self.nfc:
            text = unicodedata.normalize("NFC", text)
        ids = []
        for chunk in self.pretokenize(text):
            mapped = "".join(self.byte_encoder[b] for b in chunk.encode("utf-8"))
            ids.extend(self.vocab[p] for p in self.bpe(mapped))
        return ids

    def encode(self, text, allow_special=True):
        if not allow_special or not self.added:
            return self.encode_ordinary(text)
        alts = sorted(self.added, key=len, reverse=True)
        splitter = regex.compile("(" + "|".join(regex.escape(a) for a in alts) + ")")
        ids = []
        for part in splitter.split(text):
            if not part:
                continue
            if part in self.added:
                ids.append(self.added[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode_bytes(self, ids, skip_special=False):
        out = bytearray()
        inv_added = {i: s for s, i in self.added.items()}
        for i in ids:
            if i in inv_added:
                if skip_special and i in self.special_ids:
                    continue
                out += inv_added[i].encode("utf-8")
            else:
                out += bytes(self.byte_decoder[c] for c in self.id_to_piece[i])
        return bytes(out)

    def decode(self, ids, skip_special=False):
        return self.decode_bytes(ids, skip_special).decode("utf-8", errors="replace")


def main():
    if len(sys.argv) != 3:
        print("usage: ref_tokenizer.py tokenizer.json TEXT", file=sys.stderr)
        return 2
    tok = RefTokenizer(sys.argv[1])
    ids = tok.encode(sys.argv[2])
    print(ids)
    print(tok.decode(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
