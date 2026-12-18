#!/usr/bin/env sh
# Nawat - a from-scratch LLM inference engine
# Copyright (c) 2026 Riyadh Alotaibi (https://github.com/RiyadhAlotaibi)
# Licensed under the MIT License. See LICENSE in the project root.
#
# Download a model from Hugging Face and convert it to .nawat.
#
#   scripts/get-model.sh                       # Qwen2.5-0.5B-Instruct, q8
#   scripts/get-model.sh Qwen/Qwen2.5-0.5B-Instruct q4
#   scripts/get-model.sh HuggingFaceTB/SmolLM2-135M-Instruct q8
#
# Needs curl, Python 3 and numpy. Files go to models/<name>/.

set -eu

REPO="${1:-Qwen/Qwen2.5-0.5B-Instruct}"
TYPE="${2:-q8}"
NAME="$(basename "$REPO")"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/models/$NAME"
OUT="$ROOT/models/$(echo "$NAME" | tr '[:upper:]' '[:lower:]')-$TYPE.nawat"
BASE="https://huggingface.co/$REPO/resolve/main"

mkdir -p "$DIR"
for f in config.json tokenizer.json generation_config.json model.safetensors; do
  if [ -s "$DIR/$f" ]; then
    echo "have     $f"
    continue
  fi
  echo "download $f"
  if ! curl -fL --retry 3 -o "$DIR/$f.part" "$BASE/$f"; then
    rm -f "$DIR/$f.part"
    if [ "$f" = "generation_config.json" ]; then continue; fi
    echo "error: could not download $BASE/$f" >&2
    echo "(models split into several model-0000x-of-0000y.safetensors files are not handled by this script)" >&2
    exit 1
  fi
  mv "$DIR/$f.part" "$DIR/$f"
done

PY="${PYTHON:-python3}"
"$PY" -c "import numpy" 2>/dev/null || { echo "error: numpy is required (pip install numpy)" >&2; exit 1; }
"$PY" "$ROOT/tools/convert.py" "$DIR" -o "$OUT" -t "$TYPE"
echo
echo "ready: $OUT"
echo "try:   ./build/nawat chat \"$OUT\""
