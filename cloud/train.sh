#!/usr/bin/env bash
# The locked main run: 70m, 4B tokens. Run inside tmux. Re-running the same command resumes from the checkpoint.
#   MICRO_BS=8 bash cloud/train.sh
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=runs/70m
mkdir -p "$OUT"
resume=()
[ -f "$OUT/ckpt.pt" ] && resume=(--resume)
python -u train.py --compile --out "$OUT" --micro-bs "${MICRO_BS:-8}" ${resume[@]+"${resume[@]}"} "$@" 2>&1 | tee -a "$OUT/train.out"
