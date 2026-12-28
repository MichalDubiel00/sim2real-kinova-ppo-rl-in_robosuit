#!/usr/bin/env bash
# Compare baseline, A, B, C or D on identical seeds, with fixed evaluation rewards.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-$HOME/miniconda3/envs/robosuite/bin/python}"
ROOT="${FLIP_ROOT:-logs/flip_abcd}"
stage="${1:-base}"
case "$stage" in
  base) model=models/arm_p85gl.zip ;;
  A|B|C|D) model="$ROOT/train/$stage/ppo_board_final.zip" ;;
  *) echo "usage: $0 base|A|B|C|D [normal|stress]"; exit 2 ;;
esac
mode="${2:-normal}"
flags=()
case "$mode" in
  normal) ;;
  stress) flags+=(--stress) ;;
  *) exit 2 ;;
esac
n="${N:-100}"; first="${FIRST:-13000}"; delay="${DELAY:-0}"
mkdir -p "$ROOT/results"
out="$ROOT/results/${stage}_${mode}_${first}_${n}_d$delay"
test -f "$model" || { echo "Missing $model"; exit 1; }
tmp=$(mktemp "$out.XXXXXX")
"$PY" training/eval_flip_starts.py ros2_bridge/experiments/flip_start/poses.json \
  --quality --check-paths --model "$model" --n "$n" --first "$first" --delay "$delay" \
  --workers "${WORKERS:-8}" "${flags[@]}" > "$tmp"
"$PY" training/flip_report.py "$tmp" --n "$n" > "$tmp.csv"
mv "$tmp" "$out.jsonl"
mv "$tmp.csv" "$out.csv"
echo "$out.csv"
