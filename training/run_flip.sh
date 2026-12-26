#!/usr/bin/env bash
# bash training/run_flip.sh smoke | A | B | C | D | all | status
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY="${PY:-$HOME/miniconda3/envs/robosuite/bin/python}"
ROOT="${FLIP_ROOT:-logs/flip_abcd}"
flags=()
case "${1:-}" in
  smoke) stages="A B C D"; flags=(--smoke); mode=smoke ;;
  all) stages="A B C D"; mode=train ;;
  A|B|C|D) stages="$1"; mode=train ;;
  status) for f in "$ROOT"/*/*.log; do
      [[ -f "$f" ]] || continue
      echo "$f"
      grep -E 'total_timesteps|success_rate|fps |remaining steps|Model saved|complete |Error:' "$f" | tail -5 || true
    done
    exit 0 ;;
  *) echo "usage: $0 smoke|A|B|C|D|all|status"; exit 2 ;;
esac
mkdir -p "$ROOT/$mode"
for stage in $stages; do
  "$PY" -m training.flip_train "$stage" --envs "${NENV:-8}" --root "$ROOT" "${flags[@]}" 2>&1 | tee -a "$ROOT/$mode/$stage.log"
done
