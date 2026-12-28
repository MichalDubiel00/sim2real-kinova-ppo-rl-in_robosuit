#!/usr/bin/env bash
# Run offline only. A rerun resumes the last unfinished stage.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="${PY:-$HOME/miniconda3/envs/robosuite/bin/python}"
out=logs/flip_e
mkdir -p "$out"/{train,results}
exec 9>"$out/chain.lock"
flock -n 9 || { echo 'E is already running'; exit 1; }
status() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$out/chain.log" > "$out/status.tmp"
    mv "$out/status.tmp" "$out/status.txt"
    cat "$out/status.txt"
}
phase=setup
trap 'rc=$?; if (( rc )); then status FAILED "$phase" "$rc"; fi' EXIT
sha256sum -c models/flip_abcd.sha256
grep -q '13083 stale retry correctly excluded' "$out/contact_check.log"
for stage in E0 E1 E2; do
    phase="train-$stage"
    status RUNNING "$phase"
    "$py" -u -m training.flip_e "$stage" --envs 8 >> "$out/train/$stage.log" 2>&1
    status FINISHED "$phase"
done
for stage in C D E0 E1 E2; do
    phase="validation-$stage"
    status RUNNING "$phase"
    "$py" -u -m training.eval_flip_e "$stage" >> "$out/results/$stage.log" 2>&1
    status FINISHED "$phase"
done
phase=export
(
    cd "$out"
    sha256sum train/E*/ppo_board_final.zip results/{C,D,E0,E1,E2}.csv results/{C,D,E0,E1,E2}_{random,fixed}.jsonl > SHA256SUMS.tmp
    mv SHA256SUMS.tmp SHA256SUMS
)
status DONE
