#!/usr/bin/env bash
# Run in the PC experiment directory, inside tmux. No ROS or hardware calls.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-osmesa}" CUDA_VISIBLE_DEVICES=""
py="${PY:-$HOME/miniconda3/envs/robosuite/bin/python}"
out=logs/flip_f
mkdir -p "$out"/{train,results}
exec 9>"$out/chain.lock"
flock -n 9 || { echo 'F is already running'; exit 1; }
status() {
    printf '%s %s\n' "$(date -Is)" "$*" | tee -a "$out/chain.log" > "$out/status.tmp"
    mv "$out/status.tmp" "$out/status.txt"
    cat "$out/status.txt"
}
phase=setup
on_exit() {
    rc=$?
    if (( rc )); then
        if [[ -f "$out/train/F/STOPPED" ]]; then status STOPPED regression
        else status FAILED "$phase" "$rc"
        fi
    fi
}
trap on_exit EXIT
sha256sum --quiet -c models/flip_abcd.sha256
status RUNNING checks
"$py" -m unittest training.test_flip_abcd training.test_flip_f >> "$out/tests.log" 2>&1
phase=train-F
status RUNNING "$phase"
"$py" -um training.flip_f F --envs 8 >> "$out/train/F.log" 2>&1
status FINISHED "$phase"
phase=validation
status RUNNING "$phase"
"$py" -um training.eval_flip_f "$out/results/fixed.jsonl" --models P85GL E2 F --first 17000 --n 50 >> "$out/validation.log" 2>&1
"$py" -um training.report_flip_f "$out/results/fixed.jsonl" "$out/results/fixed.csv" >> "$out/validation.log" 2>&1
(cd "$out" && sha256sum train/F/ppo_board_final.zip results/fixed.{jsonl,csv} > SHA256SUMS)
status DONE
