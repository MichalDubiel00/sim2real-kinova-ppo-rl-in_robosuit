#!/bin/bash
# Local run of arm_p85h (docs 6.104).  bash training/run_p85h.sh start | status | stop
# start also RESUMES from the newest checkpoint. Optional: NENV=16 (power of two), PY=/path/to/python
set -euo pipefail
cd "$(dirname "$0")/.."
ARM=arm_p85h; LOG="${LOG:-logs/board_6dof/$ARM}"; OUT="$LOG/stdout.log"; PIDF="$LOG/train.pid"
START=178623552; TARGET="${TARGET:-212623552}"
PY="${PY:-$HOME/miniconda3/envs/robosuite/bin/python}"; [ -x "$PY" ] || PY="$(command -v python || command -v python3)"
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

case "${1:-}" in
start)
  running && { echo "already running (pid $(cat "$PIDF"))"; exit 1; }
  "$PY" -c "import sys; sys.modules['tensorflow']=None
import robosuite, mujoco, stable_baselines3, torch" 2>/dev/null || { echo "missing packages in $PY (see cloud/startup.sh, section 2)"; exit 1; }
  CORES=$(nproc); MEM=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  N="${NENV:-$([ "$CORES" -ge 20 ] && echo 16 || ([ "$CORES" -ge 10 ] && echo 8 || echo 4))}"
  # ~0.85 GB per process, N envs + 5 others; WSL2 gets half of the RAM by default (.wslconfig raises it)
  while [ -z "${NENV:-}" ] && [ "$N" -gt 2 ] && [ $(( (N + 5) * 85 / 100 )) -ge "$MEM" ]; do N=$((N / 2)); done
  mkdir -p "$LOG/checkpoints"
  sed -e "s/^n_envs: .*/n_envs: $N/" -e "s/^n_steps: .*/n_steps: $((16384 / N))/" -e "s#^log_dir: .*#log_dir: $LOG#" \
      training/configs/$ARM.yaml > "$LOG/run.yaml"
  LAST=$(ls "$LOG"/checkpoints/ppo_board_*_steps.zip 2>/dev/null | sed 's/.*board_\([0-9]*\)_steps.zip/\1 &/' | sort -n | tail -1 || true)
  if [ -n "$LAST" ]; then CUR=${LAST%% *}; CKPT=${LAST#* }; else CUR=$START; CKPT=models/arm_p85g.zip; fi
  LEFT=$((TARGET - CUR)); [ "$LEFT" -gt 0 ] || { echo "target $TARGET reached (step $CUR)"; exit 0; }
  echo "$CORES cores, $MEM GB free: $N envs x $((16384 / N)); from $CKPT (step $CUR), $LEFT steps left"
  OMP_NUM_THREADS=1 setsid nohup "$PY" training/train_board.py --config "$LOG/run.yaml" --resume "$CKPT" --timesteps "$LEFT" >> "$OUT" 2>&1 < /dev/null &
  echo $! > "$PIDF"; echo "started, log: $OUT";;
status)
  running && echo "running (pid $(cat "$PIDF"))" || echo "NOT running"
  grep -E "^\|    (total_timesteps|fps|ep_len_mean) " "$OUT" | tail -3 || true
  grep "force-stop adaptive" "$OUT" | tail -8 || true
  grep -E "Traceback|Error|Killed" "$OUT" | tail -3 || true;;
stop)
  running || { echo "not running"; exit 0; }
  kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null || kill "$(cat "$PIDF")"; sleep 3; running && echo "still stopping" || echo "stopped; 'start' resumes from the last checkpoint";;
*) sed -n 2,3p "$0";;
esac
