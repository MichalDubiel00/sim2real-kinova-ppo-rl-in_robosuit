#!/bin/bash
# Local run of arm_p85gf (docs 6.108).  bash training/run_p85gf.sh start | status | stop
# ARM=arm_p85gf2 for the restart, ARM=arm_p85gl for the loop run (docs 6.109). start also RESUMES from the newest checkpoint. Optional: NENV=16 (power of two), PY=/path/to/python
set -euo pipefail
cd "$(dirname "$0")/.."
ARM="${ARM:-arm_p85gf}"
 LOG="${LOG:-logs/board_6dof/$ARM}"; OUT="$LOG/stdout.log"; PIDF="$LOG/train.pid"
CUR0=178623552; CKPT0=models/arm_p85g.zip; TARGET="${TARGET:-186623552}"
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
  if [ -n "$LAST" ]; then CUR=${LAST%% *}; CKPT=${LAST#* }; else CUR=$CUR0; CKPT=$CKPT0; fi
  LEFT=$((TARGET - CUR)); [ "$LEFT" -gt 0 ] || { echo "target $TARGET reached (step $CUR)"; exit 0; }
  echo "$CORES cores, $MEM GB free: $N envs x $((16384 / N)); from ${CKPT:-scratch} (step $CUR), $LEFT steps left"
  OMP_NUM_THREADS=1 setsid nohup "$PY" training/train_board.py --config "$LOG/run.yaml" ${CKPT:+--resume "$CKPT"} --timesteps "$LEFT" >> "$OUT" 2>&1 < /dev/null &
  echo $! > "$PIDF"; echo "started, log: $OUT";;
status)
  running && echo "running (pid $(cat "$PIDF"))" || echo "NOT running"
  grep -E "^\|    (total_timesteps|fps|ep_len_mean) " "$OUT" | tail -3 || true
  grep -E "force-stop adaptive|rub-stop" "$OUT" | tail -4 || true
  grep -E "rub_(stop|max_median)_mm|rub_trip_rate|btn_steps_(median|p90)|retry_per_ep|success_rate" "$OUT" | tail -5 || true
  grep -E "Traceback|Error|Killed" "$OUT" | tail -3 || true;;
stop)
  running || { echo "not running"; exit 0; }
  kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null || kill "$(cat "$PIDF")"; sleep 3; running && echo "still stopping" || echo "stopped; 'start' resumes from the last checkpoint";;
*) sed -n 2,3p "$0";;
esac
