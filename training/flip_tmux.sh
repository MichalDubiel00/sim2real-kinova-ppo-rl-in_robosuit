#!/usr/bin/env bash
# Start or resume the A-D chain in tmux session "flip". Arguments go to flip_chain, e.g. --accept A
set -euo pipefail
cd "$(dirname "$0")/.."
tmux has-session -t flip 2>/dev/null && { echo "Session exists: tmux attach -t flip"; exit 1; }
L=logs/flip_abcd
tmux new-session -d -s flip -n chain -c "$PWD" \
  "$HOME/miniconda3/envs/robosuite/bin/python -m training.flip_chain $* 2>&1 | tee -i -a $L/chain.log; exec bash"
tmux new-window -d -t flip -n log -c "$PWD" \
  "tail -n 40 -F $L/train/A.log $L/train/B.log $L/train/C.log $L/train/D.log 2>/dev/null"
sleep 3
# Hidden Windows process: keeps WSL alive until the chain releases its lock.
(cd /mnt/c && /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -Command \
  "Start-Process -WindowStyle Hidden wsl.exe -ArgumentList '-d $WSL_DISTRO_NAME --exec flock /home/michal/flip_abcd.wE4Xer/logs/flip_abcd/chain.lock true'" </dev/null) \
  || echo "WARNING: no WSL keep-alive"
echo "tmux attach -t flip"
