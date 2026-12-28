#!/usr/bin/env bash
# Add F to the existing FLIP session without disturbing the other windows.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/flip_f/train
if tmux has-session -t '=flip' 2>/dev/null; then
    if tmux list-windows -t '=flip' -F '#{window_name}' | grep -Fxq stage-F; then
        echo 'stage-F already exists. Check logs/flip_f/status.txt.'
        exit 1
    fi
    tmux new-window -d -t flip -n stage-F -c "$PWD" 'bash training/run_flip_f.sh'
else
    tmux new-session -d -s flip -n stage-F -c "$PWD" 'bash training/run_flip_f.sh'
fi
if ! tmux list-windows -t '=flip' -F '#{window_name}' | grep -Fxq F-log; then
    tmux new-window -d -t flip -n F-log -c "$PWD" \
      'tail -n 25 -F logs/flip_f/status.txt logs/flip_f/train/F.log logs/flip_f/validation.log'
fi
echo 'tmux attach -t flip'
