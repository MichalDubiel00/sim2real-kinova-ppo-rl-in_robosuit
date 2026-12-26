#!/bin/bash
# Starts stage E as soon as stage D has finished (docs 6.107). setsid nohup bash training/chain_p85z_e.sh &
cd "$(dirname "$0")/.."
D=logs/board_6dof/arm_p85z_d; E=logs/board_6dof/arm_p85z_e
while kill -0 "$(cat $D/train.pid)" 2>/dev/null; do sleep 60; done
[ -f $D/checkpoints/ppo_board_28800000_steps.zip ] || { echo "$(date) stage D ended without 28.8M, E not started"; exit 1; }
mkdir -p $E/checkpoints
[ -f $E/checkpoints/force_stop_state.json ] || cp $D/checkpoints/force_stop_state.json $E/checkpoints/
echo "$(date) stage D done, force stop $(cat $E/checkpoints/force_stop_state.json)"
STAGE=e NENV=8 bash training/run_p85z.sh start
