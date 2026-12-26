#!/bin/bash
# Bridge + mock driver on an isolated local RMW (laptop, no arm): bash ros2_bridge/tools/dummy_run.sh TAG [SCENE]
# One continuous run over 5 buttons, without the return/Measure loop. Logs in logs/dummy/.
cd "$(dirname "$0")/../.." || exit 1
TAG="${1:?tag}"; SC="${2:-p85gl}"; case "$SC" in p85gl|p85gf2|p85g_flip) ST=rl_look_flip;; *) ST=rl_start;; esac
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${DUMMY_DOMAIN:-77}"   # another domain per parallel run
PY=~/miniconda3/envs/robosuite/bin/python; S=logs/dummy; mkdir -p $S
$PY ros2_bridge/tools/mock_labpy.py --scene $SC --plant sim --start $ST --base-height 0.195 > $S/mock_$TAG.log 2>&1 &
M=$!; trap 'kill $M 2>/dev/null' EXIT; sleep 25
timeout 900 $PY ros2_bridge/bridge_node.py --scene $SC --backend labpy --board nominal --base-height 0.195 \
  --sequence 0,1,2,3,4 --press-topic /estop_pressed --target-wall 0.02 --pressed-wall 0.04 --force-limit 50 \
  --steps 2400 --log-csv $S/$TAG.csv > $S/bridge_$TAG.log 2>&1
echo "bridge exit $?"; grep -E "PRESSED|STEP LIMIT|force|start pose|error" $S/bridge_$TAG.log | tail -15
