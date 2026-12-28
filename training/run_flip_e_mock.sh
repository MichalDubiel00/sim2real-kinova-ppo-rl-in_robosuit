#!/usr/bin/env bash
# Start this sidecar after run_flip_e.sh. Only invokes the synthetic ROS mock.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD/logs/flip_e
mkdir -p "$root/mock" "$root/ros"
exec 9>"$root/mock.lock"
flock -n 9 || exit 1
export PATH="$HOME/miniconda3/envs/robosuite/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
ros="${FLIP_ROS:-$HOME/flip_e_ros_humble_20261226}"
if [[ -f "$ros/setup.bash" ]]; then
    source "$ros/setup.bash"
elif [[ -d "$ros/local/lib/python3.10/dist-packages/rclpy" ]]; then
    export PYTHONPATH="$ros/lib/python3.10/site-packages:$ros/local/lib/python3.10/dist-packages"
    export LD_LIBRARY_PATH="$ros/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" AMENT_PREFIX_PATH="$ros"
else
    source /opt/ros/humble/setup.bash
fi
set -u
export PYTHONPATH="$PWD:$PWD/ros2_bridge:$PWD/ros2_bridge/tools:$PYTHONPATH"
export ROS_DOMAIN_ID=187 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOG_DIR="$root/ros"
status() {
    echo "$(date -Is) $*" | tee "$root/mock/status.txt" | tee -a "$root/mock/chain.log"
}
trap 'rc=$?; if (( rc )); then status FAILED "$rc"; fi' EXIT
python -c 'import dummy_loop, dummy_policy, loop_worker, rclpy'
status WAITING
while true; do
    if grep -q ' DONE$' "$root/status.txt"; then break; fi
    if grep -q ' FAILED ' "$root/status.txt"; then exit 2; fi
    sleep 60
done
(cd "$root" && sha256sum -c SHA256SUMS)
sha256sum -c models/flip_abcd.sha256
status RUNNING
python -u ros2_bridge/tools/batch_dummy_e.py "$root"
status FINISHED
