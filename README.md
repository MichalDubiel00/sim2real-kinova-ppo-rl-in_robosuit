# sim2real-kinova-ppo-rl-in_robosuite

PPO policy for a **Kinova Gen3 6DOF** (Robotiq 2F-85) mounted on a Boston Dynamics
**Spot**, trained in robosuite/MuJoCo to press the five emergency-stop buttons of a
RoboCup Rescue **omniboard**, and a ROS 2 bridge that runs the same policy on the real arm
through `ros2_kortex`. Engineering thesis project.

<p align="center">
  <img src="docs/img/e2b_board_view.png" width="640" alt="Gen3 on Spot in front of the omniboard (training scene)"/>
</p>

**Status (2026-10-19):** the hardware model is trained and evaluated in simulation; the
bridge is verified offline, in Webots and on a mock of `ros2_kortex`. **No session on the
real robot yet.**

## Task

The omniboard is a cross-shaped block whose arms end in 45-degree bevels, mounted on a wall
rolled by 45 degrees. Five latching E-stops sit on it; each needs a different end-effector
orientation. The operator (supervisor) gives the order; the policy gets the current target
as a one-hot and must press all five.

```
        [1]
    [4] [0] [2]      0 = front face, 1-4 on the 45-degree bevels
        [3]
```

## Results (hardware model `arm_d`)

Evaluated in the full hardware envelope: Spot body and front camera in the scene, Gen3
velocity limits (1.39/1.22 rad/s, proportional scaling, tool caps 0.5 m/s / 0.8727 rad/s),
hard acceleration limits 5.2/10 rad/s^2 in firmware (`scale`) semantics, latching E-stop
20 N / 6 mm, horizon 2000 steps (100 s), n = 100 paired episodes:

| loop dead time | success | collision steps/ep (median) |
|---|---|---|
| 0 | 98/100 | 3.46 (0) |
| 1 step = 50 ms | 99/100 | 4.90 (3) |
| 2 steps = 100 ms | 98/100 | 18.74 (11) |

<p align="center">
  <img src="docs/img/learning_curve_lineage.png" width="900" alt="Learning curve of the hardware-model lineage"/>
</p>

Learning curve of the whole lineage, from scratch to `arm_d`; every stage resumes from the
previous one, and the shaded bands are environment versions (each new constraint first
breaks the policy, then training recovers it). The metric is mean episode length as a fraction
of the horizon, because an episode ends early only on success; red markers are the paired
n = 100 evaluations. Regenerate with `python training/plots/plot_lineage.py` after
`bash cloud/tb_pull.sh` (cloud runs).

Fallback model `arm_sb`: 100/100 at d = 0 but 93/100 at d = 2. Scene contract per
checkpoint and the exact evaluation command: [`models/README.md`](models/README.md).
How the project got here, with all negative results: [`docs/thesis_notes_en.md`](docs/thesis_notes_en.md)
(English summary) and [`docs/project_documentation_pl.md`](docs/project_documentation_pl.md)
(full journal, Polish).

## Design in one paragraph

The policy sees only what the robot can reproduce: joint states, kinematics, and the target
pose **as perception estimates it** (per-episode bias + per-step noise); button states are not
observed. Action = 6-D OSC_POSE delta at 20 Hz. Training adds the real robot's constraints as
simulator fidelity (limits, latching button, Spot geometry, randomised loop delay 0-2 steps)
rather than as reward terms. On hardware the bridge rebuilds the exact training observation by
running the joint angles through the training MuJoCo model, converts actions to a TOOL-frame
twist for `twist_controller`, and leaves task logic and safety outside the policy.

## Repository layout

```
envs/                    ButtonBoardEnv (the task), Gen3 6DOF registration, OSC scale helpers
objects/, my_assets/     button and omniboard MJCF objects, meshes, 6DOF robot model
training/
  train_board.py         PPO training (YAML config, SubprocVecEnv, curricula, LogStdClamp)
  compare_models.py      paired evaluation (identical episodes per model, CSV, tests)
  watch_board.py         viewer / offscreen recorder (same envelope flags as the evaluation)
  configs/               one YAML per run; header = start, change, criterion, result
  verify_obs_core.py     offline check of the bridge core against the env
  check_wall_robosuite.py, eval_press_detector.py, diag_*.py   diagnostics
  plots/plot_lineage.py  learning curve of the hardware-model lineage (README figure)
ros2_bridge/
  bridge_node.py         the bridge: CLI, startup checks, 20 Hz loop, step test
  board.py               board pose sources (nominal, x,y,z, ArUco)
  core/                  no ROS, testable offline
    obs_core.py          observation core (training MuJoCo model, angle unwrapping)
    twist_out.py         action -> twist filter, caps, frame transforms
    step_test.py         step-response identification and filter retuning
    safety.py            virtual wall for the in-air test
    operator_input.py    operator as press detector (Enter / n / q)
    aruco_board.py       board pose from an ArUco marker
    webots_truth.py      ground-truth board pose in Webots
  robots/                one file per backend, shared base (joint states, TF, homing, watchdog)
    base.py              common ROS side; also the dry backend
    kortex.py            hardware: ros2_kortex twist_controller, controller switching
    servo.py, ik.py      Webots: MoveIt Servo / Jacobian steps to the JTC
  tools/
    deadman.py           independent heartbeat watchdog (zero twist + JTC on silence)
    mock_kortex.py       mock of ros2_kortex for rehearsing sessions without the robot
    kortex_limits.py     read-only Kortex API check: speed limits per control mode, active mode
    aruco_probe.py, record_demo.py, diag_latency.py   Webots tools
cloud/                   preemption-tolerant GCP training (spot VMs)
models/README.md         model manifest: scene contract and evaluation command per checkpoint
docs/                    documentation, figures, recording scripts (docs/video/*.sh)
```

Trained checkpoints and logs live in `logs/` (git-ignored; backup in GCS).

## Setup

Simulation and training (conda):

```bash
conda create -n robosuite python=3.10 && conda activate robosuite
pip install robosuite==1.5.1 mujoco==3.3.7 numpy==1.26.4 \
            "stable-baselines3[extra]==2.3.2" gymnasium==0.29.1 torch pyyaml opencv-python   # >= 4.7 includes cv2.aruco
```

ROS 2 side: Ubuntu 22.04, ROS 2 Humble, `ros2_kortex` (Kinova upstream) for the robot,
MASKOR `webots_ros2_spot` (branch `kinova_gen3`) for Webots. The bridge runs with the conda
interpreter, which works with ROS because both are Python 3.10:

```bash
source /opt/ros/humble/setup.bash
~/miniconda3/envs/robosuite/bin/python ros2_bridge/bridge_node.py ...
```

Two pitfalls: conda's `base` env must not be active in ROS terminals (`conda config --set
auto_activate_base false`), and every script that loads a PPO model blocks TensorFlow
(`sys.modules["tensorflow"] = None`) before importing SB3, otherwise `PPO.load` segfaults.

## Simulation

```bash
# evaluate the hardware model in its scene (command and flags: models/README.md)
python training/compare_models.py "arm_d=models/arm_d_98123552.zip" \
  --robot Kinova3_6DOF --episodes 100 --seed 1234 --horizon 2000 \
  --kinova-limits --acc-limits --acc-mode scale --action-delay 0 \
  --estop-config training/configs/ppo_board_6dof_estop_hw.yaml \
  --spot-body --spot-front-cam --base-x-offset=-0.34 \
  --init-qpos="0.0,1.4692,-2.2410,3.1403,-2.0200,3.1416"

# record the same episodes (seed = 1234 + episode index from the CSV)
bash docs/video/record_arm_d.sh

# train / resume (every config header has its launch command)
python training/train_board.py --config training/configs/arm_d.yaml \
  --resume models/arm_sb_90123552.zip --timesteps 8000000

# offline check of the bridge core (observation bit-exact, closed loop through the core)
python training/verify_obs_core.py --episodes 3
```

`--timesteps` on resume means additional steps. Any evaluation must use the same scene flags
as training; a model loads without error in a different scene and only scores low.

## Lab runbook (ALeRT lab, lab driver `kortex_ros2_python`, supervisor GUI)

Current hardware model: **P85GL** (`models/arm_p85gl.zip`), scene **`p85gl`**, start pose
`rl_look_flip`, lying Spot (docs 6.109). Per-session checklists: `docs/CHECKLISTA_*.md`.
The section after this one (`ros2_kortex`) is the older Webots-era path.

**Machines.** Laptop: bridge, GUI, measurement (conda + system ROS Humble). max1 (PC on Spot,
`ssh max1` = `max1@192.168.50.10`): lab driver, zenoh router, wrench publisher, bags.
Arm: `192.168.50.9`. Wi-Fi **ALeRT-4G** (not `Robolab`). Laptop ROS via zenoh client
(`~/.bashrc`):

```bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
export ZENOH_CONFIG_OVERRIDE='mode="client";connect/endpoints=["tcp/192.168.50.10:7447"]'
ping -c1 192.168.50.10 && ping -c1 192.168.50.9
```

**Never** run `mock_labpy.py` / `dummy_run.sh` on this RMW: the mock publishes the arm's topics.
They use `rmw_fastrtps_cpp` + `ROS_LOCALHOST_ONLY=1` themselves.

### 1. max1: arm stack (if `ros2 topic list` is empty)

Normally started from the Steam Deck. By hand, in your own tmux session (in a foreign tmux window
never press Ctrl+C, leave with `Ctrl+b d`):

```bash
ssh max1
tmux new -s rl_arm          # or: tmux attach -t rl_arm
ros2 launch kortex_ros2_python manipulator_launch.py
# second window (Ctrl+b c): the Kinova Vision camera node (kinova_vision), as started by the lab
```

**Spot driver OFF** during runs: with it the arm's `/joint_states` stop for ~3 s
(`docs/PROBLEM_spot_driver_joint_states.md`). **Steam Deck locked.**

### 2. max1: force feedback (required: the bridge's force limit needs it)

```bash
# copy once from the laptop: scp ros2_bridge/tools/kortex_wrench_pub.py ros2_bridge/tools/kortex_poses.py max1:~/
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python3 ~/kortex_wrench_pub.py --ip 192.168.50.9 --rate 40     # own tmux window, keep running
```

### 3. Saved poses in the arm (once; `kortex_poses.py` on max1)

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python3 ~/kortex_poses.py list                       # saved actions
python3 ~/kortex_poses.py read                       # joint angles now
python3 ~/kortex_poses.py save rl_look_flip 0 328.1 216.7 180 348.5 270   # saves, no motion
python3 ~/kortex_poses.py goto-angles 0 328.1 216.7 180 348.5 270 --speed 10   # slow first move, asks 'yes'
```

The GUI calls actions by name; needed: `nuc`, `rl_look`, `Home`, `rl_via`, `rl_start`,
`rl_look_flip` (angles in `ros2_bridge/robots/labpy.py`, `POSES_DEG`). Allowed moves:
`nuc - rl_look - Home - rl_via - rl_start` one leg at a time, `nuc <-> Home`,
`rl_look <-> rl_look_flip`.

### 4. Laptop: checks before a run

```bash
source /opt/ros/humble/setup.bash
ros2 topic list | grep -E "joint_states|twist_controller|goto_position|kinova_color|kinova_tool_wrench"
ros2 topic hz /joint_states --window 500        # steady ~1000 Hz; drops to ~30 = Spot driver on
ros2 topic hz /kinova_color/compressed          # ~15 Hz (camera tracking)
ros2 topic hz /kinova_tool_wrench               # ~40 Hz (step 2)
ros2 topic hz /twist_controller/commands        # with the bridge off: nothing (Deck locked)
ros2 topic echo /joint_states --once            # angles in rad
```

| topic | type | from | use |
|---|---|---|---|
| `/joint_states` | JointState | lab driver | arm state (1 kHz) |
| `/twist_controller/commands` | TwistStamped | bridge | tool twist, driver scales x0.5, dead band 0.05, stop after 0.2 s |
| `/goto_position`, `/goto_position/result` | String, Bool | GUI | run a saved action by name |
| `/kinova_color`, `/kinova_color/compressed`, `/kinova_color_camera_info` | Image, CompressedImage, CameraInfo | camera | Measure (caps), `--track` |
| `/kinova_tool_wrench`, `/kinova_joint_torques` | WrenchStamped, JointState | `kortex_wrench_pub` | force limit, contact analysis |
| `/rl_supervisor/status`, `/rl_supervisor/cmd` | String | bridge / GUI | run state, operator keys |

### 5. max1: bag (new name for every run; stop with Ctrl+C before copying)

```bash
mkdir -p ~/bags
ros2 bag record -o ~/bags/$(date +%F_%H%M)_p85gl /joint_states /twist_controller/commands \
  /kinova_tool_wrench /kinova_joint_torques /rl_supervisor/status /rl_supervisor/cmd /kinova_color/compressed
# no metadata.yaml after an unclean stop:
ros2 bag reindex ~/bags/<dir>
# laptop, afterwards (the laptop disk is nearly full: copy only what is needed):
scp -r max1@192.168.50.10:~/bags/$(date +%F)_* logs/hw/$(date +%F)/
```

### 6. Laptop: supervisor GUI (runs the bridge and Measure itself)

```bash
cd ~/Batchelor/sim2real-kinova-ppo-rl-in_robosuite
source /opt/ros/humble/setup.bash
/usr/bin/python3 ros2_bridge/tools/supervisor_gui.py      # system Python; the bridge runs in conda
```

Settings: scene `p85gl` (loop pose switches to `rl_look_flip`), `target wall 0.02`,
`pressed wall 0.04`, `force limit 50`, `--track` ON, keep the full measured board orientation, sequence `0,1,2,3,4`,
csv `logs/hw/<date>/gl1.csv` (the GUI appends `_b0`, `_b1`, ...).

1. Arm at `rl_look`; first with `--no-send` and **Loop**: rl_look → Measure → rl_look_flip → bridge.
   The log must show `|q - start| max` below 2 deg, `[track] camera tracking on`,
   `[force] limit on: 28-50 N ...`. (`q1` 6.28 in the raw line is fine: unwrapped before the policy.)
2. Untick `--no-send`, **Loop** with `0` first, then the rest.
3. Keys: **Space** = latched, **R** = retry the same button after a new Measure (~50 s without
   a latch), **N** = skip, **Esc** = stop (not an emergency stop; does not stop a running goto).
4. Interrupted loop: latched caps (checked by hand) go into `latched`, then Loop again.

STOP (Esc / E-stop): arm pushes the housing and Spot moves; gripper slides on a cap > 5 s;
`trk` jumps > 3 cm with nothing moving; image lag > 0.5 s.

### 7. Bridge without the GUI (same arguments the GUI uses)

```bash
PY=~/miniconda3/envs/robosuite/bin/python
$PY ros2_bridge/bridge_node.py --scene p85gl --backend labpy --board <x,y,z from Measure> --sequence 0 --operator-topic \
  --target-wall 0.02 --pressed-wall 0.04 --force-limit 50 --track --steps 2400 --no-send \
  --log-csv logs/hw/$(date +%F)/manual.csv
```

### 8. Rehearsal without the arm (laptop only, isolated RMW)

```bash
bash ros2_bridge/tools/dummy_run.sh test1 p85gl     # mock driver + bridge, 5 buttons, logs in logs/dummy/
```

## Running on the robot (ros2_kortex, Webots-era path)

Three terminals with `source /opt/ros/humble/setup.bash`. Commands below use
`PY=~/miniconda3/envs/robosuite/bin/python`; outputs go to `logs/hw/` (`mkdir -p logs/hw` first).

**1. Driver.** Start `ros2_kortex` for the 6DOF arm, then make sure both controllers are
loaded: the joint trajectory controller active and `twist_controller` loaded (the bridge
switches between them itself).

```bash
ros2 launch kortex_bringup gen3.launch.py robot_ip:=<ROBOT_IP> dof:=6 gripper:=robotiq_2f_85
ros2 control list_controllers        # joint_trajectory_controller active, twist_controller present
ros2 run controller_manager spawner twist_controller --inactive   # only if it is missing
```

With the apt packages `kortex_description` 0.2.3 and `robotiq_description` 0.0.1, xacro fails
with `Invalid parameter "isaac_joint_commands"` (the 2F-85 macro does not declare it). Fix: an
overlay copy of `robotiq_description` whose `robotiq_2f_85_macro.urdf.xacro` declares
`isaac_joint_commands` and `isaac_joint_states`, placed first on the path before the launch:
`export AMENT_PREFIX_PATH=~/ros2_overlays/robotiq_fix:$AMENT_PREFIX_PATH`.

**2. Deadman** (before the bridge, for the whole session). `twist_controller` keeps executing
its last command; if the bridge dies, the deadman sends zeros and switches back to the JTC.

```bash
$PY ros2_bridge/tools/deadman.py
```

**3. Bridge.** At start it homes along a collision-checked path, compares its FK with the
robot's TF (refuses to run above 5 mm / 2 deg), switches to `twist_controller`, and on exit
always sends zeros and switches back to the JTC. `--speed-scale` < 1 reduces the caps for
first runs (this changes the dynamics, so judge directions only).

```bash
# a) step test: twist pulses per axis, no policy; writes step_test_raw.csv and step_test_filter.json
$PY ros2_bridge/bridge_node.py --backend kortex --home-safe --step-test --step-out logs/hw/step_test

# b) in-air test without the board: the board is virtual (nominal pose relative to the base),
#    the virtual wall stops the arm where the real board would be
$PY ros2_bridge/bridge_node.py --backend kortex --home-safe --board nominal \
    --filter-json logs/hw/step_test_filter.json --speed-scale 0.3 \
    --sequence 2,1,4,0,3 --steps 2000 --log-csv logs/hw/air.csv

# c) with the real board: no virtual wall (it failed with a real board), operator detects presses
$PY ros2_bridge/bridge_node.py --backend kortex --home-safe --board <x,y,z[,rx,ry,rz]> --no-wall \
    --filter-json logs/hw/step_test_filter.json --sequence 2,1,4,0,3 --operator \
    --steps 6000 --log-csv logs/hw/board.csv
```

Operator keys (each followed by Enter): **Enter** = button latched (next target), **n** =
skip, **q** = stop. Ctrl+C also stops safely.

**Before the first session, still to do on the robot:**
- read the tool TCP from the Kinova Web App and pass it as `--tool-tcp-z` (default 0.1448 m
  assumes the TCP is set at the grip point);
- `--board aruco` on the robot needs the wrist-camera extrinsic from the Kinova Vision
  calibration added to `aruco_board.py` / `--cam-extrinsic` (today only the Webots value
  exists), the real camera topics checked against the `kortex` profile in `bridge_node.py`,
  and the marker placement on the board measured (`P_BOARD_MARKER`). Until then pass the
  board pose by hand (`--board x,y,z`, base frame, metres) or use `nominal`;
- park Spot so the board sits within the measured tolerance: from 2 cm farther to 4 cm closer
  than in training (board centre at about x = 0.84 m in the arm base frame).

**Rehearsal without the robot.** `mock_kortex.py` imitates the driver (wrapped joint angles,
TF, TOOL-frame twist that holds its last command, JTC, controller manager). Run it instead of
step 1 and use the same commands. It checks the bridge logic, not the policy's success.

```bash
$PY ros2_bridge/tools/mock_kortex.py --dead 0.04 --tau 0.06 --gain 0.95
```

## Webots (sim2sim)

`--backend ik` (Jacobian steps streamed to the JTC) or `--backend servo` (MoveIt Servo), with
`--board webots` (ground truth from the world file) or `--board aruco` (wrist camera). Webots
verifies kinematics, the observation, ArUco and the stand-off; it cannot measure task success
(its buttons have no physics and the model has a 2F-140 gripper). Details: docs 6.58-6.60.

## Training in the cloud

`cloud/` contains the scripts used for the four-arm control campaign: `bundle.sh` packs the
repo and start checkpoint to GCS, `startup.sh` provisions a spot VM idempotently, `run_arm.sh`
resumes from the highest checkpoint after preemption and shuts the VM down when done. See
`cloud/README.md`.

## Acknowledgements

The simulation is built on robosuite:

```bibtex
@inproceedings{robosuite2020,
  title={robosuite: A Modular Simulation Framework and Benchmark for Robot Learning},
  author={Yuke Zhu and Josiah Wong and Ajay Mandlekar and Roberto Mart\'{i}n-Mart\'{i}n and Abhishek Joshi and Soroush Nasiriany and Yifeng Zhu and Kevin Lin},
  booktitle={arXiv preprint arXiv:2009.12293},
  year={2020}
}
```

Other software and work used in this project:

- **MuJoCo**: E. Todorov, T. Erez, Y. Tassa, *MuJoCo: A physics engine for model-based
  control*, IROS 2012.
- **Stable-Baselines3**: A. Raffin et al., *Stable-Baselines3: Reliable Reinforcement Learning
  Implementations*, JMLR 22(268), 2021.
- **PPO**: J. Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
- **ros2_kortex** (Kinova ROS 2 driver): https://github.com/Kinovarobotics/ros2_kortex
- **Gen3 6DOF MJCF model** adapted from https://github.com/goldengeko/robosuite_training_examples
- **Webots Spot + Gen3 world** (MASKOR, FH Aachen): https://github.com/MASKOR/webots_ros2_spot
