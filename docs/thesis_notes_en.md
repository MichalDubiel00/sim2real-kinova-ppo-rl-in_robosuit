# Thesis notes (EN): RL button pressing with a Kinova Gen3 6DOF on Spot, sim2real

Condensed English companion to `docs/project_documentation_pl.md` (the full Polish lab
journal). This file keeps what a thesis needs: the problem, the design,
results with their exact conditions, negative results, lessons and open issues.
Section references like *(PL 6.25)* point to the journal for raw tables and logs.
Updated 28 December 2026.

**Reporting rule used throughout.** Every success rate is given with its horizon (h, in
control steps at 20 Hz; h = 2000 is 100 s) and its environment version (E-A ... E-H,
section 3.7). Models load without error after geometry changes; the only symptom of a
mismatched evaluation is a low score, so a number without its environment is meaningless.

---

## 1. Problem

- **Task.** RoboCup Rescue "omniboard": press five emergency-stop buttons mounted on a
  cross-shaped panel (front face + four 45-degree bevels, cross rolled 45 degrees on the
  wall), in an order given by an operator.
- **Robot.** Kinova Gen3 **6DOF** (the lab variant, not the stock 7DOF of robosuite) with a
  Robotiq 2F-85 gripper, mounted on a Boston Dynamics Spot.
- **Approach.** PPO policy trained in robosuite/MuJoCo; deterministic supervisor around it on
  hardware; transfer through ROS 2 (`ros2_kortex`).
- **Core design principle.** The policy only sees quantities reproducible on the robot.
  Target pose comes from perception (ArUco), never from privileged simulator state. Task
  logic (target order, press detection) and safety live outside the policy.

## 2. Software and hardware stack

| component | version / note |
|---|---|
| robosuite | 1.5.1 (OSC_POSE inside the BASIC composite controller) |
| MuJoCo | 3.3.7 |
| stable-baselines3 | 2.3.2, PPO, `MlpPolicy` [256, 256] |
| gymnasium / numpy / PyTorch | 0.29.1 / 1.26.4 / 2.12 |
| ROS 2 | Humble; `ros2_kortex` (Kinova upstream) on hardware |
| Webots | R2025a, MASKOR `webots_ros2_spot` branch `kinova_gen3` (sim2sim only) |
| training hardware | laptop i7-9750H 6C/12T, RTX 2060, 15 GB RAM; GCP `e2-standard-8` spot VMs |

Throughput: MuJoCo on CPU is the bottleneck (GPU ~1 %). ~150-290 env steps/s on the laptop
with 8 `SubprocVecEnv` workers, 164-180 on the cloud VMs. A 4M-step fine-tune is ~4-6.5 h.

## 3. Simulation environment (`envs/button_board.py`)

### 3.1 Scene and robot

- Arm base on a rigid mount at the measured Spot height; the board's back face on a wall.
- Final geometry (from the MASKOR Webots model, measured via TF, PL 6.24): board centre
  z = 0.64 m, arm base z = 0.62 m, socket radius 0.107 m, cross rolled 45 degrees.
- Final stand-off and start pose (PL 6.42): `base_x_offset = -0.34` (base 0.763 m from the
  wall face), `init_qpos = [0, 1.4692, -2.2410, 3.1403, -2.0200, 3.1416]`, chosen for
  manipulability (sqrt(det J J^T) 0.050 vs 0.023 at -0.18), joint-limit margin (0.389 rad),
  wrist-camera view of the board (3/5 buttons in frame, align 8.4 degrees) and OSC stability
  (drift 0.017 rad in 30 zero-action steps). Access to the board *improves* with distance:
  close up the arm folds near singularities.
- Spot body (16 boxes of `Spot.proto`, rotations included) and the front Kinect bar as
  collision obstacles (PL 6.42).
- 6DOF model adapted from goldengeko/robosuite_training_examples; two fixes were required:
  `init_qpos` copied from 7DOF without remapping pitch joints, and missing
  `conaffinity="0"` causing a permanent phantom base-shoulder contact (-14.4 mm) during the
  first 5.2M steps of 6DOF training (PL 6.7, 6.9).

### 3.2 Action and control

- 7-D action in [-1, 1]: 6-D OSC_POSE delta in the base frame (+ gripper, overridden to
  "closed"). Default output_max 0.05 m / 0.5 rad per step; 20 Hz control, 500 Hz physics.
- In robosuite the realised TCP velocity is a first-order filter of the action, not a gain:
  v[t+1] = alpha v[t] + beta a[t], R^2 0.87-0.97 vs 0.05-0.71 for v = k a (2484 steps of
  `arm_d`, PL 6.56). Translation time constant ~0.5 s, rotation ~0.16 s; realised speeds sit
  on the twist caps (p95 0.50 m/s, 0.87 rad/s).

### 3.3 Observation (120-D for 6DOF)

60 unique values duplicated by robosuite's `*-state` aggregates: joint pos/cos/sin/vel (24),
`eef_pos` (absolute, world frame), `eef_quat`, `eef_quat_site`, gripper qpos/qvel (12),
`target_relative_pos`, `target_distance`, `target_onehot` (5), `target_press_axis`,
`eef_align_with_target`. Contract in `envs/obs_contract.json`. Button depressions are
deliberately absent (the real board is not wired).

Pitfalls found during transfer (PL 6.26-6.27, 6.57):
- `eef_pos` is absolute, not base-relative; `eef_pos` comes from a site and `eef_quat` from a
  body (robosuite issue #298), with different quaternion sign conventions.
- `eef_pos`/`eef_quat` lag `joint_pos` by one 2 ms physics substep (positions computed before
  integration); the bridge reproduces this artifact.
- The gripper block (12 of 60 values) moves the policy disproportionately: a sign/statistic
  error there changed |a| from 0.94 to 0.45.

### 3.4 Reward (final = v2.3)

```
r = 10 (d_prev - d)                         potential-based approach shaping
  + 0.05 exp(-8 d) + dense_align_coef exp(-3 theta)
  + 25 [target pressed] + 100 [all five]    episode terminates on success
  - collision_cost [arm/board or wall contact] - 0.01 ||a||^2 - action_rate_cost ||a_t - a_{t-1}||^2
r_norm = r / 225
```
A press counts only with a gripper finger on the cap (finger gate, v2.2+); arm-link contact
with a button is penalised like a collision (v2.3). Optional terms used in curricula: depth
shaping `depress_shaping_k` with reward clipping at activation + 1 mm, Spot-body contact cost.
Reward always uses ground truth; noise exists only in observations.

### 3.5 Button model

- Original: linear spring 500 N/m, 15 mm travel, activation at 12 mm (~6 N). Arbitrary; the
  "realistic" label had no source (PL 6.33).
- Datasheet E-stop: 5 mm stroke, 25 N, latching. The sim was 4x too soft and 2.4x too deep.
- Final model (PL 6.34): non-linear latching profile, 10 -> 20 N up to 4 mm, drop to 5 N,
  6 mm stroke, latch = press (activation 5.9 mm), force via `qfrc_applied`, hard kinematic
  end stops (MuJoCo soft limits yielded 8 mm under a 15 N preload).

### 3.6 Domain randomisation and fidelity layers

| item | value | type |
|---|---|---|
| board position noise | +-6 cm (Y, Z) per episode | randomisation |
| perception bias / per-step noise | +-15 mm / 5 mm | randomisation (ArUco-scale) |
| press-axis noise | 0.05 rad per episode | randomisation |
| arm base height | +-3 cm per episode | randomisation (only measured transfer failure mode, PL 6.22) |
| joint velocity limits | 1.39 / 1.22 rad/s, proportional scaling | fidelity (Gen3 manual table 46) |
| tool twist caps | 0.5 m/s, 0.8727 rad/s | fidelity (Cartesian joystick mode) |
| joint acceleration limits | 5.2 / 10.0 rad/s^2, proportional scaling | fidelity (table 48, hard) |
| acceleration-limit multiplier | [0.6, 1.4] per episode (from e6ab on, inherited by `arm_sb`/`arm_d`) | randomisation (variant B, PL 6.46) |
| loop dead time | 0-2 control steps, drawn per episode | randomisation from measurement |
| E-stop profile | 20 N / 6 mm latching | fidelity |

Limits are enforced in a hook after every physics substep (clip/scale velocity, then
q = q_prev + v dt), verified on the physical effect, not on the parameter (PL 6.32, 6.37).

### 3.7 Environment versions (needed to read any number)

| id | date | what defines it |
|---|---|---|
| E-A | July | 7DOF, original (wrong) geometry: base effectively 1.56 m, board 1.24 m, no roll, no wall |
| E-B | 08-02/05 | 6DOF, audited geometry (board 0.60, base 0.65, roll 45), physical wall from 08-05 |
| E-C | 09-01 | Webots-measured geometry (0.64 / 0.62 / r 0.107) + perception-level noise |
| E-D | 09-15 | + Gen3 manual velocity limits (scale) and tool caps, E-stop 20 N / 6 mm |
| E-E | 10-02/04 | + Spot body and camera, stand-off -0.34, new start pose |
| E-F | 10-05/06 | + acceleration limits 5.2/10 in per-joint `clip` |
| E-G | 10-07/09 | acceleration limits in `scale` semantics (as the firmware); training keeps the per-episode limit multiplier [0.6, 1.4] from e6ab |
| E-H | 10-09/10 | + training with dead time [0, 2] steps; evaluated at d = 0/1/2 |

## 4. Training methodology

- PPO, lr 3e-4 (fine-tunes 1e-4, final ones 3e-5), n_steps 2048, batch 64, 10 epochs,
  gamma 0.99, lambda 0.95, clip 0.2, 8 envs; `target_kl` 0.03 and `log_std_max` 0.0 from
  September on.
- Curriculum that worked: scratch on loose conditions (free gripper, no finger gate,
  collision cost 0.5, depth shaping) -> fine-tunes that tighten towards the hardware
  protocol, one variable at a time. Scratch directly on the full v2.3 reward collapses to
  "do nothing" (0/20 7DOF, 0/100 6DOF `sc2_full`).
- Evaluation: `training/compare_models.py`, paired episodes (np.random re-seeded with
  seed + k before episode k), so every model sees identical boards, orders and noise
  sequences. Paired sign/binomial tests on discordant pairs; Wilson 95 % CI for n = 100.
  Fisher's exact test (printed by the tool) is too conservative for paired designs
  (0.079 vs 0.00098 on the same data, PL 6.23).
- Pre-registered criteria were written into configs before each run and judged literally.

## 5. Results timeline (main line only)

| stage | model | env, h | result | PL |
|---|---|---|---|---|
| 7DOF reward v2, scratch | v4 @6M | E-A, h1000 | 89/100 | 6.3 |
| 7DOF v2.1 (collision 5.0, action rate) | @8M | E-A, h1000 | 100/100, collisions 15.8 -> 2.4 steps/ep | 6.3 |
| 7DOF v2.3 (finger gate) | @10-12M | E-A, h1000 | 85-90/100 | 6.3 |
| 7DOF + supervisor with retry | v2.3 | E-A, 75 s | 92/100 | 5.2 |
| 6DOF v4-like on fixed geometry | 6M | E-B, h1000 | 0/50 (depth stalls at 7.6 mm) | 6.16 |
| + depth shaping (one variable) | depress_ft 14.23M | E-B, h1000, free gripper, no wall | 80/100 | 6.17 |
| hardware protocol (closed gripper, gate, v2.3) | s2 16.43M | E-B + wall | 51 / 74 / 85 at h 1000/1500/2000 | 6.19-6.23 |
| Webots geometry + noise | s2 | E-C, h1500 | 53/100 (before) | 6.24 |
| log_std clamp, scratch -> fine-tune | ft_sc1_v23_long 15.91M | E-C, h1500 | 76/100, collisions 37.2 -> 7.9 | 6.25 |
| same model under manual limits + E-stop | model A | E-D, h2000 | 1/20 | 6.37 |
| fine-tune in hardware envelope, lr 1e-4 | 17.81M | E-D, h2000 | 7/40, then degrades to 0/40 | 6.38 |
| same, lr 3e-5, +6M, +6M | 28.02M | E-D, h2000 | **92/100**, 23.9 s, 2.3 collision steps | 6.39-6.40 |
| 28.02M in the Spot scene, unchanged | 28.02M | E-E, h2000 | 20/40, 446 Spot-contact steps/ep | 6.42 |
| new stand-off + start pose, fine-tune | spot_e2b 50.22M | E-E, h2000 | 100/100, 7.4 s | 6.42 |
| + acceleration limits (clip) | e5 74.12M | E-F, h2000 | 38/40, 17.5 s | 6.44-6.45 |
| | e6ab 86.12M | E-F, h2000 | 100/100 (clip); 99/100, collisions 14.65 in `scale` | 6.50-6.51 |
| train in `scale`, acc penalties removed | arm_sb 90.12M | E-G, h2000 | **100/100**, 12.8 s, collisions 6.98 (median 4) | 6.51 |
| + dead-time randomisation [0,2] | **arm_d 98.12M** | E-H, h2000 | 98 / 99 / 98 % at d = 0/1/2 | 6.55 |

**Hardware model: `arm_d`** (`models/arm_d_98123552.zip`).
Compared with `arm_sb` on identical seeds: lower collisions at every delay
(3.46 vs 6.98 at d=0, p = 0.0002; 5.62 vs 10.15 at d=1, p = 0.041; 18.74 vs 30.68 at d=2,
p < 0.0001), 98 vs 93/100 at d = 2, at the cost of 2 lost episodes at d = 0 (98 vs 100/100,
p = 0.50). Revert to `arm_sb` only if hardware shows dead time persistently < 50 ms without a
tail. Contract of the scene per checkpoint: `models/README.md`, `training/configs/arm_d.yaml`.

## 6. Key findings (what the thesis can argue)

### 6.1 Penalties added to a working policy mostly failed; structural changes worked
Six attempts to fix behaviour through reward failed: v2.2 finger-misuse penalty (0/100, the
policy learned to avoid buttons), v2.4 contact-quality penalties (85 -> 70 -> 43 %), v2.5
corrected penalties (83 -> 61 %), s3 reward clipping (no effect, more collisions), approach
speed penalty (no effect), acceleration-demand penalty (measured controller ripple, PL 6.48).
The v2.4 collapse had a measurement artefact at its root: the target advances on the press
step, so the lingering contact with the just-pressed cap was taxed as "wrong button"
(~93 % of all "wrong contact" steps). The one success was `collision_cost` 0.5 -> 5.0 for
arm/board contact (collisions 4.7x lower). What did work were structural changes: geometry,
horizon, a log_std clamp, the right limit semantics, the stand-off.
This is an empirical observation for penalties added during fine-tuning, not a general rule:
other reward designs (e.g. an action-rate weight ramped up over training, as in standard Isaac
Lab tasks) were not tested and remain a legitimate option, e.g. for jitter at 8 Hz.

### 6.2 The horizon was hiding most of the "plateau"
`s2` at h = 1000 / 1500 / 2000: 51 / 74 / 85/100, paired 23:0 and 11:0. The max success
time always sat just under the limit (959/1000, 1429/1500, 1926/2000): for a truncated
distribution the observed maximum always looks safe. The same reasoning error was made twice
in a row (PL 6.21, 6.23).

### 6.3 Geometry audit: four defects invalidated a month of 6DOF results (PL 6.15)
Forced-closed gripper from step 0 (costs 32 pp on a trained 7DOF policy, A/B 33/40 vs
20/40), arm base 0.91 m too high (`set_base_xpos` sets the pedestal bottom), board at 1.20 m
instead of 0.60 m, missing 45-degree roll. The "hard button btn3" and "6DOF manipulability"
explanations were wrong; btn3 was simply the farthest button in a wrong scene (7DOF hits it
95/100 under the same code). After the fixes, the 7DOF v2.3 model scored 0/100 on the new
geometry; ablation: relative target encoding absorbs the board roll (D: 2.04 presses/ep), but
moving the base is fatal (C: 0.12), because joint angles and `eef_pos` are absolute.
**Consequence for transfer: the arm mounting height must match the simulation.**

### 6.4 log_std explosion made the policy bang-bang (PL 6.25)
Entropy bonus plus SB3's pre-env action clipping gave a free reward channel: sigma grew to 21,
|mu| to 14.8, 96 % of action components saturated, so the policy was a switch, not a
regulator. A callback capping log_std at 0 (sigma <= 1) gave, at matched budget (~16M):
53 -> 76/100 (paired 34:11, p = 8e-4), collisions 37.2 -> 7.9 steps/ep, smoothness 2.4x.
A first sweep wrongly "refuted" this hypothesis by comparing 4-6M-step runs with a 16M-step
baseline; the run evaluated at 7.59M as "flat" broke through 0.5M steps later.

### 6.5 Velocity limits: the right number and the right semantics (PL 6.31-6.40)
- Applying 0.8727 rad/s per joint (from `joint_limits.yaml`) dropped the best model to 0/40,
  and three curricula, a fine-tune and a scratch could not recover it.
- The Gen3 manual (R07) showed that 0.8727 is the admittance/force-control limit; Cartesian
  joystick (twist) mode uses 1.39 / 1.22 rad/s with **proportional scaling of all joints**
  (direction preserved) plus tool caps 0.5 m/s / 0.8727 rad/s.
- The first limit implementation leaked (wrist up to 2.9x the limit, saturating qvel before
  the step), and an OOM came from a reference cycle in the limit hook (old MjSim freed only by
  cyclic GC). Both found by testing physical effect and memory over many hard resets.
- With the correct envelope, a fine-tune at lr 1e-4 peaked at 25 % and degraded; the same at
  lr 3e-5 rose steadily to 92/100 (std decreasing instead of saturating at the clamp).

### 6.6 Acceleration limits and a measurement-scale error (PL 6.44-6.49)
- Table 48 hard limits 5.2 / 10 rad/s^2: the 100/100-in-5.5 s model relied on 15-27 rad/s^2
  peaks; the honest hardware number became 39/40 in 18.8 s.
- "Demand above the limit" (62 -> 78 % of steps) was chased for three stages. It was not a
  pathology: with the limiter in the loop, demand above it neither helps nor costs, so its
  gradient is zero (the clipped-action problem of Fujita & Maeda, ICML 2018).
- The penalty and the saturation sensor were computed per 2 ms substep, where the OSC ripple
  of low-inertia wrist joints reads hundreds of rad/s^2 even with zero action (MuJoCo's
  qacc is (v+ - v)/h and depends on h). At the 50 ms control scale typical motion fits the
  envelope; only peaks violate it.
- robosuite's `LinearInterpolator` cannot be added after training (0/8); smoothing filters
  (EMA) and command-rate limiters also destroy a trained closed-loop policy. **Envelope and
  smoothness must be inside training, never in the execution path.**

### 6.7 Clip vs scale semantics and control arms (PL 6.50-6.51)
Our per-joint `clip` for accelerations flattered the policy: in `scale` (firmware semantics)
collisions doubled (7.02 -> 14.65, p = 0.035, effect in the tail). Four parallel cloud arms
from one checkpoint, +4M each, one change per arm:

| arm | change | collisions mean (median) | time |
|---|---|---|---|
| K | none (control) | 14.91 (8.0), vs e6ab p = 0.55 | faster, p = 0.022 |
| S | train in `scale` | 6.59 (4.0), vs K p = 0.0001 | same as K |
| SM | `scale` + tighter 4.0/8.0 limits | 15.13 (3.0) | 21.7 s, slower |
| SB | `scale`, acceleration penalties removed | 6.98 (4.0), 100/100 | 12.8 s |

The control arm separated two effects: collisions improve because of the semantics, speed
because of the extra steps. Without arm K the improvement of S would have been unattributable,
which is exactly what happened in an earlier stage (PL 6.46).

### 6.8 Scene geometry beats penalties (PL 6.42)
Adding Spot's body to the scene dropped the 92/100 model to 20/40 with 446 contact steps/ep.
Two stages of Spot-contact penalty (up to 5.0) reduced contact 5.9x at a loss of success.
Moving the stand-off by 24 cm gave contact 0.0 and collisions 0.2 immediately. A symmetric
start pose (j1 = 0) fixed a 0/40 mirror button caused by an optimiser bound at j1 = -0.4.

### 6.9 Dead time (PL 6.52-6.55)
- robosuite has zero loop delay. `arm_sb` without delay training: 40/40 at 1 step (50 ms),
  37/40 at 2 steps, 30/40 at 3 steps; the cliff is between 50 and 100 ms.
- Webots measurement: median 24 ms, range 0-80 ms (sim clock). Kinova documents 40 Hz
  high-level commands and feedback (25 ms quantisation each way).
- Training with delay drawn per episode from [0, 2] steps (range from measurement, unlike the
  failed `gain_rnd` [0.3, 1.2] guess that raised collisions 9.4x) improved collisions and time
  at every delay without hurting success. The failure mode at d = 2 is the same for both
  models (horizon exhausted, contact with Spot's body) but rarer and lighter after training.
- Not modelled: perception delay; no action history in the observation (Katsikopoulos &
  Engelbrecht 2003, DiAReL), so the delayed problem is not Markov for the policy.

### 6.10 Press detection on hardware
Force + TCP kinematics cannot detect presses for these policies: they push at > 20 N for tens to
hundreds of steps before activation, with the TCP up to 10 cm off the button axis (7DOF v2.3,
PL 5.2). For `arm_d` a geometric grip-point criterion catches at best 32/150 activations: at
activation the gripper is at a median 49 degrees to the press axis with 30 mm lateral offset
(it presses with the side of the fingers, PL 6.61). First hardware sessions therefore use the
operator as the detector (the E-stop latch is visible); a "virtual button" (gripper geometry
penetration into the cap, in the bridge's MuJoCo model) is the next automatic candidate.

## 7. Sim2sim in Webots

What Webots verified: kinematics (core FK vs Webots TF 0.2 mm, 0.00 degrees), the observation
vector (blocks equal to 0.17 mm; actions equal to 0.001), stand-off reproduction, ArUco
perception (1.1 mm, 0.88 degrees), and the direction of the first approach.

What Webots cannot measure: policy success. Buttons have no physics, the arm passes through
the board, the gripper is a 2F-140 instead of the 2F-85, and the execution path realised only
~13-14 % of commanded motion through MoveIt Servo or a joint trajectory controller. Root cause
found late (PL 6.60): the Gen3 proto motors had no `controlPID`, so Webots used P = 10
(tau = 0.1 s); with P = 40 realisation rose to 1.00 (translation) and 0.80 (rotation). Earlier
"ceilings" were also partly caused by trajectory horizons shorter than the control period
(goal preempted every step) and by command flooding (each new trajectory replaces the old).
Even with these fixes the closed loop does not complete the task (0/5 on a sequence).

## 8. Hardware deployment pipeline (`ros2_bridge/`)

```
Kortex /joint_states (wrapped to [-pi, pi])
  -> JointUnwrapper (continuous j1/j4/j6 branch anchored at init_qpos)
  -> ObsCore: same angles in the training MuJoCo model -> exact [120] observation
     board pose from ArUco (or nominal), gripper block = training medians
  -> PPO arm_d
  -> ActionToTwist: robosuite filter v+ = alpha v + beta a, caps 0.5 m/s / 0.8727 rad/s
  -> base -> TOOL frame, grip point -> Web App TCP (v += w x r)
  -> /twist_controller/commands (firmware: proportional joint scaling)
```

- **FK from MuJoCo, not TF.** Hand-built conventions (grip offset 0.1448 m, flange rotation,
  quaternion sign rule) broke on the `arm_d` pose; the core reuses the training model and
  reads robosuite observations directly. Offline verification: proprioception bit-exact;
  closed loop with median gripper values 96/100 vs 98/100 with true values (n = 100,
  McNemar p = 0.69, pre-registered fine-tune criterion not met).
- **Startup check.** Core FK vs robot TF must agree within 5 mm / 2 degrees or the bridge
  refuses to run (wrong joint zeros, directions or frames).
- **Unwrapping is critical.** In `arm_d` episodes j6 is always in [3.14, 6.37] and j4 exceeds
  pi in 71 % of steps; `ros2_kortex` wraps to [-pi, pi].
- **Controllers.** JTC for homing (collision-checked path in the training model; straight
  joint interpolation self-collided in Webots), `twist_controller` for the policy; automatic
  switching with zero twist before every handover.
- **Step test** (`--step-test`): +-A twist pulses per axis, first-order-plus-dead-time fit
  (L and tau from 10 %/63 % times, K from the pulse tail); the bridge filter is retuned so that
  (bridge filter -> arm) matches robosuite, otherwise the arm's own lag counts twice.
  Recovered L, tau, K within a few ms on a mock robot.
- **Safety.** Internal watchdog (zeros after 0.1 s without a command); independent deadman
  process on a heartbeat (`twist_controller` holds the last command: on a mock, killing the
  bridge left the arm moving 0.9 rad in 2 s; with the deadman, 0.0 rad after a 154 ms trip).
  Virtual wall for the in-air test (braking v <= gap / t_brake); with a real board it failed
  its pre-registered robosuite criterion three times (39 -> 33-36/40 with STOPs), so it is used
  only in the air.
- **Perception.** ArUco DICT_4X4_50 id 0, 48 mm, averaged over 20 frames on a still arm
  (board pose constant per episode, as in training). Planar-marker PnP ambiguity resolved with
  IPPE + iterative candidates, a "board faces the robot" prior, then min reprojection error
  (IPPE alone picked a 28-degree-wrong solution on noise-free synthetic data).
- **Operator mode** (`--operator`): Enter = pressed, n = skipped, q = stop; logged per step.
- **Stand-off tolerance** (robosuite, `arm_d`, n = 40): from 2 cm farther to 4 cm closer than
  trained; farther loses reach, closer raises collisions (34.9 steps/ep at 6 cm). Yaw tolerance
  not measured.
- **Mock `ros2_kortex`** (`tools/mock_kortex.py`): tests the bridge logic without the robot, not
  the policy's success.
- **Code structure (PL 6.64).** `core/` (no ROS: observation, filter, step-test analysis, wall,
  operator, ArUco), `robots/` (one backend per file over a shared base: joint states, TF, JTC
  homing, watchdog; a backend adds only its output and start/stop hooks), `bridge_node.py`
  (CLI, startup checks, loop), `tools/`. Regression on the mock: step test and a 120-step policy
  run match the pre-split code (grip-to-target distance within 1.5 mm, timing jitter).
- **Upstream driver with mock hardware** (`kortex_bringup`, `use_fake_hardware:=true`, PL 6.64):
  core FK vs the Kortex URDF (6DOF + 2F-85) 0.2 mm / 0.00 deg; switching to `twist_controller`
  is rejected by mock hardware, as documented upstream.

### 8.0 Arm PS: one policy across Spot postures (PL 6.76)

P8F +16M with the arm base height drawn per episode from [0.20, 0.65] m, stand-off keeping the
base-to-board distance, EEF observed relative to the base. n = 100, d = 0: base height 0.62 m
100/100 (26.9 s, 1.0 contact steps/ep), 0.40 m 100/100 (24.2 s, 1.1), 0.20 m (lying) 92/100
(42.5 s, 19.6 contact steps/ep, Spot contact 4/100); d = 1: 0.62 m 100/100, 0.20 m 99/100
(13.3). Pre-registered criterion failed in 1 of 12 checks (board contacts at 0.20 m). P8F
zero-shot at 0.20 m was 2/20 with 213 contact steps/ep.

### 8.1 Lab-driver backend for the 8 Hz policies (PL 6.77)

```
lab /joint_states (j1/j4/j6 in [0, 2pi), velocities present)
  -> JointUnwrapper -> ObsCore built from the TRAINING CONFIG (noise off, nominal base;
     obs_base_relative needs no shift, the board pose in the base frame carries the posture)
  -> PPO P8F/PS
  -> RefPlant: training model set to the measured (q, qd), action through the training chain
     (in-loop EMA 0.5, OSC, twist/joint caps, acceleration limits) for one 124 ms period,
     contacts off -> mean grip-point twist
  -> TOOL frame from FK, grip point (0.2075 m) -> Web App TCP (0.20 m), x2 (driver halves)
  -> /twist_controller/commands (TwistStamped); start pose via saved actions
     nuc -> Home -> rl_via -> rl_start (/goto_position)
```

- **Driver choice.** The lab's `kortex_ros2_python` instead of `ros2_kortex`: the latter switches
  the arm to LOW_LEVEL and cannot run beside the lab stack, needs `ros2_control` from apt on the
  robot PC, and the lab deploys its own driver. Measured on 18.11: dead time 30-80 ms, tau
  ~85 ms, smooth at 8 Hz, no stops over Wi-Fi, Cartesian Joystick caps (0.2 m/s) apply to API
  twists.
- **Action -> twist is not a per-axis gain.** robosuite's OSC couples rotation and translation:
  a rotation command moves the grip point (v_y <- e_wz 0.35, v_z <- e_wy -0.21 m/s per unit).
  Per-axis gains reproduced the simulated linear direction with median cosine 0.68 and failed
  in closed loop (0/5 targets on a kinematic mock); a 6x6 matrix gave cosine 0.95 but stayed
  order-sensitive. Using the training plant itself from the measured state (RefPlant) matches
  simulated free-space velocity with a median error of 3 mm/s at ~30 ms per step. No extra
  first-order filter: the arm's own lag (60 ms + 85 ms) replaces robosuite's (50-170 ms).
- **Driver dead band irrelevant.** 0 of 2298 P8F commands fall below it; near-target grip
  speed median 0.16 m/s.
- **Verification.** Core observations equal the env's bit for bit across random postures
  (0.34-0.47 m base height), up to the 6 mm cap depression in `target_rel`.
- **Physics mock** (`tools/mock_labpy.py`: training scene with board and caps, joint servo
  following the twist with the measured lag, own /clock): 3/5 targets for P8F and PS vs
  99-100/100 in simulation. Large tool-to-axis angles also occur in training (median 14-83 deg
  for btn0-4): the policy presses side caps with the side of the long 2F-140 fingers, presses
  register with the grip point 2-8 cm from the cap centre, so target switching must come from
  press detection, not distance. The remaining gap is contact behaviour (stiff servo vs
  compliant OSC); only hardware can settle it.
- **Route hazard at the lying posture.** With the board at its current height and the trained
  stand-off (0.82 m at 0.20 m base height), the rl_via -> rl_start sweep crosses the centre cap
  (-1.9 cm); rl_start itself is clear. Procedure: go to rl_start while standing at 0.93 m
  (>= 11 cm from the board), approach to 0.82 m (>= 5.5 cm), lie down (clearance grows to
  19.5 cm). Lying down in place at 0.93 m puts the board centre 1.03 m from the base, outside
  PS's training distribution (0.93 m).

### 8.2 PH85 failed; arm P85 (2F-85 from rl_start)

- **PH85** (2F-85 and Home start at once, +16M from PS): eval episode length stayed at the
  2000-step horizon throughout, eval reward -13.4 -> -3.9. Home requires a ~180 deg wrist flip and a
  pass under the board next to Spot that PS never performed (PS zero-shot from Home: 0-5/20
  presses per cap vs 13-16/20 from rl_start with the same gripper). Fine-tuning hyperparameters
  (lr 3e-5, target_kl 0.03) stopped 430/980 updates after the first epoch: adequate for
  correcting a working policy, not for learning a new manoeuvre. Lesson: change one factor per
  fine-tuning run; leave transfer motions to saved arm actions.
- **P85**: PS +8M with only the gripper changed, start rl_start reached by saved actions.
- **P85B** (PL 6.83): P85 158.62M +8M in a scene corrected after the 25.11 lab session: constant
  gripper observation (closed, zero velocity, as on hardware), joint ranges narrowed by the
  bridge's 1.5 deg guard, base height from 0.18 m. Final 166.62M, n=100, d=0, rl_start:
  99/100, 100/100, 99/100 at base heights 0.20/0.40/0.62 m; time to success 208/170/164 steps;
  board-contact steps/ep 1.5/0.3/0.6; Spot-contact episodes 1/0/1. Pre-registered criterion met
  at every point. Hardware model: models/arm_p85b.zip.
- **P85B bridge on the physics mock** (PL 6.86): mock fixed first (wrist drifted 15.6 deg at
  rl_start: windup-limited PD with diagonal inertia only; added a capped integral term). Offline:
  bridge observation identical to the env's (no component > 1e-3), and the bridge loop with an
  ideal contact plant presses 5/5. Mock with hardware lag, 12 runs: 8/12 complete, 51/60 presses
  (85 %), completion 33-88 s; failures at the top-left cap near the elbow singularity and three
  virtual-wall stops after losing orientation. Sim reference at d=1: 100/100, 267 steps, so the
  delay alone does not explain the gap. Also: in sim the corner caps are pressed at 48-64 deg
  with the side of the fingers; a real latching E-stop may not actuate that way.

### 8.3 Board pose from the red caps (PL 6.85)

- Chain T_base_board = T_base_flange (training FK) * T_flange_cam (Kortex URDF) * T_cam_board
  (PnP on the five cap tops, known 3D layout; centre cap 6.3 cm proud of the corner plane, so
  the points are non-coplanar). HSV red mask (two hue bands), round blobs, border-touching blobs
  dropped, association by projecting a tape-measured prior (120 px gate), one-outlier rejection
  at 4 px, mean of 20 frames. Colour + camera_info only; depth is a cross-check.
- Extrinsic validated by FK: URDF end_effector_link vs training flange agree to 0.1 mm, rotated
  +90 deg about Z, the same matrix as R_FLANGE_TOOL fitted independently from twists (PL 6.80).
- Viewing pose matters: with a lying Spot the board is out of view at rl_start (camera 0.42 m
  below it) and too close at Home; Home moved 0.25 m back fits all caps in a worst-case 65 deg
  diagonal FOV. The board pose in the base frame is invariant to arm motion, so measuring before
  the route is equivalent.
- Synthetic: 0.4 mm / 0.02 deg with a 39 mm / 3 deg prior error and red distractors. Not yet run on
  real images (lighting, glare, finger occlusion, dome-centroid bias of a few mm untested).

### 8.4 Arm P85S: straight press (PL 6.87)

- Env option press_align_max_deg: beyond the threshold a cap does not travel inward (jammed
  mushroom, enforced per physics substep) and a press does not count; a counting gate alone left
  a loophole through the latch (latches at 6 mm, counts at 5.9 mm).
- P85B zero-shot under the rule: 65 deg 20/20 (h 0.20, 0.40); 45 deg 8/11, 2/8; 30 and 20 deg 0/7.
- Run: P85B 166.62M +16M, threshold curriculum 65 -> 20 deg over 10M, then 6M at 20 deg; eval
  env at 20 deg. Pre-registered criterion as for P85B, in the P85S scene at 20 deg.
- Press detection by force: read-only Kortex feedback node (tool external wrench, joint
  torques); the lab driver publishes positions only.

### 8.5 Lab 2026-11-27: board measurement, camera error, first P85B hardware run (PL 6.88)

- P85S: no successes at 20 deg by ~177.6M; training episode length grew from the
  start of the curriculum (244 steps at 65 deg, 714 at 51 deg, horizon from ~38 deg).
- Lying Spot, arm base 18.5 cm above the floor. Lab `camera_info` topic is `/kinova_color_camera_info`.
- Cap detection: prior-free association (all assignments, SQPnP + LM; the cross is 90-deg symmetric,
  so the fit closest in rotation to the prior wins) after a 10 cm prior error broke the greedy match.
- Ground truth by fingertip touch (Kortex pose, 2F-85 tips 0.150 m from the flange): centre cap
  (0.669, 0.010, 0.457) m; board back face (0.827, 0.029, 0.458), 6 deg rotation, residuals 4–15 mm;
  inside the P85B envelope. Cap spacing by tape (23 / 32 cm) matches the model.
- Camera with URDF extrinsic and `camera_info` K: centre cap ~8 cm too far, ~6 cm too low. FK
  agrees with Kortex (1.0 deg, 6 mm). Fit to the touch points: ~4.5 deg + ~2 deg camera rotation
  and fx ~585 instead of 654; one pose only, not validated, not in code. Kortex reports the same
  K as camera_info (fx 653.68 at 640x480, read 2026-12-03), so fx ~585 is unconfirmed.
- P85B on hardware (0/5, ~12 s): twist executed faithfully (gain 0.93–0.98, cos 0.99, ~1 step lag),
  so the mock's twist-path suspicion is refuted. btn0 missed ~4 cm to the side with 27–50 N contact;
  96 N at the stop with the grip point inside the cap housings — the virtual wall does not cover them.
- Manual straight press (Steam Deck): latch at a 55–57 N peak (fast press, upper bound); force noise
  3 N at rest, 5–10 N in free motion. Kortex `tool_external_wrench` is in the BASE frame.
- Open: possible board/Spot shift of ~4.5 cm after the touch measurement; FK-vs-Kortex 11–24 mm at
  corner-touch poses; force stop in the bridge; slow and angled presses.

### 8.6 Arm P85A: straight-press feasibility map and adaptive curriculum (PL 6.89)

An IK search (front branch, tilt 0–60 deg in 5 deg steps, azimuth in 45 deg steps, collision-free,
fingertips on the cap) gives the minimum feasible gripper-axis tilt per cap and base height.
Up to ~0.45 m every cap can be pressed within 10 deg; with a high base the lower corner caps need
20–40 deg (btn3/btn4: 15/40 at 0.50, 20/20 at 0.55, 40/25 at 0.60, 40/30 at 0.65). A global 20 deg
rule was therefore infeasible in part of the episodes, and the fixed 65→20 deg schedule of P85S
outran the policy. P85A (from arm_p85b 166.62M, +20M budget) adds a per-cap floor (map minimum
+10 deg, interpolated over height) and an adaptive threshold: −2.5 deg after ≥80 % success over 400
training episodes, +2.5 deg below 30 %. Criterion written before the run: ≥95/100 at base 0.20,
0.40, 0.62 (n=100, h=2000, d=0, P85A scene), board contact ≤2.0 steps/ep, Spot ≤5/100, time ≤800
steps; progress rule: threshold ≤45 deg within +6M steps.

P85A outcome: 65→50 deg in 1.3M steps, then 7.5M steps at 50 deg (training success 0.70–0.75), 45 deg at
178.6M; eval at 20 deg 0/20 (h=2000). The progress rule failed (50 deg at +6M); stopped at 180.62M.
23 % of PPO updates stopped by `target_kl` in the first epoch (P85S 26 %, P85B 5 %).

### 8.7 Arm P85K: approach-direction shaping (PL 6.90)

P85A + one term: potential-based shaping phi = k·exp(−d/0.10 m)·exp(−max(0, α − α_min,i)/10 deg),
reward = phi(s′) − phi(s) for the current target, k = 25 (= press bonus). The press gate rewards
alignment only at a successful press; the potential pays for lining the axis up near the cap and
leaves the optimal policy unchanged. On P85B at a 45 deg threshold the episode return is dominated
by the action-rate penalty (~1000–1200 per episode), so k = 10 (Σ 2–5 per episode) was too small.
Start arm_p85b 166.62M, +20M, criterion and progress rule as P85A.

### 8.8 Lab 2026-12-03: latch angle, FK vs Kortex, camera (PL 6.91)

- Slow manual presses of btn0 latched at 3, 30 and 52 deg between gripper and cap axis (peak axial force
  61, 43, 34 N). Four more presses at 47-52 deg, pushing and sliding, also latched (~30-50 N): 7/7 in total,
  5/5 at 47-52 deg; btn0 only, manual control. A 40 N detection threshold would miss some of them. The 20 deg target of
  P85S/P85A/P85K was an assumption and is not supported by this measurement.
- In the head-on press the fingertips went ~27 mm past the cap top (stroke ~6 mm): the board or Spot gave way.
- Training FK vs Kortex TCP: 7 mm at btn0, 8–27 mm (up to 3.5 deg) at the corner caps. Constant joint offsets
  reduce this to 1–5 mm, also across sessions, but not for two poses of 18.11; not in the bridge.
- Camera over eight poses: board ~2 cm from the touch fit with the FK offsets, ~5 cm without; not ready for use.
- P85B on 27.11 already used the touch-measured board, so the ~4 cm miss at btn0 is not a camera error.

### 8.9 First cap pressed by the policy on hardware; force limit (PL 6.92)

- Bridge FK reads the TCP 20 mm too high at rl_start (22.7 mm total); joint offsets fitted on touches only cut this
  to 2.7 mm at that unseen pose. The board was therefore given in the FK frame. The 27.11 run aimed ~2 cm low and was
  stopped after 43 steps at btn0; in simulation (P85B, base 0.185 m, d=0, 700-step cap) btn0 is pressed by step 43 in
  3/10 episodes (median 51, max 123) and all five in 10/10.
- Run 2026-12-03 (P85B, 8.065 Hz, 138 steps): btn0 latched after 9.2 s (76 N peak). At btn1 the fingers passed ~5 cm
  beside the cap and wedged against its box: 128 N, Spot pushed away, no latch.
- The training OSC yields to contact, the lab driver does not. Added a force limit (`--force-limit`, default 70 N):
  from 40 N the velocity into the contact is reduced, at 70 N it is zero, at 100 N the run ends. Unit-tested only.

- Second run with the force limit (board re-measured, camera and touch within 5 mm): at btn0 the fingers entered beside the
  cap and pushed on the box; peak 74 N (128 N before), but the lying Spot still slid. Arm motion lags the command by 120 ms
  (one step, inside the training range), gain 0.95. The simulated base is fixed; the real one slides at forces close to
  those needed for latching (30-61 N).

### 8.10 Arm and wrist-camera calibration on the lab robot (PL 6.93)

- Joint offsets (max 1.45 deg) reduce the training-FK vs Kortex TCP error from up to 27 mm to 4-9 mm in held-out groups
  (two poses of 18.11: 9 -> 11 mm).
- Camera mount correction (~3.8 deg, ~2 cm) fitted on one board placement; btn0 error vs touch on held-out placements
  48 -> 12 mm and 54 -> 9 mm, and 111 -> 29 mm on another day. In `core/lab_calib.py`; tested on the mock only.
- In simulation (P85B, base 0.185 m, d=1, 10 episodes, 700-step cap) all five caps are pressed in 10/10, with peak arm
  force on the board of 137 N (median), 200 N (max). Scaling actions to 30 % within 15 cm lowers the peak to 81 N, but success to 1/10;
  50 % within 10 cm gives 8/10 with no lower peak (136 N median, 355 N max).

### 8.11 Policy impact force with the force limit on the mock (PL 6.94)

- P85B, base 0.185-0.205 m, caps 0-2, 12 layouts, board error +-1 cm: with the force limit 12/36 pressed, 9/12 runs ended by the
  100 N stop; without it 30/36 at 114 N median peak. The policy was never trained under a force limit.
- The mock's closed fingers chattered (up to 47 rad/s) and dragged the arm until first contact; they are rigid now.

### 8.12 Tracking the board when Spot moves (PL 6.95)

- Calibrated wrist camera: btn0 within ~6 mm of the fingertips. During policy runs four or more caps were in view in 0 % of frames,
  so it cannot track the board in motion; the front cameras of the lying Spot see the floor.
- Lying Spot pushed by hand: odometry follows a sideways shift with yaw (~8 mm residual) but misses a 32 mm backward shift,
  the direction in which a press pushes it. The board has to be re-measured after a press. Standing Spot not tested.

- All five caps on a new placement: camera vs touch 4-6 mm at btn0, 18-24 mm at the corners (limit set beforehand 15 mm: met only
  at btn0). The corner touches themselves deviate 7-17 mm from the known layout. The camera overestimates the board yaw by 5-7 deg
  in three placements; a constant correction, judged on the held-out placement, helped in one of three and was not adopted.

### 8.13 Arm P85F: training inside the bridge's envelope (PL 6.96, prepared)

- The env now has the bridge's constraints: a wall 2 cm behind the target cap, the 40-70 N force limit with 0.1 s delay, and a
  contact-force threshold that ends the episode (150 -> 80 N, adaptive). P85B zero-shot (n=8, h=1200): peak force median 132 N
  without constraints (8/8), 113 N with the force limit (8/8), 60 N with the 2 cm wall as well (7/8).
- On the mock with its stiff servo the wall alone gave only 11/36 -> 16/36 presses: the training OSC yields more than the lab
  driver, so the trained policy has to be checked there too. Smoke-tested, not trained yet.

### 8.14 Arm joint states drop out while the Spot driver runs (PL 6.97)

- With the Spot driver on, the arm's `/joint_states` stop for about 3.0 s (8 times in recordings of 86 s and 50 s); with it off no gaps were
  seen, also with `kortex_wrench_pub` running (~13 s each). Cause not confirmed. The bridge ends a run when joint data are older than 300 ms.

- Board measurement without touching: the fit assumes an upright board (2 deg tolerance) and rejects views from more than 55 cm. Corner error vs
  touch 17 -> 13 mm and 15 -> 12 mm, centre 17 -> 13 and 9 -> 6 mm (two placements). Centre-cap error 6-19 mm at 35-50 cm, 38 mm at 66 cm.

- P85B run after the calibration (2026-12-03, 2 cm wall, force limit, 74 steps): no cap latched. The "pressed" marks in the csv were set by hand
  after misses. By the bridge's own data the gripper passed btn0 and btn1 at 3-4 cm; up to 69 N. The board had moved 39 mm sideways between the
  measurements before and after the run.

- P85F tools: `training/run_p85f.sh` and `training/eval_p85f.py`. P85B baseline in the P85F scene (n=8 per height, h=2000, d=0, 80 N stop): 6/8, 5/8, 7/8
  at base 0.20, 0.40, 0.62 m.

### 8.15 Arm P85F: training result (PL 6.98)

Trained to 172.62M. The force threshold went from 150 to 105 N by 167.85M and then stayed there (training success 0.76-0.80, 0.85 needed), so
the 80 N target was not reached. Evaluation (n=100 per height, horizon 2000, d=0, 80 N stop, P85F scene), success at base 0.20/0.40/0.62 m:
P85F 75/67/54, P85B 49/59/48; median peak force 61/71/74 N vs 59/67/82 N. **The criterion was not met** (>= 90/100 and <= 60 N at each height).
Stiff mock (12 runs over btn0-btn2, base 0.185-0.205 m, 2 cm wall, force limit, 100 N stop, 40 s per cap): P85F 28/36 presses and 5/12 runs
ended by force, P85B 16/36 and 8/12. Two runs of the full ROS bridge on the mock latched 3/3 caps each at 45-47 N peak; in one, btn0 was pressed
accidentally while btn1 was the target. The mock base is fixed, so it does not reproduce Spot sliding.

### 8.16 Upper corner caps: latching, force, Spot shifts (PL 6.99)

Manual presses, Spot lying (2026-12-04): 5 on btn1 and 6 on btn2, all latched according to the operator (a hand releasing the cap is visible after 7 of them),
with the tool 10-73 deg off the cap axis (about 5 deg error). **Force** is reliable in three presses only: 25, 24 and 19 N. In the other eight (9-13 N) the elbow
was almost straight (j3 within about 7 deg, smallest Jacobian singular value <= 0.02), where Kortex underestimates the external force. In the policy runs of
2026-12-03 j3 stayed between -144 and -73 deg, so the bridge's force limit worked outside that region.
**Shifts:** at 126-129 s the fingers caught btn1 during a smooth (probably saved-pose) motion, about 84 N, board moved about 11 mm relative to the arm; at 145-149 s,
the first btn2 press, about 25 mm sideways. The background moved too, so Spot slid, not the board.
**Cap detection:** "Measure" had failed in different light; new colour thresholds find the board in 23/23 saved images (19/23 before).
**Placement check:** "Measure" compares the board with the training range (`ObsCore.placement`) and the GUI shows "OK" or the Spot move needed. The 10 deg turn
limit is assumed, not measured. "OK" means training conditions, not a guaranteed press. Run checklist (Polish): `docs/CHECKLISTA_bieg.md`.

### 8.17 First P85F runs on the arm (PL 6.100)

**run2** (order 0-4, 40 s): btn0 (19 s) and btn1 (3 s) latched according to the operator; btn2-btn4 did not, although the csv marks them "pressed" (set by hand).
The arm followed about 94 % of the commanded speed. **run3** (27 s, no press) is invalid: the bridge commanded about 0.19 m/s, but the arm moved at 21 % of the run2
speed and stuttered. Probable cause: an unlocked Steam Deck sending zero commands in parallel. Simulated zeros at 20 Hz give 20 % speed and a similar rhythm; not
confirmed, as the command topic was not recorded.

**Run at 13:19** (`run3_1319.csv`, bag `2026-12-04_2118_p85f`): btn0 not pressed in 30 s, stopped by hand. About 94 % of the commanded speed was executed and the
centre cap was within about 1 cm of where the bridge assumed it, so the misses do not come from the measurement. The policy moved at about 0.19 m/s throughout: 18 passes
closer than 5 cm, mostly 1-4 cm off the cap axis. Once (20.2 s) the fingers hit the centre and slid off (33 N, no latch). Twice they leaned on the housing beside the cap
(65 N, 61 N); after the second time the board had moved about 2.5 cm sideways relative to the arm (Spot slid). The force limit zeroes the push only at 70 N.
On the stiff mock the same model pressed btn0 in 9/9 trials (30 s limit, median 6.3 s); 6-9 of 9 with +-15 mm or 4-7 deg measurement errors, 8/8 with a 35 N cap. The mock is
easier than the hardware; the reason is not known.

### 8.18 Live camera tracking, Spot sliding and a slow zone: P85G (PL 6.101)

- Motivation: on 4.12 (13:19) the board pose was measured once; leaning on the housing at 61-65 N slid the lying Spot ~2.5 cm and the policy kept aiming at the old pose. The camera stays out of the policy and updates the target position while the arm moves.
- Tracker (`ros2_bridge/core/cap_track.py`): Kalman filter on the board translation in the arm base frame, rotation from the initial measurement; image age 0.24 s fitted on bags (image stamp = publish time); drift model 0.008 m/sqrt(s) (0.02 let a single cap pull the estimate 5 cm along the viewing ray in 0.3 s).
- Offline check, bags of 4.12: control recording within 3 mm also with one cap visible; 13:19 run within ~1 cm of window fits, caps used in ~90 % of frames; the Spot slide (60 N) seen within <= 0.5 s as -21...-22 mm (window fit -24 mm); the board sat 1.2-1.8 cm higher than measured during the whole run. Bridge code path identical, ~5 ms per frame. Not yet tested through live ROS.
- Env options (off by default): `board_slip` (push on board > per-episode 35-65 N moves it 5-15 mm along the push, max 4 cm; observation follows 2-4 steps later) and `slow_zone` (grip-point speed cap near the target cap; same filter in the bridge).
- P85F zero-shot (n=20/height, h=2000, d=0, base 0.20/0.40; gate >= 50 %): unchanged 15/15; slip only 15/16; slip + slow zone 0.06 m/s 8 cm 3/6, 0.08 m/s 5 cm 8/13, 0.10 m/s 5 cm 10/18. Slip is harmless, the slow zone is not; 0.10 m/s within 5 cm chosen.
- P85G criterion (before the run; n=100, h=2000, d=0, P85G env, force stop 80 N; base 0.20/0.40/0.62): success >= 90/100 per height, median peak force <= 60 N, Spot contact <= 5/100, steps <= 800.


- Result (8.12; laptop, 8 envs, ~66 steps/s, 172.62M -> 178.62M, ~25 h; final checkpoint; n=100, h=2000, d=0, P85G env, force stop 80 N; same seeds for P85F): base 0.20 / 0.40 / 0.62: P85G 76 / 79 / 64 of 100, P85F 52 / 74 / 56. P85G force stops 22 / 20 / 32, median peak force 54 / 57 / 66 N, Spot contact 0 / 1 / 2, median steps 286 / 219 / 218. Criterion not met (success < 90, force > 60 N at 0.62); +24 points over P85F for the lying Spot. Force stops remain the main failure. Not tested on hardware.

### 8.19 P85G force stops and a wall at latched caps (PL 6.102)

- Diagnosis (P85G env, h=2000, d=0): at the 80 N stop the median is 2-2.5 steps after the target switch; fingers on the cap or socket of the button just pressed, 16-20 cm from the new target. After a latch the target wall and slow zone jump to the next target, nothing slows motion into the latched cap.
- `target_wall.pressed_radius` (env and bridge `--pressed-wall`): a latched cap within the radius stops motion inward at its top.
- P85G zero-shot (n=50, h=2000, P85G env; base 0.20/0.62; gate: force stops at least halved, success not lower): without 40/50, 32/50 (stops 10, 17; median force 54, 66 N); with 4 cm 42/50, 34/50 (stops 8, 14; 47, 55 N). Gate not met (27 -> 22). Force rises 40 -> 80 N in 14-290 ms, mostly faster than the 0.1 s guard delay; in 4 of 12 traced stops 1-3 steps after a latch, otherwise 26-170 steps later.

- Live ROS test (9.12, isolated domain, `ros2 bag play` of the 4.12 bag, bridge `--no-send --track`): image lag 0.00-0.07 s, values as offline. Fixed: ~300 Hz joint states starved the camera callback in the main executor (frames up to 18 s late), so the camera has its own node and thread; image and joint times from header stamps; tracking uses `/kinova_color/compressed` (raw is ~13 MB/s over the lab Wi-Fi); frames older than 1 s skipped.

### 8.20 Lab 9.12: P85G on the arm, tracking gate cap (PL 6.103)

- Result (P85G, h=2400, ~8 Hz, lying Spot, `--track`, board measured from `rl_look`): 7/11 targets in 4 runs; run 3 = 3/3 in 27 s; btn0 latched in every run.
- Failures: contact above ~40 N slides the lying Spot (2-5 cm per run); at close range the gripper hides the caps (0-1 visible); corner caps approached at 45-70 deg.
- Run 4 tracking error: after 7 s without a cap the search gate grew past 400 px and the single visible cap was matched to its neighbour; the board estimate jumped 35 mm. Gate capped at 200 px (replayed on 4 bags: removes the jump, keeps both confirmed slides; 120 px delays one slide by 2.7 s).
- Force limit 70 -> 50 N (slows from 28.5 N, no inward motion at 50 N, run ends at 80 N).

### 8.21 Start pose, measure-between-buttons loop, P85H curriculum (PL 6.104)

- 50 N in sim (P85G, n=100, h=2000, P85G env, base 0.20): 77/100 vs 76/100 at 70 N; criterion (drop <= 5 points) met.
- Zero-shot from `rl_look`: 1/100 (93 force stops, Spot contact 46). Intermediate poses on the joint-space line `rl_start` -> `rl_look`: success falls from 77 (alpha 0) to 4/50 (alpha 0.9).
- Loop evaluation (`training/eval_loop.py`: after each latch back to the start pose at rest, filters reset, fresh perception error; n=100, same seeds): continuous from `rl_start` 77, loop from `rl_start` **94** (median peak force 51 -> 25 N, force stops 21 -> 6); loop from alpha 0.6 49 (pre-registered >= 72 not met). Most continuous-run failures start from the state left by the previous button.
- GUI Loop mode: per button `rl_look` -> Measure -> `rl_start` -> bridge with one target -> back.
- P85H (start-pose curriculum `rl_start` -> `rl_look`, from P85G 178.62M, PC): alpha_max reached 0.9 within ~1M steps and oscillated 0.9 <-> 1.0; eval from `rl_look` 0-5 %. Interrupted at 188.42M by a WSL crash. From `rl_start`: loop 86/100, continuous 70/100, worse than P85G. The last step is a 90 deg roll of the gripper about its axis.

### 8.22 Lab 11.12: loop on hardware, upper corners, role of tracking (PL 6.105)

- Setup: P85G, h=2400, ~8 Hz, lying Spot, GUI loop mode, force limit 50 N (runs p1-p7) and 40 N (p8-p14).
- Per button: btn0 4/4 with tracking (~4.2 s each) but 1/4 without; btn1 1/3 with tracking, 0/1 without; btn2 0/2; btn3 1/1 (29 s); btn4 1/1 (11 s). No 5/5 run; the pre-registered 3 x 5 series was not completed (code faults, board shifts).
- The board moved 4-6 cm at every corner press (Measure before each button: y +0.004 -> -0.041 -> -0.001 -> +0.060 m, last with 9.3 deg tilt). The loop still pressed the lower corners because it re-measures before each button.
- Upper corners: the first approach misses the cap by 2-3 cm (btn1, board frame: [-17, 31, -21], [-19, 19, -31], [-22, -30, 8] mm); retries go under the cap and pry it and the board. Cause unknown.
- Touch test (gripper tip jogged onto the cap centre; FK minus measured cap): btn0 11 mm lateral, btn1 23 mm; with the measured board yaw (5.5-6.4 deg all day) zeroed, 8 and 8 mm. Zeroing yaw on hardware (p13) missed btn0, and p14 with the measured yaw missed too, so the test does not decide.
- Tracking at btn0: in every approach the tracker shifts the board by about [6, -19, -7] mm at steps 15-25. With tracking the gripper passes btn0 at +9...+10 mm lateral at step 30 and latches (44-65 N within steps 28-30); without it +22...+64 mm, later and softer contact, 1/4 latched. The board pose measured from `rl_look` and the close-range camera view disagree by ~2 cm at btn0; the source (camera calibration, FK across poses) is open.
- P85H resumed on the PC on 11.12 (~16:30) from 188.42M with the curriculum fixes (fine step 0.02 from alpha 0.8, 20 % of episodes from `rl_start`), 8 envs (15 GB WSL RAM; 16 envs need ~18 GB, a possible cause of the crash, unconfirmed).

### 8.23 P85H: loose force until the measuring pose is reached (PL 6.106)

- After the resume from 188.42M, alpha_max reached 0.92 at 196.85M and stalled for ~6M steps (frontier success 0.22-0.26, threshold 0.5).
- As the starts moved toward `rl_look`, contact forces rose: trips at the 80 N stop 0.20 -> ~0.51 per 200 episodes, median peak 49 -> ~81 N, success 0.80 -> ~0.42. A trip without a press counts as a failure, so the force limit held back the start curriculum. P85H had also changed two things at once versus P85G: the start pose and the slow-down thresholds (28.5/50 N instead of 40/70 N).
- Resumed from 202.72M with the order of difficulty used in P85F: stop limit from 150 N, lowered in 5 N steps to 80 N only after alpha_max reaches 1.0; slow-down thresholds 40/70 N. The eval env still stops at 80 N.
- Result (212.62M, env P85H, h=2000): alpha_max reached 0.94 twice and fell back to 0.92 each time (frontier success 0.31-0.54); rollout success rose from ~0.44 to 0.64-0.74, but 20-35 % of episodes still exceeded 150 N (median peak 62-82 N), so the loose limit did not lower contact forces. The limit never started to tighten. Periodic eval from `rl_look` (n=20 per point, 80 N stop, 25 points): 0-1/20. Criterion (>= 85/100 from `rl_look`) not met; no formal n=100 run.

### 8.24 Board geometry, simulation vs lab; P85Z from scratch (PL 6.107)

- The rigid simulated cap layout refitted to the 11.12 images (all from `rl_look`) leaves a repeatable residual of ~4-5 mm at btn1 and btn4, ~1-3.5 mm at the others. Errors along the camera axis are not observable this way.
- Training always used an upright board (R = I); the camera measured ~4-9 deg yaw in the lab.
- P85G, loop from `rl_start`, n=100, h=2000, env P85G, base 0.20, random delay 0-1: upright board 96/100; yaw 6 / roll -3 deg, correctly measured, 97/100; position error +/-30 mm per axis instead of +/-15 mm, 90/100. Neither reproduces the hardware misses at the upper corners, so their cause is still open.
- P85Z stage A prepared: from scratch, start at `rl_look`, board rotation +/-10/5/5 deg, loose joint speed, button force and force stop; limits tightened later, one at a time. Gate to stage B >= 70/100 from `rl_look`; final criterion >= 85/100 in the full envelope.
- P85Z stage A at 12.8M steps (n=100, h=2000, d=0, start `rl_look`, base 0.20, continuous): 99/100, median 98 steps; with joint speed 0.873 rad/s 98/100; with the 10/20/5 N button 76/100, zero-shot. The start at `rl_look` is learnable from scratch, although fine-tuning from `rl_start` (P85H) did not reach it; the two runs also differ in the limits, so the comparison is not clean. Corner caps are pressed at a median of 51-65 deg to their axis.
- P85Z stage B final checkpoint, 20.8M steps (same protocol, stage B env: 10/20/5 N button, joint speed 0.873 rad/s, force stop 150 N): 81/100, gate >= 85/100 NOT met; 14 force stops, Spot contact 2/100, peak force median 67 N, p90 167 N. With the force stop at 80 N, zero-shot: 60/100. A preliminary 19.7M check on the same seeds gave 86/100 (within the spread at n=100, not a substitute for the final check). Excess force, not position, is the main failure. Stage D (force stop 150 -> 80 N adaptive, action-rate cost 0.02 -> 0.3, lr 5e-5) was nevertheless started from 20.8M as a deliberate deviation: the stage B eval curve was flat from 16.8M and force, the subject of stage D, dominated the failures. Stage D stalled at a 95 N force stop from 22.0M (training success 0.76-0.79 < 0.85 needed to lower it, peak force median ~63 N throughout); a per-step force penalty above 40 N (k=10, linear, capped at 3x) was added at 24.9M and kept for stage E. The penalty did not change the course: stage D ended at 28.8M with the force stop at 95 N (peak force median 62-70 N, last-5 eval 0.70); stage E (full envelope: board slip, base height 0.18-0.65 m) ran 28.8M -> 36.8M, the force stop went back to 100 N, training success 0.72-0.74, ~26 % force stops.
- P85Z final, 36.8M (n=100 per height, h=2000, d=0, start rl_look, stage E env, force stop 80 N), bases 0.20 / 0.40 / 0.62 m: 60 / 72 / 45 per 100; force stops 38 / 29 / 55; Spot contact 1 / 1 / 21; peak force median 64 / 62 / 85 N. With a 100 N stop: 71 / 82 / 50. Criterion (>= 85/100 at each height, Spot <= 5/100) NOT met.
- P85G (178.62M, bridge model) in the same stage E env and protocol, but started from rl_start (its training start): 89 / 84 / 68 per 100; force stops 10 / 14 / 28; Spot 0 / 1 / 2; peak force median 45 / 52 / 59 N. P85G is better at every height and presses 10-25 N softer; training from scratch at rl_look (stages A-E, 36.8M steps) did not produce a replacement. Negative result: the force constraint, approached by an adaptive stop and a per-step penalty, was not learned below ~95 N.
- Wrist branch (docs 6.108): a 6-DOF arm has two wrist solutions for one tool pose, (j4, j5, j6) and (j4+pi, -j5, j6+pi); Cartesian velocity control keeps the start branch for the whole episode. P85G lives in the rl_start branch, P85Z in the rl_look branch, where the wrist hits caps and the floor. rl_look with the wrist flipped gives the same camera view; P85G from there, zero-shot (n=48, h=2000, d=0, stage E env, 80 N): 81 / 69 / 40 % at base 0.20 / 0.40 / 0.62 m. Hypothesis: the P85H failure (start curriculum toward rl_look) had the same cause.
- Rubbing: both models slide the gripper along the caps in contact instead of backing off and retrying; longest stretch of sideways travel at contact force >= 8 N, median per episode (n=48): P85Z 108 / 97 mm, P85G 72 / 62 mm (base 0.20 / 0.62). P85Z backs off before 46 % of presses, P85G before 84 %. Added rub_guard: a stretch above a threshold ends the episode as a failure, threshold 150 -> 40 mm over 4M steps.
- P85GF: P85G fine-tuned from the flipped rl_look in the stage E env with rub_guard, 80 N force stop, +8M steps (started 16.12). Criterion: >= 70/100 per height with rub stop 40 mm and force stop 80 N, Spot <= 5/100. Stopped at 182.62M by the stop rule (evals 0/20). Two setup errors: the rub counter used the peak force over the whole 124 ms control step, so backing off right after a touch counted as rubbing; and the start had j6 = -pi/2 instead of +3pi/2 - the observation holds raw joint angles, so the policy sees a different state (P85G from the flipped pose, base 0.20, n=56: 50/56 vs 39/56). With contact required at both ends of a step: longest rub stretch median / p90 per episode P85G 32 / 47 mm, P85Z 43 / 101 mm (base 0.20). Restarted as P85GF2 (rub stop 80 -> 40 mm), 17.12.
- P85GF2 result (18.12, final 186.64M; n=100, h=2000, d=0, flipped rl_look start, P85GF2 env, rub stop 40 mm, force stop 80 N), P85GF2 vs P85G under the same conditions: base 0.20 71 vs 63/100 (rub trips 16 vs 19, force trips 11 vs 16), base 0.40 50 vs 53/100 (rub trips 32 vs 22, force trips 20 vs 25); Spot <= 3/100. Criterion failed at 0.40; evaluation stopped before 0.62. Longest rub stretch median / p90 unchanged (27-30 / 41-45 mm for both). Negative result: an episode-ending rub threshold alone did not shorten rubbing in 8M fine-tuning steps; eval success was flat (0.40-0.65, n=20) once the threshold reached 40 mm.
- Measure loop in training (docs 6.109, `loop_reset`): after every latched target, and after 400 steps without one (retry), the arm is reset to the start pose at rest (the Kortex return move, not counted in the horizon); the board moves 0-15 mm in a random direction (at most 50 mm; Spot moving) and is re-measured (new perception bias). Matches the hardware loop, where each button is a separate run from the look pose. No per-step time cost: with a 2000-step horizon and a force trip costing one press, it could make deliberate force trips pay off.
- P85G zero-shot in the loop (n=100, h=2000, d=0, flipped rl_look start, P85GL env, 80 N): bases 0.20 / 0.40 / 0.62: 91 / 71 / 25; force trips 9 / 30 / 73; steps per latched button median 46 / 53 / 65. Without the loop, base 0.20: 50/56. Failures are almost only force trips, rising with the base height.
- P85GL: P85G fine-tuned in the loop, +8M steps, started 18.12. Criterion: >= 90 / 80 / 50 at the three bases, Spot <= 5/100. Result (final 186.64M; n=100, h=2000, d=0, loop, flipped start, P85GL env, 80 N), P85GL vs P85G: 93 vs 91, 84 vs 71, 74 vs 25 at bases 0.20 / 0.40 / 0.62; force trips 7 vs 9, 16 vs 30, 26 vs 73; peak force median 39 / 40 / 58 N vs 44 / 53 / 99 N; steps per latched button median 46 / 46 / 56 vs 46 / 53 / 65 (p90 at 0.62: 104 vs 163); Spot <= 1. Criterion passed. The gain is a gentler press; training in the deployment loop removed the train/deploy mismatch. Bridge scene `p85gl`; not yet tested on the dummy or the arm.
- Bridge matched to P85GL (21.12): the bridge's force limit (slows from 28.5 N, no push at 50 N, stop at 80 N) differs from training (40 / 70 / 80 N). P85GL with the bridge limit in sim (h=2000, d=0, loop, flipped start, P85GL env): 91/100 at base 0.20 (93/100 with the training limit, same seeds), 34/42 at 0.40, 28/42 at 0.62. Return path (10 cm retreat, straight joint move to the flipped look pose), kinematic check: 665 returns, 0 contacts. GUI: scene sets the loop start pose; Retry repeats the same button after a new Measure.
- P85GL on the mock driver (21.12; scene p85gl, base 0.195 m, nominal board, 50 N limit, up to 2400 steps, continuous run without return/Measure, 3 runs): 5/5, 2/5, 2/5 (9/15, compromised by independent board rotation draws in the mock and bridge, discovered 22.12; repeat before comparing with P85G). Both aborts: 88 and 82 N, 3-6 steps after btn1 latched, on the way to btn2. The loop retreats 10 cm after each button, so this transition does not occur there; the loop itself was not run on the mock.
- Lesson: angle-wrapping of continuous joints is part of the observation contract; a pose that is physically identical can be out of distribution.

<a id="hardware-run-0010"></a>
### P85GL hardware trial on Spot, 22 December 2026

The operator confirmed all five targets in one sequence. Four targets were completed on the first attempt. The first attempt at B3 ended with a skip and the second succeeded. Thus 5/5 describes target coverage, 4/5 describes first-attempt completion and 5/6 describes operator-confirmed attempts. A single completed sequence cannot establish a hardware success probability comparable to the 93 successful simulation episodes out of 100 at a base height of 0.20 m.

![Target completion and time allocation](img/p85gl_0010/completion.png)

**Figure A. Cumulative target completion and elapsed time on the physical robot.** Each label B*i*.*j* identifies target *i* and its one-based attempt number *j*. Circles mark operator confirmations. The cross marks the unsuccessful first attempt at B3. The lower panel separates time before each attempt from the interval between the first running status and the operator command. The first interval starts at bag recording onset. Of the 375.3 s to final confirmation, 29.1 s preceded the first attempt, 201.2 s elapsed between attempts, 84.1 s were spent on the skipped attempt and 60.9 s on confirmed attempts. The recording does not isolate software startup time within the gaps.

![Distance, force and tracking traces](img/p85gl_0010/telemetry.png)

**Figure B. Estimated target distance, raw force magnitude and visual tracking corrections by attempt.** Time is relative to each attempt and the horizontal scale varies by row. Distance is the bridge estimate. Force is the Euclidean norm of the recorded force vector before bridge filtering and taring. The right column shows the estimated translation of the board relative to the initial measurement in the arm base frame. The peak vertical correction during the first two seconds ranged from +29 to +32 mm across attempts. Its cause remains unresolved. B1.1 shows a nearly monotonic approach, whereas B3.1 shows repeated reversals. The phone recording suggests possible wrist contact on B4.1, so operator confirmation alone cannot establish fingertip precision.

**Reproduction and collection protocol.** Use the closed, single-file ROS 2 SQLite bag `2026-12-23_0010_p85gl` (recording started at 16:10:53 CET on 22 December despite the NUC directory date). Preserve the original bag, camera calibration and images, phone video, model identifier, code revision, initial pose and controller settings. Record all attempts including failures. For one tracked sequence per bag, retain `/rl_supervisor/status`, `/rl_supervisor/cmd` and `/kinova_tool_wrench`. The exporter expects one target per attempt and a pressed or skipped decision. Review interrupted or missing decisions separately and keep them in the evaluation log.

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 ros2_bridge/tools/plot_press_run.py "$BAG_DB3" "docs/img/$RUN_ID"
```

Set `BAG_DB3` to the file path and use a unique `RUN_ID` for each sequence. Archive the [attempt table](img/p85gl_0010/attempts.csv), [completion PDF](img/p85gl_0010/completion.pdf) and [telemetry PDF](img/p85gl_0010/telemetry.pdf). For later comparisons, report completed sequences over all started sequences, first-attempt completions per target, retries, elapsed time and contact quality. Annotate contact as fingertip, other or unclear from video and report unclear cases separately. Keep simulation and hardware denominators separate.

### FLIP training, contact quality and the P85GL control (PL 6.111–6.113, 28 December 2026)

On 22 December the operator confirmed five different targets in six attempts with P85GL on Spot (run 0010). Four targets latched on the first attempt. The last confirmation came 375.3 s after the start of the recording. This is a single hardware sequence.

**Training.** The A–D runs successively introduced height-specific starts, contact costs, a stagnation penalty and larger disturbances. E0 and E1 both started from C and added 4,014,080 PPO steps each. E0 controlled for further training. E1 penalised loading outside the fingertip and pad. E2 continued from E1 for 6,012,928 steps with additional angle and offset costs. Mean success across periodic evaluations was 91.75%, 92.25% and 92.33% for E0, E1 and E2 respectively. Each evaluation comprised 20 episodes every 200,000 steps. The changed reward function limits comparison of raw returns across stages.

[TensorBoard A–D](img/flip_ef/tb_abcd.pdf) · [TensorBoard E0–E2](img/flip_ef/tb_e.pdf) · [Exported scalars](img/flip_ef/tensorboard.csv)

**Held-out simulation.** The five policies shared initial layouts and target order within each series. Each ran 300 random-order and 150 fixed-order episodes, equally split across 20, 40 and 62 cm base heights. The FLIP evaluation used 2,000 steps at 124 ms per step, zero action delay, an 80 N stop and a simulated return between buttons. The precision criterion requires an impulse-weighted radial offset ≤10 mm and more than half of the axial impulse from the fingertip and pad combined, measured up to the first physical latch. Angle is secondary given the manual latch observations in PL 6.91 and 6.99.

| Policy | Random 5/5 | Fixed 5/5 | Precise presses, fixed | Precise B3, fixed |
|---|---:|---:|---:|---:|
| C | 269/300 | 137/150 | 41/726 | 0/144 |
| D | 265/300 | 141/150 | 43/725 | 0/142 |
| E0 | 263/300 | 133/150 | 39/719 | 1/141 |
| E1 | 266/300 | 140/150 | 49/724 | 2/143 |
| E2 | 268/300 | 144/150 | 51/738 | 0/146 |

Across both series, 668 of 10,565 credited fresh presses met both criteria, including only 8 of 2,087 on B3. No episode met both criteria on all five targets. E2 completed 96% of the fixed-order sequences, yet its median B3 offset was 21.09 mm on a 22 mm radius cap. [Per-button figure](img/flip_ef/contact_fixed.pdf) · [Counts](img/flip_ef/contacts.csv)

**ROS 2 mock.** P85GL completed 0/2 runs at each height when five confirmed retreats were required. At 20 cm it once latched all five but confirmed only four retreats. Changes to stop handling increased confirmed retreats from 8 of 13 latches to 15 of 21, with 0/6 complete runs in each series. With the mock servo integral term disabled, all ten initiated retreats were confirmed across three further runs. Force stops on B3 or B4 still ended all three runs. These small samples cannot establish hardware suitability or isolate a policy effect.

**F10 pilot.** A single 16,384-step rollout from C used a hard precision gate and removed angle rewards. The gate accepted 15 of 343 fresh latches, none on B3. There was no separate checkpoint evaluation. The hard F10 gate was suspended pending the gripper checks below. A replay check took 205 steps on the training PC and 312 on the laptop even with the original code. Keep the two machines' results separate. P85GL remains the hardware reference. [Detailed controls and limitations](FLIP_F_kontrola_20261228.md)

### Unconstrained gripper linkage in simulation (PL 6.114, 28 December 2026)

**Observation.** The median off-axis offset of the cap load stayed near 20 mm for every approach angle: 19.8 mm below 15°, 20.9 mm at 60–90°. The correlation with angle was 0.12, over 10,565 credited presses.

**Cause.** robosuite's `Robotiq85Gripper` has no four-bar linkage constraints. Only two joints are actuated, and tendon coupling allows relative motion of the inner knuckle and inner finger joints. When force-closed, the drive reaches about 0.41 of 0.8 rad and the fingers fold asymmetrically, differently in every episode. Over 30 fixed-order E2 episodes, the left fingertip sat 12.8 ± 10.4 mm lateral and −17.4 ± 12.3 mm axial from the grip site, with a lateral range of −5 to +43 mm. Contacts landed on the cap rim (21–22 mm on a 22 mm cap). The first probe sampled contact points after policy steps. Median grip-site offsets were 26 mm (E2) and 36 mm (P85GL), with more weight given to sustained and multi-point contacts.

**Hardware.** All 766,738 joint-state messages in bag `2026-12-23_0010_p85gl` reported exactly 0.7895196676254272 rad for `finger_joint` over 393.886 s, including the 75.075 N wrench peak. The other five channels repeated its magnitude with different signs. The drive reading was constant. Passive deflection requires an independent measurement. The quoted 3D distances of 27, 37, 72, 35 and 76 mm came from status messages 78–184 ms after the operator commands. These samples cannot locate the contact patch. The B4 video suggests contact near the wrist but the view is partially occluded.

**Kinematic lock.** An experimental option `gripper_lock_q` holds the gripper joints at the 2F-85 mimic pose every physics step. At q = 0.8 the pad gap is 0.9 mm and the fingertips sit ±3.9 mm off the axis, compared with ±4.53 mm at the recorded drive angle. Without retraining, fixed-order latches over 30 episodes were:

| Policy | Unlocked | Locked | Hardware (22 Dec) |
|---|---:|---:|---:|
| E2 | 147/150 | 26/150 | — |
| P85GL | 142/150 | 15/150 | 5/5 targets, 6 attempts |

An independent run at 0.8 rad yielded 146 → 25 physical latches for E2 and 133 → 16 for P85GL. The discrepancy with the [first probe](../experiments/gripper_lock_20261228/) is unresolved. The following comparisons use matched initial layouts within the new series.

**Ablation at the measured drive angle.** The imposed joint pattern gives each tendon a coordinate of 3.9476 outside the active [−1, 1] range. Two internal link pairs overlap by 11.324 mm. Both policies hit the force limit in all 30 episodes. Excluding the two pairs alone produced the same failure rate. Shifting only the tendon limits and rest lengths while retaining the rigid lock allowed P85GL to complete 7/30 sequences and E2 21/30. Combining both changes gave 10/30 and 16/30. Holding just the two simulated drives fixed with damped joint springs gave 7/30 and 19/30. This identifies a simulator constraint conflict. The data cannot establish the stiffness of the physical fingers. [Paired results](img/flip_ef/grip_modes.csv)

**Aim at activation.** All 150 fixed-order E2 episodes were reproduced separately, matching step counts, peak forces, outcomes and contact scores exactly. Across 738 credited presses the median grip-site distance to the cap axis was 23.7 mm and the impulse-weighted radial offset was 20.4 mm. On B3 the medians were 32.1 and 21.1 mm. Seven of 146 presses were within 10 mm by grip-site distance and two by radial offset. The sets were disjoint. A validated closed-gripper model is needed before setting precision rewards. [Activation geometry](img/flip_ef/grip_b3.pdf) · [Per-button counts](img/flip_ef/grip_aim.csv) · [Methods and limitations](FLIP_grip_20261228.md)

### Sim-to-real transfer with a fixed closed tool (PL 6.115, 28 December 2026)

**Modelling decision.** The task never requires opening the gripper. Given the single constant drive reading in run 0010, F compiles the symmetric closed pose into the local link transforms at 0.78952 rad. The links retain their mass and inertia and move rigidly with the wrist. This removes the incompatible tendon constraints and internal contact forces without overwriting joint states at each physics step. The collision-box centres are ±4.53 mm from the grip axis. Extending each pad inward by 1.03 mm closes the residual gap. Pad contact and rigidity are modelling assumptions. Neither can be inferred from a single encoder. The 120 inputs, constant gripper observation block and seven policy outputs remain compatible with E2.

**Paired simulation screen.** Each policy used eight seeds at each of three heights, with fixed order B0–B4. Changing the second explicit finger contact parameter in MuJoCo's `solref` from 0.25 to 1.0 increased P85GL completion from 11/24 to 17/24 and reduced force trips from 12 to 6. E2 improved from 22/24 to 24/24 with trips falling from two to zero. The latter setting was selected for training. A simulated P85GL peak of 142.43 N and the difference between filtered simulator forces and raw hardware wrench readings preclude a claim of hardware calibration. [Paired peak forces, PDF](img/flip_ef/f_contact.pdf) · [Per-height results](img/flip_ef/f_contact.csv)

**Task success and contact quality.** E2 completed every selected screening scene, yet only 6/120 presses met the joint centre and fingertip criterion, including 0/24 on B3. Fixing the geometry removed a spurious degree of freedom while leaving the targeting problem open. A 20 mm radial threshold alone covered 45/120 presses. This motivated a continuous bonus centred at 20, 15 and 10 mm over successive two-million-step phases. The fingertip and pad impulse weight increases from 0 to 3 to 6. No episode terminates solely for an off-centre press.

**Prospective evaluation.** Training started from E2 on 28 December at 19:00 CET with a six-million-step budget. Two consecutive fixed-order evaluations below 45/60 trigger an early stop. After a full run, compare P85GL, E2 and F on the same 150 historical scenes per policy. Require at least 128 complete sequences, a precision fraction of at least 102/738, improvement over the matched E2 control overall and on B3, and no increase in force trips. Independent confirmation requires unseen seeds. The screening data above precede F training. [Protocol and limitations](FLIP_F_start_20261228.md)

## 9. Negative results worth reporting

| hypothesis / intervention | outcome | PL |
|---|---|---|
| reward penalties for contact quality (v2.2, v2.4, v2.5) | all collapsed or degraded | 6.3-6.6 |
| reward clipping prevents late collapse (s3) | refuted, collisions up | 6.20 |
| gain randomisation [0.3, 1.2] for mechanism robustness | collisions 9.4x up, no gain | 6.30 |
| curricula on joint velocity limit (3 variants) | no adaptation at 0.8727 | 6.32, 6.34 |
| smaller OSC output_max (rotation 0.1, translation 0.02) | rotation tunes, translation breaks the task | 6.35-6.36 |
| approach-speed penalty | no measurable effect | 6.45 |
| acceleration-demand penalty / saturation sensor | measured substep ripple, not behaviour | 6.46-6.48 |
| tighter-than-hardware envelope in training (SM) | median better, mean and time worse | 6.51 |
| post-hoc EMA filter, command-rate limiter, OSC interpolator | destroy a trained closed-loop policy | 6.42, 6.46, 6.49 |
| press detection from force + TCP kinematics / grip geometry | infeasible (32/150 at best) | 5.2, 6.61 |
| virtual wall with a real board | fails pre-registered criterion 3x | 6.62 |
| Webots closed loop as a success benchmark | cannot measure success | 6.58-6.60 |
| fine-tuning a new start pose and gripper at once (PH85) | no completed episodes in 16M | 6.81 |
| start-pose curriculum to the measuring pose (P85H, first run) | stuck at alpha 0.9-1.0, worse also from the old start | 6.104 |
| same, resumed with a loose force limit (150 N) until rl_look | alpha stuck at 0.92-0.94, eval from rl_look 0-1/20, contact forces not lower | 6.106 |
| board pose from the measuring pose only, no close-range tracking | btn0 4/4 -> 1/4 | 6.105 |

## 10. Methodological lessons (protocol rules adopted)

1. Report horizon **and** environment version with every success rate.
2. A truncated distribution's maximum always looks safe; only a longer horizon decides.
3. Pass a known-good model through any new envelope (limits, geometry, mechanism) before
   designing a multi-hour run; also check the curriculum's start point, not only its end.
4. Verify every constraint mechanism on its physical effect and every sim hook on memory over
   many hard resets, not on the parameter value.
5. Pre-register the criterion and the stop rule in steps; do not move the goalposts on a
   flat curve (sparse rewards with threshold shaping break through late).
6. A borderline result at n = 20 does not justify a multi-hour decision; confirm on new seeds
   (n = 20: p = 0.057 -> n = 40: p = 0.20; best at n = 40 was worst at n = 100).
7. Use paired tests on discordant pairs, not Fisher, for seed-paired designs.
8. Heavy-tailed metrics (collisions): compare medians and paired tests, aggregate per episode
   first, never one median over pooled steps.
9. `best_model` selected by eval reward is misleading when reward is dominated by shaping or
   penalties; select by success on paired evaluation.
10. A parameter duplicated in two places changes silently in one (hard-coded noise in tools,
    missing `base_x_offset` in the evaluator, missing flags in the recorder). One source of
    truth; tools take defaults from the env.
11. A scripted test's failure does not prove infeasibility, only that the strategy is bad
    (12 mm "impossible" for 6DOF was a scripting artefact).
12. Attribute improvements only with a control arm (same extra steps, no change).
13. Shutdown and supervision logic must live on the machine, not in the supervising session.

## 11. Limitations and open issues

> Status 2026-12-11: parts of this section are historical. Hardware results exist (8.17, 8.20, 8.22); the lab gripper is a Robotiq **2F-85** (measured 19.11; the Web App entry "2F-140" is a lab configuration error), so the 2F-140 items below describe an earlier, superseded assumption.

- No hardware result yet. Unmeasured on hardware: wall-clock loop dead time and its tail,
  perception delay, arm step response (filter retuning), TCP offset in the Kinova Web App,
  camera extrinsic (Kinova Vision calibration), camera topics, marker placement on the board.
- **Gripper mismatch (found 2026-10-29):** the lab arm carries a Robotiq 2F-140 (Web App;
  TCP Z 0.2 m, 1.025 kg), while `arm_d` was trained with robosuite's `Robotiq85Gripper`.
  The 2F-140 grip site lies 62 mm farther from the flange (0.2075 vs 0.145 m); unadapted, the
  policy would drive the real fingers about 6 cm into the board. The observation size is
  unchanged (6 gripper joints), so `arm_d` can be fine-tuned in a 2F-140 scene. The MASKOR
  Webots model already uses the 2F-140.
- Hardware scene (docs 6.66): 2F-140 plus the lab E-stop boxes (cap top 80 mm above the face
  vs 53 mm). `arm_d` there, n=20, h=2000: still 20/20, but board-contact steps per episode
  2.0 -> 35.3 and Spot contact 0/20 -> 8/20. The boxes alone change nothing (1.4); the gripper
  alone gives 103.8. Fine-tuning in the hardware scene is required, with collisions as the
  criterion.
- Arm G (docs 6.68): `arm_d` +8M in the hardware scene with training speed caps. n=100, h=2000:
  100/100 at d=0 and d=2, board-contact steps 2.6 / 8.9 per episode (vs `arm_d` in its own
  scene 3.5 / 18.7), but Spot contact in 27 / 52 episodes (vs 2 / 11), so it fails the
  pre-registered criterion on Spot contact. Arm L (lab caps) was preempted at 99.7M and resumed.
  Diagnosis (n=30): the wrist links touch the front camera bar / front edge of Spot, mostly at
  the centre and lower-bevel buttons; the 2F-140 (+62 mm) and the taller caps (+27 mm) pull the
  wrist ~9 cm back over Spot at the 2F-85 stand-off (-0.34 m). Parking Spot 6-9 cm farther
  (-0.40 / -0.43) gives 0/30 Spot contact at d=0 and 3-4/30 at d=2 without retraining, at the
  cost of longer episodes (n=100 confirmation pending).
  Stand-off sweep with clearance (n=30, -0.34...-0.52): the usable window is -0.40...-0.43;
  beyond -0.46 reach fails (24/30 -> 1/30). At -0.43, d=0: 30/30, no Spot contact, minimum
  clearance 3.5 cm; d=2: 30/30 but 3/30 contact (min -1.6 cm), so no stand-off removes contact
  under dead time. The start pose itself clears the camera bar by only 0.7-0.9 cm.
- Arm L (docs 6.68, lab Web App caps 0.2 m/s, 20 deg/s, joints 50 deg/s): 0/17 at d=0 and d=2
  (h=2000, evaluation stopped once the >= 90/100 criterion was unreachable); every episode hits
  the horizon with 1.6-1.9 of 5 buttons pressed. 8M steps of fine-tuning from `arm_d` do not
  adapt the policy to the lab speed limit.
- Arm L2 (docs 6.70): arm L continued for +16M with horizon 4000 (lab caps). A longer horizon
  should not by itself teach slowness: time pressure comes from discounting (gamma 0.99, ~100-step
  effective horizon), and the only per-step presence term (<= 0.05/step) sums to <= 5 points,
  below one press (25). Criterion: >= 90/100 at h=4000 (n=100, d=0 and d=2).
- Slower control loop under the lab limits (docs 6.71): the lab caps are exactly 0.4 x the
  training caps (linear and angular), so at ~8 Hz the cap per control step matches the 20 Hz
  training loop; velocity observations are scaled by 20/f. A robosuite pitfall: with a
  non-integer number of physics substeps per control step (8 Hz = 62.5 x 2 ms) observations are
  sampled one control step late; 500/62 = 8.065 Hz is used and the env now rejects such rates.
  Arm P8 fine-tunes P for +8M at 8.065 Hz with the lab caps and delay [0, 1] step. Criterion:
  >= 90/100, Spot contact <= 5/100, board contact <= 2.0 steps/ep, time to success <= 800 steps.
- Arm P8 (n=100, lab caps, 8.065 Hz, -0.43): 99/100 (d=0) and 100/100 (d=1) in 36-43 s, Spot
  contact 3-4, board contact 1.2 / 3.7 steps/ep (fails <= 2.0 at d=1). Jitter (docs 6.72, 500 Hz):
  bang-bang actions, TCP direction reversals 1.10/s vs 0.16/s for P at 20 Hz; a deployment-only
  action EMA trades jitter for collisions. Arm P8F (docs 6.73) trains with the EMA (alpha 0.5)
  inside the loop; criterion adds median reversals <= 0.3/s and tremor <= 1.0 mm.
- Arm P8F result (docs 6.73, n=100, h=2000 at 8.065 Hz, lab caps, -0.43, in-loop EMA 0.5, lab camera
  box): 99/100 (d=0) and 100/100 (d=1) in 26-29 s, Spot contact 0/100 at both, board contact 1.0 / 3.0
  steps/ep (fails <= 2.0 at d=1); jitter n=20: median TCP reversals 0.41/s (d=0, fails <= 0.3) and
  0.25/s (d=1), tremor 0.94 / 0.83 mm. Criterion missed in 2 of 12 checks, but better than P8 on every
  metric (reversals 1.10 -> 0.41/s, tremor 1.44 -> 0.94 mm, time 36 -> 26 s, Spot contact 3-4 -> 0):
  an action filter inside the training loop reduces jitter without the collision cost of a
  deployment-only filter. P8F becomes the hardware model.
- Arm PS (docs 6.76): one policy for lying / crouched / standing Spot. Arm base height drawn per
  episode from [0.20, 0.65] m (lying measured 0.20 m), stand-off keeps the base-board distance,
  EEF position observed in the arm base frame. P8F zero-shot (n=20): 20/20 at 0.62 and 0.50 m,
  15/20 at 0.40, 7/20 at 0.30, 2/20 at 0.20 (212 board-contact steps/ep). +16M from P8F 130.12M;
  criterion: >= 90/100 at 0.20/0.40/0.62 m and >= 95/100 at 0.62, Spot contact <= 5/100,
  board contact <= 2.0 steps/ep.
- Measured lab front camera (docs 6.74): ifm O3R ToF head, 7.5-10 cm in front of the arm base
  axis, top 4.5 cm above Spot - closer and higher than the 28 cm Kinect bar used in training.
  Added as an extra collision box with a 1.5 cm margin (`lab_cam_box`). n=50, lab caps, -0.43:
  P8F at 128.42M has 0/50 Spot contact at d=0 and d=1 and never comes closer to the camera box
  than in the start pose (9.7 cm); the Kinect bar stays the binding buffer (min 2.5 cm).
  P8 entered the margin box once (-1.8 cm). No scene change needed for training.
- Lab session 2026-11-12 (docs 6.75, read-only): `/joint_states` at ~1 kHz with gaps up to 0.56 s
  (bridge needs an observation-age guard); the lab driver sends each twist twice, stops after
  0.20-0.25 s without a message, and also offers a 1 kHz low-level `FollowJointTrajectory` path
  (hardware route for a position-action policy, future work). Saved robot poses were checked in
  simulation: the Web App angle convention matches the sim; rest/nuc -> RL start is clear, but a
  straight joint move Home -> RL start dips the gripper 0.5-2.6 cm into Spot's front, so a via
  point is used. Home as the training start pose was considered and deferred (needs fine-tuning,
  off-distribution wrist branch); it returns if the measured start clearance is < 2 cm.
  The lab already runs a classical visual-servoing E-stop pipeline - a baseline for comparison.
- Arm L2 was stopped at 118.02M: the 4M checkpoint rule failed (eval episode length 4000).
- Arm P (docs 6.69): `arm_g` +8M at the chosen stand-off (-0.43, i.e. arm base 0.93 m from the
  wall) with a new per-episode stand-off randomisation of +/-2 cm (arm and Spot move together).
  Pre-registered criterion (n=100, h=2000): success >= 95/100, Spot contact <= 2/100 at d=0 and
  <= 5/100 at d=2; at -0.41 and -0.45 (d=0) success >= 95/100 and Spot contact <= 2/100.
  Result (n=100, h=2000): 100/100 at -0.41, -0.43 (d=0 and d=2), 99/100 at -0.45; Spot contact
  2 / 0 / 7 / 0 episodes; board-contact steps 0.4-1.5 per episode; time to success 192-258 steps.
  Fails the criterion only on Spot contact at d=2 (7 > 5; arm_g: 10).
- Lab Web App speed limits (Cartesian Joystick 0.2 m/s, 20 deg/s; docs 6.67), hardware scene,
  n=20, h=2000: `arm_d` 20/20 with training caps -> 2/20 with the lab twist caps, 1/20 adding the
  50 deg/s joint limit. The linear cap alone gives 0/20; the angular cap alone 16/20. The policy
  gets lost rather than slowing down. Either the lab raises the limit or training uses it.
- One controller snapshot disagrees with the core's nominal FK by about 8 mm / 0.6 deg
  (vs 0.2 mm against the Kortex URDF); more poses are needed.
- Web App joint limits in Angular Joystick mode: 50 deg/s, 1 rad/s^2 (joints 1-3) and
  10 rad/s^2 (4-6), vs 1.39/1.22 rad/s and 5.2/10 rad/s^2 in training; twist-mode limits unread.
- Gripper observation is a constant (training medians).
- Button model from a datasheet, not from the lab's board; force profile and stroke unmeasured.
- Board dimensions taken from the MASKOR Webots model (one socket inconsistent), not measured
  with a tape on the real board.
- Stand-off yaw tolerance unmeasured; mounting height must match within the +-3 cm trained.
- No action history in the observation under dead time.
- Contact in MuJoCo and Webots/ODE is modelled differently and cannot be tuned to agree.
- Retry in the old supervisor retreats along the press axis and reproduces the same joint-4
  limit configuration that causes most "stuck" episodes (73.6 % of stuck time near the j4
  limit vs 20 % for successes, p = 0.0031); a configuration-changing retry is future work.
- 7DOF and 6DOF results are from different task versions and are not comparable numerically.

## 12. Artefacts index

- Models and scene contracts: `models/README.md`; configs in `training/configs/`.
- Evaluation CSVs: `logs/board_6dof/eval_YYYY-MM-DD/`.
- Videos: `docs/video/` (e.g. `model_arm_d_successes*.mp4` d = 0/1/2 triptych on identical
  seeds; `model_arm_d_d2_robustness.mp4` vs `model_arm_sb_d2_comparison.mp4`, seed 1253, d = 2:
  `arm_d` 5/5 in 523 steps, `arm_sb` 2/5 with 350 steps of contact with Spot;
  `webots_bridge_aruco_btn0_clip.mp4` Webots + ArUco demo). Episode steps in every recording
  match the evaluation CSV step for step.
- Figures: `docs/img/` (learning curves, geometry before/after the audit).

## 13. References

Hardware and software documentation:
- Kinova, *Gen3 Ultra lightweight robot User Guide*, R07 - tables 46-50 (joint speed,
  acceleration, torque limits; Cartesian joystick behaviour, p. 98-100).
  https://www.kinovarobotics.com/uploads/User-Guide-Gen3-R07.pdf
- Kinovarobotics `ros2_kortex` (`hardware_interface.cpp`: TOOL-frame twist, angle wrapping;
  `joint_limits.yaml`, `twist_limits.yaml` not read). https://github.com/Kinovarobotics/ros2_kortex
- Kinovarobotics `ros_kortex/kortex_driver/readme.md`: high-level commands every 25 ms, 40 Hz.
- applied-ai-lab `kortex_hardware`: high-level servoing 40 Hz, low-level 1 kHz.
- MuJoCo documentation, *Computation - Numerical integration* (qacc as (v+ - v)/h) and *XML
  reference* (armature). https://mujoco.readthedocs.io
- robosuite controller documentation (`LinearInterpolator`, `ramp_ratio`).
  https://robosuite.ai/docs/simulation/controller.html
- MASKOR / FH Aachen `webots_ros2_spot`, branch `kinova_gen3`. https://github.com/MASKOR/webots_ros2_spot
- goldengeko `robosuite_training_examples` (6DOF Gen3 MJCF). https://github.com/goldengeko/robosuite_training_examples
- E-stop datasheet (22/30 mm mushroom button): 5 mm stroke, 25 N, latching.

Literature:
- Fujita, Maeda. *Clipped Action Policy Gradient*. ICML 2018. arXiv:1802.07564.
- Aljalbout, Frank, Karl, van der Smagt. *On the Role of the Action Space in Robot
  Manipulation Learning and Sim-to-Real Transfer*. arXiv:2312.03673.
- Katsikopoulos, Engelbrecht. *Markov decision processes with delays and asynchronous cost
  collection*. IEEE TAC 48(4):568-574, 2003.
- Malmir, Josifovski, Klarmann, Knoll. *DiAReL* (state augmented with recent actions).
  arXiv:2306.09010, IEEE TCST.
- *Non-Prehensile Throwing: A Reinforcement Learning Perspective*. alphaxiv 2609.00771.
- *Generating Realistic Arm Movements in Reinforcement Learning: A Quantitative Comparison of
  Reward Terms and Task Requirements*. arXiv:2402.13949.
- Delay randomisation practice (uniform per-episode delay): survey arXiv:2502.13187.

Rejected sources (do not cite): a third-party "13 Hz gRPC ceiling" claim without method;
arXiv 2606.05236 (search snippet not supported by the paper); `ros2_kortex` PR #241 values as
general limits.
