"""
ButtonBoard-v0: Kinova Gen3 (on a Spot base) presses 5 E-stop buttons on the
cross-shaped Omniboard, in a sequence chosen by the supervisor (target_onehot).

        [1]
    [4] [0] [2]      0 = front centre face, 1-4 on the 45-degree bevels
        [3]

Observations hold only what the real robot can reproduce: target position/axis
from perception (per-episode bias + per-step noise); button depression is not
observed. A press counts only with a FINGER on the cap (finger_press_gate);
arm-link contact with a button is penalised like a board collision.

Default reward = v2.3; the v2.4/v2.5 contact penalties failed (docs 6.6) and are
opt-in. Frame: arm base at (base_x_offset, 0, KINOVA_BASE_Z) facing +X, board back
face on the wall at x = WALL_X.
"""

import numpy as np
import mujoco
import xml.etree.ElementTree as ET

import robosuite
import robosuite.utils.transform_utils as T
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import EmptyArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from objects.button_object import ButtonObject
from objects.custom_objects import OmniBoardObject

_ROBOSUITE_PKG_PATH = os.path.split(robosuite.__file__)[0]

# Button layout on the UNROLLED board: (face centre offset from the back-face centre,
# outward face normal), world frame. Radius 107 mm measured on the MASKOR model (2026-09-01).
_S = 0.7071067811865476  # sqrt(2)/2
_BUTTON_FACES_FLAT = [
    ((-0.08, 0.00, 0.00), (-1.0, 0.0, 0.0)),    # 0: front centre
    ((-0.04, 0.00, 0.107), (-_S, 0.0, _S)),      # 1: top bevel
    ((-0.04, 0.107, 0.00), (-_S, _S, 0.0)),      # 2: right bevel
    ((-0.04, 0.00, -0.107), (-_S, 0.0, -_S)),    # 3: bottom bevel
    ((-0.04, -0.107, 0.00), (-_S, -_S, 0.0)),    # 4: left bevel
]


def _roll_x(vec, ang):
    """Rotate a vector about world X (the board normal) by ang [rad]."""
    c, s = np.cos(ang), np.sin(ang)
    x, y, z = vec
    return (x, y * c - z * s, y * s + z * c)


def _rolled_button_faces(roll_deg):
    """Button layout after rolling the board by roll_deg about its normal (45 deg =
    diagonal layout, as mounted in Rescue League). The board body gets the same roll."""
    a = np.radians(roll_deg)
    return [(_roll_x(off, a), _roll_x(nrm, a)) for off, nrm in _BUTTON_FACES_FLAT]


class ButtonBoardEnv(ManipulationEnv):
    """
    5 E-stop buttons on the Omniboard, pressed in sequence.

    Args (selection; history in docs 6.x):
        random_order:        randomise the press order each episode
        board_pos_noise:     +/- board centre noise (Y, Z) per episode [m]
        percep_pos_bias:     +/- per-episode bias on the perceived target [m] (ArUco-scale)
        percep_pos_noise:    per-step gaussian noise on the perceived target [m]
        percep_axis_noise:   per-episode perturbation of the press axis
        base_z_noise:        +/- arm base height noise per episode [m]
                             Noise is in observations only; reward uses ground truth.
        force_gripper_closed: override the gripper action to "close" (action dim stays 7)
        finger_press_gate:   press counts only with a finger on the cap; False for
                             curriculum stage 1 (the gate stalls exploration from scratch)
        finger_misuse_cost, contact_speed_cost: v2.5 penalties (rejected), default 0
        dense_align_coef:    axis-alignment dense term weight (v2.3: 0.05)
        approach_dir_k:      potential shaping on the approach direction (docs 6.90), 0 = off:
                             phi = k * exp(-dist/range) * exp(-max(0, axis_err - floor_i)/tol)
        approach_dir_range, approach_dir_tol_deg: distance scale [m] and angle scale [deg] of phi
        press_align_max_deg: straight press (docs 6.87): with the gripper axis more than this
                             from a cap's axis the cap does not travel inward (jammed) and a
                             press does not count; None = off
        target_wall:         dict(margin, t_brake[, pressed_radius]) or None: virtual wall `margin` [m] behind the target
                             cap's top, as in the bridge; speed toward it is capped at gap / t_brake (docs 6.96);
                             pressed_radius [m]: a latched cap within this lateral distance is a wall at its top (6.102)
        slow_zone:           dict(radius, v) or None: grip-point speed capped at v [m/s] within radius [m] of the
                             target cap's top, as in the bridge (docs 6.101)
        board_slip:          dict(force=[lo, hi], step=[lo, hi], max, delay=[lo, hi]) or None: a contact force above
                             a per-episode threshold [N] shifts the board horizontally along the push by `step` [m]
                             (Spot sliding, at most `max` in total); the target observation follows the shift
                             `delay` control steps later (camera tracking, docs 6.101)
        board_rot_noise:     [yaw, pitch, roll] or None: per-episode board rotation about its back-face centre [deg],
                             each uniform in +/- a or in [lo, hi] (lab 11.12: yaw 4-9 deg, roll -3 deg; docs 6.107)
        loop_reset:          dict(btn_steps, shift=[lo, hi], shift_max) or None: the bridge's measure loop (docs 6.109).
                             After every latched target, and after `btn_steps` control steps without one (retry of the
                             same target), the arm is put back at init_qpos at rest (the Kortex return move, not counted
                             in the horizon); the board moves by a random step of length in `shift` [m] (Spot moving,
                             at most `shift_max` from its episode pose); the observed board is re-measured: slip seen
                             = slip done, new perception bias and axis noise; command filters, delay queue and
                             filtered force restart from zero
        rub_guard:           dict(contact, stop[, cost]) or None: grip-point travel along the board (world y-z) while
                             the filtered contact force is >= `contact` [N] at both ends of a control step adds up;
                             a stretch longer than `stop` [m]
                             ends the episode as a failure (cost as force_trip_cost); `cost` per cm of such travel;
                             leaving contact resets the stretch (docs 6.108)
        force_cost:          dict(above, k) or None: per control step -k * (F_peak - above) / above, capped at 3,
                             F_peak = filtered contact force over the step [N] (docs 6.107)
        force_guard:         dict(lo, hi, stop, delay) or None: the bridge's contact force limit; motion into the
                             contact is scaled down from lo to hi [N], `stop` ends the episode as a failure,
                             delay [s] = wrench + driver dead time
        press_align_floor_deg: dict(heights=[h...], caps=[[btn0..btn4] per height]): per-cap lower
                             bound on that threshold vs arm base height, from the IK feasibility
                             map (docs 6.89); a cap is never stricter than its geometric minimum
        collision_cost:      per-step arm/board contact penalty (v2.1+: 5.0; use 0.5
                             from scratch, or the policy learns to avoid the board)
        action_rate_cost:    penalty on ||a_t - a_{t-1}||^2
        activation_depth:    cap travel counting as a press (6DOF uses 0.010; 12 mm is
                             at the physical limit of the Robotiq85 + cap geometry)
        base_x_offset:       arm base shift toward the wall [m] (where Spot parks)
        base_x_noise:        +/- per-episode stand-off noise [m]; moves arm and Spot together
        action_ema:          alpha of a low-pass on arm actions inside the loop (None = off);
                             the bridge applies the same filter (docs 6.73)
        obs_vel_scale:       factor on joint/gripper velocity observations; 20/control_freq
        gripper_obs_const:   [qpos6, qvel6] observed for the gripper instead of the simulated one
        gripper_lock_q:      hold the Robotiq85 kinematically at this finger angle (0.8 = closed, pads
                             touching on the grip axis as in the lab). The model has no linkage
                             constraints, so a force-closed gripper folds asymmetrically. None = off.
                             (hardware: fingers closed and still; the closed sim fingers chatter
                             with velocities up to hundreds, docs 6.82). None = simulated.
        joint_range_margin_deg: limited arm joints lose this margin at both ends (the bridge keeps
                             the real joints that far from the Kortex limit, which stops the arm)
                             makes a slower loop look like the 20 Hz training loop (docs 6.71)
        depress_shaping_k:   potential shaping on the target's depression (discovery aid)
        depress_clip_buffer: cap on the depth fed to that shaping (docs 6.18)
    """

    N_BUTTONS = 5
    WALL_X = 0.50           # wall face; omniboard big (back) face sits here
    BOARD_DEPTH = 0.08      # omniboard depth (mesh: 80 mm)
    BOARD_Y = 0.0           # board lateral centre
    # Board centre height measured on the MASKOR model (2026-09-01): 2 cm above the arm base.
    BOARD_Z = 0.64
    # ABSOLUTE arm base height (Spot ~0.5 m + mount). set_base_xpos() takes the pedestal
    # BOTTOM, so _load_model subtracts bottom_offset (docs 6.15). 0.62 from Webots TF;
    # Spot height is adjustable, hence base_z_noise.
    KINOVA_BASE_Z = 0.62

    # Board roll about its normal; 45 deg = diagonal layout (Rescue League).
    BOARD_ROLL_DEG = 45.0
    BUTTON_FACES = _rolled_button_faces(BOARD_ROLL_DEG)

    SPRING_STIFFNESS = 500.0  # N/m, matches button.xml
    ACTIVATION_DEPTH = 0.012  # default activation_depth (7DOF/v2.3)
    # Example latching E-stop profile (docs 6.33): f_start/f_peak/x_peak from the user
    # (15 -> 35 N at 3-4 mm), x_stroke from a datasheet; f_after and snap_width are assumptions.
    ESTOP_PROFILE_EXAMPLE = dict(f_start=15.0, f_peak=35.0, x_peak=0.0035,
                                 f_after=5.0, snap_width=0.0003, x_stroke=0.005,
                                 latch=True)

    def __init__(
        self,
        robots="Kinova3",
        env_configuration="default",
        controller_configs=None,
        gripper_types="Robotiq85Gripper",
        initialization_noise=None,
        use_camera_obs=False,
        use_object_obs=True,
        reward_scale=1.0,
        horizon=500,
        random_order=False,
        board_pos_noise=0.06,
        percep_pos_bias=0.015,
        percep_pos_noise=0.005,
        percep_axis_noise=0.05,
        base_z_noise=0.03,
        gain_noise_lin=None,
        gain_noise_rot=None,
        joint_vel_limits=None,
        joint_acc_limits=None,
        joint_acc_limit_ref="qvel",
        joint_acc_limit_mode="clip",
        joint_vel_limit_mode="clip",
        eef_twist_limits=None,
        init_qpos=None,
        init_qpos_to=None,
        spot_body=False,
        spot_front_cam=False,
        obs_acc_saturation=False,
        action_rate_limit=None,
        action_ema=None,
        lab_cam_box=None,
        base_z_range=None,
        standoff_keep_reach=False,
        obs_base_relative=False,
        action_delay_steps=None,
        acc_demand_cost=0.0,
        acc_margin_bonus=0.0,
        joint_acc_limits_noise=None,
        approach_speed_cost=0.0,
        approach_brake_time=0.30,
        spot_collision_cost=0.0,
        button_stiffness=None,
        button_estop_profile=None,
        button_xml="button.xml",
        force_gripper_closed=True,
        finger_press_gate=True,
        finger_misuse_cost=0.0,
        contact_speed_cost=0.0,
        dense_align_coef=0.05,
        approach_dir_k=0.0,
        approach_dir_range=0.10,
        approach_dir_tol_deg=10.0,
        collision_cost=5.0,
        action_rate_cost=0.02,
        depress_shaping_k=0.0,
        depress_clip_buffer=0.001,
        # Spot stand-off: -0.10 gives zero start contacts for 6DOF and 7DOF (docs 6.15).
        base_x_offset=-0.10,
        base_x_noise=0.0,
        obs_vel_scale=1.0,
        gripper_obs_const=None,
        gripper_lock_q=None,
        joint_range_margin_deg=0.0,
        activation_depth=None,
        press_align_max_deg=None,
        press_align_floor_deg=None,
        target_wall=None,
        force_guard=None,
        force_trip_cost=25.0,
        force_cost=None,
        rub_guard=None,
        slow_zone=None,
        board_slip=None,
        board_rot_noise=None,
        loop_reset=None,
        **kwargs,
    ):
        self.use_object_obs = use_object_obs
        self.reward_scale = reward_scale
        self.random_order = random_order
        self.board_pos_noise = board_pos_noise
        self.percep_pos_bias = percep_pos_bias
        self.percep_pos_noise = percep_pos_noise
        self.percep_axis_noise = percep_axis_noise
        self.base_z_noise = base_z_noise
        self.force_gripper_closed = force_gripper_closed
        # Button model: "button.xml" (cap top 53 mm above the face) or "button_lab.xml"
        # (lab boxes, 80 mm; docs 6.66)
        self.button_xml = button_xml
        self.finger_press_gate = finger_press_gate
        self.finger_misuse_cost = finger_misuse_cost
        self.contact_speed_cost = contact_speed_cost
        self.dense_align_coef = dense_align_coef
        self.approach_dir_k = float(approach_dir_k)
        self.approach_dir_range = float(approach_dir_range)
        self.approach_dir_tol_deg = float(approach_dir_tol_deg)
        self.press_align_max_deg = (None if press_align_max_deg is None else float(press_align_max_deg))
        self.press_align_floor_deg = press_align_floor_deg
        self.target_wall = None if target_wall is None else dict(target_wall)
        self.force_guard = None if force_guard is None else dict(force_guard)
        self.force_trip_cost = float(force_trip_cost)
        self.force_cost = None if force_cost is None else dict(force_cost)
        self.rub_guard = None if rub_guard is None else dict(rub_guard)
        self.slow_zone = None if slow_zone is None else dict(slow_zone)
        self.board_slip = None if board_slip is None else dict(board_slip)
        self.loop_reset = None if loop_reset is None else dict(loop_reset)
        self._loop_off = np.zeros(3)
        self._loop_k, self._loop_kt, self._loop_back, self._loop_retry, self._loop_steps = 0, 0, 0, 0, []
        self.board_rot_noise = None
        if board_rot_noise is not None:
            a = np.radians(np.asarray(board_rot_noise, float))
            self.board_rot_noise = np.stack([-a, a], 1) if a.ndim == 1 else a      # [3, (lo, hi)]
        self._board_R = np.eye(3)
        self._slip_off = np.zeros(3)
        self._slip_seen = np.zeros(3)
        self._rob_geom = None
        self._reset_force()
        self._cap_hold = None
        self.collision_cost = collision_cost
        self.action_rate_cost = action_rate_cost
        self.depress_shaping_k = depress_shaping_k
        self.depress_clip_buffer = depress_clip_buffer
        self.base_x_offset = base_x_offset
        self.base_x_noise = base_x_noise
        self.obs_vel_scale = float(obs_vel_scale)
        self.gripper_obs_const = (None if gripper_obs_const is None else
                                  (np.asarray(gripper_obs_const[0], dtype=np.float64),
                                   np.asarray(gripper_obs_const[1], dtype=np.float64)))
        self.joint_range_margin_deg = float(joint_range_margin_deg)
        self.gripper_lock_q = None if gripper_lock_q is None else float(gripper_lock_q)
        self._base_x = base_x_offset
        self.activation_depth = (activation_depth if activation_depth is not None
                                 else self.ACTIVATION_DEPTH)

        # Per-episode, per-axis gain randomisation (lo, hi) or None (docs 6.30).
        self.gain_noise_lin = gain_noise_lin
        self.gain_noise_rot = gain_noise_rot
        # Joint velocity limits [rad/s] (6 values) or None: simulator FIDELITY, not
        # randomisation. Enforced after every physics substep (hook on sim.step/step2):
        # v = clip(v), q = q_prev + v*dt. Pre-step saturation leaked up to 2.9x (docs 6.32).
        self.joint_vel_limits = (None if joint_vel_limits is None
                                 else np.asarray(joint_vel_limits, dtype=np.float64))
        # Joint acceleration limits [rad/s^2], off by default: the 1.0/10.0 values may be
        # MoveIt planner limits, not firmware (docs 6.31).
        self.joint_acc_limits = (None if joint_acc_limits is None
                                 else np.asarray(joint_acc_limits, dtype=np.float64))
        # Velocity limit mode (docs 6.37): "clip" per joint (changes direction),
        # "scale" all joints proportionally (direction kept; Gen3 twist mode).
        if joint_vel_limit_mode not in ("clip", "scale"):
            raise ValueError(f"joint_vel_limit_mode: {joint_vel_limit_mode}")
        self.joint_vel_limit_mode = joint_vel_limit_mode
        # Tool speed caps (lin [m/s], ang [rad/s]) or None; Gen3 twist: 0.5 / 0.8727,
        # proportional. Applied to realised joint velocity via damped least squares.
        self.eef_twist_limits = (None if eef_twist_limits is None
                                 else (float(eef_twist_limits[0]), float(eef_twist_limits[1])))
        self._limit_debug = False      # tests: store the last substep in _limit_last
        self._limit_last = None
        # Cap spring stiffness [N/m] or None (button.xml: 500). Real E-stops need 20-40 N
        # (docs 6.33). Start pose: None = robot default (gripper pointing down, the wrist
        # camera sees the floor); a 6-value list overrides it (docs 6.42).
        self.init_qpos = (None if init_qpos is None
                          else np.asarray(init_qpos, dtype=np.float64))
        # Start-pose curriculum (docs 6.104): start = init_qpos + alpha * (init_qpos_to - init_qpos). Without the
        # training callback alpha = 1 (evaluation starts at init_qpos_to).
        self.init_qpos_to = None if init_qpos_to is None else np.asarray(init_qpos_to, dtype=np.float64)
        self._start_amax, self._start_band, self._start_front, self._start_p0 = 1.0, 0.1, 1.0, 0.0
        self._start_alpha = 0.0
        # Spot body under the arm, measured from Webots Spot.proto (2026-10-01) incl. box
        # rotations; arm base frame: X -0.729..+0.266, Y +-0.139, Z -0.202..+0.002.
        # Off by default (changes the task vs runs 6.1-6.41).
        self.spot_body = bool(spot_body)
        # Front Spot camera, modelled as the Kinect sensor bar (a deliberate buffer; the lab
        # camera is smaller). Arm base frame: X +0.209..+0.273, Y +-0.140, Z -0.026..+0.012.
        self.spot_front_cam = bool(spot_front_cam)
        # Saturation signal in the observation (docs 6.47). Off by default: obs 120 -> 132.
        self.obs_acc_saturation = bool(obs_acc_saturation)
        # Command rate LIMIT (docs 6.47): |a_t - a_{t-1}| <= action_rate_limit per component,
        # before the controller. A constraint, not a penalty - penalties were paid off.
        # The bridge can apply the same limit.
        self.action_rate_limit = (None if action_rate_limit is None
                                  else float(action_rate_limit))
        # Low-pass a = alpha*a + (1-alpha)*a_prev on arm actions, part of the dynamics so the
        # policy learns through it (a deployment-only filter raised collisions, docs 6.72).
        self.action_ema = None if action_ema is None else float(action_ema)
        # Measured lab front camera incl. margin, added on top of the Kinect bar:
        # [x0, x1, y0, y1, z0, z1] in the arm base frame [m] (docs 6.74).
        # Spot posture (docs 6.76): absolute arm base height [lo, hi] per episode (lying ~0.20,
        # standing ~0.62) replaces KINOVA_BASE_Z +/- base_z_noise. standoff_keep_reach moves Spot so
        # the base keeps the nominal distance to the board centre (closer when lying).
        self.base_z_range = None if base_z_range is None else tuple(float(v) for v in base_z_range)
        self.standoff_keep_reach = bool(standoff_keep_reach)
        # EEF position observed relative to the arm base, re-anchored at the nominal base, so
        # the observation does not depend on where Spot stands (the bridge works in the base frame).
        self.obs_base_relative = bool(obs_base_relative)
        self.lab_cam_box = (None if lab_cam_box is None
                            else np.asarray(lab_cam_box, dtype=np.float64))
        self._ema_state = None
        # Loop dead time (docs 6.52): robosuite has none. Modelled as ACTION delay (same
        # loop effect as observation delay, obs size unchanged).
        #   int       fixed delay
        #   [lo, hi]  per-episode random delay
        # Take the range from MEASUREMENT (ros2_bridge/tools/diag_latency.py), not a guess.
        if action_delay_steps is None:
            self.action_delay_steps = None
        elif isinstance(action_delay_steps, (list, tuple)):
            self.action_delay_steps = (int(action_delay_steps[0]), int(action_delay_steps[1]))
        else:
            self.action_delay_steps = int(action_delay_steps)
        self._delay_buf = None      # commands in flight
        self._delay_d = 0           # delay drawn for this episode
        self._prev_cmd = None
        # Variant A (docs 6.46): penalty on DEMANDED acceleration above the limit plus a
        # bonus for margin below it (the realised one is clipped, so always compliant).
        # The bonus gives a gradient on both sides of the threshold.
        self.acc_demand_cost = float(acc_demand_cost)
        self.acc_margin_bonus = float(acc_margin_bonus)
        self._acc_demand = None      # [rad/s^2] demand from the last control step
        # Acceleration limit reference (docs 6.48): "qvel" = measured velocity (eaten by
        # OSC ripple), "cmd" = own previous command (what the Kinova firmware limits).
        # Default "qvel" keeps the evaluation history valid.
        self.joint_acc_limit_ref = str(joint_acc_limit_ref)
        # Acceleration clipping (docs 6.50): "clip" per joint (changes direction), "scale"
        # one factor for the whole increment (direction kept, as Gen3 twist mode).
        self.joint_acc_limit_mode = str(joint_acc_limit_mode)
        self._v_cmd_prev = None      # reference for "cmd" mode

        # Variant B (docs 6.46): per-episode acceleration limit multiplier [lo, hi].
        self.joint_acc_limits_noise = (None if joint_acc_limits_noise is None
                                       else (float(joint_acc_limits_noise[0]),
                                             float(joint_acc_limits_noise[1])))
        self._acc_limits_base = None
        # Approach-speed penalty (docs 6.45): after the Gen3 acceleration limit, collisions
        # rose 0.4 -> 67 steps/episode because the clipped command could not brake in time.
        # Penalises approach speed above v_ok = distance / approach_brake_time, toward the
        # target only (lateral motion and retreat are free).
        self.approach_speed_cost = float(approach_speed_cost)
        self.approach_brake_time = float(approach_brake_time)
        # Spot-body contact penalty per step, before normalisation (225). Do NOT reuse 5.0:
        # hundreds of contact steps per episode would teach the policy to stand still (6.20).
        self.spot_collision_cost = float(spot_collision_cost)
        self.button_stiffness = button_stiffness
        # Non-linear latching E-stop model, or None (= linear spring). Force rises f_start ->
        # f_peak at x_peak, drops to f_after over snap_width, then constant; travel capped
        # at x_stroke; latch=True keeps the cap down until reset. The press counts at the
        # force drop unless activation_depth is given.
        self.button_estop_profile = (None if button_estop_profile is None
                                     else dict(button_estop_profile))
        if self.button_estop_profile is not None:
            _p = self.button_estop_profile
            _miss = {"f_start", "f_peak", "x_peak", "f_after", "snap_width", "x_stroke"} - set(_p)
            if _miss:
                raise ValueError(f"button_estop_profile: missing keys {sorted(_miss)}")
            if self.button_stiffness is not None:
                raise ValueError("button_stiffness and button_estop_profile are mutually exclusive")
            if activation_depth is None:
                self.activation_depth = _p["x_peak"] + _p["snap_width"]
            if self.activation_depth > _p["x_stroke"]:
                raise ValueError("activation_depth greater than x_stroke")
        self._btn_latched = [False] * self.N_BUTTONS
        self._gain = np.ones(6)
        self._raw_action = None

        self._base_z = self.KINOVA_BASE_Z
        self._current_idx = 0
        self._pressed = [False] * self.N_BUTTONS
        # Per-episode perception errors (redrawn in _reset_internal)
        self._bias_pos = np.zeros(3)
        self._bias_axis = np.zeros(3)
        # Potential-based shaping state (reward v2)
        self._prev_dist = None
        self._prev_target = None
        self._prev_dir_phi = None
        self._prev_action = None
        self._prev_cmd = None

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            horizon=horizon,
            **kwargs,
        )
        # Non-integer substeps per control step make robosuite sample observations one
        # control step late (8 Hz: 62.5 substeps; docs 6.71). Use e.g. 500/62 Hz instead.
        n_sub = self.control_timestep / self.model_timestep
        if abs(n_sub - round(n_sub)) > 1e-6:
            raise ValueError(f"control_freq {self.control_freq} gives {n_sub:.3f} substeps per "
                             f"step; pick one with an integer count (e.g. {1 / (round(n_sub) * self.model_timestep):.6g} Hz)")

    # ------------------------------------------------------------------
    # XML path fix (same workaround as other envs in this project)
    # ------------------------------------------------------------------

    def edit_model_xml(self, xml_str):
        path_split = _ROBOSUITE_PKG_PATH.split("/")
        tree = ET.fromstring(xml_str)
        asset = tree.find("asset")
        if asset is not None:
            for elem in asset.findall("mesh") + asset.findall("texture"):
                old_path = elem.get("file")
                if old_path is None or not old_path.startswith(_ROBOSUITE_PKG_PATH):
                    continue
                old_path_split = old_path.split("/")
                check_lst = [i for i, v in enumerate(old_path_split) if v == "robosuite"]
                if check_lst:
                    ind = max(check_lst)
                    new_path = "/".join(path_split + old_path_split[ind + 1:])
                    elem.set("file", new_path)
        return ET.tostring(tree, encoding="utf8").decode("utf8")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    def _btn_body_pos(self, i):
        """World position of button body origin (centre of its mounting face)."""
        dx, dy, dz = self.BUTTON_FACES[i][0]
        return (self.WALL_X + dx, self._board_y + dy, self._board_z + dz)

    @staticmethod
    def _face_quat(normal):
        """Quat (wxyz string) rotating button local +Z onto the face normal."""
        z = np.asarray(normal, dtype=float)
        z = z / np.linalg.norm(z)
        up = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(up, z)) > 0.99:
            up = np.array([0.0, 1.0, 0.0])
        x = np.cross(up, z)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        q = T.mat2quat(np.column_stack([x, y, z]))  # xyzw
        return f"{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}"

    def _load_model(self):
        super()._load_model()

        # Per-episode domain randomisation: board centre shifts in Y/Z
        yz_noise = np.random.uniform(-self.board_pos_noise,
                                     self.board_pos_noise, size=2)
        self._board_y = self.BOARD_Y + yz_noise[0]
        self._board_z = self.BOARD_Z + yz_noise[1]
        # Board rotation: the instance BUTTON_FACES shadows the class layout for this episode.
        self._board_R = np.eye(3)
        if self.board_rot_noise is not None:
            y, p, r = np.random.uniform(self.board_rot_noise[:, 0], self.board_rot_noise[:, 1])
            self._board_R = T.euler2mat([r, p, y])
        self.BUTTON_FACES = [(tuple(self._board_R @ np.asarray(o)), tuple(self._board_R @ np.asarray(n)))
                             for o, n in type(self).BUTTON_FACES]

        # Arm at Spot height; base_x_offset = Spot parked closer to the wall.
        # set_base_xpos() places the pedestal BOTTOM (bottom_offset is negative).
        # Base height is randomised: base pose was the only measured transfer failure
        # mode (docs 6.22), since obs contains absolute joint angles and EEF position.
        self._gain = np.ones(6)
        if self.gain_noise_lin is not None:
            lo, hi = self.gain_noise_lin
            self._gain[0:3] = np.random.uniform(lo, hi, 3)
        if self.gain_noise_rot is not None:
            lo, hi = self.gain_noise_rot
            self._gain[3:6] = np.random.uniform(lo, hi, 3)

        if self.joint_acc_limits_noise is not None and self.joint_acc_limits is not None:
            if self._acc_limits_base is None:
                self._acc_limits_base = np.array(self.joint_acc_limits, dtype=np.float64)
            lo, hi = self.joint_acc_limits_noise
            self.joint_acc_limits = self._acc_limits_base * float(np.random.uniform(lo, hi))

        if self.base_z_range is not None:
            self._base_z = float(np.random.uniform(*self.base_z_range))
        else:
            self._base_z = self.KINOVA_BASE_Z + np.random.uniform(
                -self.base_z_noise, self.base_z_noise)
        x_nom = self.base_x_offset
        if self.standoff_keep_reach:
            reach = np.hypot(self.WALL_X - self.base_x_offset, self.BOARD_Z - self.KINOVA_BASE_Z)
            dz = self.BOARD_Z - self._base_z
            x_nom = self.WALL_X - np.sqrt(max(reach ** 2 - dz ** 2, 0.0))
        self._base_x = x_nom + (np.random.uniform(-self.base_x_noise, self.base_x_noise)
                                if self.base_x_noise else 0.0)
        mount_z = float(self.robots[0].robot_model.bottom_offset[2])
        self.robots[0].robot_model.set_base_xpos(
            [self._base_x, 0, self._base_z + mount_z])
        if self.init_qpos is not None:
            # init_qpos is a property without a setter: set the instance attribute,
            # which robosuite applies in _reset_internal (survives hard_reset).
            self.robots[0].init_qpos = self.init_qpos.copy()

        mujoco_arena = EmptyArena()

        # Camera: side-front view — robot centre-left, wall+buttons right
        # pos=(-0.2, -1.5, 1.5) looking toward (0.3, 0, 1.2)
        # view direction (0.31, 0.93, -0.19), xyaxes computed from that
        cam = ET.SubElement(mujoco_arena.worldbody, "camera")
        cam.set("name", "board_view")
        # Framed for the docs 6.15 geometry (~4 cm low since 2026-09-01); recordings only.
        cam.set("pos", "-0.25 -0.75 0.95")
        cam.set("xyaxes", "0.7458 -0.6662 0 0.2190 0.2452 0.9445")
        # Wide side view framing Spot, arm and board (recordings only).
        eye = np.array([self._base_x - 0.6, -2.1, 1.55])
        fwd = np.array([self._base_x + 0.45, 0.0, 0.55]) - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        wide = ET.SubElement(mujoco_arena.worldbody, "camera")
        wide.set("name", "wide_view")
        wide.set("pos", " ".join(f"{v:.4f}" for v in eye))
        wide.set("xyaxes", " ".join(f"{v:.4f}" for v in (*right, *up)))

        # PHYSICAL wall behind the board (visual-only before 2026-08-05, letting the arm
        # reach through the board; docs 6.19). The flush board/wall pair is static, so
        # MuJoCo filters it.
        wall = ET.SubElement(mujoco_arena.worldbody, "geom")
        wall.set("name", "wall_panel")
        wall.set("type", "box")
        # half-sizes: 10 cm deep, 60 cm wide, 50 cm tall; face flush with board back
        wall.set("size", "0.10 0.60 0.50")
        wall.set("pos", f"{self.WALL_X + 0.10:.4f} "
                        f"{self._board_y:.4f} {self._board_z:.4f}")
        wall.set("rgba", "0.55 0.55 0.55 1.0")
        # group 1 = visual group; otherwise robosuite does not render the geom.
        wall.set("group", "1")
        wall.set("contype", "1")
        wall.set("conaffinity", "1")

        if self.spot_body:
            # One box covering body + front section (conservative).
            spot = ET.SubElement(mujoco_arena.worldbody, "geom")
            spot.set("name", "spot_body_collision")
            spot.set("type", "box")
            # half-sizes: (0.266+0.729)/2, 0.139, (0.002+0.202)/2
            spot.set("size", "0.4975 0.1390 0.1020")
            spot.set("pos", f"{self._base_x - 0.2315:.4f} 0 "
                            f"{self._base_z - 0.1000:.4f}")
            spot.set("rgba", "0.85 0.45 0.10 1.0")   # orange: graphite blended with the pedestal
            spot.set("group", "1")   # visual group, otherwise not rendered
            spot.set("contype", "1")
            spot.set("conaffinity", "1")

        if self.spot_front_cam:
            cam_g = ET.SubElement(mujoco_arena.worldbody, "geom")
            cam_g.set("name", "spot_frontcam_collision")
            cam_g.set("type", "box")
            cam_g.set("size", "0.0320 0.1400 0.0190")
            cam_g.set("pos", f"{self._base_x + 0.2410:.4f} 0 "
                             f"{self._base_z - 0.0070:.4f}")
            cam_g.set("rgba", "0.10 0.55 0.85 1.0")  # blue, to tell the bar from the body
            cam_g.set("group", "1")
            cam_g.set("contype", "1")
            cam_g.set("conaffinity", "1")

        if self.lab_cam_box is not None:
            x0, x1, y0, y1, z0, z1 = self.lab_cam_box
            lab_g = ET.SubElement(mujoco_arena.worldbody, "geom")
            lab_g.set("name", "spot_labcam_collision")
            lab_g.set("type", "box")
            lab_g.set("size", f"{(x1 - x0) / 2:.4f} {(y1 - y0) / 2:.4f} {(z1 - z0) / 2:.4f}")
            lab_g.set("pos", f"{self._base_x + (x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} "
                             f"{self._base_z + (z0 + z1) / 2:.4f}")
            lab_g.set("rgba", "0.10 0.10 0.10 1.0")
            lab_g.set("group", "1")
            lab_g.set("contype", "1")
            lab_g.set("conaffinity", "1")

        # Omniboard: big (back) face on the wall at WALL_X, block tapers toward
        # the robot. Body local +Z (depth axis) must map to world -X:
        # rotate -90 deg around Y.
        self._board_obj = OmniBoardObject(name="omniboard")
        self._board_obj.get_obj().set(
            "pos", f"{self.WALL_X:.4f} {self._board_y:.4f} {self._board_z:.4f}")
        # The board body gets the same roll as BUTTON_FACES: R = Rx(roll) @ Ry(-90).
        a = np.radians(self.BOARD_ROLL_DEG)
        rx = np.array([[1.0, 0.0, 0.0],
                       [0.0, np.cos(a), -np.sin(a)],
                       [0.0, np.sin(a), np.cos(a)]])
        ry = np.array([[0.0, 0.0, -1.0],
                       [0.0, 1.0, 0.0],
                       [1.0, 0.0, 0.0]])
        bq = T.mat2quat(self._board_R @ rx @ ry)  # xyzw
        self._board_obj.get_obj().set(
            "quat", f"{bq[3]:.6f} {bq[0]:.6f} {bq[1]:.6f} {bq[2]:.6f}")

        # 5 buttons: centre on the front face, 4 on the 45-deg bevels
        self._button_objs = []
        for i in range(self.N_BUTTONS):
            btn = ButtonObject(name=f"btn{i}", xml=self.button_xml)
            bx, by, bz = self._btn_body_pos(i)
            btn.get_obj().set("pos", f"{bx:.4f} {by:.4f} {bz:.4f}")
            btn.get_obj().set("quat", self._face_quat(self.BUTTON_FACES[i][1]))
            self._button_objs.append(btn)

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=[self._board_obj] + self._button_objs,
        )

    # ------------------------------------------------------------------
    # References (IDs into sim arrays, set up after model compile)
    # ------------------------------------------------------------------

    def _setup_references(self):
        super()._setup_references()
        self._grip_lock_idx = None
        if self.gripper_lock_q is not None:
            # 2F-85 mimic: knuckles +q, inner fingers -q (fingertips stay parallel)
            m, q = self.sim.model, self.gripper_lock_q
            sign = {"finger_joint": 1, "right_outer_knuckle_joint": 1, "left_inner_knuckle_joint": 1,
                    "right_inner_knuckle_joint": 1, "left_inner_finger_joint": -1, "right_inner_finger_joint": -1}
            ids = [m.joint_name2id(f"gripper0_right_{n}") for n in sign]
            self._grip_lock_idx = (np.array([m.jnt_qposadr[i] for i in ids]),
                                   np.array([m.jnt_dofadr[i] for i in ids]),
                                   q * np.array(list(sign.values()), dtype=np.float64))

        self._btn_top_ids = [
            self.sim.model.site_name2id(f"btn{i}_button_top")
            for i in range(self.N_BUTTONS)
        ]

        jnt_ids = [
            self.sim.model.joint_name2id(f"btn{i}_button_slide")
            for i in range(self.N_BUTTONS)
        ]
        self._btn_qposadr = [self.sim.model.jnt_qposadr[j] for j in jnt_ids]
        self._btn_dofadr  = [self.sim.model.jnt_dofadr[j]  for j in jnt_ids]

        # Geom IDs for the v2.2 press gate / button-misuse penalty
        arm = self.robots[0].arms[0]
        gripper = self.robots[0].gripper[arm]
        finger_names = (gripper.important_geoms["left_finger"]
                        + gripper.important_geoms["right_finger"])
        self._finger_geom_ids = {self.sim.model.geom_name2id(n)
                                 for n in finger_names}
        self._cap_geom_ids = [
            self.sim.model.geom_name2id(f"btn{i}_cap_collision")
            for i in range(self.N_BUTTONS)
        ]
        self._btn_geom_ids = set(self._cap_geom_ids) | {
            self.sim.model.geom_name2id(f"btn{i}_base_collision")
            for i in range(self.N_BUTTONS)
        }
        # v2.3: misuse = only ARM links (robot0_*) on a button; gripper
        # housing/knuckles must stay free to touch during fingertip presses
        self._arm_geom_ids = {
            gid for gid in range(self.sim.model.ngeom)
            if (self.sim.model.geom_id2name(gid) or "").startswith("robot")
        }
        # v2.4: geom -> button index, to tell WHICH button a finger touches
        self._geom_to_btn = {}
        for i in range(self.N_BUTTONS):
            self._geom_to_btn[self._cap_geom_ids[i]] = i
            self._geom_to_btn[self.sim.model.geom_name2id(
                f"btn{i}_base_collision")] = i
        # Bodies moved by board_slip, with their compiled positions
        self._slip_bodies = [self.sim.model.body_name2id(o.root_body)
                             for o in [self._board_obj] + self._button_objs]
        self._slip_geoms = [self.sim.model.geom_name2id("wall_panel")]
        self._slip_body0 = self.sim.model.body_pos[self._slip_bodies].copy()
        self._slip_geom0 = self.sim.model.geom_pos[self._slip_geoms].copy()
        root = self.sim.model.body_rootid
        self._board_geom = np.array([root[self.sim.model.geom_bodyid[g]] in self._slip_bodies
                                     or g in self._slip_geoms for g in range(self.sim.model.ngeom)])
        eef_site_id = self.robots[0].eef_site_id[arm]
        self._eef_site_name = self.sim.model.site_id2name(eef_site_id)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _reset_internal(self):
        if self.init_qpos_to is not None and self.init_qpos is not None:
            m, u = self._start_amax, np.random.rand()
            if u < self._start_p0:
                a = 0.0                          # keep the original start pose (P85H forgot it: 94 -> 86/100)
            elif u < self._start_p0 + self._start_front:
                a = 1.0 if m >= 1.0 else np.random.uniform(max(0.0, m - self._start_band), m)
            else:
                a = np.random.uniform(0.0, m)
            self._start_alpha = float(a)
            self.robots[0].init_qpos = self.init_qpos + a * (self.init_qpos_to - self.init_qpos)
        super()._reset_internal()

        for i in range(self.N_BUTTONS):
            self.sim.data.qpos[self._btn_qposadr[i]] = 0.0
            self.sim.data.qvel[self._btn_dofadr[i]]  = 0.0
            self.sim.data.qfrc_applied[self._btn_dofadr[i]] = 0.0
        self._btn_latched = [False] * self.N_BUTTONS
        self._cap_hold = np.zeros(self.N_BUTTONS)
        self._v_cmd_prev = None
        if self.action_delay_steps is None:
            self._delay_d, self._delay_buf = 0, None
        else:
            d = self.action_delay_steps
            self._delay_d = (int(np.random.randint(d[0], d[1] + 1))
                             if isinstance(d, tuple) else int(d))
            # The queue starts with ZERO commands ("stand still"), as on hardware.
            self._delay_buf = [np.zeros(self.action_dim) for _ in range(self._delay_d)]
        # Filter starts from "stand still", as the bridge does
        self._ema_state = None if self.action_ema is None else np.zeros(6)

        self._current_idx = 0
        self._pressed = [False] * self.N_BUTTONS

        if self.random_order:
            self._order = np.random.permutation(self.N_BUTTONS).tolist()
        else:
            self._order = list(range(self.N_BUTTONS))

        # Per-episode perception error: constant board-pose estimation bias
        self._bias_pos = np.random.uniform(
            -self.percep_pos_bias, self.percep_pos_bias, size=3)
        self._bias_axis = np.random.normal(0.0, self.percep_axis_noise, size=3)

        self._rob_geom = None            # the model may be new after a hard reset
        self._reset_force()
        self._reset_slip()
        self._loop_k, self._loop_kt, self._loop_back, self._loop_retry, self._loop_steps = 0, 0, 0, 0, []
        # Reset shaping state (reward v2)
        self._prev_dist = None
        self._prev_target = None
        self._prev_dir_phi = None
        self._prev_action = None
        self._prev_depress = None
        self._prev_depress_target = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _target_btn(self):
        """Index of the button the robot should press right now."""
        if self._current_idx >= self.N_BUTTONS:
            return self.N_BUTTONS - 1  # all done, avoid out-of-bounds
        return self._order[self._current_idx]

    def _depression(self, i):
        return float(self.sim.data.qpos[self._btn_qposadr[i]])

    # ------------------------------------------------------------------
    # Observables
    # ------------------------------------------------------------------

    def _setup_observables(self):
        observables = super()._setup_observables()
        pf = self.robots[0].robot_model.naming_prefix

        @sensor(modality="object")
        def target_relative_pos(obs_cache):
            """EEF->target vector as the PERCEPTION would see it:
            true vector + per-episode board-pose bias + per-step noise."""
            eef = obs_cache.get(f"{pf}eef_pos", np.zeros(3))
            tgt = self.sim.data.site_xpos[self._btn_top_ids[self._target_btn()]]
            noise = np.random.normal(0.0, self.percep_pos_noise, size=3)
            return (tgt - self._slip_off + self._slip_seen - eef) + self._bias_pos + noise

        @sensor(modality="object")
        def target_distance(obs_cache):
            """Norm of the perceived (noisy) relative vector — consistent
            with target_relative_pos computed earlier this step."""
            rel = obs_cache.get("target_relative_pos")
            if rel is None:
                eef = obs_cache.get(f"{pf}eef_pos", np.zeros(3))
                tgt = self.sim.data.site_xpos[self._btn_top_ids[self._target_btn()]]
                rel = (tgt - eef) + self._bias_pos
            return np.array([np.linalg.norm(rel)])

        @sensor(modality="object")
        def target_onehot(obs_cache):
            """One-hot: which button is current target (5-dim)."""
            oh = np.zeros(self.N_BUTTONS, dtype=np.float32)
            oh[self._target_btn()] = 1.0
            return oh

        @sensor(modality="object")
        def target_press_axis(obs_cache):
            """Push direction of the current target as PERCEIVED
            (per-episode board orientation estimation error)."""
            n = np.asarray(self.BUTTON_FACES[self._target_btn()][1], dtype=np.float64)
            axis = -n + self._bias_axis
            return (axis / np.linalg.norm(axis)).astype(np.float32)

        @sensor(modality="object")
        def eef_align_with_target(obs_cache):
            """Angle [rad] between EEF +Z axis and the perceived press axis."""
            eef_quat = obs_cache.get(f"{pf}eef_quat", np.array([0, 0, 0, 1]))
            eef_z = T.quat2mat(eef_quat)[:, 2]
            axis = obs_cache.get("target_press_axis")
            if axis is None:
                axis = -np.asarray(self.BUTTON_FACES[self._target_btn()][1])
            cos_a = np.clip(np.dot(eef_z, axis), -1.0, 1.0)
            return np.array([np.arccos(np.abs(cos_a))])

        @sensor(modality="object")
        def joint_acc_saturation(obs_cache):
            """How much the acceleration limit CLIPPED the command, per joint: 0 = within
            the envelope, 1.0 = demand twice the limit (capped). Makes the clipping
            observable (docs 6.47). Zero when the limit is off."""
            if self.joint_acc_limits is None or self._acc_demand is None:
                return np.zeros(6, dtype=np.float32)
            lim = np.asarray(self.joint_acc_limits, dtype=np.float64)
            nad = np.clip((self._acc_demand - lim) / lim, 0.0, 1.0)
            return nad.astype(np.float32)

        new_sensors = ([joint_acc_saturation] if self.obs_acc_saturation else []) + [
            target_relative_pos,
            target_distance,
            target_onehot,
            target_press_axis,
            eef_align_with_target,
        ]
        new_names = (["joint_acc_saturation"] if self.obs_acc_saturation else []) + [
            "target_relative_pos",
            "target_distance",
            "target_onehot",
            "target_press_axis",
            "eef_align_with_target",
        ]

        for name, s in zip(new_names, new_sensors):
            observables[name] = Observable(
                name=name,
                sensor=s,
                sampling_rate=self.control_freq,
            )

        return observables

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Joint drive limits (docs 6.31, 6.32)
    # ------------------------------------------------------------------

    def _initialize_sim(self, xml_string=None):
        super()._initialize_sim(xml_string)
        # hard_reset creates a NEW sim each reset: reinstall the hook every time.
        self._install_joint_limit_hook()
        self._apply_button_model()
        self._apply_joint_range_margin()

    def _apply_joint_range_margin(self):
        m = getattr(self, "joint_range_margin_deg", 0.0)
        if not m:
            return
        M = self.sim.model._model
        for k in range(1, 7):
            jn = f"robot0_joint_{k}"
            jid = self.sim.model.joint_name2id(jn)
            if M.jnt_limited[jid]:
                lo, hi = M.jnt_range[jid]
                if not getattr(self, "_jr_orig", None):
                    self._jr_orig = {}
                lo, hi = self._jr_orig.setdefault(jn, (lo, hi))
                M.jnt_range[jid] = (lo + np.radians(m), hi - np.radians(m))

    def _apply_button_model(self):
        # Applied after model compile on every init; getattr because the first init may run
        # inside super().__init__ before the attributes exist.
        k = getattr(self, "button_stiffness", None)
        prof = getattr(self, "button_estop_profile", None)
        if k is None and prof is None:
            return
        M = self.sim.model._model
        for i in range(self.N_BUTTONS):
            jid = self.sim.model.joint_name2id(f"btn{i}_button_slide")
            if prof is not None:
                M.jnt_stiffness[jid] = 0.0          # force comes from the profile, not the spring
                M.jnt_range[jid, 1] = float(prof["x_stroke"])
            else:
                M.jnt_stiffness[jid] = float(k)

    def _estop_force(self, x):
        """Force [N] opposing the press at depth x [m], from button_estop_profile."""
        p = self.button_estop_profile
        if x <= 0.0:
            return p["f_start"]
        if x < p["x_peak"]:
            return p["f_start"] + (p["f_peak"] - p["f_start"]) * x / p["x_peak"]
        x1 = p["x_peak"] + p["snap_width"]
        if x < x1:
            return p["f_peak"] + (p["f_after"] - p["f_peak"]) * (x - p["x_peak"]) / p["snap_width"]
        return p["f_after"]

    def _set_slip(self, off):
        self._slip_off = np.asarray(off, dtype=np.float64)
        if getattr(self, "_slip_bodies", None) is None:
            return
        self.sim.model.body_pos[self._slip_bodies] = self._slip_body0 + self._slip_off
        self.sim.model.geom_pos[self._slip_geoms] = self._slip_geom0 + self._slip_off
        self.sim.forward()

    def _board_push(self):
        """Contact force of the arm and gripper on the board, buttons and wall [N]."""
        m, d = self.sim.model._model, self.sim.data._data
        if self._rob_geom is None:
            self._update_force()
        F, f6 = np.zeros(3), np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            r1, r2 = self._rob_geom[c.geom1], self._rob_geom[c.geom2]
            if r1 != r2 and self._board_geom[c.geom2 if r1 else c.geom1]:
                mujoco.mj_contactForce(m, d, i, f6)
                F += (1 if r1 else -1) * (c.frame.reshape(3, 3).T @ f6[:3])
        return F

    def _reset_slip(self):
        b = self.board_slip
        self._loop_off = np.zeros(3)
        self._set_slip(np.zeros(3))
        self._slip_hist = [np.zeros(3)]
        self._slip_seen = np.zeros(3)
        if b is not None:
            self._slip_f = float(np.random.uniform(*b["force"]))
            d = b.get("delay", [0, 0])
            self._slip_delay = int(np.random.randint(d[0], d[1] + 1))
            self._slip_cool = 0

    def _step_slip(self):
        """Spot sliding: once per control step, after physics (docs 6.101)."""
        b = self.board_slip
        F = self._board_push()
        h = np.array([F[0], F[1], 0.0])
        self._slip_cool = max(self._slip_cool - 1, 0)
        rel = self._slip_off - self._loop_off   # `max` holds per loop leg
        if (np.linalg.norm(F) >= self._slip_f and np.linalg.norm(h) > 1e-6 and self._slip_cool == 0
                and np.linalg.norm(rel) < b["max"]):
            off = rel + h / np.linalg.norm(h) * np.random.uniform(*b["step"])
            n = np.linalg.norm(off)
            self._set_slip(self._loop_off + off * min(1.0, b["max"] / n))
            self._slip_cool = 2              # one slide per event, not one per step
        self._slip_hist.append(self._slip_off.copy())
        self._slip_hist = self._slip_hist[-(self._slip_delay + 1):]
        self._slip_seen = self._slip_hist[0]

    def _loop_return(self):
        """Back at the start pose after a Kortex return move and a fresh Measure (loop_reset)."""
        r, L = self.robots[0], self.loop_reset
        self.sim.data.qpos[r._ref_joint_pos_indexes] = r.init_qpos
        self.sim.data.qvel[r._ref_joint_vel_indexes] = 0.0
        u = np.random.normal(size=3)
        off = self._slip_off + u / np.linalg.norm(u) * np.random.uniform(*L["shift"])
        n = np.linalg.norm(off)
        self._set_slip(off * min(1.0, L["shift_max"] / n) if n > 0 else off)
        self._loop_off = self._slip_off.copy()
        self.sim.forward()
        r.part_controllers["right"].reset_goal()
        if self._delay_buf is not None:
            self._delay_buf = [np.zeros(self.action_dim) for _ in range(self._delay_d)]
        self._ema_state = None if self.action_ema is None else np.zeros(6)
        self._v_cmd_prev = self._prev_cmd = self._prev_action = None
        self._prev_dist = self._prev_target = self._prev_dir_phi = None
        self._prev_depress = self._prev_depress_target = None
        self._slip_hist = [self._slip_off.copy()]
        self._slip_seen = self._slip_off.copy()
        self._bias_pos = np.random.uniform(-self.percep_pos_bias, self.percep_pos_bias, size=3)
        self._bias_axis = np.random.normal(0.0, self.percep_axis_noise, size=3)
        self._force, self._force_hist, self._force_step = np.zeros(3), [], 0.0   # peak and trip kept
        self._loop_k = 0
        self._loop_back += 1
        self._update_observables(force=True)

    def _reset_force(self):
        self._force = np.zeros(3)            # low-passed contact force on the arm [N]
        self._force_peak = 0.0
        self._force_hist = []
        self._force_trip = False
        self._force_step = 0.0               # peak over the current control step [N]
        self._rub_prev, self._rub_run, self._rub_max, self._rub_dl, self._rub_trip = None, 0.0, 0.0, 0.0, False
        self._rub_f_prev = 0.0

    def set_start_curriculum(self, amax, band, front, p0=0.0):
        """Start-pose curriculum (docs 6.104): alpha_max, frontier band width, share of frontier episodes,
        share of episodes at alpha = 0."""
        self._start_amax, self._start_band = float(amax), float(band)
        self._start_front, self._start_p0 = float(front), float(p0)

    def get_start_curriculum(self):
        return self._start_amax, self._start_band, self._start_front, self._start_p0

    def set_force_stop(self, v):
        """Episode-ending contact force [N] (curriculum, docs 6.96)."""
        self.force_guard["stop"] = float(v)

    def set_rub_stop(self, v):
        self.rub_guard["stop"] = float(v)

    def get_rub_stop(self):
        return None if self.rub_guard is None else self.rub_guard["stop"]

    def _update_rub(self):
        """Sideways travel over the last control step while the filtered contact force stayed above threshold."""
        p = np.array(self.sim.data.site_xpos[self.robots[0].eef_site_id[self.robots[0].arms[0]]])
        dl = 0.0 if self._rub_prev is None else float(np.hypot(*(p - self._rub_prev)[1:]))
        self._rub_prev = p
        f = float(np.linalg.norm(self._force))           # in contact at both ends of the step, not just a touch inside it
        held, self._rub_f_prev = f >= self.rub_guard["contact"] and self._rub_f_prev >= self.rub_guard["contact"], f
        if held:
            self._rub_dl = dl
            self._rub_run += dl
        else:
            self._rub_dl, self._rub_run = 0.0, 0.0
        self._rub_max = max(self._rub_max, self._rub_run)
        self._rub_trip = self._rub_trip or self._rub_run > self.rub_guard["stop"]

    def get_force_stop(self):
        return None if self.force_guard is None else self.force_guard["stop"]

    def _update_force(self):
        """Contact force of the environment on the arm and gripper, once per physics substep."""
        m, d = self.sim.model._model, self.sim.data._data
        if self._rob_geom is None:
            self._rob_geom = np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
                                       .startswith(("robot0_", "gripper0_")) for i in range(m.ngeom)])
        F, f6 = np.zeros(3), np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            r1, r2 = self._rob_geom[c.geom1], self._rob_geom[c.geom2]
            if r1 != r2:
                mujoco.mj_contactForce(m, d, i, f6)
                F += (1 if r2 else -1) * (c.frame.reshape(3, 3).T @ f6[:3])
        self._force += min(1.0, self.model_timestep / 0.02) * (F - self._force)
        f = float(np.linalg.norm(self._force))
        self._force_peak = max(self._force_peak, f)
        self._force_step = max(self._force_step, f)
        self._force_trip = self._force_trip or f >= self.force_guard["stop"]
        self._force_hist.append(self._force.copy())
        n = int(round(self.force_guard.get("delay", 0.1) / self.model_timestep))
        if len(self._force_hist) > n + 1:
            self._force_hist.pop(0)

    def _safety_twist(self, t, site):
        """The bridge's filters on the grip-point twist (world frame): target wall, force limit."""
        t = t.copy()
        if self.target_wall is not None and getattr(self, "_btn_top_ids", None) is not None and not all(self._pressed):
            x = float(self.sim.data.site_xpos[site][0])
            gap = float(self.sim.data.site_xpos[self._btn_top_ids[self._target_btn()]][0]) + self.target_wall["margin"] - x
            t[0] = min(t[0], gap / self.target_wall["t_brake"] if gap > 0 else -0.05)      # behind it: drift back out
            r = self.target_wall.get("pressed_radius")
            if r:                            # latched caps stay a wall while the fingers are at them (docs 6.102)
                g = self.sim.data.site_xpos[site]
                for i in range(self.N_BUTTONS):
                    c = self.sim.data.site_xpos[self._btn_top_ids[i]]
                    if self._pressed[i] and np.hypot(g[1] - c[1], g[2] - c[2]) < r:
                        gp = float(c[0]) - float(g[0])
                        t[0] = min(t[0], gp / self.target_wall["t_brake"] if gp > 0 else 0.0)
        z = self.slow_zone
        if z is not None and getattr(self, "_btn_top_ids", None) is not None and not all(self._pressed):
            dist = np.linalg.norm(self.sim.data.site_xpos[self._btn_top_ids[self._target_btn()]]
                                  - self.sim.data.site_xpos[site])
            nl = float(np.linalg.norm(t[:3]))
            if dist < z["radius"] and nl > z["v"]:
                t[:3] *= z["v"] / nl
        g = self.force_guard
        if g is not None and self._force_hist:
            F = self._force_hist[0]
            f = float(np.linalg.norm(F))
            if f > g["lo"]:
                s = float(np.clip((g["hi"] - f) / (g["hi"] - g["lo"]), 0.0, 1.0))
                n = F / f
                t[:3] -= (1.0 - s) * min(0.0, float(t[:3] @ n)) * n
                t[3:] *= s
        return t

    def _install_joint_limit_hook(self):
        # Hook both step1/step2 (lite_physics) and step. Call the CLASS implementation on
        # the current self.sim, never a bound self.sim method: the closure would form a
        # cycle that keeps old MjSims alive after hard resets (OOM, docs 6.32).
        cls = type(self.sim)
        for name in ("step", "step2"):
            fn = getattr(cls, name, None)
            if fn is not None:
                setattr(self.sim, name, self._limited_integration(fn))

    def _limited_integration(self, fn):
        def integrate(*args, **kwargs):
            d = self.sim.data
            prof = getattr(self, "button_estop_profile", None)
            btn_ok = prof is not None and getattr(self, "_btn_qposadr", None) is not None
            if btn_ok:
                if getattr(self, "_btn_latched", None) is None:
                    self._btn_latched = [False] * self.N_BUTTONS
                for i in range(self.N_BUTTONS):
                    da = self._btn_dofadr[i]
                    if self._btn_latched[i]:
                        d.qfrc_applied[da] = 0.0
                    else:
                        d.qfrc_applied[da] = -self._estop_force(float(d.qpos[self._btn_qposadr[i]]))
            lim_v, lim_a = self.joint_vel_limits, self.joint_acc_limits
            tw = getattr(self, "eef_twist_limits", None)
            robots = getattr(self, "robots", None)
            safe = self.target_wall is not None or self.force_guard is not None or self.slow_zone is not None
            arm_ok = not ((lim_v is None and lim_a is None and tw is None and not safe) or not robots or
                          getattr(robots[0], "_ref_joint_vel_indexes", None) is None)
            if arm_ok:
                vidx = robots[0]._ref_joint_vel_indexes
                qidx = robots[0]._ref_joint_pos_indexes
                q_prev = np.array(d.qpos[qidx], dtype=np.float64)
                v_prev = np.array(d.qvel[vidx], dtype=np.float64)
            out = fn(self.sim, *args, **kwargs)
            if arm_ok:
                v = np.array(d.qvel[vidx], dtype=np.float64)
                v_in = v.copy()
                if self.force_guard is not None:
                    self._update_force()
                if tw is not None or safe:
                    M = self.sim.model._model
                    site = robots[0].eef_site_id[robots[0].arms[0]]
                    jacp = np.zeros((3, M.nv)); jacr = np.zeros((3, M.nv))
                    mujoco.mj_jacSite(M, self.sim.data._data, jacp, jacr, site)
                    J = np.vstack([jacp[:, vidx], jacr[:, vidx]])
                    t = J @ v
                    nl, na = np.linalg.norm(t[:3]), np.linalg.norm(t[3:])
                    t2 = t
                    if tw is not None and (nl > tw[0] or na > tw[1]):
                        t2 = np.concatenate([t[:3] * min(1.0, tw[0] / max(nl, 1e-12)),
                                             t[3:] * min(1.0, tw[1] / max(na, 1e-12))])
                    if safe:
                        t2 = self._safety_twist(t2, site)
                    if np.any(t2 != t):
                        lam2 = 1e-6
                        v = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), t2)
                v_tw = v.copy()
                if lim_v is not None:
                    if getattr(self, "joint_vel_limit_mode", "clip") == "scale":
                        ratio = np.max(np.abs(v) / lim_v)
                        if ratio > 1.0:
                            v = v / ratio
                    else:
                        v = np.clip(v, -lim_v, lim_v)
                # Acceleration clip LAST: earlier, twist caps and the velocity limit changed v
                # afterwards (j1 hit 33.9 rad/s^2 vs 5.2). Clipping toward v_prev stays inside
                # the (convex) velocity envelope.
                if lim_a is not None:
                    # Reference: measured velocity or own previous command (joint_acc_limit_ref).
                    if self.joint_acc_limit_ref == "cmd":
                        if self._v_cmd_prev is None:
                            self._v_cmd_prev = v_prev.copy()
                        v_ref = self._v_cmd_prev
                    else:
                        v_ref = v_prev
                    # DEMAND before clipping, the only place it is visible
                    zad = np.abs(v - v_ref) / max(self.model_timestep, 1e-12)
                    self._acc_demand = (zad if self._acc_demand is None
                                        else np.maximum(self._acc_demand, zad))
                    dv = lim_a * self.model_timestep
                    if self.joint_acc_limit_mode == "scale":
                        # one factor for the whole increment, direction kept
                        d_req = v - v_ref
                        ratio = np.max(np.abs(d_req) / dv)
                        if ratio > 1.0:
                            v = v_ref + d_req / ratio
                    else:
                        v = np.clip(v, v_ref - dv, v_ref + dv)
                    self._v_cmd_prev = v.copy()
                if getattr(self, "_limit_debug", False):
                    self._limit_last = dict(v_in=v_in, v_tw=v_tw, v=v.copy(), q_prev=q_prev,
                                            J=(J if tw is not None or safe else None))
                d.qvel[vidx] = v
                d.qpos[qidx] = q_prev + v * self.model_timestep
            if btn_ok:
                # Hard kinematic stops, like a latch: the soft MuJoCo joint limit yields
                # 8 mm under a 15 N preload on the 36 g cap (docs 6.34).
                xs = float(prof["x_stroke"])
                latch = prof.get("latch", True)
                for i in range(self.N_BUTTONS):
                    qa, da = self._btn_qposadr[i], self._btn_dofadr[i]
                    if latch and (self._btn_latched[i] or d.qpos[qa] >= xs - 1e-4):
                        self._btn_latched[i] = True
                        d.qpos[qa] = xs
                        d.qvel[da] = 0.0
                    elif d.qpos[qa] <= 0.0:
                        d.qpos[qa] = 0.0
                        d.qvel[da] = max(float(d.qvel[da]), 0.0)
                    elif d.qpos[qa] >= xs:
                        d.qpos[qa] = xs
                        d.qvel[da] = min(float(d.qvel[da]), 0.0)
            if btn_ok and self.press_align_max_deg is not None and robots:
                self._jam_misaligned_caps(d, robots[0])
            g = getattr(self, "_grip_lock_idx", None)
            if g is not None:
                d.qpos[g[0]] = g[2]
                d.qvel[g[1]] = 0.0
            return out
        return integrate

    def step(self, action):
        action = np.asarray(action, dtype=np.float64).copy()
        if self.force_gripper_closed:
            action[-1] = 1.0  # Robotiq85/140: 1 = close
        # Action penalties use the POLICY's output, before gain randomisation (docs 6.30).
        if self.action_rate_limit is not None:
            if self._prev_cmd is not None:
                d = self.action_rate_limit
                action[0:6] = np.clip(action[0:6], self._prev_cmd[0:6] - d,
                                      self._prev_cmd[0:6] + d)
            self._prev_cmd = action.copy()
        # ... but after the rate limit, which is the command that reaches the controller.
        self._raw_action = action.copy()
        # Filter and delay applied AFTER `_raw_action`, so penalties refer to what the policy
        # issued. Order as on hardware: bridge filter, then transport delay.
        if self._ema_state is not None:
            self._ema_state = (self.action_ema * action[0:6]
                               + (1.0 - self.action_ema) * self._ema_state)
            action[0:6] = self._ema_state
        if self._delay_buf is not None and self._delay_d > 0:
            self._delay_buf.append(action.copy())
            action = self._delay_buf.pop(0)
        if self.gain_noise_lin is not None or self.gain_noise_rot is not None:
            action[0:6] = np.clip(action[0:6] * self._gain, -1.0, 1.0)
        return super().step(action)

    # ------------------------------------------------------------------
    # Reward
    # ------------------------------------------------------------------

    # Fixed weights; default constructor args = reward v2.3.
    SHAPING_K = 10.0        # per metre of approach
    PRESS_BONUS = 25.0      # per press of the current target
    COMPLETE_BONUS = 100.0  # for all 5 buttons
    DENSE_COEF = 0.05       # small distance term (early gradient)
    ACTION_COST = 0.01      # action magnitude penalty
    ACTION_RATE_COST = 0.02  # default action_rate_cost (v2.1+)
    COLLISION_COST = 5.0    # default collision_cost (v2.1+)
    CONTACT_SPEED_THRESH = 0.15  # m/s; contact_speed_cost threshold (v2.5)
    REWARD_NORM = 225.0     # ~max episode return: 5*25 + 100

    def reward(self, action=None):
        if self._raw_action is not None:
            action = self._raw_action        # see step(): penalties on the policy's action
        tgt = self._target_btn()
        depress = self._depression(tgt)

        # Potential shaping on the target's depression, using the PRE-advance target.
        # The depth is capped at activation_depth + depress_clip_buffer: deeper travel
        # only buys contact force, which collision_cost penalises (docs 6.18). The capped
        # depth is still a state function, so the optimal policy is unchanged.
        depress_shaped = min(depress,
                             self.activation_depth + self.depress_clip_buffer)
        r_depress = 0.0
        if (self.depress_shaping_k
                and self._prev_depress_target == tgt
                and self._prev_depress is not None):
            r_depress = self.depress_shaping_k * (depress_shaped
                                                  - self._prev_depress)
        self._prev_depress_target = tgt
        self._prev_depress = depress_shaped

        # Advance the sequence on activation. With finger_press_gate the press must come
        # from a finger on the cap.
        press_bonus = 0.0
        if (
            self._current_idx < self.N_BUTTONS
            and depress >= self.activation_depth
            and not self._pressed[tgt]
            and (not self.finger_press_gate or self._finger_on_cap(tgt))
            and (self.press_align_max_deg is None
                 or self._press_axis_err_deg(tgt) <= self._press_align_limit(tgt))
        ):
            self._pressed[tgt] = True
            self._current_idx += 1
            press_bonus = self.PRESS_BONUS

        # Reward uses TRUE state (sim-only signal, no perception noise)
        arm = self.robots[0].arms[0]
        eef_site = self.robots[0].eef_site_id[arm]
        eef_pos = self.sim.data.site_xpos[eef_site]
        tgt = self._target_btn()  # may have advanced above
        tgt_pos = self.sim.data.site_xpos[self._btn_top_ids[tgt]]
        dist = float(np.linalg.norm(tgt_pos - eef_pos))

        eef_z = self.sim.data.site_xmat[eef_site].reshape(3, 3)[:, 2]
        axis = -np.asarray(self.BUTTON_FACES[tgt][1])
        cos_a = np.clip(np.dot(eef_z, axis), -1.0, 1.0)
        axis_err = float(np.arccos(np.abs(cos_a)))

        # Potential shaping: pays only for progress; no term on target switch.
        if self._prev_target == tgt and self._prev_dist is not None:
            r_shape = self.SHAPING_K * (self._prev_dist - dist)
        else:
            r_shape = 0.0
        self._prev_target = tgt
        self._prev_dist = dist

        # Approach direction: pays for lining the gripper axis up with the cap axis near the cap.
        r_dir = 0.0
        if self.approach_dir_k:
            excess = max(0.0, np.degrees(axis_err) - self._press_align_floor(tgt))
            phi = (self.approach_dir_k * np.exp(-dist / self.approach_dir_range)
                   * np.exp(-excess / self.approach_dir_tol_deg))
            if self._prev_dir_phi is not None and self._prev_dir_phi[0] == tgt:
                r_dir = phi - self._prev_dir_phi[1]
            self._prev_dir_phi = (tgt, phi)

        r_dense = (self.DENSE_COEF * np.exp(-8.0 * dist)
                   + self.dense_align_coef * np.exp(-3.0 * axis_err))
        r_complete = self.COMPLETE_BONUS if all(self._pressed) else 0.0
        r_collision = (-self.collision_cost
                       if (self._check_board_collision()
                           or self._check_button_misuse()) else 0.0)
        # Spot body: separate coefficient (contacts are far more frequent than with the board).
        if self.spot_collision_cost and self._check_spot_collision():
            r_collision -= self.spot_collision_cost

        # v2.5 (opt-in): penalise touching a button that is neither the target nor already
        # pressed, and doing so fast. Excluding pressed buttons matters: in v2.4 the lingering
        # contact after every press was penalised (~93 % of 'wrong contact').
        r_finger_misuse = 0.0
        r_contact_speed = 0.0
        if self.finger_misuse_cost or self.contact_speed_cost:
            touched = self._finger_touched_buttons()
            wrong_touched = any(i != tgt and not self._pressed[i]
                                for i in touched)
            if wrong_touched:
                r_finger_misuse = -self.finger_misuse_cost
                if self.contact_speed_cost:
                    speed = float(np.linalg.norm(
                        self.sim.data.get_site_xvelp(self._eef_site_name)))
                    if speed > self.CONTACT_SPEED_THRESH:
                        r_contact_speed = -self.contact_speed_cost * (
                            speed - self.CONTACT_SPEED_THRESH)

        r_acc = 0.0
        if (self.acc_demand_cost or self.acc_margin_bonus) and self._acc_demand is not None \
                and self.joint_acc_limits is not None:
            lim = self.joint_acc_limits
            # LINEAR and capped at 3x the limit: the quadratic version scored contact
            # impulses (max over substeps), giving -274 per episode.
            nad = np.clip((self._acc_demand - lim) / lim, 0.0, 3.0)
            zapas = np.maximum(lim - self._acc_demand, 0.0) / lim
            r_acc = (-self.acc_demand_cost * float(np.mean(nad))
                     + self.acc_margin_bonus * float(np.mean(zapas)))
        self._acc_demand = None     # reset for the next control step

        r_approach = 0.0
        if self.approach_speed_cost:
            v_eef = np.asarray(self.sim.data.get_site_xvelp(self._eef_site_name),
                               dtype=np.float64)
            # TRUE geometry, not the observation: reward must not depend on sensor noise.
            kier = np.asarray(tgt_pos - eef_pos, dtype=np.float64)
            d = dist
            if d > 1e-6:
                # velocity component toward the target (positive = approaching)
                v_do = float(np.dot(v_eef, kier / d))
                v_dop = d / max(self.approach_brake_time, 1e-3)
                nadmiar = v_do - v_dop
                if nadmiar > 0.0:
                    r_approach = -self.approach_speed_cost * nadmiar * nadmiar

        r_action = 0.0
        if action is not None:
            action = np.asarray(action, dtype=np.float64)
            r_action = -self.ACTION_COST * float(np.sum(np.square(action)))
            if self._prev_action is not None:
                delta = action - self._prev_action
                r_action -= self.action_rate_cost * float(np.sum(np.square(delta)))
            self._prev_action = action.copy()

        r_rub = 0.0
        if self.rub_guard is not None and self.rub_guard.get("cost"):
            r_rub = -self.rub_guard["cost"] * 100.0 * self._rub_dl
        r_force = 0.0
        if self.force_cost is not None:      # per control step, linear above the threshold, capped at 3x
            thr = self.force_cost["above"]
            r_force = -self.force_cost["k"] * min(3.0, max(0.0, (self._force_step - thr) / thr))
        self._force_step = 0.0

        total = (r_shape + r_dense + r_depress + press_bonus + r_complete
                 + r_collision + r_action + r_finger_misuse + r_contact_speed
                 + r_approach + r_acc + r_dir + r_force + r_rub)

        return total * self.reward_scale / self.REWARD_NORM

    # ------------------------------------------------------------------
    # Termination
    # ------------------------------------------------------------------

    # proprio-state layout: joint_pos, cos, sin (18) | joint_vel 18:24 | eef pos+quats (11)
    # | gripper_qpos 35:41 | gripper_qvel 41:47
    _PROPRIO_VEL = (("robot0_joint_vel", 18, 24), ("robot0_gripper_qvel", 41, 47))

    _PROPRIO_EEF = 24  # eef_pos slice start in proprio-state

    def _get_observations(self, force_update=False):
        obs = super()._get_observations(force_update)
        if self.obs_base_relative and "robot0_eef_pos" in obs:
            shift = np.array([self._base_x - self.base_x_offset, 0.0,
                              self._base_z - self.KINOVA_BASE_Z])
            e = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
            if "robot0_proprio-state" in obs:
                prop = np.array(obs["robot0_proprio-state"], dtype=np.float64)
                a = self._PROPRIO_EEF
                assert prop.shape == (47,) and np.allclose(prop[a:a + 3], e), "proprio layout changed"
                prop[a:a + 3] = e - shift
                obs["robot0_proprio-state"] = prop
            obs["robot0_eef_pos"] = e - shift
        g = getattr(self, "gripper_obs_const", None)
        if g is not None and "robot0_gripper_qpos" in obs:
            # g is in observation units; qvel stored unscaled, the block below multiplies by k
            qv = g[1] / (self.obs_vel_scale or 1.0)
            obs["robot0_gripper_qpos"] = g[0].copy()
            obs["robot0_gripper_qvel"] = qv
            if "robot0_proprio-state" in obs:
                prop = np.array(obs["robot0_proprio-state"], dtype=np.float64)
                prop[35:41] = g[0]
                prop[41:47] = qv
                obs["robot0_proprio-state"] = prop
        k = self.obs_vel_scale
        if k != 1.0 and "robot0_proprio-state" in obs:
            prop = np.array(obs["robot0_proprio-state"], dtype=np.float64)
            for name, a, b in self._PROPRIO_VEL:
                v = np.asarray(obs[name], dtype=np.float64)
                assert prop.shape == (47,) and np.allclose(prop[a:b], v), "proprio layout changed"
                obs[name] = v * k
                prop[a:b] = v * k
            obs["robot0_proprio-state"] = prop
        return obs

    def _check_success(self):
        return all(self._pressed)

    def _post_action(self, action):
        """Terminate the episode once all buttons are pressed (reward v2):
        the completion bonus is a terminal reward, no post-success loitering."""
        if self.board_slip is not None:
            self._step_slip()
        if self.rub_guard is not None:
            self._update_rub()
        reward, done, info = super()._post_action(action)
        success = self._check_success()
        if (self._force_trip or self._rub_trip) and not success:
            reward -= self.force_trip_cost * self.reward_scale / self.REWARD_NORM
            done = True
        if success:
            done = True
        if self.loop_reset is not None:
            self._loop_k += 1
            self._loop_kt += 1
            if self._current_idx > len(self._loop_steps):          # target latched this step
                self._loop_steps.append(self._loop_kt)              # steps on this target, retries included
                self._loop_kt = 0
                if not done:
                    self._loop_return()
            elif not done and self._loop_k >= self.loop_reset["btn_steps"]:
                self._loop_retry += 1
                self._loop_return()
            info["loop_back"], info["loop_retry"] = self._loop_back, self._loop_retry
            info["btn_steps"] = list(self._loop_steps)
        info["is_success"] = bool(success)
        info["force_peak"], info["force_trip"] = float(self._force_peak), bool(self._force_trip)
        info["rub_max"], info["rub_trip"] = float(self._rub_max), bool(self._rub_trip)
        info["start_alpha"] = self._start_alpha
        info["slip"] = float(np.linalg.norm(self._slip_off))
        return reward, done, info

    def _check_spot_collision(self):
        """True if any robot geom touches the Spot body. Counted separately from
        board collisions to keep the metric comparable with runs 6.1-6.41."""
        if not (self.spot_body or self.spot_front_cam or self.lab_cam_box is not None):
            return False
        wlasne = ("spot_body_collision", "spot_frontcam_collision", "spot_labcam_collision")
        for contact in self.sim.data.contact[: self.sim.data.ncon]:
            g1 = self.sim.model.geom_id2name(contact.geom1) or ""
            g2 = self.sim.model.geom_id2name(contact.geom2) or ""
            if g1 in wlasne or g2 in wlasne:
                other = g2 if g1 in wlasne else g1
                if other.startswith("robot0") or "gripper0" in other:
                    return True
        return False

    def _check_board_collision(self):
        """True if any robot geom touches the board plate or the wall behind it
        (buttons excluded). The wall counts like the plate (docs 6.19)."""
        for contact in self.sim.data.contact[: self.sim.data.ncon]:
            geom1 = self.sim.model.geom_id2name(contact.geom1) or ""
            geom2 = self.sim.model.geom_id2name(contact.geom2) or ""
            robot_geom = any(g.startswith(("robot", "gripper"))
                             for g in (geom1, geom2))
            board_geom = any("board" in g or g == "wall_panel"
                             for g in (geom1, geom2))
            if robot_geom and board_geom:
                return True
        return False

    def _press_axis_err_deg(self, i, eef_site=None):
        """Angle [deg] between the gripper axis and cap i's press axis (as in the obs, |cos|)."""
        if eef_site is None:
            eef_site = self.robots[0].eef_site_id[self.robots[0].arms[0]]
        z = self.sim.data.site_xmat[eef_site].reshape(3, 3)[:, 2]
        ax = -np.asarray(self.BUTTON_FACES[i][1], dtype=np.float64)
        c = abs(float(np.dot(z, ax))) / (np.linalg.norm(ax) + 1e-12)
        return float(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))))

    def _jam_misaligned_caps(self, d, robot):
        """Straight press: a cap pushed by a gripper tilted beyond press_align_max_deg does not
        travel inward (a real mushroom jams and needs 15-35 N along its axis); it may spring back."""
        if self._cap_hold is None:
            self._cap_hold = np.zeros(self.N_BUTTONS)
        site = robot.eef_site_id[robot.arms[0]]
        for i in range(self.N_BUTTONS):
            if self._btn_latched[i]:
                continue
            qa, da = self._btn_qposadr[i], self._btn_dofadr[i]
            if self._press_axis_err_deg(i, site) > self._press_align_limit(i):
                if d.qpos[qa] > self._cap_hold[i]:
                    d.qpos[qa] = self._cap_hold[i]
                    d.qvel[da] = min(float(d.qvel[da]), 0.0)
                else:
                    self._cap_hold[i] = float(d.qpos[qa])
            else:
                self._cap_hold[i] = float(d.qpos[qa])

    def _press_align_floor(self, i):
        """Geometric floor [deg] of cap i at this base height, 0 without a floor table."""
        f = self.press_align_floor_deg
        if f is None:
            return 0.0
        return float(np.interp(self._base_z, f["heights"], [row[i] for row in f["caps"]]))

    def _press_align_limit(self, i):
        """Threshold for cap i: the global one, never below the cap's floor at this base height."""
        lim = self.press_align_max_deg
        f = self.press_align_floor_deg
        if f is None:
            return lim
        return max(lim, float(np.interp(self._base_z, f["heights"], [row[i] for row in f["caps"]])))

    def set_press_align_max_deg(self, v):
        self.press_align_max_deg = None if v is None else float(v)

    def get_press_align_max_deg(self):
        return self.press_align_max_deg

    def _finger_on_cap(self, i):
        """True if any gripper finger geom touches button i's cap."""
        cap_id = self._cap_geom_ids[i]
        for contact in self.sim.data.contact[: self.sim.data.ncon]:
            g1, g2 = contact.geom1, contact.geom2
            if (g1 == cap_id and g2 in self._finger_geom_ids) or \
               (g2 == cap_id and g1 in self._finger_geom_ids):
                return True
        return False

    def _check_button_misuse(self):
        """True if an ARM link geom (robot0_*) touches any button. Gripper geoms are
        exempt (v2.3): penalising them made the policy avoid buttons."""
        for contact in self.sim.data.contact[: self.sim.data.ncon]:
            g1, g2 = contact.geom1, contact.geom2
            for r, b in ((g1, g2), (g2, g1)):
                if b in self._btn_geom_ids and r in self._arm_geom_ids:
                    return True
        return False

    def _finger_touched_buttons(self):
        """Button indices touched by any gripper finger geom this step (v2.5)."""
        touched = set()
        for contact in self.sim.data.contact[: self.sim.data.ncon]:
            g1, g2 = contact.geom1, contact.geom2
            for a, b in ((g1, g2), (g2, g1)):
                if a in self._finger_geom_ids and b in self._geom_to_btn:
                    touched.add(self._geom_to_btn[b])
        return touched
