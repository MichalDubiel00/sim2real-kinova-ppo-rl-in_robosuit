#!/usr/bin/env python3
"""
Observation core of the bridge, shared by Webots and hardware (no ROS). Docs 6.56-6.57.

Input: joint angles/velocities, board pose in the arm base frame, target index.
Output: the exact [120] observation the policy saw in training.

FK runs in the training MuJoCo model, not TF: hand-made conventions (grip offset,
site rotation, quaternion sign rule) broke on the arm_d pose. Requires the robot's
joint zeros/directions to match robosuite (checked in Webots, docs 6.26).

Angle unwrapping is critical: j1, j4, j6 are continuous in robosuite (arm_d j6 is
always in [3.14, 6.37]), while ros2_kortex wraps them to [-pi, pi].

Board pose = (p, R) of the cross centre on the back plate, in the arm base frame.
"""

import sys
sys.modules["tensorflow"] = None   # before SB3, otherwise segfault (docs 7.6)

import os

import numpy as np

_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, _REPO)

# arm_d scene contract (models/README.md, training/configs/arm_d.yaml).
SCENE_ARM_D = dict(
    model=os.path.join(_REPO, "models/arm_d_98123552.zip"),
    base_x_offset=-0.34,
    init_qpos=[0.0, 1.4692, -2.2410, 3.1403, -2.0200, 3.1416],
    estop_cfg=os.path.join(_REPO, "training/configs/ppo_board_6dof_estop_hw.yaml"),
)

# P8F/PS scene contract (docs 6.77): env built from the training config with noise off and the
# nominal base, so obs_base_relative needs no shift and the board pose in the base frame is the
# only posture-dependent input. Gripper medians (2F-140, observation units incl. obs_vel_scale) and
# the static action -> twist gain come from training/fit_twist_filter.py and sim step tests.
_LAB = dict(
    gripper_qpos_med=[0.4894, 0.3445, -0.3559, -0.4749, -0.0100, -0.3044],
    gripper_qvel_med=[0.0028, -0.0003, -0.0023, 0.0005, 0.0019, 0.0011],
    # 6x6 [m/s, rad/s per unit EMA output], rows v,w, cols e (base frame), median of sim step tests
    # at 45 policy poses (spread +-15 %). The off-diagonal terms are robosuite OSC coupling (a
    # rotation command moves the grip point): per-axis gains sent the arm ~40 deg off (docs 6.77).
    twist_gain=[
        [+0.215, +0.001, -0.010, -0.000, -0.034, -0.003],
        [+0.000, +0.121, +0.001, +0.066, -0.008, +0.351],
        [+0.002, +0.000, +0.160, -0.000, -0.207, +0.002],
        [-0.000, +0.073, +0.007, +1.683, -0.036, -0.475],
        [-0.013, +0.005, -0.185, +0.005, +1.509, +0.001],
        [-0.002, +0.267, -0.003, -0.090, +0.021, +1.235],
    ],
)
SCENE_P8F = dict(_LAB, name="p8f", cfg=os.path.join(_REPO, "training/configs/arm_p8f.yaml"),
                 model=os.path.join(_REPO, "logs/board_6dof/arm_p8f/checkpoints/ppo_board_130123552_steps.zip"))
SCENE_PS = dict(_LAB, name="ps", cfg=os.path.join(_REPO, "training/configs/arm_ps.yaml"),
                model=os.path.join(_REPO, "models/arm_ps_146123552.zip"))
# PH: PS fine-tuned from the lab's Home pose (docs 6.78); model set after the run.
SCENE_PH = dict(_LAB, name="ph", cfg=os.path.join(_REPO, "training/configs/arm_ph.yaml"),
                model=os.path.join(_REPO, "models/arm_ph.zip"))
# P85: gripper actually mounted (2F-85, measured 19.11), start rl_start (docs 6.81). Medians from
# fit_twist_filter.py on arm_p85.yaml with the PS model; model = P85 154.12M.
SCENE_P85 = dict(_LAB, name="p85", cfg=os.path.join(_REPO, "training/configs/arm_p85.yaml"),
                 model=os.path.join(_REPO, "models/arm_p85.zip"),
                 gripper_qpos_med=[0.4681, -0.1309, 0.0411, 0.5320, 0.1498, 0.2480],
                 gripper_qvel_med=[-0.0047, -0.0459, -0.0039, -0.0033, -0.0282, -0.0021])
# P85B: constant gripper observation in training (= these values), joint ranges 1.5 deg short (docs 6.83).
SCENE_P85B = dict(_LAB, name="p85b", cfg=os.path.join(_REPO, "training/configs/arm_p85b.yaml"),
                  model=os.path.join(_REPO, "models/arm_p85b.zip"),
                  gripper_qpos_med=[0.4681, -0.1309, 0.0411, 0.5320, 0.1498, 0.2480],
                  gripper_qvel_med=[0.0] * 6)
# P85S (docs 6.87): P85B + straight press; same observation contract as P85B.
SCENE_P85S = dict(SCENE_P85B, name="p85s", cfg=os.path.join(_REPO, "training/configs/arm_p85s.yaml"),
                  model=os.path.join(_REPO, "models/arm_p85s.zip"))
# P85F (docs 6.96): P85B trained with the bridge's target wall and force limit.
SCENE_P85F = dict(SCENE_P85B, name="p85f", cfg=os.path.join(_REPO, "training/configs/arm_p85f.yaml"),
                  model=os.path.join(_REPO, "models/arm_p85f.zip"))
SCENE_P85G = dict(SCENE_P85F, name="p85g", cfg=os.path.join(_REPO, "training/configs/arm_p85g.yaml"),
                  model=os.path.join(_REPO, "models/arm_p85g.zip"))
# P85G started from rl_look with the wrist flipped (docs 6.108): same tool pose and camera view as rl_look,
# P85G's wrist branch; j6 = +3pi/2 (the obs holds raw angles: sim 50/56 vs 39/56 with -pi/2 at base 0.20).
SCENE_P85G_FLIP = dict(SCENE_P85G, name="p85g_flip",
                       init_qpos_override=[0.0, -0.5568, -2.5011, 3.14159265, -0.2007, 4.71238898])
# P85GF2 (docs 6.108): P85G fine-tuned from the flipped rl_look; start pose comes from its config.
SCENE_P85GF2 = dict(SCENE_P85G, name="p85gf2", cfg=os.path.join(_REPO, "training/configs/arm_p85gf2.yaml"),
                    model=os.path.join(_REPO, "models/arm_p85gf2.zip"))
# P85G fine-tuned in the measure loop from the flipped rl_look (docs 6.109); start pose comes from its config.
SCENE_P85GL = dict(SCENE_P85G_FLIP, name="p85gl", cfg=os.path.join(_REPO, "training/configs/arm_p85gl.yaml"),
                   model=os.path.join(_REPO, "models/arm_p85gl.zip"))
SCENES = {"arm_d": SCENE_ARM_D, "p8f": SCENE_P8F, "ps": SCENE_PS, "ph": SCENE_PH, "p85": SCENE_P85,
          "p85b": SCENE_P85B, "p85s": SCENE_P85S, "p85f": SCENE_P85F,
          "p85g": SCENE_P85G, "p85g_flip": SCENE_P85G_FLIP, "p85gf2": SCENE_P85GF2,
          "p85gl": SCENE_P85GL}

# Training noise switched off for the core (posture, stand-off, board, perception, delay, gains).
# Measure, tracking, policy and mock must share one local layout. Apply the measured rotation only once.
NOMINAL_OVERRIDES = dict(board_pos_noise=0.0, board_rot_noise=None,
                         percep_pos_bias=0.0, percep_pos_noise=0.0,
                         percep_axis_noise=0.0, base_z_noise=0.0, base_z_range=None, base_x_noise=0.0,
                         action_delay_steps=None, gain_noise_lin=None, gain_noise_rot=None,
                         joint_acc_limits_noise=None, target_wall=None, force_guard=None, slow_zone=None, board_slip=None, loop_reset=None, rub_guard=None, has_renderer=False, has_offscreen_renderer=False,
                         use_camera_obs=False)

CONTINUOUS = (0, 3, 5)          # j1, j4, j6: unlimited in robosuite and Kortex
# Gripper medians from arm_d episodes (closed throughout training; 6.56).
GRIPPER_QPOS_MED = np.array([0.4786, -0.2359, 0.2425, 0.5619, 0.1558, 0.1560])
GRIPPER_QVEL_MED = np.array([-0.0002, -0.0041, 0.0004, 0.0015, -0.0006, 0.0010])

OBJECT_KEYS = ("target_relative_pos", "target_distance", "target_onehot",
               "target_press_axis", "eef_align_with_target")


def wrap_pi(x):
    return (np.asarray(x) + np.pi) % (2 * np.pi) - np.pi


class JointUnwrapper:
    """Continuous branch of the continuous joints, anchored at the start pose.

    reset(q_hw) picks the branch nearest init_qpos; each step then adds the wrapped
    increment (< 0.07 rad at 20 Hz, so a pi jump between samples is impossible).
    """

    def __init__(self, anchor):
        self.anchor = np.asarray(anchor, dtype=np.float64)
        self.q_prev_hw = None
        self.q_prev = None

    def reset(self, q_hw):
        q = np.asarray(q_hw, dtype=np.float64).copy()
        for j in CONTINUOUS:
            q[j] = self.anchor[j] + wrap_pi(q[j] - self.anchor[j])
        self.q_prev_hw = np.asarray(q_hw, dtype=np.float64).copy()
        self.q_prev = q
        return q.copy()

    def __call__(self, q_hw):
        if self.q_prev is None:
            return self.reset(q_hw)
        q_hw = np.asarray(q_hw, dtype=np.float64)
        q = q_hw.copy()
        for j in CONTINUOUS:
            q[j] = self.q_prev[j] + wrap_pi(q_hw[j] - self.q_prev_hw[j])
        self.q_prev_hw, self.q_prev = q_hw.copy(), q
        return q.copy()


class ObsCore:
    """Builds the [120] observation from (q, qd, board pose, target) using the
    training scene's MuJoCo model. The env is used only as a kinematics
    calculator; env.step() is never called."""

    def __init__(self, scene=SCENE_ARM_D):
        import robosuite as suite
        import yaml
        from envs.button_board import ButtonBoardEnv

        self.scene = scene
        if "cfg" in scene:
            sys.path.insert(0, os.path.join(_REPO, "training"))
            from train_board import env_kwargs_from_cfg
            cfg = yaml.safe_load(open(scene["cfg"]))
            if scene.get("init_qpos_override") is not None:
                cfg["init_qpos"] = list(scene["init_qpos_override"])
            kw = env_kwargs_from_cfg(cfg)
            kw.update(NOMINAL_OVERRIDES)
            self.env = ButtonBoardEnv(**kw)
            self.rate = float(cfg.get("control_freq", 20))
            self.action_ema = cfg.get("action_ema")
            self.twist_caps = tuple(cfg.get("eef_twist_limits") or (0.5, 0.8727))
            init_qpos = cfg["init_qpos"]
            self.g_med = (np.asarray(scene["gripper_qpos_med"]), np.asarray(scene["gripper_qvel_med"]))
        else:
            c = yaml.safe_load(open(scene["estop_cfg"]))
            ctrl = suite.load_composite_controller_config(controller="BASIC", robot="Kinova3_6DOF")
            self.env = ButtonBoardEnv(
                robots="Kinova3_6DOF", controller_configs=ctrl,
                has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
                horizon=2000, random_order=True,
                activation_depth=c.get("activation_depth"),
                force_gripper_closed=True, finger_press_gate=True,
                base_x_offset=scene["base_x_offset"], init_qpos=scene["init_qpos"],
                spot_body=True, spot_front_cam=True,
                button_estop_profile=c["button_estop_profile"],
                board_pos_noise=0.0, base_z_noise=0.0, percep_pos_bias=0.0,
                percep_pos_noise=0.0, percep_axis_noise=0.0,
            )
            self.rate, self.action_ema, self.twist_caps = 20.0, None, (0.5, 0.8727)
            init_qpos = scene["init_qpos"]
            self.g_med = (GRIPPER_QPOS_MED, GRIPPER_QVEL_MED)
        self.env.reset()
        env, sim = self.env, self.env.sim
        rob = env.robots[0]
        self.pf = rob.robot_model.naming_prefix
        self.q_idx = np.asarray(rob._ref_joint_pos_indexes)
        self.qd_idx = np.asarray(rob._ref_joint_vel_indexes)
        base_id = sim.model.body_name2id(f"{self.pf}base")
        self.base_in_world = sim.data.body_xpos[base_id].copy()
        assert np.allclose(sim.data.body_xmat[base_id].reshape(3, 3), np.eye(3), atol=1e-6), \
            "arm base rotated in the scene - the core assumes R = I"

        # Socket layout relative to the board cross centre (board frame = world, R = I).
        self.board_center_world = np.array([env.WALL_X, env._board_y, env._board_z])
        tops = np.array([sim.data.site_xpos[i] for i in env._btn_top_ids])
        self.btn_offsets = tops - self.board_center_world
        self.btn_normals = np.array([np.asarray(env.BUTTON_FACES[i][1], dtype=float)
                                     for i in range(env.N_BUTTONS)])
        self.n_buttons = env.N_BUTTONS
        self.init_qpos = np.asarray(init_qpos, dtype=np.float64)
        self.fk_dt = float(sim.model.opt.timestep)
        self.eef_site = rob.eef_site_id[rob.arms[0]]
        # Flange = robot0_right_hand (Kortex end_effector_link, docs 6.26): grip point on its
        # Z axis, site rotated about Z. 2F-85 0.145 m, 2F-140 0.2075 m.
        hand = sim.model.body_name2id(f"{self.pf}right_hand")
        Rh = sim.data.body_xmat[hand].reshape(3, 3)
        rel = Rh.T @ (sim.data.site_xpos[self.eef_site] - sim.data.body_xpos[hand])
        assert np.allclose(rel[:2], 0, atol=1e-4), f"grip point off the flange axis: {rel}"
        self.grip_offset = float(rel[2])
        self.R_flange_site = Rh.T @ sim.data.site_xmat[self.eef_site].reshape(3, 3)

        obs = env._get_observations(force_update=True)
        self.keys = list(obs.keys())
        self._check_aggregates(obs)

    # ---------------------------------------------------------------- FK --
    def flange_pose_R(self, q):
        """(p[3], R[3x3]) of the flange in the base frame from the training FK."""
        p, R = self.grip_pose(q)
        Rf = R @ self.R_flange_site.T
        return p - self.grip_offset * Rf[:, 2], Rf

    def grip_pose(self, q):
        """(p[3], R[3x3]) of the grip point in the base frame. Wrapped angles are fine."""
        import mujoco
        sim = self.env.sim
        m, d = sim.model._model, sim.data._data
        sim.data.qpos[self.q_idx] = np.asarray(q, dtype=np.float64)
        mujoco.mj_kinematics(m, d)
        return (d.site_xpos[self.eef_site].copy() - self.base_in_world,
                d.site_xmat[self.eef_site].reshape(3, 3).copy())

    # ------------------------------------------------------ jacobian --
    def joint_step(self, q, v, w, dt, damping=0.02):
        """Joint increment realising grip-point twist (v, w) in the base frame over dt:
        DLS on the training-model Jacobian. Local and continuous, unlike MoveIt KDL,
        which returned random flipped branches (15.10)."""
        import mujoco
        sim = self.env.sim
        m, d = sim.model._model, sim.data._data
        sim.data.qpos[self.q_idx] = np.asarray(q, dtype=np.float64)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.eef_site)
        J = np.vstack([jp[:, self.qd_idx], jr[:, self.qd_idx]])   # base = world up to rotation
        x = np.r_[np.asarray(v, dtype=np.float64), np.asarray(w, dtype=np.float64)] * dt
        return J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), x)

    def limit_twist(self, q, v, w, dt, margin_deg=1.5):
        """Grip-point twist (base frame) with limited joints kept out of the last `margin_deg` of their
        range: a joint that would enter it is frozen and the rest of the arm realises what it can.
        This is what the MuJoCo joint limit does in training; Kortex instead stops the whole arm
        (j5 at -120.4 deg twice on 19.11). Returns (v, w, frozen joint numbers)."""
        import mujoco
        sim = self.env.sim
        m, d = sim.model._model, sim.data._data
        q = np.asarray(q, dtype=np.float64)
        jid = [sim.model.joint_name2id(f"{self.pf}joint_{i + 1}") for i in range(6)]
        x = np.r_[np.asarray(v, dtype=np.float64), np.asarray(w, dtype=np.float64)] * dt
        sim.data.qpos[self.q_idx] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, self.eef_site)
        J = np.vstack([jp[:, self.qd_idx], jr[:, self.qd_idx]])
        free = list(range(6))
        for _ in range(3):
            Jf = J[:, free]
            dq = np.zeros(6)
            dq[free] = Jf.T @ np.linalg.solve(Jf @ Jf.T + 0.02 ** 2 * np.eye(6), x)
            bad = []
            for i in free:
                if not m.jnt_limited[jid[i]]:
                    continue
                lo, hi = m.jnt_range[jid[i]] + np.radians([margin_deg, -margin_deg])
                if (q[i] + dq[i] < lo and dq[i] < 0) or (q[i] + dq[i] > hi and dq[i] > 0):
                    bad.append(i)
            if not bad:
                break
            free = [i for i in free if i not in bad]
        frozen = [i + 1 for i in range(6) if i not in free]
        if not frozen:
            return np.asarray(v, dtype=np.float64), np.asarray(w, dtype=np.float64), []
        t = J @ dq / dt
        return t[:3], t[3:], frozen

    # ------------------------------------------- collisions (planning) --
    def collisions(self, q, tol=0.002):
        """Arm/gripper contacts deeper than tol in the training scene (self, Spot
        body, camera, board), excluding adjacent links. Checks homing paths."""
        import mujoco
        sim = self.env.sim
        m, d = sim.model._model, sim.data._data
        if not hasattr(self, "_geom_names"):
            self._geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
        names = self._geom_names
        rob = lambda g: names[g].startswith(("robot0_", "gripper0_"))
        sim.data.qpos[self.q_idx] = np.asarray(q, dtype=np.float64)
        mujoco.mj_forward(m, d)
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if not (rob(g1) or rob(g2)) or c.dist > -tol:
                continue
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            if rob(g1) and rob(g2) and (b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1):
                continue
            if names[g1].startswith("gripper0_") and names[g2].startswith("gripper0_"):
                continue
            out.append((names[g1], names[g2], round(float(c.dist), 4)))
        return out

    def safe_home_path(self, q_now, n=60, depart_frac=0.15):
        """Path to init_qpos: straighten the arm (j2 0.3, j3 -1.1, j5 -1.6) ->
        rotate j4, j6 while straight -> init_qpos. A straight joint-space line from
        the Webots start pose self-collides (15.10). Returns (waypoints, report) or
        (None, report). Contacts allowed only at the start of the first segment."""
        q_now = np.asarray(q_now, dtype=np.float64)
        q_now = q_now.copy()
        home = self.init_qpos
        # j4/j6 branch nearest the goal, so the wrist does not spin 2*pi
        for j in CONTINUOUS:
            q_now[j] = home[j] + wrap_pi(q_now[j] - home[j]) if j != 0 else q_now[j]
        W1 = np.array([q_now[0], 0.3, -1.1, q_now[3], -1.6, q_now[5]])
        W2 = np.array([home[0], 0.3, -1.1, home[3], -1.6, home[5]])
        wps = [q_now, W1, W2, home]
        bad = []
        for s_i, (a, b) in enumerate(zip(wps[:-1], wps[1:])):
            for k, t in enumerate(np.linspace(0, 1, n)):
                c = self.collisions((1 - t) * a + t * b)
                if c and not (s_i == 0 and k <= depart_frac * n):
                    bad.append((s_i, k, c[0]))
        if bad:
            return None, f"collision on the path: segment {bad[0][0]}, sample {bad[0][1]}: {bad[0][2]} (+{len(bad) - 1})"
        return [W1, W2, home], "collision-free path (except leaving the start pose)"

    # --------------------------------------------------------- board --
    def nominal_board_pose(self):
        """Noise-free training board pose in the base frame."""
        return self.board_center_world - self.base_in_world, np.eye(3)

    def posture_board_pose(self, base_height):
        """Board pose in the base frame for an arm base at `base_height` [m] above the floor,
        Spot parked by the training stand-off rule (standoff_keep_reach, docs 6.76)."""
        env = self.env
        reach = np.hypot(env.WALL_X - env.base_x_offset, env.BOARD_Z - env.KINOVA_BASE_Z)
        dz = env.BOARD_Z - base_height
        base_x = env.WALL_X - np.sqrt(max(reach ** 2 - dz ** 2, 0.0))
        return self.board_center_world - np.array([base_x, 0.0, base_height]), np.eye(3)

    def placement(self, cfg, board_p, board_R, max_turn_deg=10.0):
        """Is the measured board where training put it? cfg: the scene's training config. Returns (ok, text with
        the Spot move that fixes it). The yaw limit is an operator threshold shared across scenes."""
        p = np.asarray(board_p, dtype=np.float64)
        tol, tx = cfg.get("board_pos_noise", 0.06), cfg.get("base_x_noise", 0.0)
        z0, dz = self.env.KINOVA_BASE_Z, cfg.get("base_z_noise", 0.0)
        hs = np.linspace(*(cfg.get("base_z_range") or (z0 - dz, z0 + dz)), 200)
        nom = np.array([self.posture_board_pose(h)[0] for h in hs])
        near = np.abs(nom[:, 2] - p[2]) <= tol
        todo = []
        if not near.any():
            todo.append(f"board height {p[2]:.2f} m, training {nom[:, 2].min() - tol:.2f}..{nom[:, 2].max() + tol:.2f}")
        else:
            lo, hi = nom[near, 0].min() - tx, nom[near, 0].max() + tx
            mid = 0.5 * (lo + hi)
            if not lo <= p[0] <= hi:
                todo.append(f"Spot {100 * abs(p[0] - mid):.0f} cm {'FORWARD' if p[0] > hi else 'BACK'}")
        if abs(p[1]) > tol:
            todo.append(f"Spot {100 * abs(p[1]):.0f} cm {'LEFT' if p[1] > 0 else 'RIGHT'}")
        yaw = float(np.degrees(np.arctan2(board_R[1, 0], board_R[0, 0])))
        if abs(yaw) > max_turn_deg:
            todo.append(f"turn Spot {abs(yaw):.0f} deg {'LEFT' if yaw > 0 else 'RIGHT'}")
        return not todo, "in the training range" if not todo else ", ".join(todo)

    def buttons_base(self, board_p, board_R):
        """(sockets[5,3], normals[5,3]) in the base frame."""
        R = np.asarray(board_R, dtype=np.float64)
        p = np.asarray(board_p, dtype=np.float64)
        return p + self.btn_offsets @ R.T, self.btn_normals @ R.T

    # --------------------------------------------------- observation --
    def build(self, q, qd, board_p, board_R, target_idx, gripper="median", btn_depth=None):
        """q, qd: UNWRAPPED joint angles [6] and velocities [6].
        board_p, board_R: board pose in the base frame. Returns (flat[120], dict).
        btn_depth: [5] cap depression [m]; training targets the live button_top
        site, which sinks up to 6 mm. None = not pressed."""
        sim = self.env.sim
        q = np.asarray(q, dtype=np.float64)
        qd = np.asarray(qd, dtype=np.float64)
        # Reproduce a training artifact: eef_pos/eef_quat lag joint_pos by one
        # 2 ms physics substep, so FK uses q - qd*dt and joint blocks use q.
        sim.data.qpos[self.q_idx] = q - qd * self.fk_dt
        sim.data.qvel[self.qd_idx] = qd
        sim.forward()
        obs = self.env._get_observations(force_update=True)
        pf = self.pf
        obs[f"{pf}joint_pos"] = q.copy()
        obs[f"{pf}joint_pos_cos"] = np.cos(q)
        obs[f"{pf}joint_pos_sin"] = np.sin(q)

        # Gripper: training medians (the real 2F-85 has no counterpart of the
        # 6 Robotiq85 joints). A (qpos, qvel) tuple is used as-is, for verification.
        gq, gqv = (self.g_med if gripper == "median" else gripper)
        obs[f"{pf}gripper_qpos"] = np.asarray(gq, dtype=np.float64).copy()
        obs[f"{pf}gripper_qvel"] = np.asarray(gqv, dtype=np.float64).copy()

        # Object part: same formulas as ButtonBoardEnv._setup_observables, with
        # the socket from perception instead of the simulator.
        btn, nrm = self.buttons_base(board_p, board_R)
        if btn_depth is not None:
            btn = btn - nrm * np.asarray(btn_depth, dtype=np.float64)[:, None]
        eef_base = np.asarray(obs[f"{pf}eef_pos"]) - self.base_in_world
        rel = btn[target_idx] - eef_base
        axis = -nrm[target_idx]
        axis = axis / np.linalg.norm(axis)
        oh = np.zeros(self.n_buttons, dtype=np.float32)
        oh[target_idx] = 1.0
        eef_z = _quat2mat(np.asarray(obs[f"{pf}eef_quat"]))[:, 2]
        align = np.arccos(np.clip(abs(float(np.dot(eef_z, axis))), -1.0, 1.0))
        obs["target_relative_pos"] = rel
        obs["target_distance"] = np.array([np.linalg.norm(rel)])
        obs["target_onehot"] = oh
        obs["target_press_axis"] = axis.astype(np.float32)
        obs["eef_align_with_target"] = np.array([align])

        self._rebuild_aggregates(obs)
        flat = np.concatenate([np.asarray(obs[k]).ravel() for k in self.keys]).astype(np.float32)
        return flat, obs

    # robosuite builds "*-state" aggregates in registration order.
    def _modality_keys(self, agg):
        mod = agg[:-len("-state")]
        obsv = self.env._observables
        return [k for k in self.keys if k in obsv and obsv[k].modality == mod]

    def _check_aggregates(self, obs):
        for agg in [k for k in self.keys if k.endswith("-state")]:
            parts = self._modality_keys(agg)
            cat = np.concatenate([np.asarray(obs[k]).ravel() for k in parts])
            assert np.allclose(cat, np.asarray(obs[agg]).ravel()), \
                f"aggregate {agg} is not a concatenation of {parts}"
        self.agg_parts = {agg: self._modality_keys(agg)
                          for agg in self.keys if agg.endswith("-state")}

    def _rebuild_aggregates(self, obs):
        for agg, parts in self.agg_parts.items():
            obs[agg] = np.concatenate([np.asarray(obs[k]).ravel() for k in parts])


class RefPlant:
    """Training plant as the action -> twist model (docs 6.77): from the measured (q, qd) the
    policy action goes through the same chain as in training (in-loop EMA, OSC, twist/joint
    caps, acceleration limits) for one control period; the mean grip-point twist over that
    period is what the robot is asked to do. Contacts are disabled (the real board is physical).
    Static gains cannot do this: the OSC couples rotation and translation and its response
    depends on the current velocity."""

    def __init__(self, scene):
        import mujoco
        import yaml
        from envs.button_board import ButtonBoardEnv
        sys.path.insert(0, os.path.join(_REPO, "training"))
        from train_board import env_kwargs_from_cfg
        cfg = yaml.safe_load(open(scene["cfg"]))
        kw = env_kwargs_from_cfg(cfg)
        kw.update(NOMINAL_OVERRIDES)
        kw["horizon"] = 10 ** 9
        self.env = ButtonBoardEnv(**kw)
        self.env.reset()
        self.mj = mujoco
        m = self.env.sim.model._model
        # contacts off only with the scene (board, caps, Spot, walls, floor): the closed 2F-85 fingers
        # push on each other, and without that contact the arm moved ~3x slower than in training (25.11)
        name = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        off = [i for i in range(m.ngeom) if not name(i).startswith(("robot0", "gripper0", "fixed_mount0"))]
        m.geom_contype[off] = 0
        m.geom_conaffinity[off] = 0
        rob = self.env.robots[0]
        self.rob = rob
        self.q_idx = np.asarray(rob._ref_joint_pos_indexes)
        self.qd_idx = np.asarray(rob._ref_joint_vel_indexes)
        self.site = rob.eef_site_id[rob.arms[0]]
        self.T = 1.0 / float(cfg.get("control_freq", 20))
        self.base = self.env.sim.data.body_xpos[self.env.sim.model.body_name2id(
            f"{rob.robot_model.naming_prefix}base")].copy()
        # "internal": joint velocity carried over from the plant's own previous step. Starting each
        # step from the MEASURED qd counts the arm's lag twice (model accel + hardware lag): on
        # 25.11 commands rose ~2x slower than in training and the policy overshot (docs 6.82).
        self.vel_mode = "internal"
        self.qd_int = None

    def reset(self):
        """New episode: clears the in-loop EMA state and the internal velocity."""
        if getattr(self.env, "_ema_state", None) is not None:
            self.env._ema_state = np.zeros(6)
        self.qd_int = None

    def gripper_obs(self):
        """(qpos, qvel) of the plant's gripper in observation units: the policy moved the fingers
        throughout training, and constant medians gave actions unlike the training ones (25.11)."""
        o = self.env._get_observations(force_update=True)
        pf = self.rob.robot_model.naming_prefix
        return np.asarray(o[f"{pf}gripper_qpos"]).copy(), np.asarray(o[f"{pf}gripper_qvel"]).copy()

    def resync(self):
        """Next step starts from the measured qd (arm held by a wall, limit or contact)."""
        self.qd_int = None

    def twist(self, q, qd, action):
        """(v[3], w[3]) of the grip point in the base frame over the next control period."""
        sim = self.env.sim
        sim.data.qpos[self.q_idx] = np.asarray(q, dtype=np.float64)
        use = self.qd_int if (self.vel_mode == "internal" and self.qd_int is not None) else qd
        sim.data.qvel[self.qd_idx] = np.asarray(use, dtype=np.float64)
        sim.forward()
        p0 = sim.data.site_xpos[self.site].copy()
        R0 = sim.data.site_xmat[self.site].reshape(3, 3).copy()
        a = np.zeros(7)
        act = np.asarray(action, dtype=np.float64)
        a[:len(act[:7])] = np.clip(act[:7], -1, 1)   # gripper action drives the plant's virtual gripper
        self.env.step(a)
        self.qd_int = sim.data.qvel[self.qd_idx].copy()
        p1 = sim.data.site_xpos[self.site].copy()
        R1 = sim.data.site_xmat[self.site].reshape(3, 3).copy()
        return (p1 - p0) / self.T, _rotvec(R1 @ R0.T) / self.T


def _rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _quat2mat(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
