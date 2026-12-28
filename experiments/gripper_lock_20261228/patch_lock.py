import sys
f = "envs/button_board.py"; s = open(f).read()
def sub(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
sub('''        gripper_obs_const:   [qpos6, qvel6] observed for the gripper instead of the simulated one
''', '''        gripper_obs_const:   [qpos6, qvel6] observed for the gripper instead of the simulated one
        gripper_lock_q:      hold the Robotiq85 kinematically at this finger angle (0.8 = closed, pads
                             touching on the grip axis as in the lab). The model has no linkage
                             constraints, so a force-closed gripper folds asymmetrically. None = off.
''')
sub('''        gripper_obs_const=None,
        joint_range_margin_deg=0.0,''', '''        gripper_obs_const=None,
        gripper_lock_q=None,
        joint_range_margin_deg=0.0,''')
sub('''        self.joint_range_margin_deg = float(joint_range_margin_deg)''', '''        self.joint_range_margin_deg = float(joint_range_margin_deg)
        self.gripper_lock_q = None if gripper_lock_q is None else float(gripper_lock_q)''')
sub('''    def _setup_references(self):
        super()._setup_references()
''', '''    def _setup_references(self):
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
''')
sub('''            if btn_ok and self.press_align_max_deg is not None and robots:
                self._jam_misaligned_caps(d, robots[0])
            return out''', '''            if btn_ok and self.press_align_max_deg is not None and robots:
                self._jam_misaligned_caps(d, robots[0])
            g = getattr(self, "_grip_lock_idx", None)
            if g is not None:
                d.qpos[g[0]] = g[2]
                d.qvel[g[1]] = 0.0
            return out''')
open(f, "w").write(s)
f = "training/train_board.py"; s = open(f).read()
sub('''        gripper_obs_const=cfg.get("gripper_obs_const"),''', '''        gripper_obs_const=cfg.get("gripper_obs_const"),
        gripper_lock_q=cfg.get("gripper_lock_q"),''')
open(f, "w").write(s)
print("patched")
