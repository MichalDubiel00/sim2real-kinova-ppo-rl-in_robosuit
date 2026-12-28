import sys; sys.modules["tensorflow"] = None
import numpy as np, mujoco
from training import eval_flip_e as fe, eval_flip_starts as ev
fe.initialize("E2", True, "E2")
R = ev.env._env; ev.env.reset(seed=1)
m = R.sim.model._model; d = mujoco.MjData(m); d.qpos[:] = R.sim.data._data.qpos
adr = {n: m.jnt_qposadr[mujoco.mj_name2id(m, 3, "gripper0_right_" + n)] for n in
       ("finger_joint", "left_inner_finger_joint", "left_inner_knuckle_joint", "right_outer_knuckle_joint", "right_inner_finger_joint", "right_inner_knuckle_joint")}
g = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"gripper0_right_{n}_collision")
sid = R.robots[0].eef_site_id["right"]
def pose(q):
    d.qpos[[adr["finger_joint"], adr["left_inner_knuckle_joint"], adr["right_outer_knuckle_joint"], adr["right_inner_knuckle_joint"]]] = q
    d.qpos[[adr["left_inner_finger_joint"], adr["right_inner_finger_joint"]]] = -q
    mujoco.mj_kinematics(m, d); mujoco.mj_collision(m, d)
    G = d.site_xmat[sid].reshape(3, 3); e = d.site_xpos[sid]
    loc = lambda i: G.T @ (d.geom_xpos[i] - e)
    dist = mujoco.mj_geomDistance(m, d, g("left_fingerpad"), g("right_fingerpad"), 0.05, None)
    return loc(g("left_fingertip")), loc(g("right_fingertip")), dist
for q in np.arange(0.0, 0.81, 0.05):
    a, b, dist = pose(q); print(f"q {q:.2f}  L {np.round(1000*a,1)}  R {np.round(1000*b,1)}  pad gap {1000*dist:6.1f} mm")
