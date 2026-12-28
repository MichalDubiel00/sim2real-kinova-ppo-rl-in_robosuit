# One E2 episode (fixed order): at each step with finger contact on the target cap, log aim error
# (grip site distance from the cap axis), contact points' radius, and fingertip offsets in grip frame.
import sys; sys.modules["tensorflow"] = None
import numpy as np, mujoco, json
from training import eval_flip_e as fe, eval_flip_starts as ev
fe.initialize("E2", True, "E2")
env = ev.env; R = env._env
m, d = R.sim.model._model, R.sim.data._data
arm = R.robots[0]; sid = arm.eef_site_id[arm.arms[0]]
name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
rows = []
for seed in (17000, 17001):
    obs, _ = env.reset(seed=seed)
    m, d = R.sim.model._model, R.sim.data._data   # hard reset rebuilds the sim
    for k in range(900):
        a, _ = ev.model.predict(obs, deterministic=True)
        obs, _, done, trunc, info = env.step(a)
        t = R._target_btn()
        top = d.site_xpos[R._btn_top_ids[t]]; ax = -np.asarray(R.BUTTON_FACES[t][1], float); cap = R._cap_geom_ids[t]
        G = d.site_xmat[sid].reshape(3, 3); eef = d.site_xpos[sid]
        pts = []
        for j in range(d.ncon):
            c = d.contact[j]; n1, n2 = name(c.geom1), name(c.geom2)
            if cap in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == cap else c.geom1
                pts.append((name(o), c.pos.copy()))
        if pts:
            ax = ax / np.linalg.norm(ax)
            perp = lambda v: np.linalg.norm(v - ax * (v @ ax))
            tips = {}
            for nm in ("left_fingertip", "right_fingertip"):
                i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"gripper0_right_{nm}_collision")
                tips[nm] = np.round(1000 * (G.T @ (d.geom_xpos[i] - eef)), 1).tolist()
            rows.append(dict(seed=seed, k=k, t=int(t), aim_mm=round(1000 * perp(eef - top), 1),
                             contacts=[(n[16:].replace('_collision',''), round(1000 * perp(p - top), 1)) for n, p in pts], tips=tips))
        if done or trunc: break
print(len(rows), "contact steps")
for r in rows[::max(1, len(rows) // 25)]: print(json.dumps(r))
aim = np.array([r["aim_mm"] for r in rows]); rad = np.array([np.mean([c[1] for c in r["contacts"]]) for r in rows])
print("aim median %.1f mm, contact radius median %.1f mm" % (np.median(aim), np.median(rad)))
