# Gripper lock check: fingertip offsets in the grip frame on every step, and cap contact radius / aim.
import sys; sys.modules["tensorflow"] = None
import numpy as np, mujoco, torch
from training import eval_flip_starts as ev, eval_flip_e as fe
from training.flip_e import plan
from training.flip_train import settings
from training.flip_env import LoggedGym
from training.train_board import env_kwargs_from_cfg
from stable_baselines3 import PPO
lock = None if sys.argv[1] == "off" else float(sys.argv[1]); N = int(sys.argv[2])
torch.set_num_threads(1)
cfg = settings('C'); cfg.update(action_delay_steps=0, random_order=False, gripper_lock_q=lock)
cfg['experiment'].update(sample_starts=False, precision=plan()['stages']['E2']['precision'])
env = LoggedGym(env_kwargs_from_cfg(cfg), cfg['experiment']); R = env._env
model = PPO.load(sys.argv[3] if len(sys.argv) > 3 else fe.checkpoint("E2"), device="cpu")
tips, aim, rad, pressed = [], [], [], 0
for seed in range(17000, 17000 + N):
    obs, _ = env.reset(seed=seed)
    m, d = R.sim.model._model, R.sim.data._data
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"gripper0_right_{n}_collision") for n in ("left_fingertip", "right_fingertip")]
    sid = R.robots[0].eef_site_id["right"]
    for k in range(1200):
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, trunc, info = env.step(a)
        G = d.site_xmat[sid].reshape(3, 3); e = d.site_xpos[sid]
        tips.append([1000 * (G.T @ (d.geom_xpos[i] - e)) for i in gid])
        t = R._target_btn(); cap = R._cap_geom_ids[t]; top = d.site_xpos[R._btn_top_ids[t]]
        ax = -np.asarray(R.BUTTON_FACES[t][1], float); ax /= np.linalg.norm(ax)
        perp = lambda v: 1000 * np.linalg.norm(v - ax * (v @ ax))
        for j in range(d.ncon):
            c = d.contact[j]
            if cap in (c.geom1, c.geom2):
                rad.append(perp(c.pos - top)); aim.append(perp(e - top))
        if done or trunc: break
    pressed += int(sum(R._btn_latched))
T = np.array(tips)
print(f"lock {lock}: {N} episodes, {len(T)} steps, caps latched {pressed}/{5*N}")
for s, nm in ((0, "left"), (1, "right")):
    print(f"  {nm} tip x {T[:,s,0].mean():6.1f} sd {T[:,s,0].std():4.1f} | z {T[:,s,2].mean():6.1f} sd {T[:,s,2].std():4.1f} mm (range x {T[:,s,0].min():.1f}..{T[:,s,0].max():.1f})")
if rad: print(f"  cap contacts {len(rad)}: radius median {np.median(rad):.1f} mm, <=10 mm {np.mean(np.array(rad)<=10):.0%}; aim median {np.median(aim):.1f} mm")
