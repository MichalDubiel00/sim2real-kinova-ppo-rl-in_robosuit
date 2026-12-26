"""Measure-between-buttons loop in simulation (docs 6.104).

After every latched target the arm is put back at the start pose (stands for: retreat, rl_look, Measure, goto
rl_s): joints at the start pose and still, command filters and delay queue empty, the observed board equal to
the true board (slip seen = slip done) and a new perception bias. Without --loop the episode runs as in
training. The time of the return moves is not counted against the horizon.

    python training/eval_loop.py models/arm_p85g.zip --alpha 0.6 --loop --n 100
"""

import sys
sys.modules["tensorflow"] = None       # before SB3, otherwise segfault (docs 7.6)

import argparse
import multiprocessing as mp
import os

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

RL_START = np.array([0.0, 1.4692, -2.2410, 3.1403, -2.0200, 3.1416])
RL_LOOK = np.array([0.0, -0.5568, -2.5011, 0.0, 0.2007, 1.5708])


def back_to_start(e, q0):
    """Teleport the arm to q0 at rest and forget everything a fresh Measure would correct."""
    r = e.robots[0]
    e.sim.data.qpos[r._ref_joint_pos_indexes] = q0
    e.sim.data.qvel[r._ref_joint_vel_indexes] = 0.0
    e.sim.forward()
    r.part_controllers["right"].reset_goal() if hasattr(r, "part_controllers") else None
    if e._delay_buf is not None:
        e._delay_buf = [np.zeros(e.action_dim) for _ in range(e._delay_d)]
    e._ema_state = None if e.action_ema is None else np.zeros(6)
    e._v_cmd_prev = e._prev_cmd = e._prev_action = None
    e._prev_dist = e._prev_target = e._prev_dir_phi = None
    e._slip_hist = [e._slip_off.copy()]
    e._slip_seen = e._slip_off.copy()
    e._bias_pos = np.random.uniform(-e.percep_pos_bias, e.percep_pos_bias, size=3)
    e._bias_axis = np.random.normal(0.0, e.percep_axis_noise, size=3)
    e._reset_force()


def run(job):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from training.train_board import env_kwargs_from_cfg, RobosuiteGymWrapper
    model, cfg, h, seeds, q0, loop = job
    cfg = dict(cfg, base_z_range=[h, h], init_qpos=q0.tolist())
    cfg.pop("init_qpos_to", None)
    cfg.pop("start_curriculum", None)
    env, net, out = RobosuiteGymWrapper(env_kwargs_from_cfg(cfg)), PPO.load(model, device="cpu"), []
    e = env._env
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done, k, n_back, spot, idx = False, 0, 0, False, 0
        while not done:
            a, _ = net.predict(obs, deterministic=True)
            obs, _, done, trunc, info = env.step(a)
            done, k = done or trunc, k + 1
            spot = spot or bool(e._check_spot_collision())
            if loop and not done and e._current_idx > idx:
                back_to_start(e, q0)
                obs = env._flatten_obs(e._get_observations(force_update=True))
                n_back += 1
            idx = e._current_idx
        out.append((info["is_success"], k, info["force_peak"], info["force_trip"], spot, sum(e._pressed), n_back))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--config", default="training/configs/arm_p85g.yaml")
    ap.add_argument("--alpha", type=float, default=0.6, help="start pose: rl_start + alpha (rl_look - rl_start)")
    ap.add_argument("--loop", action="store_true", help="back to the start pose after every press")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--height", type=float, default=0.20)
    ap.add_argument("--set", default="", help="config overrides as YAML")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg.update(yaml.safe_load(a.set) or {})
    q0 = RL_START + a.alpha * (RL_LOOK - RL_START)
    seeds = list(range(10000, 10000 + a.n))
    jobs = [(a.model, cfg, a.height, seeds[i::a.jobs], q0, a.loop) for i in range(min(a.jobs, a.n))]
    with mp.get_context("spawn").Pool(len(jobs)) as pool:
        R = [x for r in pool.imap_unordered(run, jobs) for x in r]
    ok = sum(x[0] for x in R)
    t = [x[1] for x in R if x[0]]
    print(f"{a.model}: alpha {a.alpha} ({np.round(q0, 4).tolist()}), {'LOOP' if a.loop else 'continuous'}, "
          f"base {a.height}, n={a.n}, horizon {cfg['horizon']}, force guard {cfg['force_guard']}")
    print(f"  success {ok}/{a.n}, caps {np.mean([x[5] for x in R]):.1f}/5, force stops {sum(x[3] for x in R)}, "
          f"peak force median {np.median([x[2] for x in R]):.0f} N, Spot contact {sum(x[4] for x in R)}, "
          f"steps median (success) {np.median(t) if t else float('nan'):.0f}, returns {np.mean([x[6] for x in R]):.1f}")
