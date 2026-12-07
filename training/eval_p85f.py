"""Evaluate a policy against the arm_p85f criterion (docs 6.96): force stop active, base heights 0.20/0.40/0.62.

    python training/eval_p85f.py logs/board_6dof/arm_p85f/checkpoints/ppo_board_172623552_steps.zip --n 100
"""

import sys
sys.modules["tensorflow"] = None       # before SB3, otherwise segfault (docs 7.6)

import argparse
import multiprocessing as mp
import os

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def run(job):
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from training.train_board import env_kwargs_from_cfg, RobosuiteGymWrapper
    model, cfg, h, seeds, d = job
    cfg = dict(cfg, base_z_range=[h, h], action_delay_steps=[d, d])
    env, net, out = RobosuiteGymWrapper(env_kwargs_from_cfg(cfg)), PPO.load(model, device="cpu"), []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        spot, done, k = False, False, 0
        while not done:
            a, _ = net.predict(obs, deterministic=True)
            obs, _, done, trunc, info = env.step(a)
            done, k = done or trunc, k + 1
            spot = spot or bool(env._env._check_spot_collision())
        out.append((h, info["is_success"], k, info["force_peak"], info["force_trip"], spot, sum(env._env._pressed),
                    info.get("slip", 0.0)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--config", default="training/configs/arm_p85f.yaml")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--heights", default="0.20,0.40,0.62")
    ap.add_argument("--delay", type=int, default=0, help="loop dead time [control steps]")
    ap.add_argument("--set", default="", help="config overrides as YAML, e.g. '{slow_zone: null}'")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg.update(yaml.safe_load(a.set) or {})
    hs = [float(x) for x in a.heights.split(",")]
    per = max(1, a.jobs // len(hs))
    jobs = [(a.model, cfg, h, list(range(10000, 10000 + a.n))[i::per], a.delay) for h in hs for i in range(per) if i < a.n]
    with mp.get_context("spawn").Pool(min(a.jobs, len(jobs))) as pool:
        R = [x for r in pool.imap_unordered(run, jobs) for x in r]
    print(f"{a.model}: n={a.n} per height, horizon {cfg['horizon']}, d={a.delay}, force stop {cfg['force_guard']['stop']:.0f} N")
    for h in hs:
        r = [x for x in R if x[0] == h]
        ok, f, t = sum(x[1] for x in r), np.median([x[3] for x in r]), [x[2] for x in r if x[1]]
        t = np.median(t) if t else np.inf
        sp = sum(x[5] for x in r)
        good = ok >= 0.9 * len(r) and f <= 60 and sp <= 0.05 * len(r) and t <= 800
        print(f"  base {h:.2f}: success {ok}/{len(r)}, caps {np.mean([x[6] for x in r]):.1f}/5, force stops {sum(x[4] for x in r)}, "
              f"peak force median {f:.0f} N, Spot contact {sp}, steps median {t:.0f}, board slip median "
              f"{1000 * np.median([x[7] for x in r]):.0f} mm (max {1000 * max(x[7] for x in r):.0f}) -> {'PASS' if good else 'FAIL'}")
