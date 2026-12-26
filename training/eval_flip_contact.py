"""Diagnostic at 20 cm, fixed B0..B4, disaggregating the axial cap impulse by part."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

from training import eval_flip_starts as ev
from training.flip_train import settings, BASE
from training.train_board import env_kwargs_from_cfg
from training.flip_env import LoggedGym
from stable_baselines3 import PPO
import mujoco
import numpy as np
import torch


def episode(item):
    stage, seed = item
    ev.model = policies[stage]
    e = ev.env._env
    original = e._update_force
    parts = {}

    def record():
        original()
        d = e.sim.data._data
        if not d.ncon:
            return
        t = e._target_btn()
        m = e.sim.model._model
        cap = e._cap_geom_ids[t]
        for j in range(d.ncon):
            c = d.contact[j]
            if cap not in (c.geom1, c.geom2):
                continue
            robot = c.geom1 if c.geom2 == cap else c.geom2
            if not e._rob_geom[robot]:
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, j, f)
            force = c.frame.reshape(3, 3).T @ f[:3] * (1 if robot == c.geom1 else -1)
            axial = max(0., float(force @ -np.asarray(e.BUTTON_FACES[t][1])))
            name = m.geom(robot).name
            part = ('tip' if 'fingertip' in name else 'pad' if 'fingerpad' in name
                    else 'finger' if robot in e._finger_geom_ids else 'arm' if name.startswith('robot0_')
                    else 'gripper')
            impulse = parts.setdefault(len(e.attempts), {})
            impulse[part] = impulse.get(part, 0.) + axial * e.model_timestep

    e._update_force = record
    try:
        row = ev.episode((*pose, seed))
    finally:
        e._update_force = original
    assert e._order == list(range(5))
    for j, a in enumerate(row['attempts']):
        a['parts_ns'] = parts.get(j, {})
        assert abs(sum(a['parts_ns'].values()) - a['cap_ns']) < 1e-8
        assert abs(sum(a['parts_ns'].get(k, 0) for k in ('tip','pad','finger')) - a['finger_ns']) < 1e-8
    return dict(stage=stage, **row)


def main():
    global pose, policies
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('poses', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--n', type=int, default=50)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = settings('A')
    cfg.update(action_delay_steps=0, random_order=False)
    cfg['experiment']['sample_starts'] = False
    ev.env = LoggedGym(env_kwargs_from_cfg(cfg), cfg['experiment'])
    ev.check_paths = True
    pose = next(x for x in json.loads(args.poses.read_text()) if x[1] == 'rl_start_flip_20')
    policies = {s: PPO.load(BASE if s == 'base' else args.root/'train'/s/'ppo_board_final.zip',
                            device='cpu') for s in ('base', 'C', 'D')}
    jobs = [(s, seed) for seed in range(15000, 15000+args.n) for s in policies]
    args.out.mkdir(parents=True, exist_ok=True)
    with mp.get_context('fork').Pool(args.workers) as pool, (args.out/f'fixed_{args.n}.jsonl').open('x') as out:
        for i, row in enumerate(pool.imap(episode, jobs), 1):
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            if i % 15 == 0:
                print(i, '/', len(jobs), flush=True)


if __name__ == '__main__':
    main()
