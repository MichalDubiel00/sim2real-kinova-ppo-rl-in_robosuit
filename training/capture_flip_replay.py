"""Capture verified, normal-mode validation replays without a graphics context.

Run as python -m training.capture_flip_replay ROOT POSES OUT. ROOT contains
train/ and results/ from validate_flip.sh. A separate process renders the frames.
"""
import argparse
import json
from pathlib import Path

from training import eval_flip_starts as ev
from training.flip_train import settings, BASE
from training.train_board import env_kwargs_from_cfg
from training.flip_env import LoggedGym
from stable_baselines3 import PPO
import mujoco
import numpy as np
import torch


def capture(root, stage, job, out, save):
    h, profile, _, seed = job
    path = root / 'results' / f'{stage}_normal_{seed//1000*1000}_100_d0.jsonl'
    with path.open() as f:
        ref = next(x for x in map(json.loads, f) if (x['height'], x['name'], x['seed']) == (h, profile, seed))
    e = ev.env._env
    original = e._update_force
    frames, contacts, latches = [], {}, []
    ticks = 0

    def track():
        nonlocal ticks
        original()
        ticks += 1
        m, d = e.sim.model._model, e.sim.data._data
        t = e._target_btn()
        attempt = len(e.attempts)
        if save and (ticks % 20 == 0 or ticks % 62 == 0):
            frames.append((ticks, attempt, t, np.linalg.norm(e._force), d.qpos.copy(),
                           e._slip_off.copy(), d.site_xpos[e._btn_top_ids].copy()))
        for i, latched in enumerate(e._btn_latched):
            if latched and i not in [x[0] for x in latches]:
                latches.append((i, t, attempt, ticks))
        for j in range(d.ncon):
            c = d.contact[j]
            a, b = c.geom1, c.geom2
            if e._rob_geom[a] == e._rob_geom[b]:
                continue
            if not e._rob_geom[a]:
                a, b = b, a
            if not (b in e._btn_geom_ids or e._board_geom[b]):
                continue
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, j, f)
            key = f'{attempt} B{t} {m.geom(a).name} {m.geom(b).name}'
            contacts[key] = max(contacts.get(key, 0.), float(np.linalg.norm(f[:3])))

    e._update_force = track
    try:
        row = ev.episode(job)
    finally:
        e._update_force = original
    mismatch = [k for k in row if row[k] != ref[k]]
    print(stage, profile, seed, row['steps'], ref['steps'], row['peak'], ref['peak'], mismatch, flush=True)
    if mismatch or ticks != row['steps'] * 62:
        raise ValueError('Replay does not match the recorded evaluation')
    tag = profile if profile != 'original' else f'original_{round(100*h)}'
    prefix = out / f'{stage}_{tag}_{seed}'
    prefix.with_suffix('.json').write_text(json.dumps(dict(row=row, latches=latches,
        contacts_peak_n=contacts, fingers=[e.sim.model._model.geom(i).name for i in e._finger_geom_ids]), indent=2))
    if save:
        model = out / f'{tag}_{seed}.mjb'
        if not model.exists():
            mujoco.mj_saveModel(e.sim.model._model, str(model), None)
        ticks, attempt, target, force, q, slip, tops = zip(*frames)
        np.savez_compressed(prefix, ticks=ticks, attempt=attempt, target=target, force=force,
                            q=q, slip=slip, tops=tops, bodies=e._slip_bodies, geoms=e._slip_geoms,
                            body0=e._slip_body0, geom0=e._slip_geom0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'poses', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[14000])
    parser.add_argument('--stages', nargs='+', default=['base', 'C', 'D'])
    parser.add_argument('--profile', default='rl_start_flip_20')
    parser.add_argument('--height', type=float, default=.20)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    cfg = settings('A')
    cfg['action_delay_steps'] = 0
    cfg['experiment']['sample_starts'] = False
    ev.env = LoggedGym(env_kwargs_from_cfg(cfg), cfg['experiment'])
    ev.check_paths = True
    pose = next(x for x in json.loads(args.poses.read_text()) if x[:2] == [args.height, args.profile])
    for stage in args.stages:
        path = BASE if stage == 'base' else args.root / 'train' / stage / 'ppo_board_final.zip'
        ev.model = PPO.load(path, device='cpu')
        for seed in args.seeds:
            capture(args.root, stage, (*pose, seed), args.out, not args.audit_only)


if __name__ == '__main__':
    main()
