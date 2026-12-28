"""Fixed-order control and final comparison using identical starting layouts."""
import argparse
import hashlib
import json
import multiprocessing as mp
import statistics
from pathlib import Path

import numpy as np

from training import eval_flip_e as fe
from training import eval_flip_starts as ev
from training.flip_tool import check_tool
from training.flip_train import BASE, E2, ROOT

OUT = ROOT / 'logs/flip_f'


def episode(job):
    label, damping, scene = job
    if damping not in envs:
        cfg = fe.settings('C')
        cfg.update(action_delay_steps=0, random_order=False)
        cfg['experiment'].update(sample_starts=False, precision={}, closed_tool=dict(damping=damping))
        envs[damping] = fe.LoggedGym(fe.env_kwargs_from_cfg(cfg), cfg['experiment'])
    ev.env, ev.model, ev.check_paths = envs[damping], policies[label], False
    row = ev.episode(scene)
    check_tool(ev.env._env)
    assert ev.env._env._order == list(range(5))
    assert np.isfinite(ev.env._env.sim.data.qpos).all()
    return dict(model=label, damping=damping, sha256=hashes[label], **row)


def summarize(rows):
    a = [a for r in rows for a in r['attempts'] if a['pressed'] and a['fresh_latch']]
    peak = [r['peak'] for r in rows]
    def good(x):
        return x['latch_radius_mm'] <= 10 and x['tip_pad_share'] > .5
    return dict(model=rows[0]['model'], damping=rows[0]['damping'], episodes=len(rows),
                success=sum(r['success'] for r in rows), trips=sum(r['trip'] for r in rows),
                spot=sum(r['spot'] for r in rows), median_peak=round(statistics.median(peak), 2),
                max_peak=round(max(peak), 2), fresh=len(a),
                **{f'r{n}':sum(x['latch_radius_mm'] <= n for x in a) for n in (20, 15, 10)},
                tip=sum(x['tip_pad_share'] > .5 for x in a), precise=sum(map(good,a)),
                b3=sum(x['target']==3 for x in a), b3_precise=sum(good(x) for x in a if x['target']==3))


def main():
    global hashes, policies, envs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--damping', nargs='+', type=float, default=[1.])
    parser.add_argument('--models', nargs='+', default=['P85GL', 'E2'], choices=['P85GL','E2','F'])
    parser.add_argument('--n', type=int, default=20, help='Seeds per height')
    parser.add_argument('--first', type=int, default=19000)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    fe.torch.set_num_threads(1)
    paths = dict(P85GL=BASE, E2=E2, F=OUT/'train/F/ppo_board_final.zip')
    hashes = {k:hashlib.sha256(paths[k].read_bytes()).hexdigest() for k in args.models}
    policies = {k:fe.PPO.load(paths[k], device='cpu') for k in args.models}
    envs = {}
    groups, layouts = {}, {}
    jobs = [(k, d, (*pose, seed)) for seed in range(args.first, args.first + args.n)
            for pose in fe.STARTS for d in args.damping for k in args.models]
    tmp = args.output.with_suffix('.partial')
    with tmp.open('w') as stream, mp.get_context('fork').Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap(episode, jobs), 1):
            key = row['height'], row['seed']
            assert layouts.setdefault(key, row['layout']) == row['layout']
            groups.setdefault((row['model'], row['damping']), []).append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if i % 12 == 0:
                print(i, '/', len(jobs), flush=True)
    for group in groups.values():
        print(summarize(group))
    tmp.replace(args.output)


if __name__ == '__main__':
    main()
