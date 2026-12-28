"""E validation and C replay checks. Run with python -m training.eval_flip_e."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import statistics
from pathlib import Path

from training import eval_flip_starts as ev
from training.flip_e import plan, precision_cost
from training.flip_train import settings, ROOT
from training.flip_env import LoggedGym
from training.train_board import env_kwargs_from_cfg
from stable_baselines3 import PPO
import torch

OUT = ROOT / 'logs/flip_e'
POSES = json.loads((ROOT/'ros2_bridge/experiments/flip_start/poses.json').read_text())
STARTS = [p for p in POSES if p[1] != 'original']
MODELS = ['C', 'D', 'E0', 'E1', 'E2']


def checkpoint(stage):
    if stage in ('C', 'D'):
        return ROOT/f'models/arm_p85gl_flip_{stage}.zip'
    return OUT/'train'/stage/'ppo_board_final.zip'


def initialize(stage, fixed, variant='E0'):
    torch.set_num_threads(1)
    cfg = settings('C')
    cfg.update(action_delay_steps=0, random_order=not fixed)
    cfg['experiment'].update(sample_starts=False, precision=plan()['stages'][variant]['precision'])
    ev.env = LoggedGym(env_kwargs_from_cfg(cfg), cfg['experiment'])
    ev.model = PPO.load(checkpoint(stage), device='cpu')
    ev.check_paths = True


def episode(job):
    row = ev.episode(job)
    row['order'] = ev.env._env._order
    assert row['steps'] == sum(a['steps'] for a in row['attempts'])
    assert len(row['paths']) == row['returns']
    for a in row['attempts']:
        assert 0 <= a['tip_pad_share'] <= 1
        assert a['tip_ns'] + a['pad_ns'] <= a['finger_ns'] + 1e-8
        assert a['finger_ns'] <= a['cap_ns'] + 1e-8
    return row


def check():
    for stage in ('E0','E1','E2'):
        initialize('C', False, stage)
        row = episode((*STARTS[0], 14000))
        assert row['steps'] == 205 and row['success'], row['steps']
        a = next(a for a in row['attempts'] if a['target']==3)
        assert a['fresh_latch'] and a['tip_pad_share'] == 0., a
        costs = plan()['stages'][stage]['precision']
        cost = precision_cost(a, costs)
        if stage == 'E0':
            assert cost == 0
        elif stage == 'E1':
            assert cost == 7.
        else:
            assert cost > 7.
        print(stage, 'B3', a['latch_axis_deg'], a['tip_pad_share'], cost)
        if stage != 'E2':
            ev.env._env.close()
    old = next(p for p in POSES if p[:2] == [.62,'original'])
    anomaly = episode((*old,13083))
    one, two = anomaly['attempts'][:2]
    assert one['fresh_latch'] and not one['pressed']
    assert two['pressed'] and not two['fresh_latch'] and precision_cost(two,costs) == costs['stale']
    print('13083 stale retry correctly excluded')
    ev.env._env.close()


def validate(stage, mode, n):
    fixed = mode == 'fixed'
    first = 17000 if fixed else 16000
    keys = [(h,name,q,seed) for seed in range(first,first+n) for h,name,q in STARTS]
    out = OUT/'results'/f'{stage}_{mode}.jsonl'
    out.parent.mkdir(exist_ok=True, parents=True)
    sha = hashlib.sha256(checkpoint(stage).read_bytes()).hexdigest()
    if not out.exists():
        initialize(stage, fixed)
        tmp = out.with_suffix('.partial')
        with mp.get_context('fork').Pool(8) as pool, tmp.open('w') as stream:
            for i, row in enumerate(pool.imap(episode, keys), 1):
                print(json.dumps(dict(row, sha256=sha), allow_nan=False), file=stream, flush=True)
                if i % 30 == 0:
                    print(stage, mode, i, '/',len(keys), flush=True)
        ev.env._env.close()
        tmp.replace(out)
    with out.open() as f:
        rows = list(map(json.loads, f))
    assert len(keys)==len(rows)
    for (h,name,q,seed),r in zip(keys, rows):
        assert (h,name,seed,sha)==(r['height'],r['name'],r['seed'],r['sha256'])
        if fixed:
            assert r['order']==list(range(5))
    if stage != 'C':
        with (out.parent/f'C_{mode}.jsonl').open() as f:
            reference = list(map(json.loads, f))
        assert len(rows)==len(reference)
        for ref,row in zip(reference,rows):
            assert all(ref[k]==row[k] for k in ('height','name','seed','layout','order'))
    return rows


def summary(stage, mode, rows):
    for h in (None,.2,.4,.62):
        group = [r for r in rows if h is None or r['height']==h]
        success = [r for r in group if r['success']]
        valid = [r for r in success if not r['trip'] and not r['spot'] and not r['retries']
                 and all(p=='clear' for p in r['paths']) and len(r['attempts'])==5
                 and all(a['fresh_latch'] for a in r['attempts'])]
        clean = [r for r in valid if all(a['tip_pad_share']>.5 and not a['housing_steps']
                 and not a['support_steps'] for a in r['attempts'])]
        times = [r['steps']*.124 for r in success]
        for b in (-1,0,1,2,3,4):
            attempts = [a for r in group for a in r['attempts'] if b==-1 or a['target']==b]
            presses = [a for a in attempts if a['pressed'] and a['fresh_latch']]
            def med(key):
                return round(statistics.median(a[key] for a in presses),3) if presses else None
            yield dict(model=stage, mode=mode, height=h or 'all', button=b if b>=0 else 'all',
                       episodes=len(group), success=len(success), valid_5=len(valid), clean_5=len(clean),
                       trip=sum(r['trip'] for r in group), spot=sum(r['spot'] for r in group),
                       retry=sum(r['retries'] for r in group),
                       median_s=round(statistics.median(times),3) if times else None,
                       p90_s=round(statistics.quantiles(times,n=10,method='inclusive')[-1],3) if len(times)>1 else None,
                       attempts=len(attempts), pressed=len(presses),
                       stale=sum(a['pressed'] and not a['fresh_latch'] for a in attempts),
                       tip_majority=sum(a['tip_pad_share']>.5 for a in presses),
                       near_normal_15=sum(a['latch_axis_deg']<=15. for a in presses),
                       axis_deg=med('latch_axis_deg'), radial_mm=med('latch_radius_mm'), lateral_mm=med('lateral_mm'),
                       support=sum(a['support_steps']>0 for a in attempts),
                       housing=sum(a['housing_steps']>0 for a in attempts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=MODELS+['check'])
    args = parser.parse_args()
    if args.stage=='check':
        return check()
    records = []
    for mode,n in [('random',100),('fixed',50)]:
        records.extend(summary(args.stage,mode,validate(args.stage,mode,n)))
    out = OUT/'results'/f'{args.stage}.csv'
    with out.open('w') as f:
        w = csv.DictWriter(f, fieldnames=records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    for r in records:
        if r['height']==r['button']=='all':
            print(r)


if __name__ == '__main__':
    main()
