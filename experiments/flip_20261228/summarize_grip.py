"""Check the paired PC replay against the archived E2 validation and export tables."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'logs/experiments/flip_grip_20261228'
OUT = ROOT / 'docs/img/flip_ef'


def read(*names):
    for name in names:
        with (DATA / name).open() as stream:
            yield from map(json.loads, stream)


def export(name, rows):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def contacts(rows):
    return [a for row in rows for a in row['attempts'] if a['pressed'] and a['fresh_latch']]


def check_replay():
    reference = {(row['seed'], round(100*row['height'])): row for row in
                 read('../flip_e_20261228/results/E2_fixed.jsonl')}
    rows = list(read('valid.jsonl', 'valid_more.jsonl'))
    assert len(rows) == len(reference) == 150
    for row in rows:
        old = reference.pop((row['seed'], row['height']))
        assert (row['model'], row['mode']) == ('E2', 'stock')
        assert all(row[k] == old[k] for k in ('success', 'peak', 'steps', 'trip'))
        assert row['credited'] == old['pressed']
        assert len(row['attempts']) == len(old['attempts'])
        for a, b in zip(row['attempts'], old['attempts']):
            assert all(a[k] == b[k] for k in ('target', 'pressed', 'fresh_latch',
                                              'latch_radius_mm', 'tip_pad_share'))
    attempts = contacts(rows)
    assert len(attempts) == 738
    result = []
    for target in ['all', *range(5)]:
        group = [a for a in attempts if target == 'all' or a['target'] == target]
        aim = [a['latch_aim_mm'] for a in group]
        radius = [a['latch_radius_mm'] for a in group]
        result.append(dict(target=target, n=len(group), aim_mm=round(median(aim), 3),
                           radius_mm=round(median(radius), 3), aim10=sum(x<=10 for x in aim),
                           radius10=sum(x<=10 for x in radius),
                           aim10_radius10=sum(max(x,y)<=10 for x,y in zip(aim,radius)),
                           tip_pad=sum(a['tip_pad_share']>.5 for a in group),
                           radius10_tip_pad=sum(a['latch_radius_mm']<=10 and a['tip_pad_share']>.5
                                                for a in group)))
    export('grip_aim.csv', result)


def paired():
    groups, layouts = defaultdict(list), {}
    for row in read('screen.jsonl', 'extend.jsonl', 'angle79.jsonl', 'split79.jsonl'):
        assert row['height'] == 0
        assert layouts.setdefault(row['seed'], row['layout']) == row['layout']
        if row['mode'].endswith('79'):
            angle = 0.7895196676254272
            for attempt in row['attempts']:
                if attempt['fresh_latch']:
                    q = attempt['latch_gripper_q']
                    assert q[0] == q[3] == angle
                    if row['mode'] != 'motor79':
                        assert q == [angle, -angle, angle] * 2
        groups[row['model'], row['mode']].append(row)
    result = []
    for model in ('P85GL', 'E2'):
        for mode in ('stock', 'lock', 'aligned_lock', 'soft', 'medium', 'firm',
                     'raw79', 'tendon79', 'pairs79', 'rigid79', 'motor79'):
            rows = groups[model, mode]
            n = 6 if mode in ('soft', 'medium') else 30
            assert sorted(r['seed'] for r in rows) == list(range(17000, 17000+n))
            assert all(r['success'] == (r['credited']==5) for r in rows)
            peaks = [r['peak'] for r in rows]
            a = contacts(rows)
            result.append(dict(model=model, mode=mode, n=n,
                               complete=sum(r['success'] for r in rows),
                               latched=sum(r['latched'] for r in rows),
                               credited=sum(r['credited'] for r in rows),
                               trips=sum(r['trip'] for r in rows),
                               median_peak_N=round(median(peaks), 2), max_peak_N=round(max(peaks), 2),
                               fresh=len(a),
                               median_aim_mm=round(median(x['latch_aim_mm'] for x in a), 2) if a else '',
                               median_radius_mm=round(median(x['latch_radius_mm'] for x in a), 2) if a else ''))
    export('grip_modes.csv', result)


if __name__ == '__main__':
    check_replay()
    paired()
    for name in ['bench79', 'thresholds']:
        with (DATA / (name+'.csv')).open() as stream:
            export('grip_'+name+'.csv', list(csv.DictReader(stream)))
