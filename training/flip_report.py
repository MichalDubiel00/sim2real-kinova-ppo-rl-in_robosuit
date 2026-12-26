"""Summarise one complete paired evaluation as CSV, including individual button attempts."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


def report(rows, n):
    profiles = json.loads((Path(__file__).resolve().parents[1] /
        'ros2_bridge/experiments/flip_start/poses.json').read_text())
    seeds = {r['seed'] for r in rows}
    pairs = {(r['height'], r['name'], r['seed']): r for r in rows}
    if len(seeds) != n or len(pairs) != len(rows) or len(rows) != n*len(profiles):
        raise ValueError('incomplete or duplicated evaluation')
    for h, name, _ in profiles:
        group = [pairs[h, name, seed] for seed in seeds]
        for r in group:
            if r['layout'] != pairs[h, 'original', r['seed']]['layout']:
                raise ValueError('unpaired geometry')
            if not r['attempts'] or sum(a['steps'] for a in r['attempts']) != r['steps']:
                raise ValueError('missing attempt metrics')
        success = [r['steps'] for r in group if r['success']]
        for button in [None, *range(5)]:
            attempts = [a for r in group for a in r['attempts'] if button is None or a['target']==button]
            pressed = [a for a in attempts if a['pressed']]
            def median(key):
                vals = [a[key] for a in pressed if a[key] is not None]
                return round(statistics.median(vals), 4) if vals else None
            yield dict(height=h, profile=name, button='all' if button is None else button,
                       episodes=n, success_5=len(success), trips=sum(r['trip'] for r in group),
                       spot=sum(r['spot'] for r in group), retries=sum(r['retries'] for r in group),
                       flagged_returns=sum(p!='clear' for r in group for p in r['paths']),
                       median_success_steps=statistics.median(success) if success else None,
                       attempts=len(attempts), pressed=len(pressed),
                       support_attempts=sum(a['support_steps']>0 for a in attempts),
                       excursions=sum(a['excursions'] for a in attempts),
                       **{'pressed_median_'+k:median(k) for k in
                          ['finger_share','radial_mm','axis_deg','lateral_mm','steps','peak_n']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--n', type=int, default=100)
    args = parser.parse_args()
    with args.file.open() as f:
        summary = list(report([json.loads(s) for s in f if s.startswith('{')], args.n))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(summary[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary)
