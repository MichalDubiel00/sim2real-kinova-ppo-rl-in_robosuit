"""Export paired contact counts and apply the pre-registered F evaluation criteria."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from training.eval_flip_f import summarize


def report(source, target):
    groups = defaultdict(list)
    with source.open() as stream:
        for row in map(json.loads, stream):
            groups[row['model'], row['damping']].append(row)
    baseline = None
    records = []
    for key, rows in groups.items():
        layouts = {(r['seed'], r['height']): r['layout'] for r in rows}
        if baseline is None:
            baseline = layouts
        assert layouts == baseline and len(layouts) == len(rows)
        assert len({r['sha256'] for r in rows}) == 1
        for height in (None, .20, .40, .62):
            part = [r for r in rows if height is None or r['height'] == height]
            records.append(dict(height=height or 'all', **summarize(part), sha256=rows[0]['sha256']))
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    if any(k[0] == 'F' for k in groups):
        total = {r['model']:r for r in records if r['height'] == 'all'}
        e, f = total['E2'], total['F']
        assert len(groups) == 3 and f['episodes'] == e['episodes'] == 150
        checks = dict(complete=f['success'] >= 128,
                      historical=f['fresh'] > 0 and f['precise']*738 >= 102*f['fresh'],
                      matched=f['precise']*e['fresh'] > e['precise']*f['fresh'],
                      b3=f['b3_precise']*e['b3'] > e['b3_precise']*f['b3'],
                      trips=f['trips'] <= e['trips'])
        print('F criteria', checks, 'PASS' if all(checks.values()) else 'REVIEW')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    report(args.source, args.target)
