"""Rescore saved E trials. Contact centre is impulse-weighted up to first latch."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def on_target(a, radius=10):
    return (a['pressed'] and a['fresh_latch'] and a['tip_pad_share'] > .5
            and a['latch_radius_mm'] <= radius)


def summarize(path):
    model, mode = path.stem.split('_')
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    for button in ['all', *range(5)]:
        presses = [a for r in rows for a in r['attempts'] if a['pressed'] and a['fresh_latch']
                   and (button == 'all' or button == a['target'])]
        yield dict(model=model, mode=mode, button=button, fresh=len(presses),
                   median_mm=round(median(a['latch_radius_mm'] for a in presses), 2) if presses else None,
                   tip_pad=sum(a['tip_pad_share'] > .5 for a in presses),
                   centre10=sum(a['latch_radius_mm'] <= 10 for a in presses),
                   **{f'tip_pad_{d}mm': sum(on_target(a, d) for a in presses) for d in (10, 15, 20)},
                   episodes=len(rows), success=sum(r['success'] for r in rows),
                   centred_5=sum(r['success'] and {a['target'] for a in r['attempts'] if on_target(a)}
                                 == set(range(5)) for r in rows) if button == 'all' else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    data = [row for mode in ('fixed', 'random') for model in ('C', 'D', 'E0', 'E1', 'E2')
            for row in summarize(args.results / f'{model}_{mode}.jsonl')]
    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
