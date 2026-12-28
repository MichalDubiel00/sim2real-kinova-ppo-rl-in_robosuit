"""One row per ROS mock attempt. Keep the 24 ms samples separate from the event clock."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def attempts(root, plants=None):
    with (root / 'summary.csv').open() as stream:
        runs = list(csv.DictReader(stream))
    for run in runs:
        log = Path(run['log']).relative_to('mock')
        folder = log.with_suffix('')
        text = (root / log).read_text()
        peak = float(re.search(r'SUMMARY .* peak ([0-9.]+)', text)[1])
        events = defaultdict(dict)
        with next((root / folder).glob('loop_*.jsonl')).open() as stream:
            for e in map(json.loads, stream):
                if e['event'] == 'physical_latch' and not e['intended']:
                    continue
                events[e['attempt']][e['event']] = e
        samples = defaultdict(list)
        with ((plants or root) / folder / 'plant.csv').open() as stream:
            for s in csv.DictReader(stream):
                if s['goto'] == '0':
                    samples[int(s['attempt'])].append(s)
        for index, ev in events.items():
            latch = ev.get('physical_latch', {})
            check = ev.get('retreat_check', {})
            rows = samples[index]
            def delay(event):
                if latch and event in ev:
                    return round((ev[event]['mono_ns'] - latch['mono_ns'])/1e6, 1)
            def mm(field):
                if check:
                    return round(check[field]*1000, 2)
            if check.get('ok'):
                decision = ev.get('operator_received', {}).get('decision')
                end = 'confirmed' if latch and decision == 'pressed' else 'retreat_only'
            elif check.get('fault'):
                end = 'force_at_return' if 'contact force' in check['fault'] else check['fault']
            elif check:
                end = 'unsettled' if not check['settled'] else 'short'
            else:
                end = 'force' if '[force] contact force' in text else 'other'
            yield dict(run=folder.parent.name, attempt=index, button=ev['attempt_start']['target'],
                       latched=int(bool(latch)), outcome=end, latch_n=latch.get('force_n'),
                       latch_to_cmd_ms=delay('operator_cmd'), latch_to_poll_ms=delay('operator_received'),
                       latch_to_retreat_ms=delay('retreat_start'), at_stop_mm=mm('initial_m'),
                       final_mm=mm('final_m'), settled=check.get('settled'),
                       sampled_peak_n=max(float(s['force_n']) for s in rows),
                       last_sample_n=rows[-1]['force_n'],
                       last_max_qd=max(abs(float(rows[-1][f'qd{i}'])) for i in range(6)),
                       run_peak_n=round(peak, 2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mock', type=Path)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--plants', type=Path)
    args = parser.parse_args()
    data = list(attempts(args.mock, args.plants))
    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
