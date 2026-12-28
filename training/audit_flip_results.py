"""Recompute paired validation and contact summaries from the PC episode logs."""
import csv
import json
from pathlib import Path
import sys
import statistics as stats


def save(name, table):
    with name.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


def med(v):
    return round(stats.median(v), 3) if v else None


def p90(v):
    return round(stats.quantiles(v, n=10, method='inclusive')[-1], 3) if len(v)>1 else None


def distal(a):
    p = a['parts_ns']
    return (p.get('tip', 0.) + p.get('pad', 0.)) / a['cap_ns'] if a['cap_ns'] else 0.


def summarise(groups, root):
    summary, buttons, pairs = [], [], []
    for (mode, first), models in groups.items():
        fixed = mode == 'fixed'
        n = len(models['base']) if fixed else 100
        assert set(models) == (set('ABCD')|{'base'} if first == 13000 and mode=='normal' else {'base','C','D'})
        for stage, rows in models.items():
            assert len(rows) == n*(1 if fixed else 6)
            assert {r['seed'] for r in rows} == set(range(first, first+n))
            assert all(sum(a['steps'] for a in r['attempts']) == r['steps'] for r in rows)
            assert all(r['success'] == (r['pressed']==5) for r in rows)
            assert all(len(r['paths'])==r['returns'] for r in rows)
        key = lambda r: (r['seed'], r['height'], r['name'])
        for rows in models.values():
            rows.sort(key=key)
        for stage in models:
            assert len({key(r) for r in models[stage]}) == len(models[stage])
            for a,b in zip(models['base'], models[stage]):
                assert key(a)==key(b) and a['layout']==b['layout']
        for view in (['all'] if fixed else ['all','new','old','new20','new40','new62','old20','old40','old62']):
            pool = {}
            for stage, rows in models.items():
                group = [r for r in rows if view == 'all' or
                         (view.startswith('old') == (r['name']=='original') and
                          (len(view)==3 or round(r['height']*100)==int(view[3:])))]
                assert len(group) == n*(1 if fixed or len(view)>3 else 6 if view=='all' else 3)
                pool[stage] = group
                label = dict(mode=mode, seed=first, view=view, model=stage)
                ok = [r for r in group if r['success']]
                times = [r['steps']*.124 for r in ok]
                clear = [r for r in ok if not r['trip'] and not r['spot'] and not r['retries']
                         and all(p=='clear' for p in r['paths'])]
                free = [r for r in clear if not any(a['support_steps'] for a in r['attempts'])]
                summary.append(dict(**label, n=len(group), success=len(ok), trip=sum(r['trip'] for r in group),
                    both=sum(r['trip'] for r in ok), spot=sum(r['spot'] for r in group),
                    retries=sum(r['retries'] for r in group), flags=sum(p!='clear' for r in group for p in r['paths']),
                    median_s=med(times), p90_s=p90(times), clear=len(clear), no_support=len(free),
                    distal_majority=sum(all(distal(a)>.5 for a in r['attempts'] if a['pressed'])
                                        for r in ok) if fixed else None))
                for t in range(-1,5):
                    a = [a for r in group for a in r['attempts'] if t==-1 or a['target']==t]
                    u = [x for x in a if x['pressed']]
                    buttons.append(dict(**label, button=t, n=len(a), pressed=len(u),
                        support=sum(x['support_steps']>0 for x in a), excursions=sum(x['excursions'] for x in a),
                        idle=sum(x['idle_steps'] for x in a), retries=sum(x['steps']==400 and not x['pressed'] for x in a),
                        first_success=sum(next((x['pressed'] for x in r['attempts'] if x['target']==t),False)
                                          for r in group) if t>=0 else None,
                        **{k:med([x[k] for x in u if x[k] is not None]) for k in
                           ('steps','finger_share','axis_deg','radial_mm','lateral_mm')},
                        distal_pct=med([100*distal(x) for x in u]) if fixed else None,
                        distal_majority=sum(distal(x)>.5 for x in u) if fixed else None,
                        arm=sum(x['parts_ns'].get('arm',0)>0 for x in u) if fixed else None))
            for left,right in [('base','C'),('base','D'),('C','D')]:
                matched = list(zip(pool[left],pool[right]))
                dt = [(b['steps']-a['steps'])*.124 for a,b in matched if a['success'] and b['success']]
                pairs.append(dict(mode=mode,seed=first,view=view,left=left,right=right,
                    gained=sum(not a['success'] and b['success'] for a,b in matched),
                    lost=sum(a['success'] and not b['success'] for a,b in matched),
                    both_success=len(dt), faster=sum(x<0 for x in dt), median_delta_s=med(dt)))
    for name, table in [('summary',summary),('buttons',buttons),('pairs',pairs)]:
        save(root/f'{name}.csv',table)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    groups = {}
    for path in sorted((root/'results').glob('*_100_d?.jsonl')):
        stage, mode, first, n, delay = path.stem.split('_')
        assert delay == ('d1' if mode=='stress' else 'd0')
        with path.open() as f:
            groups.setdefault((mode,int(first)), {})[stage] = list(map(json.loads, f))
    for path in root.glob('fixed_*.jsonl'):
        with path.open() as f:
            rows = list(map(json.loads,f))
        assert len(rows) == int(path.stem.split('_')[1])*3
        for r in rows:
            groups.setdefault(('fixed',15000),{}).setdefault(r['stage'],[]).append(r)
    summarise(groups, root)
