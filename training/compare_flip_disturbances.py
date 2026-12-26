"""Recompute the archived isolated-disturbance summaries. Run from repository root."""
import json, csv, gzip
from pathlib import Path
root=Path('logs/experiments/flip_abcd_20261226')
out=root/'pc/extra_D'
def data(path):
 op=gzip.open if path.suffix=='.gz' else open
 with op(path,'rt') as f: rows=list(map(json.loads,f))
 d={(x['height'],x['name'],x['seed']):x for x in rows}
 assert len(d)==len(rows)==600
 assert {i[0] for i in d}=={.2,.4,.62} and {i[2] for i in d}==set(range(14000,14100))
 return d
sets={}
for s in ('C','D'):
 sets[s,'normal']=data(root/f'results/{s}_normal_14000_100_d0.jsonl')
 for k in ('bias','shift'):
  p=out/f'{s}_{k}.jsonl'
  if k=='bias': p=Path(str(p)+'.gz')
  sets[s,k]=data(p)
for k in ('normal','bias','shift'):
 assert all(sets['C',k][i]['layout']==sets['D',k][i]['layout'] for i in sets['C',k])
with (out/'summary.csv').open('w') as f:
 w=csv.writer(f,lineterminator='\n')
 w.writerow(['policy','condition','profile','episodes','success','trips','spot','retries','same_layout_as_normal','same_layout_as_bias'])
 for (s,k),rs in sets.items():
  for group in ('all','new','original'):
   keys=[i for i in rs if group=='all' or (group=='original')==(i[1]=='original')]
   vals=[s,k,group,len(keys),*[sum(rs[i][q] for i in keys) for q in ('success','trip','spot','retries')],*[sum(rs[i]['layout']==sets[s,ref][i]['layout'] for i in keys) for ref in ('normal','bias')]]
   print(vals)
   w.writerow(vals)
