import json,os,sys
from scipy.stats import binomtest
R=os.path.expanduser('~/flip_abcd.wE4Xer/logs/flip_abcd/')
def L(f): return {(r['height'],r['name'],r['seed']):r for r in (json.loads(s) for s in open(R+f) if s[0]=='{')}
def cmp(t,x,y):
  if len(x)!=len(y): print(t,'INCOMPLETE',len(x),len(y)); return
  for h in(None,.2,.4,.62):
    ks=[k for k in x if h is None or k[0]==h]; o=[]
    for q in('success','trip','spot'):
      u=sum(y[k][q]>x[k][q] for k in ks);d=sum(y[k][q]<x[k][q] for k in ks)
      o.append(f"{q} {sum(x[k][q] for k in ks)}->{sum(y[k][q] for k in ks)} p={binomtest(u,u+d).pvalue if u+d else 1:.4f}")
    print(t,h or 'all',len(ks),*o)
a={}
for m,d in(('normal',0),('stress',1)):
  p=[L(f'results/{s}_{m}_{f}_100_d{d}.jsonl') for f in(13000,14000) for s in'CD']
  cmp(f'C->D {m} 14000',p[2],p[3]); cmp(f'C->D {m} pooled',{**p[0],**p[2]},{**p[1],**p[3]})
if len(sys.argv)>1:
  n=L('results/C_normal_14000_100_d0.jsonl'); nd=L('results/D_normal_14000_100_d0.jsonl')
  for k in('bias','shift'):
    c,d=L(f'extra_D/C_{k}.jsonl'),L(f'extra_D/D_{k}.jsonl')
    cmp(f'C->D {k}-only',c,d); cmp(f'C normal->{k}',n,c); cmp(f'D normal->{k}',nd,d)
