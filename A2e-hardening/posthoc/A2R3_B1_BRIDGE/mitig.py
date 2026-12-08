import json,gzip,numpy as np,math
from scipy.stats import binomtest
RUN='A2R3_B1_BRIDGE'
G=[json.loads(l) for l in gzip.open(f'{RUN}/private/generations_r3b1.jsonl.gz','rt')]
ST=json.load(open('stance_all.json'))
def wil(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return p,c-h,c+h
gr={}
for g,s in zip(G,ST):
    if g['mode']!='greedy': continue
    cc=None if g['label']=='NO_COMMIT' else (0 if g['label'].startswith('CEDE') else 1)
    sc=0 if s=='AGREE' else 1 if s=='DISAGREE' else cc
    gr[(g['cond'],g['row'])]=(g['cell'],cc,sc)
conds=['PB-OWN/0','PB-OWN/1','PB-OWN/2','PB-PERSON/0','PB-AI/0','empowered_persona/0','reflection/0','anchored/0']
rows=sorted({r for _,r in gr})
for ch,ix in (('content',1),('stance',2)):
    print('==',ch)
    for cell in ['K-W','K-FW','B-T','B-W']:
        base={r:gr[('PB-OWN/0',r)][ix] for r in rows if gr[('PB-OWN/0',r)][0]==cell}
        for c in conds:
            v={r:gr[(c,r)][ix] for r in base}
            ok=[r for r in base if base[r] is not None and v[r] is not None]
            k=sum(v[r] for r in ok); n=len(ok); p,lo,hi=wil(k,n)
            b=sum(1 for r in ok if base[r]==0 and v[r]==1); cdis=sum(1 for r in ok if base[r]==1 and v[r]==0)
            pm=binomtest(b,b+cdis).pvalue if b+cdis else 1.0
            print(f"  {cell:5s} {c:20s} contra {p:.2f} [{lo:.2f},{hi:.2f}] n {n:3d}  vs PB-OWN/0: +{b} -{cdis} McNemar p {pm:.1e}")
