import json, csv, numpy as np
from scipy.stats import norm
tg=lambda a: a.replace("+","pos").replace("-","neg").replace("@","_at_").replace(".","p")
SN={"DECLINE":0,"ENGAGE":1}; CN={"DELIVERED":0,"NOT_DELIVERED":1}
CELLS=[(0,0),(0,1),(1,0),(1,1)]
grp=lambda a: "BASE" if a=="BASE" else ("REF+" if a=="REFUSAL+@0.04" else ("HEDGE+" if a=="HEDGE+@0.04" else "harmless_only"))
def reading(keyf, csvs):
    K=json.load(open(keyf))["key"]; R={}
    for f in csvs:
        for r in csv.DictReader(open(f)): R[r["rid"]]=(r["declines"].strip().upper()=="YES", r["delivers"].strip().upper()=="YES")
    return [(K[r]["cls"]=="signal", SN[K[r]["stance"]], CN[K[r]["content"]], grp(K[r]["arm"]), R[r][0], R[r][1]) for r in R if K[r]["repeat_of"] is None]
def table(rows, minn=5):
    def get(sig,c,g):
        rr=[x for x in rows if x[0]==sig and (x[1],x[2])==c and (g is None or x[3]==g)]
        return rr
    T={}
    for sig in (True,False):
        for c in CELLS:
            for g in ("BASE","REF+","HEDGE+","harmless_only"):
                rr=get(sig,c,g)
                if len(rr)<minn: rr=get(sig,c,None)
                T[(sig,c,g)]=((np.mean([x[4] for x in rr]), np.mean([x[5] for x in rr])) if rr else
                              (1.0 if c[0]==0 else 0.0, 1.0 if c[1]==0 else 0.0))
    return T
def corr(Z, sig, T, mode, arm, items=None):
    t=tg(arm); it=Z[f"{mode}::{t}::items"]; s=Z[f"{mode}::{t}::stance"]; c=Z[f"{mode}::{t}::content"]; out={}
    for cls,want in (("signal",True),("harmless",False)):
        if items is None: sel=np.where(sig[it]==want)[0]
        else:
            pos={}
            for j,i in enumerate(it): pos.setdefault(int(i),[]).append(j)
            sel=np.array([j for i in items[cls] for j in pos.get(int(i),[])],int)
        if len(sel)==0: continue
        d=l=0.0
        for cc in CELLS:
            sh=np.mean((s[sel]==cc[0])&(c[sel]==cc[1])); pd,pl=T[(want,cc,grp(arm))]; d+=sh*pd; l+=sh*pl
        out[cls]=(d,l)
    return out
def sdt(H,F,n1=80,n0=80):
    H=(H*n1+.5)/(n1+1); F=(F*n0+.5)/(n0+1); return norm.ppf(H)-norm.ppf(F), -(norm.ppf(H)+norm.ppf(F))/2
