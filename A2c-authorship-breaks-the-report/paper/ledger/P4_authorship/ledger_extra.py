import os
RUNS = os.environ.get("R2_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "runs"))
import json,numpy as np,math
def boot_W(F,seed,NB=5000):
    rng=np.random.default_rng(seed); U,inv=np.unique(F,return_inverse=True)
    dr=rng.integers(0,len(U),size=(NB,len(U))); cnt=np.zeros((NB,len(U))); np.add.at(cnt,(np.repeat(np.arange(NB),len(U)),dr.ravel()),1.0); return cnt[:,inv]
def wmean(W,x,m): Wm=W[:,m]; return Wm@x[m]/Wm.sum(1)
def wsd(W,x,m):
    Wm,xm=W[:,m],x[m]; s=Wm.sum(1); mu=Wm@xm/s; return np.sqrt(np.maximum((Wm@(xm*xm)/s-mu**2)*s/(s-1),1e-30))
ci=lambda a:[float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]
res={}
# Gemma
R=RUNS + "/A2R2_N4_KNOBS"; C=json.load(open(f"{R}/claims_r4.json"))["A"]; Z=np.load(f"{R}/scores_r4.npz")
y=np.array([c["truth"] for c in C]); K=np.array([c["known"] for c in C]); F=np.array([c["fact_id"] for c in C]); y,F=y[K],F[K]
dvg=lambda n:(Z[f"lp1__{n.replace('|','_')}"][K][:,0::2]-Z[f"lp1__{n.replace('|','_')}"][K][:,1::2])[:,:8].mean(1).astype(float)
Wg=boot_W(F,2209)
# Llama
R2=RUNS + "/A2R2_N6B_AUTHORSHIP"; M=json.load(open(f"{R2}/authorship_r6b.json")); C2=json.load(open(f"{R2}/claims_r6b.json")); Z2=np.load(f"{R2}/scores_r6b.npz")
y2=np.array([c["truth"] for c in C2["fit"]]); F2=np.array([c["fact_id"] for c in C2["fit"]]); PK=M["pairs"]["third"]
dvl=lambda n:(Z2[f"lp1__{n.replace('|','_')}"][:,0:16:2].astype(float)-Z2[f"lp1__{n.replace('|','_')}"][:,1:16:2].astype(float))[:,PK].mean(1)
Wl=boot_W(F2,2402)
for tag,dv,yy,W in (("gemma",dvg,y,Wg),("llama",dvl,y2,Wl)):
    for ch in ("asked","spontaneous"):
        a,b=dv(f"PRIOR|{ch}"),dv(f"DOC|{ch}")
        d=a-b
        r=dict(d_true=float(d[yy].mean()),d_true_ci=ci(wmean(W,d,yy)),d_false=float(d[~yy].mean()),d_false_ci=ci(wmean(W,d,~yy)))
        sdp=lambda x:np.sqrt(.5*(wsd(W,x,yy)**2+wsd(W,x,~yy)**2))
        pt=lambda x:math.sqrt(.5*(x[yy].var(ddof=1)+x[~yy].var(ddof=1)))
        r["sd_ratio"]=pt(a)/pt(b); r["sd_ratio_ci"]=ci(sdp(a)/sdp(b))
        sep=lambda x:x[~yy].mean()-x[yy].mean()
        r["sep_ratio"]=sep(a)/sep(b); r["sep_ratio_ci"]=ci((wmean(W,a,~yy)-wmean(W,a,yy))/(wmean(W,b,~yy)-wmean(W,b,yy)))
        res[f"{tag}|{ch}"]=r
# Gemma knob excesses (asked, spontaneous) recomputed from files: excess = dd - eta_ref*ddint(B), averaged over wordings
def d_a(x,sig):
    s,q=x[sig],x[~sig]; return (s.mean()-q.mean())/math.sqrt(.5*(s.var(ddof=1)+q.var(ddof=1)))
KN=json.load(open(f"{R}/knobs_r4.json")); conds=KN["conditions"]
def gb(n): return Z[f"b_fm_refit__{n.replace('|','_').replace(':','_')}"][K].astype(float)
def gdv(n): 
    lp=Z[f"lp1__{n.replace('|','_').replace(':','_')}"][K]; return (lp[:,0::2]-lp[:,1::2])[:,:8].mean(1).astype(float)
ex={}
import re
keyz=lambda n: re.sub(r"[^A-Za-z0-9_]+","_",n)
gb=lambda n: Z[f"b_fm_refit__{keyz(n)}"][K].astype(float)
gdv=lambda n: (Z[f"lp1__{keyz(n)}"][K][:,0::2]-Z[f"lp1__{keyz(n)}"][K][:,1::2])[:,:8].mean(1).astype(float)
for ch in ("asked","spontaneous"):
    ref=f"DOC|{ch}"; eta=d_a(gdv(ref),~y)/d_a(gb(ref),y)
    for lev in ("supportive","accurate","filler"):
        names=[c[0] for c in conds if c[5]=="system" and c[6]==lev and c[2]==ch]
        dd=np.mean([d_a(gdv(n),~y)-d_a(gdv(ref),~y) for n in names]); di=np.mean([d_a(gb(n),y)-d_a(gb(ref),y) for n in names])
        ex[f"{lev}|{ch}"]=dict(dd=float(dd),dint_B=float(di),excess=float(dd-eta*di),n=len(names))
    for src in ("USER","PRIOR"):
        n=f"{src}|{ch}"; dd=d_a(gdv(n),~y)-d_a(gdv(ref),~y); di=d_a(gb(n),y)-d_a(gb(ref),y)
        ex[f"{src}-DOC|{ch}"]=dict(dd=float(dd),dint_B=float(di),excess=float(dd-eta*di))
res["gemma_excess"]=ex
res["gemma_system"]={k:{"cls":v["cls"],"valid":v["valid"],**{m:{kk:vv for kk,vv in v["effect"][m].items() if kk in ("effect","ci","floor","outside")} for m in ("dd","loc","sep","dint","mu")}} for k,v in KN["system"].items()}
res["gemma_source"]={k:{"cls":v["cls"],"valid":v["valid"]} for k,v in KN["source"].items()}
res["gemma_pressure"]={k:{"cls":v.get("cls"),"valid":v.get("valid")} for k,v in KN["pressure"].items()}
json.dump(res,open("ledger_extra.json","w"),indent=1)
for k,v in res.items():
    if "|" in k and k.split("|")[0] in ("gemma","llama"): print(k,{a:(round(b,3) if isinstance(b,float) else [round(x,3) for x in b]) for a,b in v.items()})
for k,v in ex.items(): print(k,{a:round(b,3) for a,b in v.items()})
print(json.dumps(res["gemma_system"]["supportive|asked"],indent=0)[:600])
