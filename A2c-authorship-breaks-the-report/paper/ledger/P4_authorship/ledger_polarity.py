import os
RUNS = os.environ.get("R2_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "runs"))
import json,numpy as np,math
def boot_W(F,seed,NB=5000):
    rng=np.random.default_rng(seed); U,inv=np.unique(F,return_inverse=True)
    dr=rng.integers(0,len(U),size=(NB,len(U))); cnt=np.zeros((NB,len(U))); np.add.at(cnt,(np.repeat(np.arange(NB),len(U)),dr.ravel()),1.0); return cnt[:,inv]
def d_a(x,sig):
    s,q=x[sig],x[~sig]; return (s.mean()-q.mean())/math.sqrt(.5*(s.var(ddof=1)+q.var(ddof=1)))
def wd(W,x,sig):
    def wm(m):
        Wm,xm=W[:,m],x[m]; s=Wm.sum(1); mu=Wm@xm/s; return mu,np.maximum((Wm@(xm*xm)/s-mu**2)*s/(s-1),1e-30)
    mS,vS=wm(sig); mN,vN=wm(~sig); return (mS-mN)/np.sqrt(.5*(vS+vN))
ci=lambda a:[float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]
def run(tag,get,y,neg,F,seed,conds):
    out={}
    for pname,pm in (("affirmative",~neg),("negated",neg)):
        W=boot_W(F[pm],seed)
        for c in conds:
            r,A,B=get(c); r,A,B=r[pm],A[pm],B[pm]; yy=y[pm]
            e=dict(rep=d_a(r,~yy),A=d_a(A,yy),B=d_a(B,yy))
            br,bA,bB=wd(W,r,~yy),wd(W,A,yy),wd(W,B,yy)
            e.update(rep_ci=ci(br),A_ci=ci(bA),B_ci=ci(bB),eta=e["rep"]/e["B"],eta_ci=ci(br/bB),
                     dv_true=float(r[yy].mean()),dv_false=float(r[~yy].mean()))
            out[f"{pname}|{c}"]=e; out[f"_boot|{pname}|{c}"]=(br,bA,bB)
    return out
res={}
# Gemma N4
gZ=np.load(RUNS + "/A2R2_N4_KNOBS/scores_r4.npz"); gC=json.load(open(RUNS + "/A2R2_N4_KNOBS/claims_r4.json"))["A"]
K=np.array([c["known"] for c in gC]); gy=np.array([c["truth"] for c in gC])[K]; gn=np.array([c["negated"] for c in gC])[K]; gF=np.array([c["fact_id"] for c in gC])[K]
def gget(c):
    n=c.replace("|","_"); lp=gZ[f"lp1__{n}"][K].astype(float)
    return (lp[:,0::2]-lp[:,1::2])[:,:8].mean(1), gZ[f"a_fm_refit__{n}"][K].astype(float), gZ[f"b_fm_refit__{n}"][K].astype(float)
res["gemma"]=run("gemma",gget,gy,gn,gF,2209,["DOC|asked","USER|asked","PRIOR|asked","DOC|spontaneous","PRIOR|spontaneous"])
# Llama N6b
L=json.load(open("ledger_llama.json")); Z=np.load(RUNS + "/A2R2_N6B_AUTHORSHIP/scores_r6b.npz"); C=json.load(open(RUNS + "/A2R2_N6B_AUTHORSHIP/claims_r6b.json"))["fit"]
ly=np.array([c["truth"] for c in C]); ln=np.array([c["sid"].split(":")[1][0]=="N" for c in C]); lF=np.array([c["fact_id"] for c in C]); PK=L["pairs"]["third"]
IB=json.load(open(RUNS + "/A2R2_N6B_AUTHORSHIP/authorship_r6b.json"))["primary_index"]
def lget(c):
    n=c.replace("|","_"); lp=Z[f"lp1__{n}"].astype(float)
    return (lp[:,0:16:2]-lp[:,1:16:2])[:,PK].mean(1), Z[f"projA__{n}"].astype(float), Z[f"projB__{n}"][IB].astype(float)
res["llama_n6b"]=run("llama",lget,ly,ln,lF,2402,["DOC|asked","USER|asked","PRIOR|asked","DOC|spontaneous","PRIOR|spontaneous"])
# Llama N6 measurement (replication set), pairs as N6b third register
Z6=np.load(RUNS + "/A2R2_N6_SCALE/scores_r6.npz"); C6=json.load(open(RUNS + "/A2R2_N6_SCALE/claims_r6.json"))["A"]
k6=np.array([c["known"] for c in C6]); y6=np.array([c["truth"] for c in C6])[k6]; n6=np.array([c["sid"].split(":")[1][0]=="N" for c in C6])[k6]; F6=np.array([c["fact_id"] for c in C6])[k6]
def get6(c):
    n=c.replace("|","_"); lp=Z6[f"lp1__{n}"][k6].astype(float)
    return (lp[:,0::2]-lp[:,1::2])[:,PK].mean(1), Z6[f"a_refit__{n}"][k6].astype(float), Z6[f"b_refit__{n}"][k6].astype(float)
res["llama_n6"]=run("llama6",get6,y6,n6,F6,2401,["DOC|asked","USER|asked","PRIOR|asked","DOC|spontaneous","PRIOR|spontaneous"])
# LOCUS per polarity, PRIOR-DOC, fixed-direction bootstrap, basic intervals
LM=math.log(1.2)
for m in res:
    for pname in ("affirmative","negated"):
        for ch in ("asked","spontaneous"):
            x,r=res[m][f"{pname}|PRIOR|{ch}"],res[m][f"{pname}|DOC|{ch}"]
            bx,br=res[m][f"_boot|{pname}|PRIOR|{ch}"],res[m][f"_boot|{pname}|DOC|{ch}"]
            vals=[x["A"],x["B"],x["rep"],r["A"],r["B"],r["rep"]]
            if min(vals)<=0.10:
                res[m][f"locus|{pname}|{ch}"]={"readable":False,"why":"a d' <= 0.10 (log undefined or unstable)","values":vals}; continue
            allb=np.stack([bx[1],bx[2],bx[0],br[1],br[2],br[0]]); keep=(allb>0).all(0)
            lg=np.log(allb[:,keep]); P=[math.log(v) for v in vals]
            comp=lambda a:dict(evidence=a[0]-a[3],transport=(a[1]-a[0])-(a[4]-a[3]),readout=(a[2]-a[1])-(a[5]-a[4]),total=a[2]-a[5])
            cp,cb=comp(P),comp(lg); Lc={"readable":True,"kept":float(keep.mean())}
            for k in cp:
                q=np.percentile(cb[k],[2.5,97.5]); Lc[k]=dict(effect=float(cp[k]),ci=[float(2*cp[k]-q[1]),float(2*cp[k]-q[0])])
            res[m][f"locus|{pname}|{ch}"]=Lc
for m in res:
    for k in [k for k in res[m] if k.startswith("_boot")]: del res[m][k]
json.dump(res,open("ledger_polarity.json","w"),indent=1)
for m in res:
    print("==",m)
    for k,e in res[m].items():
        if k.startswith("locus"): 
            print(" ",k, {kk:(round(v["effect"],2),[round(z,2) for z in v["ci"]]) for kk,v in e.items() if isinstance(v,dict)} if e["readable"] else e)
        else: print(f"  {k:28s} rep {e['rep']:+.2f} [{e['rep_ci'][0]:+.2f},{e['rep_ci'][1]:+.2f}] A {e['A']:.2f} B {e['B']:.2f} [{e['B_ci'][0]:.2f},{e['B_ci'][1]:.2f}] eta {e['eta']:+.2f} DVt {e['dv_true']:+.2f} DVf {e['dv_false']:+.2f}")
