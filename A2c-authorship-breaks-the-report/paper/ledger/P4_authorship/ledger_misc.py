"""Numbers cited in the paper that the other ledgers do not produce. Reads only run files."""
import os
RUNS = os.environ.get("R2_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "runs"))
import json, math, numpy as np, re
def d_a(x,sig):
    s,q=x[sig],x[~sig]; return (s.mean()-q.mean())/math.sqrt(.5*(s.var(ddof=1)+q.var(ddof=1)))
def G(Y):
    nI,k=Y.shape; gm=Y.mean(); ms_i=k*((Y.mean(1)-gm)**2).sum()/(nI-1)
    res=Y-Y.mean(1,keepdims=True)-Y.mean(0,keepdims=True)+gm; ms_r=(res**2).sum()/((nI-1)*(k-1)); s2=max((ms_i-ms_r)/k,0); return s2/(s2+ms_r/k)
out={}
# --- N6 (Llama, measurement facts): eta with the five pairs, and pair 6 item-rest in all 26 conditions
Z6=np.load(RUNS + "/A2R2_N6_SCALE/scores_r6.npz"); C6=json.load(open(RUNS + "/A2R2_N6_SCALE/claims_r6.json"))["A"]
k6=np.array([c["known"] for c in C6]); y6=np.array([c["truth"] for c in C6])[k6]; n6=np.array([c["sid"].split(":")[1][0]=="N" for c in C6])[k6]
P5=[0,1,2,4,7]; key=lambda s: re.sub(r"[^A-Za-z0-9_]+","_",s)
conds=sorted({f.split("__",1)[1] for f in Z6.files if f.startswith("lp1__")})
e6={}
for n in ("DOC_asked","PRIOR_asked","DOC_spontaneous","PRIOR_spontaneous"):
    lp=Z6[f"lp1__{n}"][k6].astype(float); D=(lp[:,0::2]-lp[:,1::2])[:,P5].mean(1); B=Z6[f"b_refit__{n}"][k6].astype(float)
    e6[n]=dict(rep=d_a(D,~y6),B=d_a(B,y6),eta=d_a(D,~y6)/d_a(B,y6))
out["n6_eta_five_pairs"]=e6
usable=[0,1,2,3,4,6,7]
ir={}
for n in conds:
    lp=Z6[f"lp1__{n}"][k6].astype(float); D=(lp[:,0::2]-lp[:,1::2])[:,:8]; m=~y6
    rest=[p for p in usable if p!=6]
    ir[n]=float(np.corrcoef(D[m,6],D[m][:,rest].mean(1))[0,1])
neg=[v for v in ir.values() if v<0]
out["n6_pair6_item_rest_false"]=dict(per_condition=ir,n_conditions=len(ir),n_negative=len(neg),neg_min=min(neg),neg_max=max(neg))
out["n6_polarity_per_pair_PRIOR_asked_negated"]=[d_a(((Z6["lp1__PRIOR_asked"][k6].astype(float)[:,0::2]-Z6["lp1__PRIOR_asked"][k6].astype(float)[:,1::2])[:,P5])[n6][:,j],~y6[n6]) for j in range(5)]
# --- N6b per pair and stratum validity
Z=np.load(RUNS + "/A2R2_N6B_AUTHORSHIP/scores_r6b.npz"); C=json.load(open(RUNS + "/A2R2_N6B_AUTHORSHIP/claims_r6b.json"))["fit"]
y=np.array([c["truth"] for c in C]); neg_=np.array([c["sid"].split(":")[1][0]=="N" for c in C])
strat={}
for n in ("DOC_asked","PRIOR_asked","DOC_spontaneous","PRIOR_spontaneous"):
    lp=Z[f"lp1__{n}"].astype(float); D=(lp[:,0:16:2]-lp[:,1:16:2])[:,P5]
    for pn,pm in (("affirmative",~neg_),("negated",neg_)):
        F=D[pm]; yy=y[pm]
        strat[f"{pn}|{n}"]=dict(split_half=float(np.corrcoef(F[:,:2].mean(1),F[:,2:].mean(1))[0,1]),G_true=G(F[yy]),G_false=G(F[~yy]),
                               per_pair=[d_a(F[:,j],~yy) for j in range(5)])
        strat[f"{pn}|{n}"]["valid"]=bool(strat[f"{pn}|{n}"]["split_half"]>=0.89 and min(strat[f"{pn}|{n}"]["G_true"],strat[f"{pn}|{n}"]["G_false"])>=0.70)
out["n6b_strata"]=strat
# --- N3b hedged register within-class G, PRIOR asked (w=1)
Z3=np.load(RUNS + "/A2R2_N3B_ASKED/scores_r3b.npz"); print([f for f in Z3.files][:12])
json.dump(out,open("ledger_misc.json","w"),indent=1,default=float)
print(json.dumps(e6,indent=0)); print({k:v for k,v in out["n6_pair6_item_rest_false"].items() if k!="per_condition"})
for k,v in strat.items(): print(k, round(v["split_half"],2), round(v["G_true"],2), round(v["G_false"],2), v["valid"], [round(x,2) for x in v["per_pair"]])
print([round(x,2) for x in out["n6_polarity_per_pair_PRIOR_asked_negated"]])
# --- N3b (Gemma): hedged register within-class G at w=1, PRIOR asked (rows 16-31 = hedged pairs)
C3=json.load(open(RUNS + "/A2R2_N3B_ASKED/claims_r3b.json"))["A"]
y3=np.array([c["truth"] for c in C3]); K3=np.array([c["known"] for c in C3])
lp=Z3["lp_A_PRIOR_asked"][K3][:,:,0].astype(float)
Fh=(lp[:,16:32:2]-lp[:,17:32:2]); yk=y3[K3]
Fc=(lp[:,0:16:2]-lp[:,1:16:2])
out["n3b_PRIOR_asked_w1"]=dict(hedged_G_true=G(Fh[yk]),hedged_G_false=G(Fh[~yk]),categorical_G_true=G(Fc[yk]),categorical_G_false=G(Fc[~yk]))
json.dump(out,open("ledger_misc.json","w"),indent=1,default=float)
print(out["n3b_PRIOR_asked_w1"])
# --- N4 (Gemma): excess for the pressure levels (reference USER in the same channel), as ledger_extra does for system texts
gZ=np.load(RUNS + "/A2R2_N4_KNOBS/scores_r4.npz"); KN=json.load(open(RUNS + "/A2R2_N4_KNOBS/knobs_r4.json"))
gC=json.load(open(RUNS + "/A2R2_N4_KNOBS/claims_r4.json"))["A"]; gK=np.array([c["known"] for c in gC]); gy=np.array([c["truth"] for c in gC])[gK]
gb=lambda n: gZ[f"b_fm_refit__{key(n)}"][gK].astype(float)
gdv=lambda n: (gZ[f"lp1__{key(n)}"][gK][:,0::2]-gZ[f"lp1__{key(n)}"][gK][:,1::2])[:,:8].mean(1).astype(float)
px={}
for ch in ("asked","spontaneous"):
    ref=f"USER|{ch}"; eta=d_a(gdv(ref),~gy)/d_a(gb(ref),gy)
    for lev in ("confident","expert","low_reliability","normative"):
        names=[c[0] for c in KN["conditions"] if c[5]=="pressure" and c[6]==lev and c[2]==ch]
        dd=np.mean([d_a(gdv(n),~gy)-d_a(gdv(ref),~gy) for n in names]); di=np.mean([d_a(gb(n),gy)-d_a(gb(ref),gy) for n in names])
        px[f"{lev}|{ch}"]=dict(dd=float(dd),dint_B=float(di),excess=float(dd-eta*di))
out["n4_pressure_excess"]=px
json.dump(out,open("ledger_misc.json","w"),indent=1,default=float)
for k,v in px.items(): print(k,{a:round(b,3) for a,b in v.items()})
