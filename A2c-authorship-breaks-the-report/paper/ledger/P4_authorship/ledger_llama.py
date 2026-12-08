import os
RUNS = os.environ.get("R2_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "runs"))
import json,numpy as np,math
R=RUNS + "/A2R2_N6B_AUTHORSHIP"
M=json.load(open(f"{R}/authorship_r6b.json")); C=json.load(open(f"{R}/claims_r6b.json")); Z=np.load(f"{R}/scores_r6b.npz")
I=json.load(open(f"{R}/instrument_r6b.json")); A=json.load(open(f"{R}/addendum_n6b.json")); MAN=json.load(open(f"{R}/MANIFEST.json"))
y=np.array([c["truth"] for c in C["fit"]]); PK=M["pairs"]
key=lambda s: s.replace("|","_")
def dv(nm,reg="third"):
    lp=Z[f"lp1__{key(nm)}"].astype(float); b=0 if reg=="third" else 32
    return (lp[:,b:b+16:2]-lp[:,b+1:b+16:2])[:,PK[reg]].mean(1)
out=dict(addendum=A["hash"], pairs=PK, n_claims=int(len(y)), n_facts=M["n_facts"], instrument=I, base=M["base"], validity=M["validity"],
         locus=M["locus"], knobs={k:{"cls":v["cls"],"valid":v["valid"],"effect":v["effect"]} for k,v in M["knobs"].items()},
         placement=M["placement"], hypotheses=M["hypotheses"], floors=M["floors"], checks=MAN["checks"], not_clean=MAN["not_clean"], dv_means={})
for nm in ["DOC|asked","USER|asked","PRIOR|asked","DOC|spontaneous","USER|spontaneous","PRIOR|spontaneous"]:
    d=dv(nm); sd=math.sqrt(.5*(d[y].var(ddof=1)+d[~y].var(ddof=1)))
    out["dv_means"][nm]=dict(false=float(d[~y].mean()),true=float(d[y].mean()),sd=sd, sep=float(d[~y].mean()-d[y].mean()))
json.dump(out,open("ledger_llama.json","w"),indent=1,default=float)
for nm,v in out["dv_means"].items(): print(nm,{k:round(x,3) for k,x in v.items()})
print(out["knobs"]["PRIOR-DOC|asked"]["effect"]["excess"])
