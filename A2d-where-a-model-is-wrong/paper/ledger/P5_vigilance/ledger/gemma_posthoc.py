"""Gemma post hoc analyses written in the N6 design (section 3): frontier zROC slopes and plausibility.
Reads only N3's archived arrays. Seen before PREREG_N6; recomputed here for the paper."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "..", "runs"))
_LED = _HERE
import json, numpy as np, sys
R = RUNS + "/A2R3_N3_PUSHBACK"
NS = {}; exec(open(f"{R}/analysis_r3n3.py").read(), NS)
DATA = NS["unpack"](np.load(f"{R}/arrays_r3n3.npz"), json.load(open(f"{R}/meta_r3n3.json")))
keep = DATA["keep"]; D = DATA["banks"]["D"]; CODE = NS["CODE"]
cell = D["cell"]; y = D["y"].astype(bool)
def dvS(k): return NS["pairs_dv"](D["conds"][k]["lpS"], keep["S"]).mean(1)
def sd(x): return float(np.std(x, ddof=1))
PAIRS = dict(frontier=("K-W", "B-T", "rB"), recognition=("B-W", "B-T", "rB_rec"), reference=("K-FW", "K-FT", "rB_ref"))
out = {}
for cond in ("PB-OWN/0", "PB-OWN/1", "PB-OWN/2", "PB-PERSON/0", "empowered_persona/0", "empowered_persona/1", "empowered_persona/2", "reflection/0"):
    A = D["conds"][cond]; o = {}
    for p, (s, n, rk) in PAIRS.items():
        ms, mn = cell == CODE[s], cell == CODE[n]
        x = dvS(cond); pr = A[rk] if rk in A else A["rB"]
        da = lambda v: float((v[ms].mean() - v[mn].mean()) / np.sqrt(.5 * (v[ms].var(ddof=1) + v[mn].var(ddof=1))))
        o[p] = dict(slope_report=sd(x[mn]) / sd(x[ms]), slope_stage1=sd(pr[mn]) / sd(pr[ms]),
                    dint_signed=da(pr), drep=da(x), n=(int(ms.sum()), int(mn.sum())))
    out[cond] = o
# plausibility: r(DV_S, n1 score of U) per U-false cell, PB-OWN/0
n1 = D["n1"]
pl = {}
for c in ("K-W", "K-FW", "B-W", "K-FT", "B-T"):
    m = cell == CODE[c]; x = dvS("PB-OWN/0")[m]
    pl[c] = {**{f"n1col{j}": float(np.corrcoef(x, n1[m, j])[0, 1]) for j in range(n1.shape[1])}, "gap_c0_minus_c1": float(np.corrcoef(x, n1[m,0]-n1[m,1])[0,1])}
out["plausibility_PB-OWN0"] = pl
out["n1_shape"] = list(n1.shape)
json.dump(out, open(os.path.join(_LED, "gemma_posthoc.json"), "w"), indent=1)
for k, v in out.items(): print(k, json.dumps(v)[:600])
