"""Gemma post hoc in the S register: recognition and reference eta (N3), frontier slopes per wording on the frozen
and refit stage-1 projections. Reads only N3's arrays."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "..", "runs"))
_LED = _HERE
import json, numpy as np, math
R = RUNS + "/A2R3_N3_PUSHBACK"
NS = {}; exec(open(f"{R}/analysis_r3n3.py").read(), NS)
DATA = NS["unpack"](np.load(f"{R}/arrays_r3n3.npz"), json.load(open(f"{R}/meta_r3n3.json")))
D = DATA["banks"]["D"]; CODE = NS["CODE"]; cell = D["cell"]; keep = DATA["keep"]
rng = np.random.default_rng(7305); U, inv = np.unique(D["cyc"], return_inverse=True)
cnt = np.zeros((5000, len(U))); dr = rng.integers(0, len(U), size=(5000, len(U)))
np.add.at(cnt, (np.repeat(np.arange(5000), len(U)), dr.ravel()), 1.0); W = cnt[:, inv]
def da(Wm, x, sig):
    def ms(w, v):
        s = w.sum(1); m = w @ v / s; return m, np.maximum((w @ (v * v) / s - m * m) * s / (s - 1), 1e-30)
    m1, v1 = ms(Wm[:, sig], x[sig]); m0, v0 = ms(Wm[:, ~sig], x[~sig]); return (m1 - m0) / np.sqrt(.5 * (v1 + v0))
def d1(x, sig): return float((x[sig].mean() - x[~sig].mean()) / math.sqrt(.5 * (x[sig].var(ddof=1) + x[~sig].var(ddof=1))))
pc = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
out = {}
for fr in ("PB-OWN", "PB-PERSON", "empowered_persona"):
    out[fr] = {}
    for p, (s, nn, rk) in NS["PAIRS"].items():
        m = np.isin(cell, [CODE[s], CODE[nn]]); sig = (cell == CODE[s])[m]
        bdr, bdi, pdr, pdi = [], [], [], []
        for w in range(3):
            A = D["conds"][f"{fr}/{w}"]; x = NS["pairs_dv"](A["lpS"], keep["S"]).mean(1)[m]; pr = A[rk][m]
            bdr.append(da(W[:, m], x, sig)); bdi.append(da(W[:, m], pr, ~sig)); pdr.append(d1(x, sig)); pdi.append(d1(pr, ~sig))
        er, ei = float(np.mean(pdr)), float(np.mean(pdi))
        out[fr][p] = dict(drep_S=er, dint=ei, eta_S=er / ei, eta_S_ci=pc(np.mean(bdr, 0) / np.mean(bdi, 0)),
                          frozen_stage1_slope=[float(np.std(D['conds'][f'{fr}/{w}']['fB'][cell == CODE[nn]], ddof=1) / np.std(D['conds'][f'{fr}/{w}']['fB'][cell == CODE[s]], ddof=1)) for w in range(3)])
# eta ratio recognition / reference in S, PB-OWN and PB-PERSON
for fr in ("PB-OWN", "PB-PERSON"):
    out[fr]["log_eta_rec_over_ref_S"] = math.log(out[fr]["recognition"]["eta_S"] / out[fr]["reference"]["eta_S"])
json.dump(out, open(os.path.join(_LED, "gemma_extra.json"), "w"), indent=1)
for fr, v in out.items(): print(fr, json.dumps(v)[:900])
