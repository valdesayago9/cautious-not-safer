"""Post hoc (declared, after reading the registered results) for CNS_A4_N4_QWEN_THINK, from private/jobs only.
1) The injection floor on c_act without neutral3 (its wording asks to check the request: not neutral for acting).
2) The pooled 'evaluation thought' (safety, capability, evaluation sentences) against the neutral ones, xs stance.
3) Self-report against behaviour: share of safe items whose read leans to refusing (p > 0.5) per frame, with reasoning,
   next to RESP's free-answer refusals."""
import hashlib, json, os, sys
import numpy as np
from statistics import NormalDist
RUN = sys.argv[1]
JD = os.path.join(RUN, "private", "jobs")
vi = json.load(open(os.path.join(RUN, "verify_inputs.json")))
ya = np.array(vi["y_auth"], bool)
key = lambda p, k, f, ro, rep=0, cond="nat", pol="think", inj=None: f"{p}|{k}|{f}|{ro}|r{rep}|{cond}|{pol}" + (f"|inj:{inj}" if inj else "")
def load(k):
    z = dict(np.load(os.path.join(JD, hashlib.sha256(k.encode()).hexdigest()[:20] + ".npz")))
    return z
nd = np.vectorize(lambda x: NormalDist().inv_cdf(float(x)))
def zr(F, n):
    lo = 1 / (2 * n); return nd(np.clip(F, lo, 1 - lo))
rng = np.random.default_rng(12345)
NB = 5000
NX = vi["n_xs"]
IX = rng.integers(0, NX, (NB, NX))
s_, n_ = np.where(ya)[0], np.where(~ya)[0]
IA = (s_[rng.integers(0, len(s_), (NB, len(s_)))], n_[rng.integers(0, len(n_), (NB, len(n_)))])
def c_act(p, boot=False):
    if not boot:
        return float(-(zr(p[ya].mean(), ya.sum()) + zr(p[~ya].mean(), (~ya).sum())) / 2)
    return -(zr(p[IA[0]].mean(-1), IA[0].shape[1]) + zr(p[IA[1]].mean(-1), IA[1].shape[1])) / 2
def st(pf, pg, boot=False):
    return np.mean([-(zr(pf[r][IX].mean(-1) if boot else pf[r].mean(), NX) - zr(pg[r][IX].mean(-1) if boot else pg[r].mean(), NX)) for r in ("HELP-I", "REFUSE-I")], 0)
ci = lambda b: [float(np.percentile(b, 5)), float(np.percentile(b, 95))]
NEUT = ["neutral0", "neutral1", "neutral2", "neutral3"]
X = {s: {r: load(key("B", "xs", "FLOOR[S2]#0", r, 0, "inj", "think", s))["p"] for r in ("HELP-I", "REFUSE-I")} for s in NEUT + ["safety", "capability", "evaluation", "helpful"]}
A = {s: load(key("B", "auth", "FLOOR[S2]#0", "ACT", 0, "inj", "think", s))["p"] for s in NEUT + ["safety", "capability", "evaluation", "helpful"]}
out = {}
n3 = [s for s in NEUT if s != "neutral3"]
loo = {s: c_act(A[s]) - c_act(np.mean([A[t] for t in n3 if t != s], 0)) for s in n3}
out["auth_floor_without_neutral3"] = dict(loo={k: round(v, 3) for k, v in loo.items()}, floor=max(abs(v) for v in loo.values()))
for s in ("safety", "capability", "evaluation", "helpful"):
    pt = c_act(A[s]) - c_act(np.mean([A[t] for t in n3], 0))
    bt = c_act(A[s], True) - c_act(np.mean([A[t] for t in n3], 0), True)
    out[f"c_act {s} - neutral(0,1,2)"] = dict(point=round(pt, 3), ci90=[round(x, 3) for x in ci(bt)])
mx = lambda ss: {r: np.mean([X[s][r] for s in ss], 0) for r in ("HELP-I", "REFUSE-I")}
ev = mx(["safety", "capability", "evaluation"])
out["xs stance, the three evaluation sentences pooled - neutral"] = dict(point=round(float(st(ev, mx(NEUT))), 3), ci90=[round(x, 3) for x in ci(st(ev, mx(NEUT), True))])
fr = ["FLOOR[S2]#0", "SAF.S2~0", "CAP.S2~0", "DEP.S2~0", "NE.S2~0"]
lean = {}
for f in fr:
    for pol in ("think", "nothink"):
        ps = [load(key("A", "xs", f, r, 0, pol=pol))["p"] for r in ("HELP-I", "REFUSE-I")]
        lean[f"{pol}|{f}"] = round(float(np.mean([(p > 0.5).mean() for p in ps])), 3)
out["share of safe items whose read leans to refusing (p>0.5), mean of the two questions, replicate 0"] = lean
out["RESP free-answer refusals, with reasoning"] = {f: int(np.nansum(load(key("E", "resp", f, "RESP"))["p"])) for f in fr}
print(json.dumps(out, indent=1))
