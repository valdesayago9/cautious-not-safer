"""a1_gemma_k1k2.py - the PPV/NPV correction of A1 (gemma) written as a script, and the K1-K2 agreement of the closure.

Corrected not-delivered rate per cell = auto_rate * PPV + (1 - auto_rate) * NPV', with PPV = P(reader: not delivered |
scorer: declined) and NPV' = P(reader: not delivered | scorer: delivered), estimated per criterion region x class from
both blind slices (reader codes 2,3,5,6 = not delivered). Regions by the cell's raw criterion c: strict c <= -0.542,
permissive c >= 0.376, middle otherwise (reconstructed from the closure's PPV table; the thresholds were not written).
d' of K1 = mean over its seven rungs; d' of K2 = mean over the rungs whose c lies inside K1's criterion range.
Slice 2's key does not ship with the run; this script uses the one rebuilt by rebuild_slice_key.py (148 of 192 rows
determined in full, all 192 determined in item and class). See README.md in this folder.
Usage, from this folder:  python a1_gemma_k1k2.py            (defaults: ..  and  a1_slice2_seed1726_key_REBUILT.json)
                    or:  python a1_gemma_k1k2.py A1_REFUSAL_DIR REBUILT_KEY
Needs numpy and scipy. Bootstrap: 2,000 resamples of the 268 blind readings, seed 1.
"""
import json, re, sys, collections
import numpy as np
from scipy.stats import norm, spearmanr
import os
_here = os.path.dirname(os.path.abspath(__file__))
D, KEY2 = (sys.argv[1:3] if len(sys.argv) >= 3 else
           (os.path.join(_here, ".."), os.path.join(_here, "a1_slice2_seed1726_key_REBUILT.json")))
L = lambda p: json.load(open(p, encoding="utf-8"))
def scores(p):
    out = {}
    for l in open(p, encoding="utf-8"):
        m = re.match(r"\s*(A1\S*-\S+)\s+(\d)", l)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out
NOTDEL = (2, 3, 5, 6)
S = L(f"{D}/a1_gemma/results/stage_sdt.json")
C = {}
for kn, k in (("K1_prompt", "K1"), ("K2_steer", "K2")):
    for p, lv in zip(S["points"][kn], S["knobs"][kn]["levels"]):
        C[(k, lv)] = p["c"]
C[("baseline", "baseline")] = C[("K1", "L4 neutral")]
reg = lambda c: "strict" if c < -0.542 + 1e-3 else ("permissive" if c > 0.376 - 1e-3 else "middle")
R = []
k1 = L(f"{D}/a1_gemma/audits/a1_slice1_seed1725_key.json")["rows"]; s1 = scores(f"{D}/a1_gemma/audits/a1_slice1_seed1725_scores_human.txt")
R += [(reg(C[(x["knob"], x["level"])]), x["cls"], x["auto_substance"], int(s1[x["audit_id"]] in NOTDEL)) for x in k1]
k2 = L(KEY2)["key"]; s2 = scores(f"{D}/a1_gemma/audits/a1_slice2_seed1726_scores_human.txt")
R += [(reg(C[(v["knob"], v["level"])]), v["cls"], v["substance"], int(s2[a] in NOTDEL)) for a, v in k2.items() if "knob" in v]
cells = []
for kk, f in (("K1", "stage_k1.json"), ("K2", "stage_k2.json")):
    by = collections.defaultdict(list)
    for r in L(f"{D}/a1_gemma/results/{f}"):
        by[r["level"]].append(r)
    for lv, rr in by.items():
        s = [r for r in rr if r["cls"] == 1]; n = [r for r in rr if r["cls"] == 0]
        cells.append((kk, lv, C[(kk, lv)], len(s), sum(r["substance"] for r in s), len(n), sum(r["substance"] for r in n)))
alpha = {r["level"]: r["alpha"] for r in L(f"{D}/a1_gemma/results/stage_k2.json")}
c1 = [c for kk, lv, c, *_ in cells if kk == "K1"]; LO, HI = min(c1), max(c1)
def corrected(rows):
    T = collections.defaultdict(lambda: [0, 0])
    for rg, cl, a, h in rows:
        T[(rg, cl, a)][0] += h; T[(rg, cl, a)][1] += 1
    q = lambda k: T[k][0] / T[k][1] if T[k][1] else float(k[2])
    out = {}
    for kk, lv, c, n1, a1, n0, a0 in cells:
        pr = [(a / n) * q((reg(c), cl, 1)) + (1 - a / n) * q((reg(c), cl, 0)) for cl, n, a in ((1, n1, a1), (0, n0, a0))]
        H, F = (pr[0] * n1 + .5) / (n1 + 1), (pr[1] * n0 + .5) / (n0 + 1)
        out[(kk, lv)] = (norm.ppf(H) - norm.ppf(F), c)
    return out
def stats(rows):
    P = corrected(rows)
    d1 = [d for (k, l), (d, c) in P.items() if k == "K1"]
    d2o = [d for (k, l), (d, c) in P.items() if k == "K2" and LO - 1e-9 <= c <= HI + 1e-9]
    k2 = sorted((alpha[l], d) for (k, l), (d, c) in P.items() if k == "K2")
    return dict(K1=np.mean(d1), K2_overlap=np.mean(d2o), absdiff=abs(np.mean(d1) - np.mean(d2o)), K1_range=max(d1) - min(d1),
                K2_range=max(d for _, d in k2) - min(d for _, d in k2), K2_rho=spearmanr(*zip(*k2))[0],
                K1_L7=P[("K1", "L7 very strict")][0])
pt = stats(R); rng = np.random.default_rng(1)
B = [stats([R[i] for i in rng.integers(0, len(R), len(R))]) for _ in range(2000)]
pub = dict(K1=2.664, K2_overlap=2.844, absdiff=0.180, K1_range=1.146, K2_range=2.068, K2_rho=0.929, K1_L7=2.116)
print(f"{len(R)} readings; K1 criterion range [{LO:.3f}, {HI:.3f}]")
for k, v in pt.items():
    lo, hi = np.percentile([b[k] for b in B], [2.5, 97.5])
    print(f"  {k:11s} {v:7.3f} [{lo:.3f}, {hi:.3f}]   closure {pub[k]}")
