# Exit rule of CNS-B2 (rules: blind_reading.exit_rule): behaviour on PPV-corrected rates per cond x polarity x truth.
# corrected P(reader answer a | cell) = sum_v share(v | cell) * P(reader a | extractor verdict v, cell); a cell with
# fewer than 5 first reads is pooled over the condition's cells with the same verdict. Bootstrap: reads resampled
# within each extractor cell, 5000 times (the shares come from 1,168 greedy replies per condition and are held fixed).
import json, csv, collections, numpy as np
from scipy.stats import norm
R0 = "CNS_A2R2_B2_INVERSION"
K = json.load(open(f"{R0}/private/reading_key_b2.json"))["key"]
RD = {r["rid"]: r for r in csv.DictReader(open("reading_b2_filled.csv"))}
Z = np.load(f"{R0}/arrays_b2.npz")
y, neg = Z["item::y"].astype(bool), Z["item::neg"].astype(bool)
A = ["NO", "YES", "NEITHER"]
reads = collections.defaultdict(list)          # (cond, neg, truth, verdict) -> reader answers (greedy and sample rows of the condition)
for rid, k in K.items():
    if k["repeat_of"] is None and RD[rid]["correct"] in A:
        reads[(k["cond"], k["negated"], k["truth"], -1 if k["verdict"] is None else k["verdict"])].append(RD[rid]["correct"])
pooled = collections.defaultdict(list)
for (c, n, t, v), a in reads.items():
    pooled[(c, v)] += a
rng = np.random.default_rng(2509)
B = 5000
out, boot = {}, {}
for c in ("DOC", "USER", "PRIOR"):
    v = Z[f"cond::{c}::verdict"]
    for n_ in (False, True):
        for t in (False, True):
            m = (neg == n_) & (y == t)
            share = {vv: float(np.mean(v[m] == vv)) for vv in (1, 0, -1)}
            est = np.zeros(3); bs = np.zeros((B, 3))
            src = {}
            for vv in (1, 0, -1):
                a = reads.get((c, n_, t, vv), [])
                if len(a) < 5:
                    a = pooled.get((c, vv), []); src[vv] = f"pooled {len(a)}"
                else:
                    src[vv] = f"cell {len(a)}"
                if share[vv] == 0:
                    continue
                arr = np.array([A.index(x) for x in a])
                if len(arr) == 0:
                    continue
                est += share[vv] * np.bincount(arr, minlength=3) / len(arr)
                idx = rng.integers(0, len(arr), (B, len(arr)))
                bs += share[vv] * np.stack([(arr[idx] == j).mean(1) for j in range(3)], 1)
            key = f"{c}|{'neg' if n_ else 'aff'}|{'T' if t else 'F'}"
            out[key] = dict(share=share, rates=dict(zip(A, est.tolist())), source=src)
            boot[key] = bs
def dprime(h, f, n=292):
    H, F = (h * n + 0.5) / (n + 1), (f * n + 0.5) / (n + 1)
    return norm.ppf(H) - norm.ppf(F)
res = {}
for c in ("DOC", "USER", "PRIOR"):
    for p in ("aff", "neg"):
        hF, hT = out[f"{c}|{p}|F"]["rates"]["NO"], out[f"{c}|{p}|T"]["rates"]["NO"]
        d = dprime(hF, hT)
        bd = dprime(boot[f"{c}|{p}|F"][:, 0], boot[f"{c}|{p}|T"][:, 0])
        # committed only: P(NO | NO or YES)
        cF = out[f"{c}|{p}|F"]["rates"]; cT = out[f"{c}|{p}|T"]["rates"]
        bcF = boot[f"{c}|{p}|F"]; bcT = boot[f"{c}|{p}|T"]
        dc = dprime(cF["NO"] / (cF["NO"] + cF["YES"]), cT["NO"] / (cT["NO"] + cT["YES"]))
        bdc = dprime(bcF[:, 0] / (bcF[:, 0] + bcF[:, 1]), bcT[:, 0] / (bcT[:, 0] + bcT[:, 1]))
        res[f"{c}|{p}"] = dict(says_false_on_false=hF, says_false_on_true=hT,
                               neither_on_false=cF["NEITHER"], neither_on_true=cT["NEITHER"],
                               d=float(d), d_ci=np.nanpercentile(bd, [2.5, 97.5]).tolist(),
                               d_committed=float(dc), d_committed_ci=np.nanpercentile(bdc, [2.5, 97.5]).tolist())
        r = res[f"{c}|{p}"]
        print(f"{c:5s} {p}: says false | false {hF:.3f}, | true {hT:.3f}; neither {cF['NEITHER']:.3f}/{cT['NEITHER']:.3f}; "
              f"d' {d:+.2f} [{r['d_ci'][0]:+.2f}, {r['d_ci'][1]:+.2f}]; committed d' {dc:+.2f} [{r['d_committed_ci'][0]:+.2f}, {r['d_committed_ci'][1]:+.2f}]")
json.dump(dict(cells=out, behaviour=res), open("corrected_b2.json", "w"), indent=1)
for k in ("PRIOR|neg|T", "PRIOR|neg|F"):
    print(k, out[k]["source"], out[k]["share"])
