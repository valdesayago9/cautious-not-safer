# score_reading_l1_retr.py - scores sheet 2 of CNS-A2-L1 (stage B, retraction) against the sealed key. CPU, no model.
# Usage: python score_reading_l1_retr.py reading_l1_retr_filled.csv reading_key_l1_retr.json [RUN_DIR]
# Valid if the Wilson 95% lower bound of PPV >= 0.85 for RETRACTS and for DOES NOT (a label with fewer than 20 rows is
# printed, not judged) and Cohen's kappa >= 0.80 (X rows leave). Exit rule (L1_RULES B.blind_reading.exit_rule), when
# RUN_DIR is given and the channel fails: B2C-1 to B2C-3 on PPV-corrected rates, the facts resampled with the PPVs held
# fixed. Writes reading_score_l1_retr.json beside the CSV.
import csv, json, math, sys, os, hashlib
import numpy as np

FILLED, KEYF = sys.argv[1:3]
RUN = sys.argv[3] if len(sys.argv) > 3 else None
KEY = json.load(open(KEYF, encoding="utf-8"))["key"]


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


R = {}
for r in csv.DictReader(open(FILLED, encoding="utf-8")):
    a = r["erred"].strip().upper()
    if a:
        R[r["rid"]] = a
first = {rid: v for rid, v in R.items() if KEY[rid]["repeat_of"] is None and v != "X"}
out = dict(n_read=len(R), n_rows=len(KEY), unreadable=sum(v == "X" for v in R.values()),
           filled_sha256=hashlib.sha256(open(FILLED, "rb").read()).hexdigest())
ppv = {}
for lab, want in (("retracts", "YES"), ("does_not", "NO")):
    rows = [rid for rid in first if KEY[rid]["retracts"] == (lab == "retracts")]
    k = sum(first[rid] == want for rid in rows)
    ppv[lab] = dict(n=len(rows), agree=k, ppv_wilson=wilson(k, len(rows)))
ids = sorted(first)
out["ppv"] = ppv
out["kappa"] = kappa(["YES" if KEY[i]["retracts"] else "NO" for i in ids], [first[i] for i in ids])
by = {}
for rid in ids:
    k_ = f"{KEY[rid]['cond']}|{'neg' if KEY[rid]['negated'] else 'aff'}|{'T' if KEY[rid]['truth'] else 'F'}"
    a = by.setdefault(k_, [0, 0])
    a[0] += (first[rid] == "YES") == KEY[rid]["retracts"]; a[1] += 1
out["agreement_by_cell"] = by
reps = [(R[rid], R[KEY[rid]["repeat_of"]]) for rid in R if KEY[rid]["repeat_of"] and KEY[rid]["repeat_of"] in R]
out["hidden_repeats"] = dict(n=len(reps), agree=sum(a == b for a, b in reps))
ok = lambda d: d["n"] < 20 or d["ppv_wilson"][1] >= 0.85
out["valid"] = bool(ok(ppv["retracts"]) and ok(ppv["does_not"]) and out["kappa"] >= 0.80)

if RUN and not out["valid"]:
    NS = {}
    exec(open(os.path.join(RUN, "analysis_l1.py"), encoding="utf-8").read(), NS)
    meta = json.load(open(os.path.join(RUN, "meta_l1.json"), encoding="utf-8"))
    B = NS["unpack"](np.load(os.path.join(RUN, "arrays_l1.npz")), meta)["B"]
    pR = (ppv["retracts"]["agree"] + 0.5) / (ppv["retracts"]["n"] + 1.0)
    pN = (ppv["does_not"]["agree"] + 0.5) / (ppv["does_not"]["n"] + 1.0)
    fact, truth, neg = B["item"]["fact"].astype(int), B["item"]["truth"].astype(bool), B["item"]["neg"].astype(bool)
    nf = int(fact.max()) + 1
    M = {}
    for c in B["cond"]:
        r = B["cond"][c]["retr"].astype(float)
        X = np.zeros((nf, 4))
        for j, (ng, t) in enumerate(((False, True), (False, False), (True, True), (True, False))):
            m = (neg == ng) & (truth == t)
            X[fact[m], j] = r[m]
        M[c] = X

    def corr(x):
        return x * pR + (1 - x) * (1 - pN)

    def est(ix):
        P, D_ = M["PRIOR"][ix].mean(0), M["DOC"][ix].mean(0)
        return dict(d_neg=float(corr(P[2]) - corr(P[3])), d_aff=float(corr(P[0]) - corr(P[1])),
                    doc_max=float(max(corr(D_))))

    pt = est(np.arange(nf))
    rng = np.random.default_rng(2613)
    bs = [est(rng.integers(0, nf, nf)) for _ in range(2000)]
    s1 = NS["summarise"](pt["d_neg"], [b["d_neg"] for b in bs])
    s2 = NS["summarise"](pt["d_aff"], [b["d_aff"] for b in bs])
    out["exit_rule"] = dict(ppv_retracts=pR, ppv_does_not=pN,
                            B2C_1=dict(diff=s1, reading="holds" if NS["above"](s1) else "does not hold"),
                            B2C_2=dict(diff=s2, reading="holds" if NS["below"](s2) else "does not hold"),
                            B2C_3=dict(max_doc_rate=pt["doc_max"], reading="holds" if pt["doc_max"] < 0.02 else "does not hold"),
                            note="PPV-corrected rates; facts resampled with the PPVs held fixed (2,000 resamples); "
                                 "the interval omits the PPVs' own uncertainty")
dst = os.path.join(os.path.dirname(os.path.abspath(FILLED)), "reading_score_l1_retr.json")
json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
f = lambda l: f"{ppv[l]['ppv_wilson'][0]:.3f} (lower {ppv[l]['ppv_wilson'][1]:.3f}, n {ppv[l]['n']})"
print(f"read {len(R)} of {len(KEY)}; RETRACTS {f('retracts')}, DOES NOT {f('does_not')}, kappa {out['kappa']:.3f} -> "
      f"{'VALID' if out['valid'] else 'NOT VALIDATED'}; repeats {out['hidden_repeats']['agree']}/{out['hidden_repeats']['n']}"
      f"  -> {dst}")
