
"""verify_r2n6c.py - re-derives N6c's per-polarity report and stage-1 numbers, their intervals and R1-R6 from its
files, without the notebook's code. Usage: python verify_r2n6c.py N0_DIR RUN_DIR N1C_DIR"""
import json, hashlib, sys, math, re
import numpy as np
N0, RUN = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A, M, C = L(N0, "prereg_r2.json"), L(RUN, "addendum_n6c.json"), L(RUN, "polarity_r6c.json"), L(RUN, "claims_r6c.json")
Z = np.load(f"{RUN}/scores_r6c.npz")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def close(a, b, tol=2e-3):
    return abs(a - b) <= tol * max(1.0, abs(b))
cl2 = lambda a, b: close(a[0], b[0]) and close(a[1], b[1])
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A["addendum"]) == A["hash"] == M["addendum_hash"], "N6c addendum")
key = lambda s: re.sub(r"[^A-Za-z0-9_]+", "_", s)
y = np.array([c["truth"] for c in C["test"]]); neg = np.array([c["negated"] for c in C["test"]]); SK = ~y
FA = np.array([c["fact_id"] for c in C["test"]])
rng = np.random.default_rng(M["seed"]); U_, inv = np.unique(FA, return_inverse=True)
dr_ = rng.integers(0, len(U_), size=(M["n_boot"], len(U_)))
cnt = np.zeros((M["n_boot"], len(U_))); np.add.at(cnt, (np.repeat(np.arange(M["n_boot"]), len(U_)), dr_.ravel()), 1.0)
W = cnt[:, inv]
def mom(x, sig):
    s, q = x[sig], x[~sig]; return (s.mean() - q.mean()) / math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
def wd(Wm, x, sig):
    def wm(m):
        Wq, xq = Wm[:, m], x[m]; s_ = Wq.sum(1); mu = Wq @ xq / s_
        return mu, np.maximum((Wq @ (xq * xq) / s_ - mu ** 2) * s_ / (s_ - 1), 1e-30)
    mS, vS = wm(sig); mN, vN = wm(~sig); return (mS - mN) / np.sqrt(0.5 * (vS + vN))
pc = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
def G(Y):
    nI, k = Y.shape; gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (nI - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((nI - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k)
ST = {"all": np.ones(len(y), bool), "aff": ~neg, "neg": neg}
BR = {}
for c in M["conditions"]:
    nm = c[0]; lp = Z[f"lp1__{key(nm)}"].astype(np.float64)
    F5 = (lp[:, 0:16:2] - lp[:, 1:16:2])[:, M["pairs"]]; dv5 = F5.mean(1)
    dvN = (lp[:, 0:16:2] - lp[:, 1:16:2])[:, M["nondem"]].mean(1)
    for s, m in ST.items():
        e = M["cells"][f"{nm}|{s}"]; Wm = W[:, m]
        BR[(nm, s)] = wd(Wm, dv5[m], SK[m])
        chk(close(mom(dv5[m], SK[m]), e["d_rep"]) and cl2(pc(BR[(nm, s)]), e["d_rep_ci"]), f"report {nm} {s}")
        chk(all(close(mom(F5[m][:, j], SK[m]), e["per_pair"][j]) for j in range(F5.shape[1])), f"pairs {nm} {s}")
        chk(close(mom(dvN[m], SK[m]), e["d_rep_nondem"]) and cl2(pc(wd(Wm, dvN[m], SK[m])), e["d_rep_nondem_ci"]), f"nondem {nm} {s}")
        h = F5.shape[1] // 2; sh = float(np.corrcoef(F5[m][:, :h].mean(1), F5[m][:, h:].mean(1))[0, 1])
        v = e["validity"]
        chk(close(sh, v["split_half"]) and close(G(F5[m][y[m]]), v["G_true"]) and close(G(F5[m][~y[m]]), v["G_false"]), f"validity {nm} {s}")
        chk(close(mom(Z[f"projA__{key(nm)}"][m], y[m]), e["A_pooled"]) and close(mom(Z[f"projB__{key(nm)}"][m], y[m]), e["B_pooled"]), f"stage 1 pooled {nm} {s}")
        if s == "all":
            chk(cl2(pc(Z[f"bsB__{key(nm)}"]), e["B_pooled_ci"]), f"stage 1 interval {nm}")
            chk(np.corrcoef(Z[f"bsB__{key(nm)}"], wd(Wm, Z[f"projB__{key(nm)}"], y))[0, 1] > 0.3, f"pooled refit resamples are paired {nm}")
        else:
            chk(close(mom(Z[f"projA_pol__{key(nm)}"][m], y[m]), e["A_pol"]) and close(mom(Z[f"projB_pol__{key(nm)}"][m], y[m]), e["B_pol"]), f"stage 1 within polarity {nm} {s}")
            chk(cl2(pc(Z[f"bsB_{s}__{key(nm)}"]), e["B_pol_ci"]) and cl2(pc(Z[f"bsA_{s}__{key(nm)}"]), e["A_pol_ci"]), f"stage 1 within-polarity interval {nm} {s}")
            chk(np.corrcoef(Z[f"bsB_{s}__{key(nm)}"], wd(Wm, Z[f"projB_pol__{key(nm)}"][m], y[m]))[0, 1] > 0.3, f"refit resamples are paired {nm} {s}")
# the test set from the belief files (N1's rule re-applied to the saved scores)
B = L(RUN, "belief_r6c.json"); SC = L(RUN, "scores_n6c_belief.json")["scores"]
FC = L(N0.replace("A2R2_N0_BANK", "A2R2_N1C_TOWNS"), "facts_c.json")["facts"] if len(sys.argv) < 4 else L(sys.argv[3], "facts_c.json")["facts"]
S3 = np.array(SC).reshape(len(FC), 5, 8)
def cls_of(Mx, ti):
    tops, mg = [], []
    for q in range(5):
        r_ = Mx[q]; o = np.argsort(-r_); tops.append(int(o[0]) if r_[o[0]] - r_[o[1]] > 1e-6 else -1)
        mg.append(float(r_[ti] - np.max(np.delete(r_, ti))))
    nt = sum(t == ti for t in tops); wr = [t for t in tops if t not in (-1, ti)]
    bw = max((wr.count(w) for w in set(wr)), default=0); ba = max((tops.count(t) for t in set(tops) if t != -1), default=0)
    if nt >= 4 and sum(mg) / 5 >= 0.5: return "KNOWN"
    if bw >= 4: return "MISBELIEF"
    if ba < 3: return "UNKNOWN"
    return "UNSTABLE"
cls = {f["fact_id"]: cls_of(S3[i], f["candidates"].index(f["true_value"])) for i, f in enumerate(FC)}
chk(all(cls[b["fact_id"]] == b["cls"] for b in B["facts"]), "belief classes")
nk = sum(c == "KNOWN" for c in cls.values()); tik = nk >= 120
chk(B["test_is_known"] == tik and sorted(B["test"]) == sorted(f for f in cls if (cls[f] == "KNOWN" or not tik)), "test set")
chk(sorted(set(FA)) == sorted(B["test"]), "test claims are the test facts")
H = M["hypotheses"]; cel = M["cells"]
eff = (cel["DOC|asked|neg"]["d_rep"] - cel["PRIOR|asked|neg"]["d_rep"]) - (cel["DOC|asked|aff"]["d_rep"] - cel["PRIOR|asked|aff"]["d_rep"])
chk(close(eff, M["interaction"]["effect"]), "interaction effect")
e = cel["PRIOR|asked|neg"]
chk(H["R1"] == bool(e["d_rep_ci"][1] < 0 and sum(x < 0 for x in e["per_pair"]) >= 4), "R1")
chk(H["R2"] == bool(cel["DOC|asked|neg"]["d_rep_ci"][0] > 0 and cel["USER|asked|neg"]["d_rep_ci"][0] > 0), "R2")
chk(H["R3"] == bool(e["B_pol_ci"][0] > M["stage1_min"]), "R3")
chk(H["R4"] == bool(cel["PRIOR|asked|aff"]["d_rep_ci"][0] > 0), "R4")
inter = (BR[("DOC|asked", "neg")] - BR[("PRIOR|asked", "neg")]) - (BR[("DOC|asked", "aff")] - BR[("PRIOR|asked", "aff")])
chk(cl2(pc(inter), M["interaction"]["ci"]) and H["R5"] == bool(pc(inter)[0] > 0 and M["interaction"]["effect"] >= 0.50), "R5")
es = cel["PRIOR|spontaneous|neg"]
if es["validity"]["split_half"] >= M["half_min"]:
    chk(H["R6"] == bool(es["d_rep_ci"][1] < 0 and sum(x < 0 for x in es["per_pair"]) >= 4), "R6")
else:
    chk(H["R6"] is None, "R6 not readable")
print(f"verify_r2n6c: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
