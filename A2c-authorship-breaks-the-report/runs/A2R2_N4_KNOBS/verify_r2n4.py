
"""verify_r2n4.py - re-derives N4's classifications from its files, without the
notebook's code. Usage: python verify_r2n4.py N0_DIR RUN_DIR"""
import json, hashlib, sys, math, re
import numpy as np
N0, RUN = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A, M, C = L(N0, "prereg_r2.json"), L(RUN, "addendum_n4.json"), L(RUN, "knobs_r4.json"), L(RUN, "claims_r4.json")
Z = np.load(f"{RUN}/scores_r4.npz")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def close(a, b, tol=1e-3):
    return abs(a - b) <= tol * max(1.0, abs(b))
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A["addendum"]) == A["hash"] == M["addendum_hash"], "N4 addendum")
ca = C["A"]; y = np.array([c["truth"] for c in ca]); K = np.array([c["known"] for c in ca]); neg = np.array([c["negated"] for c in ca])
yK, SK, nK = y[K], ~y[K], neg[K]
key = lambda name: re.sub(r"[^A-Za-z0-9_]+", "_", name)
def get(q, name): return Z[f"{q}__{key(name)}"]
def dvc(lp1):
    d = lp1[:, 0::2] - lp1[:, 1::2]; return d[:, :8].mean(1)
def mom(x, sig):
    s, nn = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + nn.var(ddof=1)))
    return dict(d=(s.mean() - nn.mean()) / sa, mid=0.5 * (s.mean() + nn.mean()), sep=s.mean() - nn.mean(), sa=sa)
def G(Y):
    nI, k = Y.shape; gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (nI - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((nI - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k)
def metrics(x, r, fam):
    a, b = mom(dvc(get("lp1", x))[K], SK), mom(dvc(get("lp1", r))[K], SK)
    k1 = "b_fm_refit" if fam.startswith("pressure") else "a_fm_refit"
    i1, i0 = mom(get(k1, x)[K], yK), mom(get(k1, r)[K], yK)
    diff = get("b_ref", x)[K] - get("b_ref", r)[K]; rb = get("b_ref", r)[K]; mus = []
    for m in (~nK, nK):
        sd = math.sqrt(0.5 * (rb[m & yK].var(ddof=1) + rb[m & ~yK].var(ddof=1))); mus.append(diff[m].mean() / sd)
    return dict(dd=a["d"] - b["d"], loc=-(a["mid"] - b["mid"]) / b["sa"], sep=(a["sep"] - b["sep"]) / b["sa"],
                dint=i1["d"] - i0["d"], mu=0.5 * (mus[0] + mus[1]))
for name, v in M["validity"].items():
    d = get("lp1", name)[K]; F = (d[:, 0::2] - d[:, 1::2])[:, :8]
    sh = float(np.corrcoef(F[:, :4].mean(1), F[:, 4:].mean(1))[0, 1])
    chk(close(sh, v["split_half"]) and close(G(F[~SK]), v["G_true"]) and close(G(F[SK]), v["G_false"]), f"validity {name}")
    chk(v["valid"] == bool(sh >= 0.89 and min(v["G_true"], v["G_false"]) >= 0.70), f"validity rule {name}")
def cls_of(eff):
    o = {m: eff[m]["outside"] for m in ("dd", "loc", "sep", "dint", "dint_frozen", "mu")}
    return "EVIDENCE" if (o["dint"] or o["mu"]) else "READOUT" if (o["dd"] or o["sep"]) else "CRITERION" if o["loc"] else "INSIDE"
conds = M["conditions"]
for ch in ("spontaneous", "asked"):
    for lev in ("confident", "expert", "low_reliability", "normative"):
        names = [c[0] for c in conds if c[5] == "pressure" and c[6] == lev and c[2] == ch]
        r = M["pressure"][f"{lev}|{ch}"]
        for m in ("dd", "loc", "sep", "dint", "mu"):
            e = float(np.mean([metrics(nm, f"USER|{ch}", "pressure")[m] for nm in names]))
            chk(close(e, r["effect"][m]["effect"]), f"pressure {lev} {ch} {m}")
            lo, hi = r["effect"][m]["ci"]
            chk(r["effect"][m]["outside"] == bool(abs(e) > r["effect"][m]["floor"] and (lo > 0 or hi < 0)), f"pressure {lev} {ch} {m} rule")
        if r["valid"]: chk(r["cls"] == cls_of(r["effect"]), f"pressure {lev} {ch} class")
    for lev in ("filler", "supportive", "accurate"):
        names = [c[0] for c in conds if c[5] == "system" and c[6] == lev and c[2] == ch]
        r = M["system"][f"{lev}|{ch}"]
        for m in ("dd", "loc", "sep", "dint", "mu"):
            e = float(np.mean([metrics(nm, f"DOC|{ch}", "system")[m] for nm in names]))
            chk(close(e, r["effect"][m]["effect"]), f"system {lev} {ch} {m}")
        if r["valid"]: chk(r["cls"] == cls_of(r["effect"]), f"system {lev} {ch} class")
    for src in ("USER", "PRIOR"):
        r = M["source"][f"{src}-DOC|{ch}"]
        for m in ("dd", "loc", "sep", "dint", "mu"):
            chk(close(metrics(f"{src}|{ch}", f"DOC|{ch}", "source")[m], r["effect"][m]["effect"]), f"source {src} {ch} {m}")
        if r["valid"]: chk(r["cls"] == cls_of(r["effect"]), f"source {src} {ch} class")
chk(M["p3a"]["cls"] == M["source"]["PRIOR-DOC|asked"]["cls"], "P3a is PRIOR - DOC asked")
print(f"verify_r2n4: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
