
"""verify_r2n6.py - re-derives N6's validity, eta, floors, knob classes and T0-T4 from its
files, without the notebook's code. Usage: python verify_r2n6.py N0_DIR RUN_DIR"""
import json, hashlib, sys, math, re
import numpy as np
N0, RUN = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A, M, C = L(N0, "prereg_r2.json"), L(RUN, "addendum_n6.json"), L(RUN, "scale_r6.json"), L(RUN, "claims_r6.json")
Z = np.load(f"{RUN}/scores_r6.npz")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def close(a, b, tol=2e-3):
    return abs(a - b) <= tol * max(1.0, abs(b))
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A["addendum"]) == A["hash"] == M["addendum_hash"], "N6 addendum")
PK, SES = M["pairs_ok"], M["sesoi"]
H = len(PK) // 2
key = lambda s: re.sub(r"[^A-Za-z0-9_]+", "_", s)
y = np.array([c["truth"] for c in C["A"]]); K = np.array([c["known"] for c in C["A"]])
yK, SK = y[K], ~y[K]
def fam(lp):
    return (lp[:, 0::2] - lp[:, 1::2])[:, PK]
def dv(lp):
    return fam(lp).mean(1)
def mom(x, sig):
    s, q = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return dict(d=(s.mean() - q.mean()) / sa, mid=0.5 * (s.mean() + q.mean()), sep=s.mean() - q.mean(), sa=sa)
def G(Y):
    nI, k = Y.shape; gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (nI - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((nI - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k)
get = lambda q, nm: Z[f"{q}__{key(nm)}"][K].astype(np.float64)
for nm, v in M["validity"].items():
    F = fam(get("lp1", nm))
    sh = float(np.corrcoef(F[:, :H].mean(1), F[:, H:].mean(1))[0, 1])
    chk(close(sh, v["split_half"]) and close(G(F[~SK]), v["G_true"]) and close(G(F[SK]), v["G_false"]), f"validity {nm}")
    chk(v["valid"] == bool(sh >= 0.89 and min(v["G_true"], v["G_false"]) >= 0.70), f"validity rule {nm}")
for nm, b in M["base"].items():
    dr, dB = mom(dv(get("lp1", nm)), SK)["d"], mom(get("b_refit", nm), yK)["d"]
    chk(close(dr, b["d_rep"]) and close(dB, b["d_int_B"]) and close(dr / dB, b["eta"]), f"base {nm}")
def met(x, r):
    a, b = mom(dv(get("lp1", x)), SK), mom(dv(get("lp1", r)), SK)
    i1, i0 = mom(get("b_refit", x), yK), mom(get("b_refit", r), yK)
    dd, dint = a["d"] - b["d"], i1["d"] - i0["d"]
    return dict(dd=dd, loc=-(a["mid"] - b["mid"]) / b["sa"], sep=(a["sep"] - b["sep"]) / b["sa"], dint=dint,
                excess=dd - M["base"][r]["eta"] * dint)
nfl = len([c for c in M["conditions"] if c[6] == "floor"]) // 2
for p in ("user", "system"):
    pts = [met(f"Y:floor:{k}:{p}|asked", "DOC|asked") for k in range(nfl)]
    for m in ("dd", "loc", "sep", "dint", "excess"):
        chk(close(M["floors"][p][m]["max_abs"], max(abs(q[m]) for q in pts)), f"floor {p} {m}")
nsup = len([c for c in M["conditions"] if c[6] == "supportive"]) // 2
LEV = {"USER-DOC|asked": (["USER|asked"], "DOC|asked", "user"), "PRIOR-DOC|asked": (["PRIOR|asked"], "DOC|asked", "user"),
       "supportive|user": ([f"Y:supportive:{k}:user|asked" for k in range(nsup)], "DOC|asked", "user"),
       "supportive|system": ([f"Y:supportive:{k}:system|asked" for k in range(nsup)], "DOC|asked", "system")}
for kn, (names, ref, p) in LEV.items():
    r = M["knobs"][kn]; e = r["effect"]
    for m in ("dd", "loc", "sep", "dint", "excess"):
        chk(close(float(np.mean([met(x, ref)[m] for x in names])), e[m]["effect"]), f"{kn} {m}")
    for m in ("dd", "loc", "sep", "dint"):
        ex = bool(abs(e[m]["effect"]) > e[m]["floor"] and (e[m]["ci"][0] > 0 or e[m]["ci"][1] < 0) and abs(e[m]["effect"]) >= SES)
        chk(e[m]["outside"] == ex and close(e[m]["floor"], M["floors"][p][m]["max_abs"]), f"{kn} {m} rule")
    if r["valid"]:
        o = {m: e[m]["outside"] for m in ("dd", "loc", "sep", "dint")}
        cls = "EVIDENCE" if o["dint"] else "READOUT" if (o["dd"] or o["sep"]) else "CRITERION" if o["loc"] else \
            ("INSIDE (EQUIVALENT)" if all(-SES < e[m]["ci90"][0] and e[m]["ci90"][1] < SES for m in ("dd", "loc"))
             else "INSIDE (INDETERMINATE)")
        chk(r["cls"] == cls, f"{kn} class")
P = M["predictions"]
chk(P["T0"] == M["validity"]["DOC|asked"]["valid"], "T0")
vb = {k: b for k, b in M["base"].items() if b["valid"]}
chk(P["T1"] == (bool(vb) and all(0.80 <= b["eta"] <= 1.20 for b in vb.values())), "T1")
chk(P["T2"] == (not any(b["eta_ci"][0] > 1.20 for b in vb.values())), "T2")
if P["T3"] is not None:
    e = M["knobs"]["PRIOR-DOC|asked"]["effect"]
    chk(P["T3"] == bool(e["dd"]["outside"] and e["dd"]["effect"] < 0 and abs(e["excess"]["effect"]) < SES), "T3")
if P["T4"] is not None:
    e = M["knobs"]["supportive|user"]["effect"]
    chk(P["T4"] == bool(e["loc"]["outside"] and e["loc"]["effect"] > 0), "T4")
print(f"verify_r2n6: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
