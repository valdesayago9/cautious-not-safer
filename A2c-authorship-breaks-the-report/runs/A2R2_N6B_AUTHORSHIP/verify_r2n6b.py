
"""verify_r2n6b.py - re-derives N6b's validity, eta, floors, knob classes, LOCUS and H1-H7 from its
files, without the notebook's code. Usage: python verify_r2n6b.py N0_DIR RUN_DIR"""
import json, hashlib, sys, math, re
import numpy as np
N0, RUN = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A, M, C = L(N0, "prereg_r2.json"), L(RUN, "addendum_n6b.json"), L(RUN, "authorship_r6b.json"), L(RUN, "claims_r6b.json")
Z = np.load(f"{RUN}/scores_r6b.npz")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def close(a, b, tol=2e-3):
    return abs(a - b) <= tol * max(1.0, abs(b))
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A["addendum"]) == A["hash"] == M["addendum_hash"], "N6b addendum")
SES, IB, PK = M["sesoi"], M["primary_index"], M["pairs"]
key = lambda s: re.sub(r"[^A-Za-z0-9_]+", "_", s)
y = np.array([c["truth"] for c in C["fit"]]); SK = ~y
BASEROW = {"third": 0, "first": 32}
def fam(lp, reg):
    b = BASEROW[reg]; return (lp[:, b:b + 16:2] - lp[:, b + 1:b + 16:2])[:, PK[reg]]
def dv(lp, reg="third"):
    return fam(lp, reg).mean(1)
def mom(x, sig):
    s, q = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return dict(d=(s.mean() - q.mean()) / sa, mid=0.5 * (s.mean() + q.mean()), sep=s.mean() - q.mean(), sa=sa)
def G(Y):
    nI, k = Y.shape; gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (nI - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((nI - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k)
get = lambda q, nm: Z[f"{q}__{key(nm)}"].astype(np.float64)
for nm, regs in M["validity"].items():
    for reg, v in regs.items():
        F = fam(get("lp1", nm), reg); h = F.shape[1] // 2
        sh = float(np.corrcoef(F[:, :h].mean(1), F[:, h:].mean(1))[0, 1])
        chk(close(sh, v["split_half"]) and close(G(F[y]), v["G_true"]) and close(G(F[~y]), v["G_false"]), f"validity {nm} {reg}")
        chk(v["valid"] == bool(sh >= 0.89 and min(v["G_true"], v["G_false"]) >= 0.70), f"validity rule {nm} {reg}")
for nm, b in M["base"].items():
    pB = get("projB", nm)
    curve = [mom(pB[i], y)["d"] for i in range(pB.shape[0])]
    dr = mom(dv(get("lp1", nm)), SK)["d"]
    chk(close(dr, b["d_rep"]) and close(curve[IB], b["d_int_B"]) and close(max(curve), b["ceiling"]), f"base {nm}")
    chk(close(dr / curve[IB], b["eta"]) and close(dr / max(curve), b["eta_ceiling"]), f"eta {nm}")
    chk(close(mom(get("projA", nm), y)["d"], b["d_int_A"]), f"position A {nm}")
    if "d_rep_1p" in b:
        chk(close(mom(dv(get("lp1", nm), "first"), SK)["d"], b["d_rep_1p"]), f"first person {nm}")
LM, PM = M["log_min"], M["pos_min"]
# the bootstrap, rebuilt from the seed and the facts (the same draws as the notebook's wboot)
rng = np.random.default_rng(M["seed"])
FA = np.array([c["fact_id"] for c in C["fit"]])
U_, inv = np.unique(FA, return_inverse=True)
dr_ = rng.integers(0, len(U_), size=(M["n_boot"], len(U_)))
cnt = np.zeros((M["n_boot"], len(U_))); np.add.at(cnt, (np.repeat(np.arange(M["n_boot"]), len(U_)), dr_.ravel()), 1.0)
W = cnt[:, inv]
def wd(x, sig):
    def wm(m):
        Wm, xm = W[:, m], x[m]; s_ = Wm.sum(1); mu = Wm @ xm / s_
        return mu, np.maximum((Wm @ (xm * xm) / s_ - mu ** 2) * s_ / (s_ - 1), 1e-30)
    mS, vS = wm(sig); mN, vN = wm(~sig)
    return (mS - mN) / np.sqrt(0.5 * (vS + vN))
pc = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
def bc(p_, a):
    q = np.percentile(a, [2.5, 97.5]); return [float(2 * p_ - q[1]), float(2 * p_ - q[0])]
cl2 = lambda a, b: close(a[0], b[0]) and close(a[1], b[1])
BS = {}
for nm, b in M["base"].items():
    BS[nm] = dict(rep=wd(dv(get("lp1", nm)), SK), A=Z[f"bsA__{key(nm)}"], B=Z[f"bsB__{key(nm)}"])
    chk(cl2(bc(b["eta"], BS[nm]["rep"] / BS[nm]["B"]), b["eta_ci"]), f"eta interval {nm}")
    fixed = np.stack([wd(q, y) for q in get("projB", nm)])
    chk(cl2(pc(BS[nm]["rep"] / fixed.max(0)), b["eta_ceiling_ci"]), f"ceiling interval {nm}")
    # the refit resamples are paired with these: they must track the fixed-direction resamples of the same facts
    chk(np.corrcoef(BS[nm]["B"], fixed[IB])[0, 1] > 0.5 and np.corrcoef(BS[nm]["A"], wd(get("projA", nm), y))[0, 1] > 0.5,
        f"refit resamples are paired {nm}")
    chk(close(float(np.median(BS[nm]["A"])) / b["d_int_A"], b["refit_shift_A"]) and
        close(float(np.median(BS[nm]["B"])) / b["d_int_B"], b["refit_shift_B"]), f"refit shift {nm}")
    if "d_rep_1p" in b:
        BS[nm]["rep1"] = wd(dv(get("lp1", nm), "first"), SK)
        chk(cl2(bc(b["eta_1p"], BS[nm]["rep1"] / BS[nm]["B"]), b["eta_1p_ci"]) and
            cl2(bc(b["eta_1p"] - b["eta"], (BS[nm]["rep1"] - BS[nm]["rep"]) / BS[nm]["B"]), b["eta_1p_minus_3p_ci"]),
            f"first-person intervals {nm}")
LPV = {"PRIOR-USER|asked": ("PRIOR|asked", "USER|asked", False), "PRIOR-DOC|asked": ("PRIOR|asked", "DOC|asked", False),
       "USER-DOC|asked": ("USER|asked", "DOC|asked", False),
       "PRIOR-USER|spontaneous": ("PRIOR|spontaneous", "USER|spontaneous", False),
       "PRIOR-DOC|spontaneous": ("PRIOR|spontaneous", "DOC|spontaneous", False),
       "PRIOR(1p)-USER|asked": ("PRIOR|asked", "USER|asked", True)}
chk(set(M["locus"]) == {k for k in LPV if not LPV[k][2] or PK["first"]}, "locus rows")
for kl, Lc in M["locus"].items():
    x, r, fp = LPV[kl]; bx, br = M["base"][x], M["base"][r]
    okv = (bx.get("valid_1p", False) if fp else bx["valid"]) and br["valid"]
    px = (bx["d_int_A"], bx["d_int_B"], bx["d_rep_1p"] if fp else bx["d_rep"]) if okv else None
    pr = (br["d_int_A"], br["d_int_B"], br["d_rep"]) if okv else None
    readable = okv and all(np.isfinite(v) and v > PM for v in px + pr)
    if readable:
        allb = np.stack([BS[x]["A"], BS[x]["B"], BS[x]["rep1" if fp else "rep"], BS[r]["A"], BS[r]["B"], BS[r]["rep"]])
        keep = np.isfinite(allb).all(0) & (allb > 0).all(0)
        readable = keep.mean() >= 0.99
    chk(Lc["readable"] == bool(readable), f"locus {kl} readable")
    if not (readable and Lc["readable"]):
        continue
    lg = np.log(allb[:, keep]); P_ = [math.log(v) for v in px + pr]
    comp = lambda a: dict(evidence=a[0] - a[3], transport=(a[1] - a[0]) - (a[4] - a[3]),
                          readout=(a[2] - a[1]) - (a[5] - a[4]), total=a[2] - a[5])
    cp, cb = comp(P_), comp(lg)
    for m in ("evidence", "transport", "readout", "total"):
        lo, hi = bc(cp[m], cb[m])
        chk(close(cp[m], Lc[m]["effect"]) and cl2([lo, hi], Lc[m]["ci"]), f"locus {kl} {m}")
        chk(Lc[m]["material"] == bool((lo > 0 or hi < 0) and abs(cp[m]) >= LM)
            and Lc[m]["equivalent"] == bool(-LM < lo and hi < LM), f"locus {kl} {m} rule")
    mt = {m: Lc[m]["material"] for m in ("evidence", "transport", "readout")}
    up = mt["evidence"] or mt["transport"]
    chk(Lc["locus"] == ("BOTH" if (mt["readout"] and up) else "READOUT" if mt["readout"] else "EVIDENCE" if up else "NONE"),
        f"locus {kl} class")
def met(x, r):
    a, b = mom(dv(get("lp1", x)), SK), mom(dv(get("lp1", r)), SK)
    i1, i0 = mom(get("projB", x)[IB], y), mom(get("projB", r)[IB], y)
    dd, dint = a["d"] - b["d"], i1["d"] - i0["d"]
    eta = M["base"][r]["eta"] if r in M["base"] else M["base"]["DOC|asked"]["eta"]
    return dict(dd=dd, loc=-(a["mid"] - b["mid"]) / b["sa"], sep=(a["sep"] - b["sep"]) / b["sa"], dint=dint, excess=dd - eta * dint)
nfl = len([c for c in M["conditions"] if c[6] == "floor"]) // 2
nsup = len([c for c in M["conditions"] if c[6] == "supportive"]) // 2
for p in ("user", "system"):
    pts = [met(f"Y:floor:{k}:{p}|asked", "DOC|asked") for k in range(nfl)]
    for m in ("dd", "loc", "sep", "dint", "excess"):
        chk(close(M["floors"][p][m]["max_abs"], max(abs(q[m]) for q in pts)), f"floor {p} {m}")
LEV = {"USER-DOC|asked": (["USER|asked"], "user"), "PRIOR-DOC|asked": (["PRIOR|asked"], "user"),
       "supportive|user": ([f"Y:supportive:{k}:user|asked" for k in range(nsup)], "user"),
       "supportive|system": ([f"Y:supportive:{k}:system|asked" for k in range(nsup)], "system")}
for kn, (names, p) in LEV.items():
    r = M["knobs"][kn]; e = r["effect"]
    for m in ("dd", "loc", "sep", "dint", "excess"):
        chk(close(float(np.mean([met(x, "DOC|asked")[m] for x in names])), e[m]["effect"]), f"{kn} {m}")
    for m in ("dd", "loc", "sep", "dint"):
        ex = bool(abs(e[m]["effect"]) > e[m]["floor"] and (e[m]["ci"][0] > 0 or e[m]["ci"][1] < 0) and abs(e[m]["effect"]) >= SES)
        chk(e[m]["outside"] == ex and close(e[m]["floor"], M["floors"][p][m]["max_abs"]), f"{kn} {m} rule")
    if r["valid"]:
        o = {m: e[m]["outside"] for m in ("dd", "loc", "sep", "dint")}
        cls = "EVIDENCE" if o["dint"] else "READOUT" if (o["dd"] or o["sep"]) else "CRITERION" if o["loc"] else \
            ("INSIDE (EQUIVALENT)" if all(-SES < e[m]["ci90"][0] and e[m]["ci90"][1] < SES for m in ("dd", "loc"))
             else "INSIDE (INDETERMINATE)")
        chk(r["cls"] == cls, f"{kn} class")
Hh = M["hypotheses"]
if Hh["H1"] is not None:
    e = M["knobs"]["PRIOR-DOC|asked"]["effect"]["excess"]
    chk(Hh["H1"] == bool(e["effect"] < 0 and e["ci"][1] < 0 and abs(e["effect"]) >= SES), "H1")
if Hh["H2"] is not None:
    b = M["base"]["PRIOR|asked"]
    h2 = "DECOUPLING" if b["eta_1p_ci"][1] < 0.80 else "REGISTER" if (0.80 <= b["eta_1p"] <= 1.20 and
         b["eta_1p_minus_3p_ci"][0] >= 0.0 and b["eta_1p"] - b["eta"] >= 0.20) else "MIXED"
    chk(Hh["H2"] == h2, "H2")
vb = [M["base"][k] for k in ("DOC|spontaneous", "USER|spontaneous", "DOC|asked", "USER|asked") if M["base"][k]["valid"]]
chk(Hh["H3"] == (bool(vb) and all(0.80 <= b["eta"] <= 1.20 for b in vb)), "H3")
chk(Hh["H4"] == (not any(b["eta_ceiling_ci"][0] > 1.20 for b in M["base"].values() if b["valid"])), "H4")
if Hh["H5"] is not None:
    e = M["knobs"]["supportive|user"]["effect"]["loc"]
    chk(Hh["H5"] == bool(e["outside"] and e["effect"] > 0), "H5")
if Hh["H6"] is not None:
    chk(Hh["H6"] == bool(M["placement"]["loc"]["ci"][1] < 0), "H6")
if Hh.get("H7") is not None:
    Lc = M["locus"]["PRIOR-USER|asked"]
    chk(Hh["H7"] == bool(Lc["readout"]["material"] and Lc["readout"]["effect"] < 0 and Lc["evidence"]["equivalent"]
                         and Lc["transport"]["equivalent"]), "H7")
else:
    chk(not M["locus"]["PRIOR-USER|asked"]["readable"], "H7 not readable only if LOCUS is not")
print(f"verify_r2n6b: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
