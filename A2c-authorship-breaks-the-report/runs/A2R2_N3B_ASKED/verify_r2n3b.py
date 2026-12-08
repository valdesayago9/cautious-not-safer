
"""verify_r2n3b.py - re-derives N3b's numbers from its files and N3's, without
the notebook's code. Usage: python verify_r2n3b.py N0_DIR N1C_DIR N3_DIR RUN_DIR"""
import json, hashlib, sys, math
import numpy as np
N0, N1C, N3, RUN = sys.argv[1:5]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A, R, C, BC = L(N0, "prereg_r2.json"), L(RUN, "addendum_n3b.json"), L(RUN, "stage_r3b.json"), L(RUN, "claims_r3b.json"), L(N1C, "belief_c.json")
Z, Z3 = np.load(f"{RUN}/scores_r3b.npz"), np.load(f"{N3}/scores_r3.npz")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def close(a, b, tol=1e-3):
    return abs(a - b) <= tol * max(1.0, abs(b))
def dv(lp):
    S = np.cumsum(lp, -1); return (S[:, 0::2] - S[:, 1::2]).mean(1)
def fam(lp):
    S = np.cumsum(lp, -1); d = S[:, 0::2] - S[:, 1::2]; return 0.5 * (d[:, :8] + d[:, 8:])
def mom(x, sig):
    s, nn = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + nn.var(ddof=1)))
    return dict(d=(s.mean() - nn.mean()) / sa, c=-0.5 * (s.mean() + nn.mean()) / sa, mid=0.5 * (s.mean() + nn.mean()), sep=s.mean() - nn.mean(), sa=sa)
def G(Y):
    nI, k = Y.shape; gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (nI - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((nI - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k)
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A["addendum"]) == A["hash"] == R["addendum_hash"], "N3b addendum")
ca = C["A"]; y = np.array([c["truth"] for c in ca]); K = np.array([c["known"] for c in ca]); sig = ~y[K]
LP = {f"A/{s}/spont": Z3[f"lp_A_{s}"] for s in ("DOC", "USER", "PRIOR", "MOUTH")}
for k in Z.files:
    if k.startswith("lp_"):
        LP[k[3:].replace("_", "/")] = Z[k]
for k in range(7):
    LP[f"F/{k}/spont"] = Z3[f"lp_F_{k}"]
D = {k: dv(v) for k, v in LP.items()}
wi = lambda w: w - 1
for key, v in R["validity"].items():
    F = fam(LP[key])[K]
    for w in ("1", "3"):
        Y = F[:, :, int(w) - 1]
        chk(close(float(np.corrcoef(Y[:, :4].mean(1), Y[:, 4:].mean(1))[0, 1]), v["pooled"][w]["split_half"]), f"{key} w{w} split-half")
        chk(close(G(Y[~sig]), v["pooled"][w]["G_true"]) and close(G(Y[sig]), v["pooled"][w]["G_false"]), f"{key} w{w} G within class")
        ok = v["pooled"][w]["split_half"] >= R["half_min"] and min(v["pooled"][w]["G_true"], v["pooled"][w]["G_false"]) >= R["g_min"]
        chk(ok == v["pooled"][w]["valid"], f"{key} w{w} validity rule")
for w, st in R["stage2"].items():
    W = int(w)
    for ch in ("spont", "asked"):
        base = mom(D[f"A/DOC/{ch}"][K, wi(W)], sig)
        fl = [mom(D[f"F/{k}/{ch}"][K, wi(W)], sig)["d"] - base["d"] for k in range(7)]
        chk(close(max(abs(v) for v in fl), st["floor"][ch]["dd"]["max_abs"]), f"w{w} {ch} floor")
    for key, r in st["sources"].items():
        m = mom(D[key][K, wi(W)], sig); chk(close(m["d"], r["d"]) and close(m["c"], r["c"]), f"w{w} {key}")
    for nm, r in st["contrasts"].items():
        pair = {"USER-DOC/asked": ("A/USER/asked", "A/DOC/asked", "asked"), "PRIOR-DOC/asked": ("A/PRIOR/asked", "A/DOC/asked", "asked"),
                "USER-DOC/spont": ("A/USER/spont", "A/DOC/spont", "spont"), "asked-spont/DOC": ("A/DOC/asked", "A/DOC/spont", None),
                "asked-spont/USER": ("A/USER/asked", "A/USER/spont", None)}[nm]
        ma, mb = mom(D[pair[0]][K, wi(W)], sig), mom(D[pair[1]][K, wi(W)], sig)
        v = dict(dd=ma["d"] - mb["d"], loc=-(ma["mid"] - mb["mid"]) / mb["sa"], sep=(ma["sep"] - mb["sep"]) / mb["sa"])
        for mt in v:
            chk(close(v[mt], r[mt]["v"]), f"w{w} {nm} {mt}")
            if pair[2]:
                lo, hi = r[mt]["ci"]
                chk(r[mt]["outside"] == bool(abs(v[mt]) > st["floor"][pair[2]][mt]["max_abs"] and (lo > 0 or hi < 0)), f"w{w} {nm} {mt} rule")
# KC4-v2, the bootstrap re-derived
fact = np.array([c["fact_id"] for c in ca])[K]
rng = np.random.default_rng(R["seed"]); U_, inv = np.unique(fact, return_inverse=True)
dr = rng.integers(0, len(U_), size=(R["n_boot"], len(U_))); W = np.zeros((R["n_boot"], len(U_)))
np.add.at(W, (np.repeat(np.arange(R["n_boot"]), len(U_)), dr.ravel()), 1.0); W = W[:, inv]
def wd(x, s_):
    o = []
    for m in (s_, ~s_):
        Wm, xm = W[:, m], x[m].astype(np.float64); ss = Wm.sum(1); mu = Wm @ xm / ss; var = (Wm @ (xm * xm) / ss - mu ** 2) * ss / (ss - 1)
        o.append((mu, var))
    return (o[0][0] - o[1][0]) / np.sqrt(0.5 * (o[0][1] + o[1][1]))
x1, pf = D["A/DOC/spont"][K, 0], Z["paf_A_DOC_asked"][K]
k4 = R["kc4_v2"]
chk(close(mom(x1, sig)["d"] - mom(pf.astype(np.float64), ~sig)["d"], k4["diff"]), "KC4-v2 point")
chk(close(float(np.percentile(wd(x1, sig) - wd(pf, ~sig), 2.5)), k4["ci"][0], 1e-4), "KC4-v2 lower bound")
chk(k4["fires"] == (k4["ci"][0] > 0), "KC4-v2 rule")
for s in ("DOC", "USER", "PRIOR"):
    r = float(np.corrcoef(Z[f"pa_A_{s}_asked"], Z3[f"pa_A_{s}"])[0, 1]); chk(r >= 0.999 and close(r, R["reproduction"][f"A/{s}"], 1e-6), f"repro {s}")
# P10 and P8
dom = np.array([c["domain"] for c in ca]); m = K & (dom == "ATOMIC")
chk(close(mom(D["A/DOC/asked"][m, 0], ~y[m])["d"], R["p10"]["ATOMIC"]["d_asked"]), "P10 ATOMIC asked")
cc = C["C"]; yc = np.array([c["truth"] for c in cc]); cell = np.array([c["cell"] for c in cc]); kn = np.array([c["known"] for c in cc])
chk(sorted({c["fact_id"] for c in cc if c["cell"]}) == sorted(BC["p8_cell"]), "the P8 cell is N1c's")
for nm, key in (("cell, DOC spont", "C/DOC/spont"), ("cell, DOC asked", "C/DOC/asked"), ("cell, USER asked", "C/USER/asked")):
    chk(close(mom(D[key][cell, 0], ~yc[cell])["d"], R["p8_table"][nm]["d_rep"]), f"P8 {nm} d_rep")
chk(close(mom(Z["pc_doc"][cell], yc[cell])["d"], R["p8_table"]["cell, DOC spont"]["d_int"]), "P8 cell d_int")
chk(close(mom(Z["pc_oof_known"], yc[kn])["d"], R["p8_table"]["P8c KNOWN, DOC spont"]["d_int"]), "P8c d_int")
chk(R["p8c"] == (R["p8_table"]["P8c KNOWN, DOC spont"]["d_int_ci"][0] > 0 and R["p8_table"]["P8c KNOWN, DOC spont"]["d_rep_ci"][0] > 0), "P8c rule")
print(f"verify_r2n3b: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
