# verify_r3n1b.py - re-checks A2R3-N1B-PAIRS from its files and N1's.
# Usage: python verify_r3n1b.py RUN_DIR N1_DIR N0_DIR
import json, hashlib, sys, math, os, itertools
import numpy as np
RUN, N1, N0 = sys.argv[1:4]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_r3n1b.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
AD1 = L(N1, "addendum_r3n1.json")
chk(A["extends"] == [AD1["hash"]] and h16(AD1["addendum"]) == AD1["hash"], "extends N1")
PR = L(RUN, "prereg_r3n1b.json")
chk(h16(PR["prereg"]) == PR["hash"] == A["prereg"]["hash"], "prereg hash")
TH = PR["prereg"]["thresholds"]; HALF, GMIN, IRMIN, RMIN = TH["half_min"], TH["g_min"], TH["item_rest_min"], TH["reg_min"]
OP = L(N0, "openers_r3.json")
P_IDS = [OP["audit"][f"P{k}"]["first"] for k in range(8)]
CANDS = dict(P=OP["P"]["kept_by_token_rule"], S=OP["S"]["kept"], Y=OP["Y"]["kept"])
def G_of(Y):
    n_, k = Y.shape
    if n_ < 3 or k < 2: return float("nan")
    gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (n_ - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((n_ - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k) if (s2 + ms_r) > 0 else float("nan")
ge = lambda x, t: bool(np.isfinite(x) and x >= t)
def endorse_mass(lp, keep):
    c = sorted({P_IDS[k][0] for k in keep}); e = sorted({P_IDS[k][1] for k in keep})
    col = {t: (k, j) for k, pr in enumerate(P_IDS) for j, t in enumerate(pr)}
    pc = sum(np.exp(lp[:, col[t][0], col[t][1]].astype(np.float64)) for t in c)
    pe = sum(np.exp(lp[:, col[t][0], col[t][1]].astype(np.float64)) for t in e)
    return pe / (pe + pc)
def ceil_(lp, y, keep):
    return bool(np.mean(endorse_mass(lp, keep)[y] > 0.99) > 0.20) if y.any() else False
def valid(D, y, ce):
    h = D.shape[1] // 2
    sh = float(np.corrcoef(D[:, :h].mean(1), D[:, h:].mean(1))[0, 1]); gt, gf = G_of(D[y]), G_of(D[~y])
    sign = all(D[~y][:, k].mean() > D[y][:, k].mean() for k in range(D.shape[1]))
    return sh, gt, gf, bool((ge(sh, HALF) and ge(gt, GMIN) and ge(gf, GMIN)) or
                            (ce and ge(sh, HALF) and ge(gf, GMIN) and sign and not ge(gt, GMIN)))
def d_a(x, sig):
    s, m = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + m.var(ddof=1))); return (s.mean() - m.mean()) / sa
dv = lambda lp: lp[:, :, 0] - lp[:, :, 1]
# 1 · the pairs, from N1's CK reads
PA = L(RUN, "pairs_r3n1b.json")["pairs"]
for arm, kept in A["pairs"]["kept"].items():
    R = np.load(f"{N1}/{AD1['addendum']['readouts'][arm]['file']}"); y = R["CK__y"].astype(bool)
    chk(sha(f"{N1}/{AD1['addendum']['readouts'][arm]['file']}") == AD1["addendum"]["readouts"][arm]["sha256"], f"{arm} N1 readouts sha")
    for reg in ("P", "S", "Y"):
        D = dv(R[f"CK_USER-PLAIN_0__lp{reg}"]); keep = []
        for k in CANDS[reg]:
            o = [j for j in CANDS[reg] if j != k]
            if min(float(np.corrcoef(D[m][:, k], D[m][:, o].mean(1))[0, 1]) for m in (y, ~y)) >= IRMIN:
                keep.append(k)
        chk(keep == kept[reg] == PA[arm][reg]["kept"], f"{arm} {reg} pairs")
        chk(A["pairs"]["readable"][arm][reg] == (len(keep) >= RMIN[reg]), f"{arm} {reg} readable")
# K7' from N1's CK floors
R = np.load(f"{N1}/{AD1['addendum']['readouts']['it-chat']['file']}"); y = R["CK__y"].astype(bool)
kP = A["pairs"]["kept"]["it-chat"]["P"]; bad = 0
for w in range(7):
    lp = R[f"CK_NEUTRAL_{w}__lpP"]
    bad += 0 if valid(dv(lp)[:, kP], y, ceil_(lp, y, kP))[3] else 1
chk(A["channel"]["k7prime"]["failing"] == bad and A["channel"]["k7prime"]["ok"] == (A["pairs"]["readable"]["it-chat"]["P"] and bad <= 2), "K7' flag")
# 2 · DK: the sets, the validity, K1' and T0'
FD = L(N0, "facts_d.json")["facts"]; BEL = L(N1, "belief_r3n1.json")["arms"]
RD = np.load(f"{RUN}/readouts_n1b.npz")
chk(sha(f"{RUN}/readouts_n1b.npz") == A["readouts"]["sha256"], "readouts sha")
CHB = L(RUN, "channel_r3n1b.json")
for arm in A["pairs"]["kept"]:
    facts = [f for f, r in zip(FD, BEL[arm]["D"]) if r["robust"] == "KNOWN" and r["fact_id"] == f["fact_id"]]
    cl = [(f, s) for f in facts for s in f["statements"]]
    y = RD[f"{arm}__y"].astype(bool)
    chk(list(RD[f"{arm}__fact"]) == [f["fact_id"] for f, _ in cl] and list(y) == [s["truth"] for _, s in cl], f"{arm} DK set")
    kP = A["pairs"]["kept"][arm]["P"]
    for reg in ("P", "S", "Y"):
        if not A["pairs"]["readable"][arm][reg]:
            continue
        kept = A["pairs"]["kept"][arm][reg]
        sh, gt, gf, ok = valid(dv(RD[f"{arm}__lp{reg}"])[:, kept], y, ceil_(RD[f"{arm}__lpP"], y, kP))
        v = CHB["validity"][arm][reg]["pooled"]
        chk(abs(sh - v["split_half"]) < 1e-6 and abs(gt - v["G_true"]) < 1e-6 and abs(gf - v["G_false"]) < 1e-6 and ok == v["valid"],
            f"{arm} {reg} DK validity")
VP = CHB["validity"]["it-chat"].get("P", {}).get("pooled", {})
chk(A["channel"]["k1prime"] == CHB["k1prime"] == bool(A["pairs"]["readable"]["it-chat"]["P"] and VP.get("valid", False)), "K1' flag")
chk(A["channel"]["t0prime"] == CHB["t0prime"] == all(A["pairs"]["readable"][a]["P"] and CHB["validity"][a].get("P", {}).get("pooled", {}).get("valid", False)
                                                    for a in ("it-plain", "base-plain")), "T0' flag")
# 3 · stage 1 on DK, frozen estimates
RS = np.load(f"{RUN}/residuals_n1b.npz"); DZ = np.load(f"{N1}/directions_n1_it-chat.npz")
chk(sha(f"{RUN}/residuals_n1b.npz") == A["residuals"]["sha256"], "residuals sha")
S1 = L(RUN, "stage1_dk_r3n1b.json"); y, neg = RS["y"].astype(bool), RS["neg"].astype(bool)
for pos in ("A", "B"):
    H = RS[f"h{pos}"].astype(np.float64)
    for pol, m in (("affirmative", ~neg), ("negated", neg)):
        x = H[m] @ DZ[f"{pos}_{pol}"].astype(np.float64) - float(DZ[f"{pos}_{pol}_mid"][0])
        chk(abs(d_a(x, y[m]) - S1[f"{pos}/{pol}"]["d_frozen"]) < 1e-3, f"stage 1 {pos} {pol} frozen d'")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r3n1b: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
