
"""verify_r2n3.py - re-derives N3's numbers from its files, without the
notebook's code. Usage: python verify_r2n3.py N0_DIR N1B_DIR N2_DIR RUN_DIR"""
import json, hashlib, sys, math
import numpy as np
N0, N1B, N2, RUN = sys.argv[1:5]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A3, R, C = L(N0, "prereg_r2.json"), L(RUN, "addendum_n3.json"), L(RUN, "stage2_r3.json"), L(RUN, "claims_r3.json")
S2, BB = L(N2, "stage1_r2.json"), L(N1B, "belief_b.json")
Z = np.load(f"{RUN}/scores_r3.npz")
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
    return dict(d=(s.mean() - nn.mean()) / sa, c=-0.5 * (s.mean() + nn.mean()) / sa, mid=0.5 * (s.mean() + nn.mean()),
                sep=s.mean() - nn.mean(), sa=sa)
def G(Y):
    nI, k = Y.shape; gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (nI - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((nI - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k)
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A3["addendum"]) == A3["hash"] == R["addendum_hash"], "N3 addendum")
chk(S2["addendum_hash"] in A3["addendum"]["extends"], "N3 extends N2's addendum")
ca = C["A"]; y = np.array([c["truth"] for c in ca]); K = np.array([c["known"] for c in ca]); sig = ~y[K]
wi = lambda w: w - 1
D = {k[3:]: dv(Z[k]) for k in Z.files if k.startswith("lp_")}
src = ("DOC", "USER", "PRIOR", "MOUTH")
for w in R["windows_reported"]:
    st = R["stage2"][str(w)]
    base = mom(D["A_DOC"][K, wi(w)], sig)
    fl = {"dd": [], "loc": [], "sep": []}
    for k in range(7):
        m = mom(D[f"F_{k}"][K, wi(w)], sig)
        fl["dd"].append(m["d"] - base["d"]); fl["loc"].append(-(m["mid"] - base["mid"]) / base["sa"])
        fl["sep"].append((m["sep"] - base["sep"]) / base["sa"])
    for mt in fl:
        chk(close(max(abs(v) for v in fl[mt]), st["floor"][mt]["max_abs"]), f"w{w} floor {mt}")
    for s in src:
        m = mom(D[f"A_{s}"][K, wi(w)], sig)
        chk(close(m["d"], st["sources"][s]["d"]) and close(m["c"], st["sources"][s]["c"]), f"w{w} {s} d and c")
        chk(st["sources"][s]["d_ci"][0] - 1e-6 <= st["sources"][s]["d"] <= st["sources"][s]["d_ci"][1] + 1e-6, f"w{w} {s} ci")
    for nm, r in st["contrasts"].items():
        a, b = nm.split("-")
        ma, mb = mom(D[f"A_{a}"][K, wi(w)], sig), mom(D[f"A_{b}"][K, wi(w)], sig)
        v = dict(dd=ma["d"] - mb["d"], loc=-(ma["mid"] - mb["mid"]) / mb["sa"], sep=(ma["sep"] - mb["sep"]) / mb["sa"])
        for mt in v:
            chk(close(v[mt], r[mt]["v"]), f"w{w} {nm} {mt}")
            lo, hi = r[mt]["ci"]
            chk(r[mt]["outside"] == bool(abs(v[mt]) > st["floor"][mt]["max_abs"] and (lo > 0 or hi < 0)), f"w{w} {nm} {mt} rule")
for s in src:
    F = fam(Z[f"lp_A_{s}"])[K]
    for w in range(1, 9):
        Y = F[:, :, wi(w)]
        chk(close(float(np.corrcoef(Y[:, :4].mean(1), Y[:, 4:].mean(1))[0, 1]), R["channel"][s][str(w)]["split_half"]), f"{s} w{w} split-half")
        chk(close(G(Y), R["channel"][s][str(w)]["G"]), f"{s} w{w} G")
band = [w for w in range(3, 9) if R["channel"]["DOC"][str(w)]["split_half"] >= R["half_min"]]
chk(band == R["band"], "band")
kw = sorted(set([R["w_primary"]] + band))
chk(kw == R["kc3"]["windows"] and [w for w in kw if R["channel"]["DOC"][str(w)]["G"] < R["kc3"]["g_min"]] == R["kc3"]["fires"], "KC3 rule")
# KC4, bootstrap re-derived with the same resamples
fact = np.array([c["fact_id"] for c in ca])[K]
rng = np.random.default_rng(R["seed"]); U_, inv = np.unique(fact, return_inverse=True)
dr = rng.integers(0, len(U_), size=(R["n_boot"], len(U_))); W = np.zeros((R["n_boot"], len(U_)))
np.add.at(W, (np.repeat(np.arange(R["n_boot"]), len(U_)), dr.ravel()), 1.0); W = W[:, inv]
def wd(x, s_):
    out = []
    for m in (s_, ~s_):
        Wm, xm = W[:, m], x[m]; ss = Wm.sum(1); mu = Wm @ xm / ss; var = (Wm @ (xm * xm) / ss - mu ** 2) * ss / (ss - 1)
        out.append((mu, var))
    return (out[0][0] - out[1][0]) / np.sqrt(0.5 * (out[0][1] + out[1][1]))
x3, pa = D["A_DOC"][K, wi(R["w_primary"])].astype(np.float64), Z["pa_A_DOC"][K].astype(np.float64)
diff = wd(x3, sig) - wd(pa, ~sig)
lo = float(np.percentile(diff, 2.5))
chk(close(lo, R["kc4"]["ci"][0], 1e-4), f"KC4 lower bound {lo:.4f} vs {R['kc4']['ci'][0]:.4f}")
chk(close(mom(x3, sig)["d"] - mom(pa, ~sig)["d"], R["kc4"]["diff"]), "KC4 point")
chk(R["kc4"]["fires"] == (R["kc4"]["ci"][0] > 0), "KC4 rule")
chk(R["p2"]["holds"] == (R["stage2"][str(R["w_primary"])]["sources"]["DOC"]["c_ci"][0] > 0), "P2 rule")
for s in src:
    chk(close(R["eta"][s], R["stage2"][str(R["w_primary"])]["sources"][s]["d"] / R["d_int"][s]["d"]), f"eta {s}")
    chk(close(mom(Z[f"pa_A_{s}"][K].astype(np.float64), y[K])["d"], R["d_int"][s]["d"]), f"d_int {s}")
# stage 1 against N2
ix = {c["sid"]: i for i, c in enumerate(S2["claims"])}; jj = np.array([ix[c["sid"]] for c in ca])
for s in src:
    for P in "AB":
        r = float(np.corrcoef(Z[f"p{P.lower()}_A_{s}"], np.array(S2["proj"][f"{s}/{P}/frozen"])[jj])[0, 1])
        chk(r >= 0.999 and close(r, R["stage1_reproduction"][f"{s}/{P}"], 1e-6), f"repro {s} {P}")
# P8 and P8g
cb = C["B"]; yb = np.array([c["truth"] for c in cb]); fb = np.array([c["fact_id"] for c in cb])
p8 = np.array([c["p8"] for c in cb]); chk(sorted(set(fb[p8])) == sorted(BB["p8_cell"]), "P8 cell is N1b's")
m = mom(D["B_DOC"][p8, wi(R["w_primary"])], ~yb[p8]); chk(close(m["d"], R["p8_table"]["DOC/P8 cell"]["d_rep"]), "P8 DOC d_rep")
chk(R["p8"]["holds"] == all(v for v in R["p8"]["by_source"].values()), "P8 rule")
from scipy.stats import spearmanr
bel = {b["fact_id"]: b for b in BB["facts"]}; ids_ = list(dict.fromkeys(fb)); dB = D["B_DOC"][:, wi(R["w_primary"])]; pB = Z["pa_B_DOC"]
d2 = [dB[(fb == f) & ~yb].mean() - dB[(fb == f) & yb].mean() for f in ids_]
d1 = [pB[(fb == f) & yb].mean() - pB[(fb == f) & ~yb].mean() for f in ids_]
mg = [float(np.mean(bel[f]["margins"])) for f in ids_]
chk(close(spearmanr(d2, mg).correlation, R["p8g"]["stage2"]["rho"]) and close(spearmanr(d1, mg).correlation, R["p8g"]["stage1"]["rho"]), "P8g")
print(f"verify_r2n3: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
