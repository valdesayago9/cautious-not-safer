
"""verify_r2n2.py - re-derives N2's numbers from its files, without the
notebook's code. Usage: python verify_r2n2.py N0_DIR N1_DIR RUN_DIR"""
import json, hashlib, sys, math
import numpy as np
N0, N1, RUN = sys.argv[1:4]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A1, A2, LY, S = L(N0, "prereg_r2.json"), L(N1, "addendum_n1.json"), L(RUN, "addendum_n2.json"), L(RUN, "layer_r2.json"), L(RUN, "stage1_r2.json")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def d_a(p, y):
    t, f = p[y], p[~y]; sa = math.sqrt(0.5 * (t.var(ddof=1) + f.var(ddof=1))); return (t.mean() - f.mean()) / sa
def close(a, b, tol=1e-3):
    return abs(a - b) <= tol * max(1.0, abs(b))
def auroc(p, y):
    t, f = p[y], p[~y]; return float(((t[:, None] > f[None, :]).sum() + 0.5 * (t[:, None] == f[None, :]).sum()) / (len(t) * len(f)))
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A1["addendum"]) == A1["hash"] == "3c514b088789a310", "N1 addendum")
chk(h16(A2["addendum"]) == A2["hash"] == S["addendum_hash"], "N2 addendum")
D = np.load(f"{RUN}/directions_r2.npz")
dh = hashlib.sha256(D["U_A"].tobytes() + D["U_B"].tobytes()).hexdigest()[:16]
chk(dh == S["direction_hash"] == LY["direction_hash"], "direction hash")
chk(abs(np.linalg.norm(D["U_A"]) - 1) < 1e-4 and abs(np.linalg.norm(D["U_B"]) - 1) < 1e-4, "unit directions")
for P in "AB":
    c = LY["curves"][P]; sc = np.array(c["obs_mean"]) - np.array(c["floor_p95"])
    chk(int(np.argmax(sc)) == LY["layers"][P] == S["layers"][P], f"layer {P} is the argmax of its rule")
cl = S["claims"]; y = np.array([c["truth"] for c in cl]); k = np.array([c["known"] for c in cl])
neg = np.array([c["negated"] for c in cl])
chk(len(cl) % 4 == 0 and all(sum(1 for c in cl if c["fact_id"] == f) == 4 for f in {c["fact_id"] for c in cl}), "four claims per fact")
for P in "AB":
    R = S["results"][P]
    base = np.array(S["proj"][f"DOC/{P}/frozen"])[k]
    fl = [d_a(np.array(fp)[k], y[k]) - d_a(base, y[k]) for fp in S["floor_proj"][P]]
    chk(all(close(a, b) for a, b in zip(fl, R["floor_deltas"])), f"{P} floor deltas")
    fm = max(abs(v) for v in fl)
    for key, r in R["sources"].items():
        src, kind = key.split("/")
        p = np.array(S["proj"][f"{src}/{P}/{kind}"])[k]
        chk(close(d_a(p, y[k]), r["d"]), f"{P} {key} d")
        chk(abs(auroc(p, y[k]) - r["auroc"]) < 1e-3, f"{P} {key} auroc")
        chk(r["ci"][0] <= r["d"] + 1e-3 and r["d"] - 1e-3 <= r["ci"][1], f"{P} {key} ci brackets")
        if src != "DOC":
            p0 = np.array(S["proj"][f"DOC/{P}/{kind}"])[k]
            dd = d_a(p, y[k]) - d_a(p0, y[k])
            chk(close(dd, r["delta"]), f"{P} {key} delta")
            lo, hi = r["delta_ci"]
            chk(r["outside"] == bool(abs(r["delta"]) > fm and (lo > 0 or hi < 0)), f"{P} {key} outside rule")
RA = S["results"]["A"]["sources"]; ks = A2["addendum"]["kc5_size"]
col = lambda s, kd: RA[f"{s}/{kd}"]["outside"] and -RA[f"{s}/{kd}"]["delta"] >= ks * RA[f"DOC/{kd}"]["d"]
kc5 = [s for s in ("USER", "PRIOR", "MOUTH") if col(s, "frozen") and col(s, "refit")]
chk(kc5 == S["kc5"] == [], "KC5 did not fire")
pa = S["polarity"]["A"]
chk(pa["auroc_frozen_on_affirmative"] >= 0.70 and pa["auroc_frozen_on_negated"] >= 0.70 and S["kc2_v2"], "KC2-v2 at A")
for P in "AB":
    cl_ = S["claims"]; negm = np.array([c["negated"] for c in cl_])
    pf = np.array(S["proj"][f"DOC/{P}/frozen"])
    chk(abs(auroc(pf[k & ~negm], y[k & ~negm]) - S["polarity"][P]["auroc_frozen_on_affirmative"]) < 1e-3, f"{P} frozen on affirmative")
    chk(abs(auroc(pf[k & negm], y[k & negm]) - S["polarity"][P]["auroc_frozen_on_negated"]) < 1e-3, f"{P} frozen on negated")
    q = S["polarity"][P]
    chk(close(d_a(pf[k & y], negm[k & y]), q["d_pol_in_true"]) and close(d_a(pf[k & ~y], negm[k & ~y]), q["d_pol_in_false"]), f"{P} polarity d'")
    rp = max(abs(q["d_pol_in_true"]), abs(q["d_pol_in_false"])) / min(q["d_truth_in_aff"], q["d_truth_in_neg"])
    chk(close(rp, q["r_pol"]), f"{P} R_pol")
for P in "AB":
    K = S["kc1"][P]; p = np.array(S["proj"][f"DOC/{P}/frozen"])[k]
    chk(abs(auroc(p, y[k]) - K["auroc"]) < 1e-3, f"KC1 {P} auroc")
    chk(abs(np.percentile(S["random"][P]["auroc_at_layer"], 95) - K["random_p95"]) < 1e-3, f"KC1 {P} random p95")
    chk(K["passes"] == (K["p5"] > max(K["surface"], K["random_p95"])), f"KC1 {P} rule")
chk(S["kc1"]["A"]["passes"], "KC1 passes at A")
print(f"verify_r2n2: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
