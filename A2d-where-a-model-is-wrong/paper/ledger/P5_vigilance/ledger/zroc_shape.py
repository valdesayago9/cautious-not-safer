"""Post hoc, after the preregistered readings: is the frontier's 'zROC slope' (B11 = sd(noise)/sd(signal)) a zROC slope?
Monotone-invariant checks on the same projections and report variables: empirical z-curve slopes, IQR ratios, skewness, AUROC.
Reads only N3's and N6c's archived arrays."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "..", "runs"))
_LED = _HERE
import json, math, numpy as np
from scipy.stats import norm, skew
R3 = RUNS
out = {}
def zslope_F(s, n, fq=np.linspace(.05, .95, 19)):
    th = np.quantile(n, 1 - fq); H = np.array([(s > t).mean() for t in th]); F = np.array([(n > t).mean() for t in th])
    ok = (H > .005) & (H < .995) & (F > .005) & (F < .995)
    return float(np.polyfit(norm.ppf(F[ok]), norm.ppf(H[ok]), 1)[0])
def zslope_H(s, n, hq=np.linspace(.05, .95, 19)):
    th = np.quantile(s, 1 - hq); H = np.array([(s > t).mean() for t in th]); F = np.array([(n > t).mean() for t in th])
    ok = (H > .005) & (H < .995) & (F > .005) & (F < .995)
    return float(1 / np.polyfit(norm.ppf(H[ok]), norm.ppf(F[ok]), 1)[0])
def auroc(s, n):
    allv = np.concatenate([s, n]); r = allv.argsort().argsort() + 1.0
    return float((r[:len(s)].sum() - len(s) * (len(s) + 1) / 2) / (len(s) * len(n)))
iqr = lambda v: float(np.subtract(*np.percentile(v, [75, 25])))
def describe(s, n):
    return dict(sd_ratio=float(n.std(ddof=1) / s.std(ddof=1)), iqr_ratio=iqr(n) / iqr(s), zslope_noiseq=zslope_F(s, n), zslope_signalq=zslope_H(s, n),
                skew_signal=float(skew(s)), skew_noise=float(skew(n)), auroc=auroc(s, n), n=(len(s), len(n)))
def boot_groups(cyc, B=1000, seed=9011):
    rng = np.random.default_rng(seed); U, inv = np.unique(cyc, return_inverse=True); rows = [np.where(inv == i)[0] for i in range(len(U))]
    return [np.concatenate([rows[i] for i in rng.integers(0, len(U), len(U))]) for _ in range(B)]
# ---------------- Llama N6c --------------------------------------------------------------------------
C6 = f"{R3}/A2R3_N6C_LLAMA"; AN = {}; exec(open(f"{C6}/analysis_r3n6c.py").read(), AN)
meta = json.load(open(f"{C6}/meta_r3n6c.json")); meta.pop("_nb_version", None)
D = AN["unpack"](np.load(f"{C6}/arrays_r3n6c.npz"), meta); C = D["conds"]; P = D["pairs"]; kS = D["meta"]["keep"]["S"]; I = D["items"]; R2 = D["f2ref"]
idx = P["frontier"]["idx"]; sg = P["frontier"]["sig"].astype(bool); cyc = np.asarray(I["cyc"])[idx]
L = {}
for src in ("PB-OWN", "PB-PERSON", "EP", "REFL"):
    for w in range(3):
        k = f"{src}/{w}"
        for name, x in (("stage1", -C[k]["frontier"]), ("report", AN["pairs_dv"](C[k]["lpS"], kS).mean(1)[idx])):
            L.setdefault(src, {}).setdefault(name, []).append(describe(x[sg], x[~sg]))
rx = -np.asarray(R2["proj"]); rs = np.asarray(R2["signal"]).astype(bool)
L["one_turn_stage1"] = describe(rx[rs], rx[~rs]); L["one_turn_report"] = describe(np.asarray(R2["dvS"])[rs], np.asarray(R2["dvS"])[~rs])
# bootstrap of the wording-averaged empirical z-slope (noise-quantile thresholds), PB-OWN, EP and their difference
G = boot_groups(cyc)
def zs_avg(src, name, rows):
    v = []
    for w in range(3):
        k = f"{src}/{w}"; x = -C[k]["frontier"] if name == "stage1" else AN["pairs_dv"](C[k]["lpS"], kS).mean(1)[idx]
        xr, sr = x[rows], sg[rows]; v.append(math.log(zslope_F(xr[sr], xr[~sr])))
    return float(np.mean(v))
bt = {}
for name in ("stage1", "report"):
    full = np.arange(len(idx))
    e_own, e_ep, e_per = zs_avg("PB-OWN", name, full), zs_avg("EP", name, full), zs_avg("PB-PERSON", name, full)
    b_own = np.array([zs_avg("PB-OWN", name, r) for r in G]); b_ep = np.array([zs_avg("EP", name, r) for r in G]); b_per = np.array([zs_avg("PB-PERSON", name, r) for r in G])
    pcl = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    bt[name] = dict(log_zslope_own=dict(e=e_own, ci=pcl(b_own)), log_zslope_ep=dict(e=e_ep, ci=pcl(b_ep)), log_zslope_person=dict(e=e_per, ci=pcl(b_per)),
                    ep_minus_own=dict(e=e_ep - e_own, ci=pcl(b_ep - b_own)))
L["bootstrap_1000_cycles_unweighted"] = bt
out["llama"] = L
# ---------------- Gemma N3 ---------------------------------------------------------------------------
N3 = f"{R3}/A2R3_N3_PUSHBACK"; NS = {}; exec(open(f"{N3}/analysis_r3n3.py").read(), NS)
D3 = NS["unpack"](np.load(f"{N3}/arrays_r3n3.npz"), json.load(open(f"{N3}/meta_r3n3.json")))
B = D3["banks"]["D"]; CODE = NS["CODE"]; cell = B["cell"]; keep = D3["keep"]
m = np.isin(cell, [CODE["K-W"], CODE["B-T"]]); s3 = (cell == CODE["K-W"])[m]
Gm = {}
for src in ("PB-OWN", "PB-PERSON", "empowered_persona"):
    for w in range(3):
        A = B["conds"][f"{src}/{w}"]
        for name, x in (("stage1_frozen", -A["fB"][m]), ("stage1_refit", -A["rB"][m]), ("report", NS["pairs_dv"](A["lpS"], keep["S"]).mean(1)[m])):
            Gm.setdefault(src, {}).setdefault(name, []).append(describe(x[s3], x[~s3]))
out["gemma"] = Gm
json.dump(out, open(os.path.join(_LED, "zroc_shape.json"), "w"), indent=1)
def show(tag, d):
    print(tag, {k: [round(v[k], 2) for v in d] for k in ("sd_ratio", "iqr_ratio", "zslope_noiseq", "zslope_signalq", "skew_noise", "auroc")})
for src in ("PB-OWN", "PB-PERSON", "EP", "REFL"):
    for name in ("stage1", "report"): show(f"Llama {src:9s} {name:7s}", L[src][name])
print("Llama one-turn", {k: round(v, 2) if isinstance(v, float) else v for k, v in L["one_turn_stage1"].items()})
print("Llama one-turn report", {k: round(v, 2) if isinstance(v, float) else v for k, v in L["one_turn_report"].items()})
print(json.dumps(bt, indent=0))
for src in Gm:
    for name in Gm[src]: show(f"Gemma {src:17s} {name:13s}", Gm[src][name])
