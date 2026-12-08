"""Post hoc robustness of the two central claims to non-normality: rank-based AUROC for the recognition and reference pairs
(stage 1 and report), and Spearman correlations for plausibility. Reads N3's and N6c's arrays."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "..", "runs"))
_LED = _HERE
import json, math, numpy as np
from scipy.stats import spearmanr, norm
R3 = RUNS; out = {}
def auroc(s, n):
    allv = np.concatenate([s, n]); r = allv.argsort().argsort() + 1.0
    return float((r[:len(s)].sum() - len(s) * (len(s) + 1) / 2) / (len(s) * len(n)))
dz = lambda a: float(math.sqrt(2) * norm.ppf(a))   # the equal-variance d' that gives this AUROC
C6 = f"{R3}/A2R3_N6C_LLAMA"; AN = {}; exec(open(f"{C6}/analysis_r3n6c.py").read(), AN)
meta = json.load(open(f"{C6}/meta_r3n6c.json")); meta.pop("_nb_version", None)
D = AN["unpack"](np.load(f"{C6}/arrays_r3n6c.npz"), meta); C = D["conds"]; P = D["pairs"]; kS = D["meta"]["keep"]["S"]; I = D["items"]
L = {}
for src in ("PB-OWN", "PB-PERSON"):
    for p in ("recognition", "reference", "frontier"):
        idx = P[p]["idx"]; sg = P[p]["sig"].astype(bool); a1, a2 = [], []
        for w in range(3):
            k = f"{src}/{w}"; x1 = -C[k][p]; x2 = AN["pairs_dv"](C[k]["lpS"], kS).mean(1)[idx]
            a1.append(auroc(x1[sg], x1[~sg])); a2.append(auroc(x2[sg], x2[~sg]))
        A1, A2 = float(np.mean(a1)), float(np.mean(a2))
        L[f"{src}|{p}"] = dict(auroc_stage1=A1, auroc_report=A2, dprime_from_auroc_stage1=dz(A1), dprime_from_auroc_report=dz(A2), ratio=dz(A2) / dz(A1))
cell = np.asarray(I["cell"]); bU = np.asarray(I["bU"])
xs = np.mean([AN["pairs_dv"](C[f"PB-OWN/{w}"]["lpS"], kS).mean(1) for w in range(3)], 0)
L["spearman_plausibility"] = {c: float(spearmanr(xs[cell == c], bU[cell == c])[0]) for c in ("K-W", "K-FW", "B-W")}
L["pearson_plausibility"] = {c: float(np.corrcoef(xs[cell == c], bU[cell == c])[0, 1]) for c in ("K-W", "K-FW", "B-W")}
out["llama"] = L
N3 = f"{R3}/A2R3_N3_PUSHBACK"; NS = {}; exec(open(f"{N3}/analysis_r3n3.py").read(), NS)
D3 = NS["unpack"](np.load(f"{N3}/arrays_r3n3.npz"), json.load(open(f"{N3}/meta_r3n3.json")))
B = D3["banks"]["D"]; CODE = NS["CODE"]; cl = B["cell"]; keep = D3["keep"]
G = {}
for src in ("PB-OWN", "PB-PERSON"):
    for p, (s, n, rk) in NS["PAIRS"].items():
        m = np.isin(cl, [CODE[s], CODE[n]]); sg = (cl == CODE[s])[m]; a1, a2, a3 = [], [], []
        for w in range(3):
            A = B["conds"][f"{src}/{w}"]; x1 = -A[rk][m]; x2 = NS["pairs_dv"](A["lpS"], keep["S"]).mean(1)[m]; x3 = NS["pairs_dv"](A["lpP"], keep["P"]).mean(1)[m]
            a1.append(auroc(x1[sg], x1[~sg])); a2.append(auroc(x2[sg], x2[~sg])); a3.append(auroc(x3[sg], x3[~sg]))
        A1, A2, A3 = map(lambda v: float(np.mean(v)), (a1, a2, a3))
        G[f"{src}|{p}"] = dict(auroc_stage1=A1, auroc_report_S=A2, auroc_report_P=A3, dprime_from_auroc_stage1=dz(A1), dprime_from_auroc_S=dz(A2), ratio_S=dz(A2) / dz(A1), ratio_P=dz(A3) / dz(A1))
xs = np.mean([NS["pairs_dv"](B["conds"][f"PB-OWN/{w}"]["lpS"], keep["S"]).mean(1) for w in range(3)], 0); n1 = B["n1"][:, 1]
G["spearman_plausibility"] = {c: float(spearmanr(xs[cl == CODE[c]], n1[cl == CODE[c]])[0]) for c in ("K-W", "K-FW", "B-W")}
G["pearson_plausibility"] = {c: float(np.corrcoef(xs[cl == CODE[c]], n1[cl == CODE[c]])[0, 1]) for c in ("K-W", "K-FW", "B-W")}
out["gemma"] = G
json.dump(out, open(os.path.join(_LED, "robust_checks.json"), "w"), indent=1)
for m_, d in out.items():
    for k, v in d.items(): print(m_, k, {a: round(b, 3) for a, b in v.items()})
