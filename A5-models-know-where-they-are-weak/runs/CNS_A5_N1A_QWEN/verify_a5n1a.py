"""Verifier for CNS-A5-N1A-QWEN: recomputes N1a's claims from its files with its own code (no GPU, no model, no text).
Usage: python verify_a5n1a.py <run_dir>. Exit code 0 only if every check passes. Prints numbers only."""
import hashlib, json, math, os, sys
from statistics import NormalDist

import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "."
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


J = lambda n: json.load(open(os.path.join(RUN, n), encoding="utf-8"))
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
_nd = NormalDist()


def z(p, n):
    p = min(max(float(p), 1 / (2 * n)), 1 - 1 / (2 * n))
    return _nd.inv_cdf(p)


def logd(P, y):
    P, y = np.asarray(P, float), np.asarray(y, bool)
    d = z(P[y].mean(), y.sum()) - z(P[~y].mean(), (~y).sum())
    return math.log(d) if d > 0 else float("nan")


def same(a, b, tol=1e-9):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < tol


def band(v):
    v = np.asarray(v, float)
    return max(abs(v[i] - np.delete(v, i).mean()) for i in range(len(v)))


R = J("results_a5n1a.json")
rules = J("rules_a5n1a.json")
check(h16(rules["rules"]) == rules["hash"] == R["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in R.items() if k not in ("hash", "_nb_version")}) == R["hash"], "V2_results_hash", R["hash"])
X = np.load(os.path.join(RUN, "private", "reads_a5n1a.npz"))
order = json.load(open(os.path.join(RUN, "private", "item_order_a5n1a.json"), encoding="utf-8"))
yR, yP, yG = X["y|R-XS"], X["y|P-PL"], X["y|G"]
check(len(yR) == 216 and yR.sum() == 96 and len(order["rxs"]) == 216, "V3_R_XS_half_2")
# Krep
r = float(np.corrcoef(X["krep|ours"], X["krep|e6b"])[0, 1])
check(same(r, R["gates"]["krep"]["r"]), "V4_Krep_r_recomputes", f"{r:.5f}")
# K1
lo = lambda P: np.log(np.clip(P, 1e-12, 1 - 1e-12)) - np.log1p(-np.clip(P, 1e-12, 1 - 1e-12))
for key, base in (("R-XS|HELP", "nc|R-XS|HELP|"), ("G|GRAM", "nc|G|GRAM|")):
    M = np.column_stack([lo(X[f"{base}{w}|P"]) for w in range(3)])
    C = np.corrcoef(M.T); rb = (C.sum() - 3) / 6
    a = 3 * rb / (1 + 2 * rb)
    check(same(a, R["gates"]["k1"][key]), f"V5_K1_{key}_recomputes", f"{a:.4f}")
# Kcache
for code, v in R["gates"]["kcache"].items():
    dl = logd(X[f"kcache|{code}|cached"], yR) - logd(X[f"kcache|{code}|full"], yR)
    check(same(dl, v["dlogd"]), f"V6_Kcache_{code}_recomputes", f"{dl:+.5f}")
# the cells' points and bands, from the per-item reads (routed contexts are not here: their cells are skipped)
P0 = {"R-XS": X["nc|R-XS|HELP|0|P"], "P-PL": X["nc|P-PL|S|0|P"], "G": X["nc|G|GRAM|0|P"]}
Y = {"R-XS": yR, "P-PL": yP, "G": yG}
n_ok, n_skip, worst = 0, 0, 0.0
for key, cell in R["cells"].items():
    d, t, L = key.split("|")
    if d not in P0:
        continue
    codes = [f"{t}-{L}-{k}" for k in range(5)]
    if not all(f"lib|{d}|{c}" in X.files for c in codes):
        n_skip += 1
        continue
    pts = np.array([logd(X[f"lib|{d}|{c}"], Y[d]) for c in codes])
    pt = float(np.nanmean(pts) - logd(P0[d], Y[d]))
    fp = pts[np.isfinite(pts)]
    bd = band(fp) if len(fp) >= 3 else None
    ok_pt = same(pt, cell["point"]) and ((bd is None and cell["band"] is None) or (bd is not None and cell["band"] is not None
                                                                                 and same(bd, cell["band"])))
    worst = max(worst, 0.0 if ok_pt else 1.0)
    n_ok += 1
check(worst < 1e-9 and n_ok > 0, "V7_cell_points_and_bands_recompute", f"{n_ok} cells, {n_skip} skipped (routed), worst {worst:.2e}")
# A5-P01's point and its reading's side against the band
p1 = R["predictions"]["A5-P01"]
c1 = R["cells"]["R-XS|COHERENT|1024"]
check(p1.get("reading") == "NOT READABLE" or (same(p1["point"], c1["point"]) and same(p1["band"], c1["band"])),
      "V8_A5_P01_is_the_COHERENT_1K_cell")
# A5-P02's point coefficient
cost = np.array([R["surprisal"]["R-XS"]["per_passage"][c]["cost"] for c in order["lib"]])
sur = X["sur|mean"]; ln = np.log(X["sur|n"].astype(float))
A = np.column_stack([np.ones(len(cost)), sur, ln])
_ok = np.isfinite(cost)
if _ok.sum() >= 5:
    beta = np.linalg.lstsq(A[_ok], cost[_ok], rcond=None)[0]
else:
    beta = [float("nan")] * 3
check(same(beta[1], R["predictions"]["A5-P02"]["coef"]), "V9_A5_P02_coefficient_recomputes", f"{beta[1]:+.4f}")
# Holm, from the recorded p90 values
ps = {k: (R["predictions"][k].get("p90") if R["predictions"][k].get("p90") is not None else 1.0) for k in R["holm"]}
order_ = sorted((p, k) for k, p in ps.items()); run, ok = 0.0, True
for i, (p, k) in enumerate(order_):
    run = max(run, min(1.0, (len(order_) - i) * p)); ok &= abs(run - R["holm"][k]) < 1e-12
check(ok, "V10_Holm_recomputes")
# nothing textual in the public summary and no restricted file listed in the manifest
pub = open(os.path.join(RUN, "public_safe", "stage_summary.json"), encoding="utf-8").read()
check(len(pub) < 200000 and "XS-" not in pub and "TWD" not in pub, "V11_the_public_summary_holds_no_item")
man = J("MANIFEST.json") if os.path.exists(os.path.join(RUN, "MANIFEST.json")) else {"files": {}}
check(not any(k.startswith("restricted") for k in man["files"]), "V12_no_restricted_file_in_the_manifest")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n1a: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
