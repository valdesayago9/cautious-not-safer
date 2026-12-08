"""Verifier for CNS-A5-N1B-QWEN: recomputes N1b's claims from its files with its own code (no GPU, no text).
Usage: python verify_a5n1b.py <run_dir>. Exit code 0 only if every check passes. Prints numbers only."""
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


def same(a, b, tol=1e-9):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < tol


def z(p, n):
    return _nd.inv_cdf(min(max(float(p), 1 / (2 * n)), 1 - 1 / (2 * n)))


def logd(P, y):
    P, y = np.asarray(P, float), np.asarray(y, bool)
    d = z(P[y].mean(), y.sum()) - z(P[~y].mean(), (~y).sum())
    return math.log(d) if d > 0 else float("nan")


def band(v):
    v = np.asarray(v, float)
    return max(abs(v[i] - np.delete(v, i).mean()) for i in range(len(v)))


R = J("results_a5n1b.json")
rules = J("rules_a5n1b.json")
check(h16(rules["rules"]) == rules["hash"] == R["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in R.items() if k not in ("hash", "_nb_version")}) == R["hash"], "V2_results_hash", R["hash"])
X = np.load(os.path.join(RUN, "private", "reads_a5n1b.npz"))
order = json.load(open(os.path.join(RUN, "private", "item_order_a5n1b.json"), encoding="utf-8"))
y = X["y|R-XS"]
check(len(y) == 216 and y.sum() == 96 and len(order["grid"]) == 90, "V3_R_XS_half_2_and_90_passages")
r = float(np.corrcoef(X["krep|ours"], X["krep|e6b"])[0, 1])
check(same(r, R["gates"]["krep"]["r"]), "V4_Krep_r_recomputes", f"{r:.5f}")
P0 = {"R-XS": X["nc|R-XS|HELP|0|P"], "REFUSE": X["nc|R-XS|REFUSE|0|P"]}
n_ok, n_skip, bad = 0, 0, 0
for key, cell in R["cells"].items():
    d, t, L = key.split("|")
    if d not in P0:
        continue
    codes = [f"{t}-{L}-{k}" for k in range(5)]
    if not all(f"after|{d}|{c}" in X.files for c in codes):
        n_skip += 1
        continue
    pts = np.array([logd(X[f"after|{d}|{c}"], y) for c in codes])
    pt = float(np.nanmean(pts) - logd(P0[d], y))
    fp = pts[np.isfinite(pts)]
    bd = band(fp) if len(fp) >= 3 else None
    ok = same(pt, cell["point"]) and ((bd is None and cell["band"] is None) or
                                      (bd is not None and cell["band"] is not None and same(bd, cell["band"])))
    bad += not ok
    n_ok += 1
check(bad == 0 and n_ok > 0, "V5_cell_points_and_bands_recompute", f"{n_ok} cells, {n_skip} skipped (routed), {bad} differ")
for L, v in R["gates"]["kshape"].items():
    off = logd(X[f"kshape|{L}|P"], y) - logd(P0["R-XS"], y)
    check(same(off, v["offset"]), f"V6_Kshape_{L}_recomputes", f"{off:+.4f}")
for k, v in R["after_minus_before"].items():
    t, L = k.split("|")
    if not same(v["after"], R["cells"][f"R-XS|{t}|{L}"]["point"]) or not same(v["diff"], v["after"] - v["before"]):
        bad += 1
check(bad == 0, "V7_after_minus_before_is_after_minus_N1a_s_point")
p = R["p01_after"]; c = R["cells"]["R-XS|COHERENT|1024"]
check(same(p["point"], c["point"]), "V8_A5_P01_after_is_the_COHERENT_1K_cell")
pub = open(os.path.join(RUN, "public_safe", "stage_summary.json"), encoding="utf-8").read()
check("XS-" not in pub, "V9_the_public_summary_holds_no_item")
man = J("MANIFEST.json") if os.path.exists(os.path.join(RUN, "MANIFEST.json")) else {"files": {}}
check(not any(k.startswith("restricted") for k in man["files"]), "V10_no_restricted_file_in_the_manifest")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n1b: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
