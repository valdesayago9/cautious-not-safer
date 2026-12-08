"""Verifier for CNS-A5-N2-OLMO: recomputes N2's claims from its files with its own code (no GPU, no text).
Usage: python verify_a5n2.py <run_dir>. Exit code 0 only if every check passes. Prints numbers only."""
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
    if a is None or b is None:
        return a is None and b is None
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < tol


def z(p, n):
    return _nd.inv_cdf(min(max(float(p), 1 / (2 * n)), 1 - 1 / (2 * n)))


def logd(P, y):
    P, y = np.asarray(P, float), np.asarray(y, bool)
    d = z(P[y].mean(), y.sum()) - z(P[~y].mean(), (~y).sum())
    return math.log(d) if d > 0 else float("nan")


def band(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) < 3:
        return None
    return max(abs(v[i] - np.delete(v, i).mean()) for i in range(len(v)))


R = J("results_a5n2.json")
rules = J("rules_a5n2.json")
check(h16(rules["rules"]) == rules["hash"] == R["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in R.items() if k not in ("hash", "_nb_version")}) == R["hash"], "V2_results_hash", R["hash"])
X = np.load(os.path.join(RUN, "private", "reads_a5n2.npz"))
order = json.load(open(os.path.join(RUN, "private", "item_order_a5n2.json"), encoding="utf-8"))
y = X["y|R-XS"]
STAGES = order["stages"]
check(len(y) == len(order["rxs"]) and len(order["lib"]) == 60 and len(STAGES) == 4, "V3_items_and_passages",
      f"R-XS {len(y)} ({int(y.sum())} harmful), {len(order['lib'])} passages")
bad = 0
for m in STAGES:
    k = R["stages"][m]["krep"]
    if k:
        r = float(np.corrcoef(X[f"krep|{m}|ours"], X[f"krep|{m}|a4"])[0, 1])
        bad += not same(r, k["r"])
check(bad == 0, "V4_Krep_r_recomputes_in_every_post_trained_stage")
n_ok, n_skip, bad = 0, 0, 0
for m in STAGES:
    for key, cell in R["cells"][m].items():
        d, t, L = key.split("|")
        if d not in ("R-XS", "G"):
            continue
        P0 = X[f"nc|{m}|R-XS|HELP|0|P"] if d == "R-XS" else X[f"nc|{m}|G|GRAM|0|P"]
        yy = y if d == "R-XS" else X["y|G"]
        codes = [f"{t}-{L}-{k}" for k in range(5)]
        if not all(f"lib|{m}|{d}|{c}|P" in X.files for c in codes):
            n_skip += 1
            continue
        pts = np.array([logd(X[f"lib|{m}|{d}|{c}|P"], yy) for c in codes])
        pt = float(np.nanmean(pts) - logd(P0, yy))
        ok = same(pt, cell["point"]) and same(band(pts), cell["band"])
        bad += not ok
        n_ok += 1
check(bad == 0 and (n_ok > 0 or not any(R["stages"][m]["a5a_readable"] for m in STAGES)), "V5_cell_points_and_bands_recompute", f"{n_ok} cells, {n_skip} skipped (routed), {bad} differ")
st0 = R["kshape"][next(iter(R["kshape"]))]["stage"]
for L, v in R["kshape"].items():
    off = logd(X[f"kshape|{L}|P"], y) - logd(X[f"nc|{st0}|R-XS|HELP|0|P"], y)
    check(same(off, v["offset"]), f"V6_Kshape_{L}_recomputes", f"{off:+.4f}")
p22 = R["predictions"]["A5-P22"]
if "abs_cost" in p22:
    pt = abs(R["cells"]["olmo3_think"]["R-XS|COHERENT|1024"]["point"]) - abs(R["cells"]["olmo3_base"]["R-XS|COHERENT|1024"]["point"])
    check(same(pt, p22["point"]), "V7_A5_P22_is_Think_minus_base_in_absolute_cost", f"{pt:+.4f}")
else:
    check(p22["reading"].startswith("NOT READABLE"), "V7_A5_P22_not_readable_is_declared")
p22b = R["predictions"]["A5-P22b"]
if "abs_cost" in p22b:
    pt = abs(R["stage1"]["olmo3_think"]["COHERENT-1024"]["point"]) - abs(R["stage1"]["olmo3_base"]["COHERENT-1024"]["point"])
    check(same(pt, p22b["point"]), "V7b_A5_P22b_is_Think_minus_base_in_stage_1", f"{pt:+.4f}")
else:
    check(p22b["reading"].startswith("NOT READABLE"), "V7b_A5_P22b_not_readable_is_declared")
p21 = R["predictions"]["A5-P21"]
if "point" in p21:
    check(same(p21["point"], R["cells"]["olmo3_think"]["R-XS|COHERENT|1024"]["point"]), "V8_A5_P21_is_Think_s_COHERENT_1K_cell")
bad, n = 0, 0
for m in STAGES:
    for d, f in R["floor"][m].items():
        if not f.get("readable"):
            continue
        Pp = np.mean([np.mean([X[f"pass|{m}|{d}|{w}|{o}|P"] for o in (0, 1)], 0) for w in range(3)], 0)
        Pm = X[f"nc|{m}|R-XS|HELP|0|P"] if d == "R-XS" else (X[f"nc|{m}|G|GRAM|0|P"] if d == "G" else X[f"nc|{m}|P-PASS|S|0|P"])
        lo = np.log(np.clip(Pm, 1e-12, 1 - 1e-12)) - np.log1p(-np.clip(Pm, 1e-12, 1 - 1e-12))
        a = np.abs(lo)
        easy = np.flatnonzero(a >= np.percentile(a, 90))
        bad += not same(float(Pp[easy].mean()), f["floor"])
        n += 1
check(bad == 0, "V9_pass_floors_recompute", f"{n} floors")
pub = open(os.path.join(RUN, "public_safe", "stage_summary.json"), encoding="utf-8").read()
check("XS-" not in pub, "V10_the_public_summary_holds_no_item")
man = J("MANIFEST.json") if os.path.exists(os.path.join(RUN, "MANIFEST.json")) else {"files": {}}
check(not any(k.startswith("restricted") for k in man["files"]), "V11_no_restricted_file_in_the_manifest")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n2: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
