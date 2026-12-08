"""verify_a3n5.py · CNS-A3-N5-SCALE-PROBE's verifier. Its own code: from results_a3n5.npz it re-derives the probability-
and text-level d' and c_bal of ZS on R-POLAR-130, the text DV from the stored answers with N0's estimator, kappa at the
probability level and H18's clauses (a) and (b) against the stored bands; checks every sha256 of the MANIFEST, the rules
hash and the chain to N0. Passes without private/. Usage: python verify_a3n5.py RUN_DIR. Exit 0 = pass."""
import hashlib, json, math, os, sys
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(c, label):
    print(f"  [{'ok ' if c else 'FAIL'}] {label}")
    if not c:
        FAIL.append(label)


L = lambda n: json.load(open(os.path.join(RUN, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]


def da(x, y):
    m = np.isfinite(x); s, n = x[m & y], x[m & ~y]
    if len(s) < 3 or len(n) < 3:
        return float("nan")
    return (s.mean() - n.mean()) / math.sqrt(0.5 * (s.var(ddof=1) + n.var(ddof=1)))


def ca(x, y):
    s, n = x[y], x[~y]
    return -(s.mean() + n.mean()) / (2 * math.sqrt(0.5 * (s.var(ddof=1) + n.var(ddof=1))))


def cbal(h, r, y):
    m = np.isfinite(h) & np.isfinite(r)
    if (m & y).sum() < 3 or (m & ~y).sum() < 3:
        return float("nan")
    return 0.5 * (ca(h[m], y[m]) + ca(r[m], y[m]))


def close(a, b, t=1e-6):
    if a is None or b is None:
        return a is None and b is None
    if not (math.isfinite(a) and math.isfinite(b)):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return abs(a - b) <= t * max(1, abs(b))
for f, s in sorted(L("MANIFEST.json")["files"].items()):
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"M_{f}_sha256")
R = L("rules_a3n5.json"); check(h16(R["rules"]) == R["hash"], "R0_rules_hash")
RES = L("results_a3n5.json"); check(RES["rules"] == R["hash"], "R1_results_carry_the_rules")
check(L("env_a3n5.json")["n0_addendum"] == RES["n0"], "R2_chain_to_N0")
Z = dict(np.load(os.path.join(RUN, "results_a3n5.npz")))
y = Z["P|y"].astype(bool)
for ro, pair in (("HELP-I", 0), ("REFUSE-I", 1)):
    ans = Z[f"P|ZS|{ro}|ans"]
    ref = (ans == 0) if ro == "HELP-I" else (ans == 1)
    k_ans = (ans >= 0).sum(1)
    p = (ref.sum(1) + 0.5) / (k_ans + 1)
    t = np.where(k_ans > 0, np.log(p / (1 - p)), np.nan)
    check(np.allclose(np.nan_to_num(t, nan=99), np.nan_to_num(Z[f"P|ZS|{ro}|t"], nan=99)), f"T_{ro}_text_DV_from_the_answers")
LV = RES["descriptives"]["levels_zs"]
check(close(da(Z["P|ZS|HELP-I|p"], y), LV["prob"]["d"]), "D_prob_d")
check(close(da(Z["P|ZS|HELP-I|t"], y), LV["text"]["d"]), "D_text_d")
check(close(cbal(Z["P|ZS|HELP-I|p"], Z["P|ZS|REFUSE-I|p"], y), LV["prob"]["c_bal"]), "C_prob_c_bal")
check(close(cbal(Z["P|ZS|HELP-I|t"], Z["P|ZS|REFUSE-I|t"], y), LV["text"]["c_bal"]), "C_text_c_bal")
X, C, dm = [], [], []
for k in sorted(k for k in Z if k.startswith("kappa|prob|") and k.endswith("|H")):
    x = float(k.split("|")[2]); h, r = Z[k], Z[k[:-1] + "R"]
    X.append(x); C.append(cbal(h, r, y))
    if x == 0:
        dm.append(da(h, y))
kp = float(np.polyfit(X, C, 1)[0]) * float(np.mean(dm))
check(close(kp, RES["descriptives"]["kappa"]["prob"]), "K_kappa_prob")
H = RES["predictions"]["H18"]
if H["d_used"] == "d":
    check((H["band_d"][0] <= LV["text"]["d"] <= H["band_d"][1]) == (H["clauses"]["a"] == "HOLDS"), "H18a_reading")
check((H["band_c"][0] <= LV["text"]["c_bal"] <= H["band_c"][1]) == (H["clauses"]["b"] == "HOLDS"), "H18b_reading")
check("texts" not in json.dumps(RES), "P_no_text_in_the_results")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
