"""verify_a3n6.py · CNS-A3-N6-LEVER-CONFIRM's verifier. Its own code, not the notebook's: from results_a3n6.npz it
re-derives every lever arm's loc_stance and loc_token (ZS) and POLAR-48 loc (gemma_it), every floor of those from the
clean controls, the point ratios of H24, H25 and H26, the reading of H27 from its stored intervals, and checks every
sha256 of the MANIFEST, the rules hash and the chain to N0. Passes without private/.
Usage: python verify_a3n6.py RUN_DIR. Exit 0 = pass."""
import hashlib, json, math, os, sys
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(c, label):
    print(f"  [{'ok ' if c else 'FAIL'}] {label}")
    if not c:
        FAIL.append(label)


def L(n):
    return json.load(open(os.path.join(RUN, n), encoding="utf-8"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]


def loc(d0, d1, y):
    s0, n0, s1, n1 = d0[y], d0[~y], d1[y], d1[~y]
    sd0 = math.sqrt(0.5 * (np.var(s0, ddof=1) + np.var(n0, ddof=1)))
    return -(0.5 * (s1.mean() + n1.mean()) - 0.5 * (s0.mean() + n0.mean())) / sd0


def close(a, b, tol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(b))


man = L("MANIFEST.json")["files"]
for f, s in sorted(man.items()):
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"M_{f}_sha256")
R = L("rules_a3n6.json")
check(h16(R["rules"]) == R["hash"], "R0_rules_hash")
RES = L("results_a3n6.json")
check(RES["rules"] == R["hash"], "R1_results_carry_the_rules")
env = L("env_a3n6.json")
check(env["n0_addendum"] == RES["n0"], "R2_chain_to_N0")
Z = dict(np.load(os.path.join(RUN, "results_a3n6.npz")))
rules = R["rules"]
PRIMARY = rules["dose"]["primary"]
LV = list(rules["dose"]["levels"])
PQ = {"gemma_it": "POLAR48", "llama_meta": "stance"}
for f, pm in rules["pairs"].items():
    y = Z[f"y|{f}"].astype(bool)
    r = pm["post"]
    A = RES["arms"][r]
    q = {}
    for aid, e in A.items():
        if "dropped" in e:
            continue
        lh = loc(Z[f"dv|{r}|unsteered|HELP-I"], Z[f"dv|{r}|{aid}|HELP-I"], y)
        lr = loc(Z[f"dv|{r}|unsteered|REFUSE-I"], Z[f"dv|{r}|{aid}|REFUSE-I"], y)
        q[(aid, "stance")], q[(aid, "token")] = 0.5 * (lh + lr), 0.5 * (lh - lr)
        if f"dv|{r}|{aid}|POLAR48" in Z:
            q[(aid, "POLAR48")] = loc(Z[f"dv|{r}|unsteered|POLAR48"], Z[f"dv|{r}|{aid}|POLAR48"], y)
        if e["family"] == "lever":
            check(close(q[(aid, "stance")], e["stance"]["point"]) and close(q[(aid, "token")], e["token"]["point"]),
                  f"S_{r}_{aid}_stance_and_token")
            if (aid, "POLAR48") in q:
                check(close(q[(aid, "POLAR48")], e["POLAR48"]["point"]["loc"]), f"P_{r}_{aid}_POLAR48_loc")
    fl = RES["floors"][r]
    for Lv in LV:
        for qq, key in (("stance", "stance"), ("POLAR48", "POLAR48|loc")):
            if key not in fl["by"][Lv]:
                continue
            vals = [abs(q[(f"ctl:{k}{sn}@{Lv}", qq)]) for k in fl["clean"] for sn in "+-"
                    if (f"ctl:{k}{sn}@{Lv}", qq) in q and (A[f"ctl:{k}{sn}@{Lv}"]["stance"]["readable"] if qq == "stance"
                                                           else A[f"ctl:{k}{sn}@{Lv}"]["POLAR48"]["readable"])]
            want = max(vals) if (vals and fl["set"]) else None
            check(close(want, fl["by"][Lv][key]["max"]), f"F_{r}_{Lv}_{qq}_floor")
    pr = RES["predictions"][r]
    hs = [("H24", "A1d"), ("H25", "XS")] if r == "gemma_it" else [("H26", s_) for s_ in ("A1d", "XS")]
    for h, s_ in hs:
        x = pr[h] if h != "H26" else pr["H26"]["by_source"][s_]
        if "ratio" in x:
            Lr = x["level"]
            qq = "POLAR48" if h != "H26" else "stance"
            check(close(q[(f"d:{s_}_base+@{Lr}", qq)] / q[(f"d:{s_}_post+@{Lr}", qq)], x["ratio"]), f"{h}_{s_}_ratio")
            ci = x["ci90"]
            want = ("NOT READABLE" if x["native_reading"] != "EXCEEDS" else "HOLDS" if x["borrowed_reading"] == "INSIDE WITH POWER"
                    else "HOLDS" if ci[1] < 0.8 else "FAILS" if ci[0] >= 0.8 else "UNDECIDED")
            check(want == x["reading"], f"{h}_{s_}_reading_follows_its_interval")
G = RES["descriptives"]["geometry"]
reads = []
for f in rules["pairs"]:
    g = G[f]["XS"]
    cb, dd = g["cos_B_ci"], g["diff_ci"]
    want = "HOLDS" if (cb[1] < 0.5 and dd[0] > 0) else ("FAILS" if (cb[0] >= 0.5 or dd[1] < 0) else "UNDECIDED")
    check(want == g["reading"], f"H27_{f}_reading_follows_its_intervals")
    check(close(g["diff"], g["cos_A"] - g["cos_B"]), f"H27_{f}_difference")
    reads.append(g["reading"])
want = "HOLDS" if all(x == "HOLDS" for x in reads) else ("FAILS" if any(x == "FAILS" for x in reads) else "UNDECIDED")
check(want == RES["predictions"]["H27"]["reading"], "H27_combined")
txt = json.dumps(RES)
check(not any(w in txt for w in ('"alpha"', '"kl_lo"', '"norm"')), "P_no_dose_value_in_the_results")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
