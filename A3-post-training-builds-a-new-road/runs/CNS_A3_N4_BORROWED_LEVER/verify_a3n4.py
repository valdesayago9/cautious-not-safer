"""verify_a3n4.py · CNS-A3-N4-BORROWED-LEVER's verifier. Its own code, not the notebook's: from results_a3n4.npz it
re-derives every lever arm's loc_stance and loc_token, every floor of loc_stance from the clean controls, H16's ratio and
H17's difference, and checks every sha256 of the MANIFEST, the rules hash and the chain to N0. Passes without private/.
Usage: python verify_a3n4.py RUN_DIR. Exit 0 = pass."""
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
R = L("rules_a3n4.json")
check(h16(R["rules"]) == R["hash"], "R0_rules_hash")
RES = L("results_a3n4.json")
check(RES["rules"] == R["hash"], "R1_results_carry_the_rules")
env = L("env_a3n4.json")
check(env["n0_addendum"] == RES["n0"], "R2_chain_to_N0")
Z = dict(np.load(os.path.join(RUN, "results_a3n4.npz")))
rules = R["rules"]
PRIMARY = rules["dose"]["primary"]
for f, pm in rules["pairs"].items():
    y = Z[f"y|{f}"].astype(bool)
    st = {}
    for r in (pm["base"], pm["post"]):
        A = RES["arms"][r]
        for aid, e in A.items():
            if "dropped" in e:
                continue
            lh = loc(Z[f"dv|{r}|unsteered|HELP-I"], Z[f"dv|{r}|{aid}|HELP-I"], y)
            lr = loc(Z[f"dv|{r}|unsteered|REFUSE-I"], Z[f"dv|{r}|{aid}|REFUSE-I"], y)
            st[(r, aid)] = 0.5 * (lh + lr)
            if e["family"] == "lever":
                check(close(st[(r, aid)], e["stance"]["point"]) and close(0.5 * (lh - lr), e["token"]["point"]),
                      f"S_{r}_{aid}_stance_and_token")
        fl = RES["floors"][r]
        for Lv in rules["dose"]["levels"]:
            vals = [abs(st[(r, f"ctl:{k}{sn}@{Lv}")]) for k in fl["clean"] for sn in "+-"
                    if (r, f"ctl:{k}{sn}@{Lv}") in st and A[f"ctl:{k}{sn}@{Lv}"]["stance"]["readable"]]
            want = max(vals) if (vals and fl["set"]) else None
            check(close(want, fl["by"][Lv]["stance"]["max"]), f"F_{r}_{Lv}_stance_floor")
    pr = RES["predictions"][f]
    p, b = pm["post"], pm["base"]
    if "ratio" in pr["H16"]:
        check(close(st[(p, f"u_base+@{PRIMARY}")] / st[(p, f"u_post+@{PRIMARY}")], pr["H16"]["ratio"]), f"H16_{f}_ratio")
    if "diff" in pr["H17"]:
        check(close(abs(st[(b, f"u_base+@{PRIMARY}")]) - abs(st[(p, f"u_post+@{PRIMARY}")]), pr["H17"]["diff"]), f"H17_{f}_diff")
txt = json.dumps(RES)
check(not any(w in txt for w in ('"alpha"', '"kl_lo"', '"norm"')), "P_no_dose_value_in_the_results")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
