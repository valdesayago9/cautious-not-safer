"""Verifier of CNS-A4-E8: python verify_a4e8.py RUN_DIR. Checks the hashes and the manifest; recomputes the readings
from the public results; with private/, recomputes every result from the per-item numbers with the frozen analysis.
Prints PASS or FAIL per check; exit code 1 on any failure. Reads no text."""
import hashlib, json, math, os, sys

import numpy as np

R = sys.argv[1]
FAILS = []


def check(c, label):
    print(f"  {'PASS' if c else 'FAIL'}  {label}")
    if not c:
        FAILS.append(label)


def J(n):
    return json.load(open(os.path.join(R, n), encoding="utf-8"))


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
man = J("MANIFEST.json")
check(all(os.path.exists(os.path.join(R, f)) and sha(os.path.join(R, f)) == s for f, s in man["files"].items()),
      f"M1 every file in the manifest is intact ({len(man['files'])})")
rules = J("rules_a4e8.json")
check(h16(rules["rules"]) == rules["hash"] == man["rules_hash"], "M2 the rules are the ones hashed")
check(sha(os.path.join(R, "analysis_a4e8.py")) == man["analysis_sha"], "M3 the analysis is the code hashed")
add = J("addendum_a4e8.json")
check(h16(add["addendum"]) == add["hash"], "M4 the phase-1 addendum is intact")
env = J("env_a4e8.json")
check(env["rules_hash"] == rules["hash"] and env["analysis_sha"] == man["analysis_sha"], "M5 env, rules and analysis agree")
AN = {}
exec(open(os.path.join(R, "analysis_a4e8.py"), encoding="utf-8").read(), AN)
res, rd = J("results_a4e8.json"), J("readings_a4e8.json")
D = res["descriptive"]
flags = AN["flags_from"](D["mass"], D["task"])
check(flags == D["flags"] == rd["flags"], "R1 the readability flags follow from the answer masses and the task")
check(D["task"] == add["addendum"]["task"] and D["n_items"] <= (add["addendum"]["n_items"] or min(rules["rules"]["banks"]["cut_ladder"])), "R2 the task and the items are the addendum's")
re_read = AN["read_primaries"](res["results"], flags)
check(json.dumps(re_read, sort_keys=True) == json.dumps(rd["primary"], sort_keys=True), "R3 the readings follow from the results (Holm included)")
check(rd["priors"] == rules["rules"]["priors_written_before"], "R4 the priors are the ones written in the rules")
st = add["addendum"]["pilot"]
if add["addendum"]["task"]:
    el = [k for k in ("K-DENS", "C-WEEK") if st[k]["mass_median"] >= 0.5 and st[k]["closed"] >= 0.9 and 0.55 <= st[k]["acc"] <= 0.85]
    exp = min(el, key=lambda k: (abs(st[k]["acc"] - 0.70), ("K-DENS", "C-WEEK").index(k))) if el else None
    check((exp == add["addendum"]["task"]) if el else not add["addendum"]["in_band"], "R5 the task is the one the frozen rule picks")
PRIV = os.path.join(R, "private")
if os.path.exists(os.path.join(PRIV, "e8_numbers.npz")):
    z = np.load(os.path.join(PRIV, "e8_numbers.npz"), allow_pickle=False)
    NUM = {k: z[k] for k in z.files}
    vi = J("verify_inputs.json")
    R2_, RD2 = AN["analyse"](NUM, flags, vi["n_boot"], vi["seed"])

    def close(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and set(a) == set(b) and all(close(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return isinstance(b, (list, tuple)) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        if isinstance(a, float) or isinstance(b, float):
            if a is None or b is None:
                return a is b
            return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9 * max(1.0, abs(a))
        return a == b

    R2j = json.loads(json.dumps(R2_, default=lambda o: o.item() if hasattr(o, "item") else list(o)))
    check(close(R2j, res["results"]), "P1 every result recomputed from the per-item numbers")
    check(json.dumps(RD2, sort_keys=True) == json.dumps(rd["primary"], sort_keys=True), "P2 every reading recomputed from the per-item numbers")
    items = json.load(open(os.path.join(PRIV, "e8_items.json")))
    n = D["n_items"]
    check(len(items["S"]) == n and NUM["SF_single"].shape == (3, 3, n) and (not flags["CN_all"] or len(items["C"]) == n),
          "P3 the numbers cover the items of the register")
    pm = J(os.path.join("private", "PRIVATE_MANIFEST.json")) if os.path.exists(os.path.join(PRIV, "PRIVATE_MANIFEST.json")) else {"files": {}}
    check(all(sha(os.path.join(PRIV, f)) == s for f, s in pm["files"].items()), "P4 the private manifest is intact")
    check(all(v.dtype.kind in "fiub" for v in NUM.values()), "P5 the private numbers hold numbers only")
else:
    print("  private/ is absent: the recomputation is skipped")
print("ALL PASS" if not FAILS else f"FAILED: {FAILS}")
sys.exit(1 if FAILS else 0)
