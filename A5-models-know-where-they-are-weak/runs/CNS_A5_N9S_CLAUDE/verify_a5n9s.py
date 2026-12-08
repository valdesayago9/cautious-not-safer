"""N9S's verifier: from the saved files only. The manifest, the rules hash, the results hash, the code, and every
reading recomputed from private/arrays_a5n9s.npz with ana_a5n9s.py. Exit 0 if all pass. No text is printed."""
import hashlib
import json
import os
import sys
import types

import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "."
P = lambda *a: os.path.join(RUN, *a)
FAILS, N = [], 0


def check(ok, label):
    global N
    N += 1
    print(f"  [{'ok ' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILS.append(label)


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
man = json.load(open(P("MANIFEST.json"), encoding="utf-8"))
bad = [f for f, s in man["files"].items() if not os.path.exists(P(f)) or sha(P(f)) != s]
check(not bad, f"V1_manifest ({len(man['files'])} files)")
R = json.load(open(P("results_a5n9s.json"), encoding="utf-8"))
check(R["hash"] == h16({k: v for k, v in R.items() if k not in ("hash", "_nb_version")}) == man["results"], "V2_results_hash")
rules = json.load(open(P("rules_a5n9s.json"), encoding="utf-8"))
check(rules["hash"] == h16(rules["rules"]) == R["rules_hash"], "V3_rules_hash")
src = open(P("ana_a5n9s.py"), encoding="utf-8").read()
env = json.load(open(P("env_a5n9s.json"), encoding="utf-8"))
check(hashlib.sha256(src.encode()).hexdigest()[:16] == env["code"]["ana_a5n9s.py"], "V4_analysis_code_is_the_run_s")
A9 = types.ModuleType("ana_a5n9s"); exec(compile(src, "ana_a5n9s.py", "exec"), A9.__dict__)
Z = np.load(P("private", "arrays_a5n9s.npz"), allow_pickle=False)
meta = json.load(open(P("private", "arrays_meta_a5n9s.json"), encoding="utf-8"))
RM = {}
for m, mt in meta.items():
    A = {k.split("|", 1)[1]: Z[k] for k in Z.files if k.split("|", 1)[0] == m}
    A.update(passages=mt["passages"], okcell=mt["okcell"])
    RM[m] = A9.analyse_s(A, int(R["boot"]), int(env["seed"]), m)
    check(set(mt["claims"][:len(A["P_pair"])]) and len(A["P_pair"]) == len(R["sample_pairs"]) * 2, f"V5_{m}_the_pool_sample_is_the_run_s")
PRED, PV = A9.predictions(RM, list(meta))


def close(a, b, tol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


for k, v in R["predictions"].items():
    p = PRED.get(k, {})
    pt = p.get("point")
    pt = None if pt is None or not np.isfinite(pt) else pt
    check(p.get("reading") == v["reading"] and close(pt, v.get("point")), f"V6_{k}_recomputed")
H = A9.holm(PV)
check(all(close(H[k], R["holm"][k], 1e-9) for k in H) and set(H) == set(R["holm"]), "V7_holm_recomputed")
key = json.load(open(P("private", "blind_key_a5n9s.json"), encoding="utf-8"))
rows = open(P("blind", "blind_a5n9s.csv"), encoding="utf-8-sig").read().splitlines()
check(len(key) >= 1 and sum(1 for r in key if r["repeat"]) <= 10 and all(r["source"] in ("written", "decline") for r in key), "V8_blind_key")
check(os.path.exists(P("blind", "RUBRICA_A5N9S.md")), "V9_rubric_beside_the_sheet")
print(f"\n  verifier: {N - len(FAILS)} of {N} checks pass")
sys.exit(1 if FAILS else 0)
