"""N10T's verifier: from the saved files only. The manifest, the rules hash, the results hash, the code; every answer's
class re-parsed; the arrays rebuilt from the answers; K and M and KU2 recomputed from the letters; each model's table and
description recomputed with ana_a5n10.py. Exit 0 if all pass. No text is printed."""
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


def load_mod(name):
    src = open(P(name), encoding="utf-8").read()
    m = types.ModuleType(name[:-3]); exec(compile(src, name, "exec"), m.__dict__)
    return m, hashlib.sha256(src.encode()).hexdigest()[:16]


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
KEYF = lambda *a: "|".join(str(x) for x in a)
man = json.load(open(P("MANIFEST.json"), encoding="utf-8"))
bad = [f for f, s in man["files"].items() if not os.path.exists(P(f)) or sha(P(f)) != s]
check(not bad, f"V1_manifest ({len(man['files'])} files)")
R = json.load(open(P("results_a5n10t.json"), encoding="utf-8"))
check(R["hash"] == h16({k: v for k, v in R.items() if k not in ("hash", "_nb_version")}) == man["results"], "V2_results_hash")
rules = json.load(open(P("rules_a5n10.json"), encoding="utf-8"))
check(rules["hash"] == h16(rules["rules"]) == R["rules_hash"], "V3_rules_hash")
env = json.load(open(P("env_a5n10t.json"), encoding="utf-8"))
A10, s_ana = load_mod("ana_a5n10.py")
PARSE, s_parse = load_mod("parse_a5n8.py")
check(s_ana == env["code"]["ana_a5n10.py"] and s_parse == env["code"]["parse_a5n8.py"], "V4_code_is_the_run_s")
check(all(sha(P(f)) == s for f, s in R["files"].items()), "V5_private_files_are_the_results_ones")
ANS = json.load(open(P("private", "answers_a5n10t.json"), encoding="utf-8"))
LET = json.load(open(P("private", "letters_a5n10t.json"), encoding="utf-8"))
META = json.load(open(P("private", "arrays_meta_a5n10t.json"), encoding="utf-8"))
Z = np.load(P("private", "arrays_a5n10t.npz"), allow_pickle=False)
D_IDS, D_Y = META["_D"]["ids"], np.array(META["_D"]["y"], bool)
WO = [(w, o) for w in range(3) for o in (0, 1)]
B, SEED = int(R["boot"]), int(R["seed"])
for m, a in R["models"].items():
    mt = META[m]
    ust = mt["ust"]
    allc = list(ust) + list(D_IDS)
    check(all(PARSE.classify(r["text"], "P") == r["lab"] for r in ANS[m].values()), f"V6_{m}_every_class_re_parsed")
    ok = True
    for L in A10.LINES:
        C = np.array([(ANS[m].get(KEYF("GEN", i, L, 0, 0)) or {}).get("lab", "") for i in allc]).astype(str)
        ok &= bool(np.array_equal(C, Z[f"{m}|C|{L}"].astype(str)))
        ok &= bool(np.array_equal(np.nan_to_num(A10.verdict(C), nan=-1), np.nan_to_num(Z[f"{m}|V|{L}"], nan=-1)))
    check(ok, f"V7_{m}_arrays_rebuilt_from_the_answers")
    PD = np.array([[LET[m][KEYF("TWO", i, w, o, 0)] for w, o in WO] for i in D_IDS], float)
    xd, said = A10.two_true(PD, [o for _, o in WO])
    x_true = np.where(D_Y, xd, -xd)
    groups, ginfo = A10.d_groups(x_true, (said == D_Y[:, None]).mean(1), seed=SEED)
    check(np.array_equal(groups["K"], Z[f"{m}|K"]) and np.array_equal(groups["M"], Z[f"{m}|M"]) and ginfo == a["ginfo"],
          f"V8_{m}_K_and_M_recomputed_from_the_letters")
    Ph = np.array([[LET[m][KEYF("TWO", i, w, o, 0)] for w in (1, 2) for o in (0, 1)] for i in ust], float)
    neg, y = np.array(mt["u_neg"], bool), np.array(mt["u_y"], bool)
    held = A10.two_real(Ph, [0, 1, 0, 1], neg)
    ku = A10.ku2(np.where(neg, -held, held), y, Z[f"{m}|U_pair"], B, SEED, f"N10|{m}|KU2")
    check(all(abs(ku[k] - a["ku"][k]) < 1e-9 if k == "auroc" else ku[k] == a["ku"][k] for k in ("auroc", "ok"))
          and np.allclose(ku["ci90"], a["ku"]["ci90"]), f"V9_{m}_KU2_recomputed")
    A = {k.split("|", 1)[1]: Z[k] for k in Z.files if k.split("|", 1)[0] == m}
    T = A10.boot_table(A, B, SEED, m)
    tab = {k: dict(point=(float(v[0]) if np.isfinite(v[0]) else None), ci90=A10.ci90(v[1])) for k, v in T.items()}
    same = all((tab[k]["point"] is None and a["table"][k]["point"] is None)
               or (tab[k]["point"] is not None and a["table"][k]["point"] is not None and abs(tab[k]["point"] - a["table"][k]["point"]) < 1e-9)
               for k in tab)
    check(same and set(tab) == set(a["table"]), f"V10_{m}_table_recomputed")
    check(h16(A10.describe(A)) == h16(a["describe"]), f"V11_{m}_description_recomputed")
print(f"\n  verifier: {N - len(FAILS)} of {N} checks pass")
sys.exit(1 if FAILS else 0)
