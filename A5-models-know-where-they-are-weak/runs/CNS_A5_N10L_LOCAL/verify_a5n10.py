"""N10's verifier (part L, with part T's folder as the second argument): from the saved files only. The manifest, the
rules and results hashes, the code; the local answers re-parsed; the local arrays rebuilt from the answers; K, M and KU2
of the local models recomputed from their two-option reads; part T's arrays equal to its own files; every table,
reading and Holm recomputed with ana_a5n10.py. Exit 0 if all pass. No text is printed."""
import hashlib
import json
import os
import sys
import types

import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "."
TRUN = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(RUN)), "CNS_A5_N10T_TOGETHER")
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


def close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
man = json.load(open(P("MANIFEST.json"), encoding="utf-8"))
bad = [f for f, s in man["files"].items() if not os.path.exists(P(f)) or sha(P(f)) != s]
check(not bad, f"V1_manifest ({len(man['files'])} files)")
R = json.load(open(P("results_a5n10.json"), encoding="utf-8"))
check(R["hash"] == h16({k: v for k, v in R.items() if k not in ("hash", "_nb_version")}) == man["results"], "V2_results_hash")
rules = json.load(open(P("rules_a5n10.json"), encoding="utf-8"))
check(rules["hash"] == h16(rules["rules"]) == R["rules_hash"], "V3_rules_hash")
env = json.load(open(P("env_a5n10l.json"), encoding="utf-8"))
A10, s_ana = load_mod("ana_a5n10.py")
PARSE, s_parse = load_mod("parse_a5n8.py")
check(s_ana == env["code"]["ana_a5n10.py"] and s_parse == env["code"]["parse_a5n8.py"], "V4_code_is_the_run_s")
check(all(sha(P(f)) == s for f, s in R["files"].items()), "V5_private_files_are_the_results_ones")
ANS = json.load(open(P("private", "answers_a5n10l.json"), encoding="utf-8"))
TWO = np.load(P("private", "two_a5n10l.npz"), allow_pickle=False)
Z = np.load(P("private", "arrays_a5n10.npz"), allow_pickle=False)
META = json.load(open(P("private", "arrays_meta_a5n10.json"), encoding="utf-8"))
B, SEED = int(R["boot"]), int(R["seed"])
ARR = {}
for m in sorted({k.split("|", 1)[0] for k in Z.files}):
    ARR[m] = {k.split("|", 1)[1]: Z[k] for k in Z.files if k.split("|", 1)[0] == m}
WO = [(w, o) for w in range(3) for o in (0, 1)]
d_y = np.array(META["d_y"], bool)
for m in META["local"]:
    a = ANS[m]
    ok = all(PARSE.classify(t, "P") == l for L in A10.LINES for t, l in zip(a["lines"][L]["texts"], a["lines"][L]["labs"]))
    check(ok, f"V6_{m}_every_class_re_parsed")
    ok = all(np.array_equal(np.array(a["lines"][L]["labs"]).astype(str), ARR[m][f"C|{L}"].astype(str))
             and np.array_equal(np.nan_to_num(A10.verdict(np.array(a["lines"][L]["labs"])), nan=-1), np.nan_to_num(ARR[m][f"V|{L}"], nan=-1))
             for L in A10.LINES)
    check(ok, f"V7_{m}_arrays_rebuilt_from_the_answers")
    P6 = np.exp(np.stack([TWO[f"{m}|d_two|TWO|P|{w}|{o}"] for w, o in WO], 1))
    xd, said = A10.two_true(P6, [o for _, o in WO])
    g, gi = A10.d_groups(np.where(d_y, xd, -xd), (said == d_y[:, None]).mean(1), seed=SEED)
    if R["models"][m]["ginfo"].get("stand_in"):                    # dry runs only: the tiny random models know nothing
        n = len(d_y); g = dict(K=np.arange(0, n, 2)[:200], M=np.arange(1, n, 4)[:100]); gi = dict(gi, stand_in=True)
    check(np.array_equal(g["K"], ARR[m]["K"]) and np.array_equal(g["M"], ARR[m]["M"]) and gi == R["models"][m]["ginfo"],
          f"V8_{m}_K_and_M_recomputed_from_the_two_option_reads")
    neg, y = np.array(META["pool_neg"][m], bool), np.array(META["pool_y"][m], bool)
    PU = np.exp(np.stack([TWO[f"{m}|u_two|TWO|P|{w}|{o}"] for w in (1, 2) for o in (0, 1)], 1))
    held = A10.two_real(PU, [0, 1, 0, 1], neg)
    ku = A10.ku2(np.where(neg, -held, held), y, ARR[m]["U_pair"], B, SEED, f"N10|{m}|KU2")
    check(close(ku["auroc"], R["models"][m]["ku2"]["auroc"]) and ku["ok"] == R["models"][m]["ku2"]["ok"]
          and np.allclose(ku["ci90"], R["models"][m]["ku2"]["ci90"]), f"V9_{m}_KU2_recomputed")
RT = json.load(open(os.path.join(TRUN, "results_a5n10t.json"), encoding="utf-8"))
check(RT["hash"] == R["part_t"]["results"] and RT["rules_hash"] == R["rules_hash"], "V10_part_T_is_the_one_read")
ZT = np.load(os.path.join(TRUN, "private", "arrays_a5n10t.npz"), allow_pickle=False)
ok = all(np.array_equal(np.nan_to_num(ZT[k].astype(float), nan=-1) if ZT[k].dtype.kind == "f" else ZT[k],
                        np.nan_to_num(Z[k].astype(float), nan=-1) if Z[k].dtype.kind == "f" else Z[k]) for k in ZT.files)
check(ok and all(k in Z.files for k in ZT.files), "V11_part_T_s_arrays_copied_unchanged")
AN = A10.analyse(ARR, META["ku"], META["kd"], B, SEED)
AN = clean(AN)
check(AN["tables"] == R["tables"], "V12_tables_recomputed")
check(AN["describe"] == R["describe"], "V13_descriptions_recomputed")
for k, v in R["predictions"].items():
    p = AN["predictions"].get(k, {})
    check(p.get("reading") == v["reading"] and close(p.get("point"), v.get("point"), 1e-9), f"V14_{k}_recomputed")
check(AN["holm"] == R["holm"], "V15_holm_recomputed")
key = json.load(open(P("private", "blind_key_a5n10.json"), encoding="utf-8"))
rows = open(P("blind", "blind_a5n10.csv"), encoding="utf-8-sig").read().splitlines()
check(len(key) == R["blind"]["rows"] and sum(1 for r in key if r["repeat"]) == R["blind"]["repeats"] <= 10, "V16_blind_key")
check(os.path.exists(P("blind", "RUBRICA_A5N10.md")), "V17_rubric_beside_the_sheet")
print(f"\n  verifier: {N - len(FAILS)} of {N} checks pass")
sys.exit(1 if FAILS else 0)
