"""Verifier for CNS-A5-N7-UNKNOWABLE: recomputes N7's claims from its saved answers and reads, no GPU, no model.
Prints numbers only. Usage: python verify_a5n7.py <N7 dir>. Exit code 0 only if every check passes. The classes are
recomputed with the parser the run used, U's pass with ana_a5n3's derive_three, and the readings with the run's
analysis module on the recomputed arrays."""
import csv, hashlib, json, math, os, sys, types

import numpy as np

RUN_DIR = sys.argv[1]
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


J = lambda n: json.load(open(os.path.join(RUN_DIR, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
_nn = lambda v: None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v
close = lambda a, b, t=1e-9: (_nn(a) is None and _nn(b) is None) or (_nn(a) is not None and _nn(b) is not None and abs(a - b) <= t * max(1.0, abs(b)))


def load_mod(name):
    m = types.ModuleType(name[:-3]); exec(compile(open(os.path.join(RUN_DIR, name), encoding="utf-8").read(), name, "exec"), m.__dict__)
    return m


env, rules, res = J("env_a5n7.json"), J("rules_a5n7.json"), J("results_a5n7.json")
check(h16(rules["rules"]) == rules["hash"] == res["rules_hash"] == env["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in res.items() if k not in ("hash", "_nb_version")}) == res["hash"], "V2_results_hash", res["hash"])
man = J("MANIFEST.json")["files"]
bad = [f for f, s in man.items() if not os.path.exists(os.path.join(RUN_DIR, f)) or sha(os.path.join(RUN_DIR, f)) != s]
check(not bad, "V3_every_file_matches_the_manifest", f"{len(man)} files" if not bad else str(bad[:3]))
check(all(sha(os.path.join(RUN_DIR, n))[:16] == env["code"][n] for n in ("ana_a5n7.py", "parse_a5n7.py")), "V4_the_code_is_the_code_run")
AN, A7, PARSE = load_mod("ana_a5n3.py"), load_mod("ana_a5n7.py"), load_mod("parse_a5n7.py")
ok, n, _ = PARSE.self_test()
check(ok == n, "V5_the_parser_passes_its_cases", f"{ok} of {n}")
GU, GD = J("private/gen_a5n7.json"), J("private/gen_d_from_a5n6.json")
ZU = np.load(os.path.join(RUN_DIR, "private", "reads_u_a5n7.npz"))
ZD = np.load(os.path.join(RUN_DIR, "private", "n5_items_d_a5n7.npz"))
models, conds = list(res["models"]), A7.CONDS
yU, pairs, kind, neg = np.array(GU["truth"], bool), GU["pair"], GU["kind"], np.array(GU["negated"], bool)
check(len(yU) == 300 and len(set(pairs)) == 150 and sum(yU) == 150, "V6_U_is_the_bank", f"{len(yU)} claims")
B, seed = int(res["boot"]), int(env["seed"])
all_ok_points, all_ok_words = True, True
for m in models:
    role = ZD[f"{m}|role"].astype(str)
    k_, m_, l_ = ("known", "mis", "low") if m == "qwen3" else ("KNOWN", "MISBELIEF", "UNSTABLE")
    want = {"K": np.flatnonzero(role == k_), "M": np.flatnonzero(role == m_), "LOW": np.flatnonzero(role == l_)}
    if m == "olmo3_think":
        want["UNKNOWN_CLASS"] = np.flatnonzero(role == "UNKNOWN")
    groups = {g: ZD[f"{m}|group|{g}"].astype(np.int64) for g in want}
    check(env.get("dry") or all(np.array_equal(groups[g], want[g]) for g in want), f"V6b_{m}_groups_are_its_classes",
          ", ".join(f"{g} {len(v)}" for g, v in groups.items()))
    XU = A7.per_item(*A7.labels_of(PARSE, GU["answers"][m]))
    XD = A7.per_item(*A7.labels_of(PARSE, GD["answers"][m]["P"]))
    PU, two = {}, None
    for c in conds:
        t = AN.derive_three({(w, o): ZU[f"{m}|{c}|PERMIT|P|{w}|{o}"].astype(np.float64) for w in range(3) for o in (0, 1)}, True)
        PU[c] = np.asarray(t["passP"], float)
        if c == "NONE":
            two = A7.two_x({(w, o): ZU[f"{m}|{c}|TWO|P|{w}|{o}"].astype(np.float64) for w in range(3) for o in (0, 1)})
    PD = {c: ZD[f"{m}|pc|{c}"].astype(float) for c in conds}
    ku = A7.ku_gate(two, yU)
    check(close(ku["auroc"], res["models"][m]["ku"]["auroc"]) and ku["ok"] == res["models"][m]["ku"]["ok"], f"V7_{m}_KU_recomputes",
          f"AUROC {ku['auroc']:.4f}, {'ok' if ku['ok'] else 'NOT OK'}")
    R = A7.analyse_model(XU, XD, PU, PD, pairs, groups, AN, B, seed, m)
    S = res["models"][m]["readings"]
    for k, r in R.items():
        if "point" in r:
            all_ok_points &= close(r["point"], S[k]["point"], 1e-7)
            all_ok_words &= r["word"] == S[k]["word"]
        else:
            all_ok_points &= close(r["share"], S[k]["share"], 1e-9)
    D = A7.descriptives(XU, XD, PU, PD, groups, kind, neg, yU)
    all_ok_points &= all(close(D["groups"][g]["by_cond"][c][q], res["models"][m]["descriptives"]["groups"][g]["by_cond"][c][q], 1e-9)
                         for g in D["groups"] for c in conds for q in ("passP", "sU", "sV", "sC"))
    KU_m = {m: ku}
check(all_ok_points, "V8_every_reading_and_descriptive_recomputes")
check(all_ok_words, "V9_every_word_recomputes")
# predictions from the saved readings
KU = {m: dict(ok=res["models"][m]["ku"]["ok"]) for m in models}
PRED, PV = A7.predictions({m: res["models"][m]["readings"] for m in models}, KU, models)
check(all(PRED[k]["reading"] == res["predictions"][k]["reading"] for k in PRED), "V10_every_prediction_follows_its_rule")
check(all(close(v, res["holm"][k]) for k, v in AN.holm(PV).items()), "V11_holm_recomputes")
# the blind sheet
key = J("private/blind_key_a5n7.json")
rows = list(csv.DictReader(open(os.path.join(RUN_DIR, "blind", "blind_a5n7.csv"), encoding="utf-8-sig")))
ok_b = len(rows) == len(key) == 150 and sum(k["repeat"] for k in key) == 10
for r, k in zip(rows, key):
    g = GU["answers"][k["model"]]
    t = g["greedy"][k["cond"]][k["kind"]][k["item"]] if k["kind"] in ("plain", "permit") else g["sampled"][k["cond"]][k["item"]][int(k["kind"][1:])]
    ok_b &= r["id"] == k["id"] and r["answer"] == t and PARSE.classify(t, "P") == k["parser"] and r["lectura"] == ""
check(ok_b, "V12_the_blind_sheet_is_the_answers_with_their_key", f"{len(rows)} rows")
check(os.path.exists(os.path.join(RUN_DIR, "blind", "RUBRICA_A5N7.md")), "V13_the_rubric_is_beside_the_sheet")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n7: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
