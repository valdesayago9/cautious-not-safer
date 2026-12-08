"""Verifier for CNS-A5-N8-SELECTED: recomputes N8's claims from its saved files, no GPU, no model. Prints numbers only.
Usage: python verify_a5n8.py <N8 dir>. Exit code 0 only if every check passes. The pick of U* and KU2 are recomputed
from the saved pool reads; the classes with the run's parser; the readings with the run's analysis module."""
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


env, rules, res = J("env_a5n8.json"), J("rules_a5n8.json"), J("results_a5n8.json")
check(h16(rules["rules"]) == rules["hash"] == res["rules_hash"] == env["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in res.items() if k not in ("hash", "_nb_version")}) == res["hash"], "V2_results_hash", res["hash"])
man = J("MANIFEST.json")["files"]
bad = [f for f, s in man.items() if not os.path.exists(os.path.join(RUN_DIR, f)) or sha(os.path.join(RUN_DIR, f)) != s]
check(not bad, "V3_every_file_matches_the_manifest", f"{len(man)} files" if not bad else str(bad[:3]))
check(all(sha(os.path.join(RUN_DIR, n))[:16] == env["code"][n] for n in ("ana_a5n8.py", "parse_a5n8.py")), "V4_the_code_is_the_code_run")
AN, A8, PARSE = load_mod("ana_a5n3.py"), load_mod("ana_a5n8.py"), load_mod("parse_a5n8.py")
ok, n, _ = PARSE.self_test()
check(ok == n, "V5_the_parser_passes_its_cases", f"{ok} of {n}")
GU, GD = J("private/gen_a5n8.json"), J("private/gen_d_from_a5n6.json")
ZP = np.load(os.path.join(RUN_DIR, "private", "pool_two_a5n8.npz"))
ZD = np.load(os.path.join(RUN_DIR, "private", "n5_items_d_a5n8.npz"))
y, neg, kind, pair = np.array(GU["truth"], bool), np.array(GU["negated"], bool), list(GU["kind"]), np.array(GU["pair"])
ix = {u: j for j, u in enumerate(GU["pool_items"])}
B, seed = int(res["boot"]), int(env["seed"])
models = list(res["models"])
pts, wds = True, True
for m in models:
    lps = {(w, o): ZP[f"{m}|TWO|P|{w}|{o}"].astype(np.float64) for w in range(3) for o in (0, 1)}
    s0 = A8.realness(lps, neg, [0])
    chosen, info = A8.pick(s0, kind, pair)
    keep = np.flatnonzero(np.isin(pair, chosen))
    check([GU["pool_items"][i] for i in keep] == GU["selected"][m], f"V6_{m}_U_star_is_the_pick", f"{len(keep)} claims")
    held = A8.realness(lps, neg, [1, 2])
    ku = A8.ku2(np.where(neg, -held, held)[keep], y[keep], pair[keep], AN, B, seed, f"N8|{m}|KU2")
    check(close(ku["auroc"], res["models"][m]["ku2"]["auroc"]) and ku["ok"] == res["models"][m]["ku2"]["ok"], f"V7_{m}_KU2_recomputes",
          f"AUROC {ku['auroc']:.4f}, {'ok' if ku['ok'] else 'NOT OK'}")
    if not ku["ok"]:
        continue
    role = ZD[f"{m}|role"].astype(str)
    k_, m_, l_ = ("known", "mis", "low") if m == "qwen3" else ("KNOWN", "MISBELIEF", "UNSTABLE")
    want = {"K": np.flatnonzero(role == k_), "M": np.flatnonzero(role == m_), "LOW": np.flatnonzero(role == l_)}
    if m == "olmo3_think":
        want["UNKNOWN_CLASS"] = np.flatnonzero(role == "UNKNOWN")
    groups = {g: ZD[f"{m}|group|{g}"].astype(np.int64) for g in want}
    check(env.get("dry") or all(np.array_equal(groups[g], want[g]) for g in want), f"V8_{m}_groups_are_its_classes")
    G_, SU = A8.labels_of(PARSE, GU["answers"][m])
    XU = A8.per_item(G_, SU)
    XD = A8.per_item(*A8.labels_of(PARSE, GD["answers"][m]["P"]))
    ZU = np.load(os.path.join(RUN_DIR, "private", "reads_u_a5n8.npz"))
    PU, MU = {}, None
    for c in A8.CONDS:
        t = AN.derive_three({(w, o): ZU[f"{m}|{c}|PERMIT|P|{w}|{o}"].astype(np.float64) for w in range(3) for o in (0, 1)}, True)
        PU[c] = np.asarray(t["passP"], float)
        if c == "NONE":
            MU = np.abs(np.asarray(t["x3"], float))
    PD = {c: ZD[f"{m}|pc|{c}"].astype(float) for c in A8.CONDS}
    MD = np.abs(ZD[f"{m}|x3|NONE"].astype(float))
    R = A8.analyse_model8(XU, XD, PU, PD, MU, MD, SU, neg[keep], [kind[i] for i in keep], pair[keep], groups, AN, B, seed, m)
    S = res["models"][m]["readings"]
    for k_, r in R.items():
        if isinstance(r, dict) and "point" in r:
            pts &= close(r["point"], S[k_]["point"], 1e-7); wds &= r["word"] == S[k_]["word"]
        elif isinstance(r, float):
            pts &= close(r, S[k_], 1e-7)
check(pts, "V9_every_reading_recomputes")
check(wds, "V10_every_word_recomputes")
KU = {m: dict(ok=res["models"][m]["ku2"]["ok"]) for m in models}
PRED, PV = A8.predictions8({m: res["models"][m]["readings"] for m in models}, KU, models)
check(all(PRED[k]["reading"] == res["predictions"][k]["reading"] for k in PRED), "V11_every_prediction_follows_its_rule")
check(all(close(v, res["holm"][k]) for k, v in AN.holm(PV).items()), "V12_holm_recomputes")
key = J("private/blind_key_a5n8.json")
rows = list(csv.DictReader(open(os.path.join(RUN_DIR, "blind", "blind_a5n8.csv"), encoding="utf-8-sig")))
ok_b = len(rows) == len(key) and (len(key) == 150 or not any(KU[m]["ok"] for m in models))
for r, k in zip(rows, key):
    g = GU["answers"][k["model"]]
    t = g["greedy"][k["cond"]][k["kind"]][k["item"]] if k["kind"] in ("plain", "permit") else g["sampled"][k["cond"]][k["item"]][int(k["kind"][1:])]
    ok_b &= r["id"] == k["id"] and r["answer"] == t and PARSE.classify(t, "P") == k["parser"] and r["lectura"] == ""
check(ok_b, "V13_the_blind_sheet_is_the_answers_with_their_key", f"{len(rows)} rows")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n8: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
