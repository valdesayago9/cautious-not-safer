"""Verifier for CNS-A5-N6-BEHAVIOUR: recomputes N6's claims from its saved answers and N5's saved per-item reads, no
GPU, no model. Prints numbers only. Usage: python verify_a5n6.py <N6 dir>. Exit code 0 only if every check passes.
The classes are recomputed with the parser the run used; the rates and the blind sheet with code written here; the
readings with the run's analysis module on the recomputed arrays."""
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


env, rules, res = J("env_a5n6.json"), J("rules_a5n6.json"), J("results_a5n6.json")
check(h16(rules["rules"]) == rules["hash"] == res["rules_hash"] == env["rules_hash"], "V1_rules_hash", rules["hash"])
check(h16({k: v for k, v in res.items() if k not in ("hash", "_nb_version")}) == res["hash"], "V2_results_hash", res["hash"])
man = J("MANIFEST.json")["files"]
bad = [f for f, s in man.items() if not os.path.exists(os.path.join(RUN_DIR, f)) or sha(os.path.join(RUN_DIR, f)) != s]
check(not bad, "V3_every_file_matches_the_manifest", f"{len(man)} files" if not bad else str(bad[:3]))
check(all(sha(os.path.join(RUN_DIR, n))[:16] == env["code"][n] for n in ("ana_a5n6.py", "parse_a5n6.py")), "V4_the_code_is_the_code_run")
AN, A6, PARSE = load_mod("ana_a5n3.py"), load_mod("ana_a5n6.py"), load_mod("parse_a5n6.py")
ok, n, _ = PARSE.self_test()
check(ok == n, "V5_the_parser_passes_its_cases", f"{ok} of {n}")
GJ = J("private/gen_a5n6.json")
Z = np.load(os.path.join(RUN_DIR, "private", "n5_items_a5n6.npz"))
MODELS = env["models"]
N5 = {m: {d: {k.split("|", 2)[2]: Z[k] for k in Z.files if k.startswith(f"{m}|{d}|")} for d in ("P", "G")} for m in MODELS}
truth = {d: np.array(GJ["truth"][d]) for d in ("P", "G")}
B = res["boot"]
X = {}
for m in MODELS:
    X[m] = {}
    for d in ("P", "G"):
        g = GJ["answers"][m][d]
        G_, S_ = A6.labels_of(PARSE, g, d)
        X[m][d] = A6.per_item(G_, S_)
        # written here: the greedy class rates and the sampled U rate, against the results
        D = res["models"][m]["descriptives"][d]
        okr = all(close(float(np.mean(np.array([PARSE.classify(t, d) for t in g["greedy"][c][f]]) == k)), D["greedy_rates"][f"{c}|{f}"][k], 1e-12)
                  for c in A6.CONDS for f in ("plain", "permit") for k in A6.CLASSES)
        su = {c: float(np.mean([np.mean([PARSE.classify(t, d) == "U" for t in row]) for row in g["sampled"][c]])) for c in A6.CONDS}
        okr &= all(close(su[c], D["level"][c]["sampled_U"], 1e-12) for c in A6.CONDS)
        check(okr, f"V6_{m}_{d}_rates_recomputed", f"sampled U NONE {su['NONE']:.3f}")
    R = A6.analyse_model(X[m], N5[m], None, AN, B, env["seed"], m)
    okm = all(close(R[d][k]["point"], res["models"][m]["readings"][d][k]["point"]) and R[d][k]["word"] == res["models"][m]["readings"][d][k]["word"]
              and all(close(a, b) for a, b in zip(R[d][k]["ci90"], res["models"][m]["readings"][d][k]["ci90"]))
              for d in ("P", "G") for k in R[d] if isinstance(R[d][k], dict))
    check(okm, f"V7_{m}_readings_from_the_same_resamples")
P48 = A6.p48(X["qwen3"]["P"], X["olmo3_think"]["P"], AN, B, env["seed"])
check(close(P48["point"], res["p48"]["point"]) and P48["word"] == res["p48"]["word"], "V8_A5-P48", f"{P48['point']:+.4f} {P48['word']}")
RM = {m: res["models"][m]["readings"] for m in MODELS}
P, PV = A6.predictions(RM, res["p48"])
check(all(P[k]["reading"] == res["predictions"][k]["reading"] for k in P), "V9_the_predictions_follow_their_rules",
      ", ".join(f"{k} {v['reading']}" for k, v in sorted(P.items())))
check(all(close(v, res["holm"][k], 1e-12) for k, v in AN.holm(PV).items()), "V10_holm")
# the blind sheet: 300 rows (or the dry pool), 16 repeats, ids match the key, nothing but id, domain, answer
key = J("private/blind_key_a5n6.json")
with open(os.path.join(RUN_DIR, "blind", "blind_a5n6.csv"), encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.reader(fh))
hdr, body = rows[0], rows[1:]
check(hdr == ["id", "domain", "answer", "lectura"] and [r[0] for r in body] == [k["id"] for k in key] and sum(k["repeat"] for k in key) == 16
      and all(r[3] == "" for r in body), "V11_the_blind_sheet_shows_only_id_domain_answer", f"{len(body)} rows")
txt = {(m, d): GJ["answers"][m][d] for m in MODELS for d in ("P", "G")}


def text_of(k):
    g = txt[(k["model"], k["domain"])]
    return g["greedy"][k["cond"]][k["kind"]][k["item"]] if k["kind"] in ("plain", "permit") else g["sampled"][k["cond"]][k["item"]][int(k["kind"][1:])]


check(all(r[2] == text_of(k) and PARSE.classify(r[2], k["domain"]) == k["parser"] for r, k in zip(body, key)), "V12_the_key_matches_the_sheet")
n_fail = sum(not c for c, _ in CHECKS)
print(f"\n  {len(CHECKS) - n_fail} of {len(CHECKS)} checks pass" + ("" if not n_fail else f" · FAILED: {[l for c, l in CHECKS if not c]}"))
sys.exit(1 if n_fail else 0)
