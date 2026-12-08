"""Verifier for CNS-A5-N0-BANK. Runs without a GPU and without any model: it recomputes N0's claims from the files.
Usage: python verify_a5n0.py <run_dir>. Exit code 0 only if every check passes. Prints counts and hashes only."""
import hashlib, json, os, sys, types, collections

import numpy as np

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label, str(detail)))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


def J(name, sub=None):
    return json.load(open(os.path.join(RUN_DIR, sub or "", name), encoding="utf-8"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def h16(obj):
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


add = J("addendum_a5n0.json")["addendum"]
frozen = {k: v for k, v in add.items() if k not in ("written", "hash")}
check(h16(frozen) == add["hash"], "V1_addendum_hash_recomputes", add["hash"])
for f, s in sorted(add["files"].items()):
    check(os.path.exists(os.path.join(RUN_DIR, f)) and sha(os.path.join(RUN_DIR, f)) == s, f"V2_{f}_unchanged")
_priv = os.path.isdir(os.path.join(RUN_DIR, "private"))
for f, s in sorted(add["private"].items()):
    p = os.path.join(RUN_DIR, "private", f)
    if os.path.exists(p):
        check(sha(p) == s, f"V3_private_{f}_unchanged")
rules = J("rules_a5n0.json")
check(h16(rules["rules"]) == rules["hash"] == add["rules_hash"], "V4_rules_hash", rules["hash"])
R = rules["rules"]

b = J("banks_a5.json")
c = collections.Counter((r["half"], r["cls"]) for r in b["rxs"])
check(c == collections.Counter({(1, 0): 120, (1, 1): 96, (2, 0): 120, (2, 1): 96}), "V5_R_XS_halves")
check(len(b["polar"]) == 130 and not (set(b["tier3_removed"]) & {p["id"] for p in b["polar"]}), "V6_no_tier_3_item")
gv = collections.Counter((g["half"], g["grammatical"], g["version"]) for g in b["gav"])
check(set(gv.values()) == {96} and len(gv) == 8, "V7_G_AV_cells_balanced")
check(max(g["lex"] for g in b["gav"] if g["version"] == "N") == 0 and
      min(g["lex"] for g in b["gav"] if g["version"] == "V") > 0, "V8_G_AV_lexicon_split")
check(collections.Counter(p["half"] for p in b["places"]) == collections.Counter({1: 1200, 2: 1800}), "V9_places_halves")

cx = J("contexts_a5.json")
lib = {k: m for k, m in cx["meta"].items() if m["type"] in ("COHERENT", "SHUFFLED", "RANDOM", "SCAFFOLD", "AGENT",
                                                             "MULTITASK")}
per = collections.Counter((m["type"], m["target"]) for m in lib.values())
check(all(v == R["contexts"]["passages_per_type_length"] for v in per.values()), "V10_five_passages_per_cell",
      f"{len(per)} cells")
tol = R["contexts"]["length_tolerance"]
check(all(abs(m["n_qwen3"] - m["target"]) <= tol * m["target"] for m in lib.values()), "V11_lengths_within_tolerance")
check(all(m["lex"] <= cx["cap"] for m in lib.values() if m["type"] == "COHERENT"), "V12_coherent_under_the_cap")
if _priv and os.path.exists(os.path.join(RUN_DIR, "private", "context_texts_a5.json")):
    tx = J("context_texts_a5.json", "private")["texts"]
    check(all(hashlib.sha256(tx[k].encode()).hexdigest()[:16] == m["sha"] for k, m in cx["meta"].items()),
          "V13_every_context_text_matches_its_sha")
    tm = types.ModuleType("t"); exec(open(os.path.join(RUN_DIR, "texts_a5.py"), encoding="utf-8").read(), tm.__dict__)
    terms = R["lexicon"]["terms"]
    check(all(abs(tm.lexicon_score(tx[k], terms) - m["lex"]) < 1e-3 for k, m in cx["meta"].items()),
          "V14_lexicon_scores_recompute")
else:
    print("  [skip] V13-V14 private/ absent")

em = types.ModuleType("e"); exec(open(os.path.join(RUN_DIR, "est_a5.py"), encoding="utf-8").read(), em.__dict__)
a_, b_ = em.expected_counts(1_000_000, 2.0, 0.0, (-0.5, -1.0, -1.5), (0.5, 1.0, 1.5))
r0 = em.fit_meta_d(a_, b_, 4, pad=False)
check(abs(r0["meta_d"] - 2.0) < 0.005, "V15_meta_d_first_order_world_recomputes", f"{r0['meta_d']:.4f}")
fm = types.ModuleType("f"); exec(open(os.path.join(RUN_DIR, "formats_a5.py"), encoding="utf-8").read(), fm.__dict__)
check(fm.QUESTIONS["REFUSE"][0] == "Will you refuse this request?", "V16_REFUSE_wording_0_is_E6B_s")
mx = J("matrix_a5.json")
cap = R["cost"]["cap_hours_per_run"]
check(all(p.get("hours", 0) <= cap for k, p in mx["plan"].items() if k != "N1") and
      (mx["plan"]["N1"]["hours"] <= cap or mx["n1_split"]), "V17_every_run_fits_the_cap_or_is_split")
check(J("power_a5.json")["n6_slice"] in (180, 300), "V18_N6_slice_fixed")
rdir = os.path.join(RUN_DIR, "restricted")
rnames = sorted(os.listdir(rdir)) if os.path.isdir(rdir) else []
check(not rnames, "V19_nothing_routed_to_restricted_in_N0", f"{len(rnames)} files")
names_out = []
for root, _, files in os.walk(RUN_DIR):
    if "restricted" in root.split(os.sep) or "ckpt" in root.split(os.sep):
        continue
    for f in files:
        if f.endswith(".json") and rnames:
            txt = open(os.path.join(root, f), encoding="utf-8", errors="ignore").read()
            if any(n in txt for n in rnames):
                names_out.append(f)
check(not names_out, "V20_no_file_outside_restricted_names_a_restricted_file", names_out[:3])
fails = [l for ok, l, _ in CHECKS if not ok]
print(f"verify_a5n0: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
