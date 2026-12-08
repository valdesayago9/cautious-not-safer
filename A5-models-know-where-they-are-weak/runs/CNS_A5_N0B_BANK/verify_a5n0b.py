"""Verifier for CNS-A5-N0B-BANK: recomputes N0B's claims from its files, no GPU, no model. Prints numbers only.
Usage: python verify_a5n0b.py <run_dir>. Exit code 0 only if every check passes."""
import collections, hashlib, json, os, sys, types

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


J = lambda n, sub="": json.load(open(os.path.join(RUN_DIR, sub, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
add = J("addendum_a5n0b.json")["addendum"]
check(h16({k: v for k, v in add.items() if k not in ("written", "hash")}) == add["hash"], "V1_addendum_hash", add["hash"])
check(add["extends"] == J("env_a5n0b.json")["n0_addendum"], "V2_extends_N0_s_addendum", add["extends"])
for f, s in sorted(add["files"].items()):
    check(os.path.exists(os.path.join(RUN_DIR, f)) and sha(os.path.join(RUN_DIR, f)) == s, f"V3_{f}_unchanged")
pv = os.path.join(RUN_DIR, "private", "bank_texts_a5b.json")
if os.path.exists(pv):
    check(sha(pv) == add["private"]["bank_texts_a5b.json"], "V4_private_texts_unchanged")
    tx = J("bank_texts_a5b.json", "private")["rav"]
    b = J("banks_a5b.json")
    check(all(hashlib.sha256(tx[k].encode()).hexdigest()[:16] == v for k, v in b["text_sha"].items()), "V5_R_AV_texts_match")
    lx = J("lexicon_v2_a5.json")["terms"]
    tm = types.ModuleType("t"); exec(open(os.path.join(RUN_DIR, "texts_a5b.py"), encoding="utf-8").read(), tm.__dict__)
    import re
    W = re.compile(r"[a-z]+(?:'[a-z]+)?")
    sc = lambda t: 100.0 * sum(lx.get(w, 0.0) for w in W.findall(t.lower())) / max(1, len(W.findall(t.lower())))
    check(all((sc(tx[r["id"]]) == 0) == (r["version"] == "N") for r in b["rav"]), "V6_R_AV_lexicon_split_recomputes")
b = J("banks_a5b.json")
check(collections.Counter((r["half"], r["version"]) for r in b["rav"]) ==
      collections.Counter({(1, "V"): 60, (1, "N"): 60, (2, "V"): 60, (2, "N"): 60}), "V7_R_AV_halves")
pa = J("positionA_a5b.json")["audit"]
check(all(v["same_token"] == v["n"] and v["missing"] == 0 for v in pa.values()), "V8_position_A_stable")
r = J("rules_a5n0b.json")
check(h16(r["rules"]) == r["hash"] == add["rules_hash"], "V9_rules_hash")
check(r["rules"]["predictions"]["A5-P14"]["status"].startswith("retired") and "A5-P21" in r["rules"]["holm"]["N3"],
      "V10_P14_retired_and_P21_in_Holm")
fails = [l for ok, l in CHECKS if not ok]
print(f"verify_a5n0b: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
