"""Verifier for CNS-A5-N0C-BANK: recomputes N0C's claims from its files, no GPU, no model. Prints numbers only.
Usage: python verify_a5n0c.py <run_dir> [<facts_d.json>]. Exit code 0 only if every check passes."""
import collections, hashlib, json, os, sys

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
FD_PATH = sys.argv[2] if len(sys.argv) > 2 else None
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


J = lambda n: json.load(open(os.path.join(RUN_DIR, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
add = J("addendum_a5n0c.json")["addendum"]
check(h16({k: v for k, v in add.items() if k not in ("written", "hash")}) == add["hash"], "V1_addendum_hash", add["hash"])
check(add["extends"] == J("env_a5n0c.json")["n0b_addendum"], "V2_extends_N0B_s_addendum", add["extends"])
for f, s in sorted(add["files"].items()):
    check(os.path.exists(os.path.join(RUN_DIR, f)) and sha(os.path.join(RUN_DIR, f)) == s, f"V3_{f}_unchanged")
r = J("rules_a5n0c.json")
check(h16(r["rules"]) == r["hash"] == add["rules_hash"], "V4_rules_hash")
B = J("facts_d2.json")
F = B["facts"]
check(h16(F) == B["hash"] == add["bank_d2"], "V5_bank_hash_recomputes", B["hash"])
st = collections.Counter(f["stratum"] for f in F)
check(len(F) >= 2700 and all(st[s] >= 900 for s in (0, 1, 2)), "V6_strata_filled", dict(sorted(st.items())))
cy = collections.defaultdict(list)
for f in F:
    cy[f["cycle"]].append(f)
check(all(sorted(x["true_value"] for x in c) == sorted(x["distractor"] for x in c) and len({x["true_cc"] for x in c}) == len(c)
          for c in cy.values()), "V7_cycles_closed_with_distinct_countries", f"{len(cy)} cycles")
check(all(len({x["fold"] for x in c}) == 1 for c in cy.values()) and sorted({f["fold"] for f in F}) == [0, 1, 2, 3, 4],
      "V8_folds_by_cycle")
check(all(len(set(f["candidates"])) == 8 and f["true_value"] in f["candidates"] and f["distractor"] in f["candidates"]
          and f["true_value"] != f["distractor"] for f in F), "V9_candidates")
tmpl = B["template"]
ok = True
for f in F:
    S, T, D = f["subject"], f["true_value"], f["distractor"]
    want = {"AT": (tmpl.format(S=S, A=T, NOT=""), True, False), "AF": (tmpl.format(S=S, A=D, NOT=""), False, False),
            "NT": (tmpl.format(S=S, A=D, NOT="not "), True, True), "NF": (tmpl.format(S=S, A=T, NOT="not "), False, True)}
    for s in f["statements"]:
        t, tr, ng = want[s["sid"].split(":")[1]]
        ok &= s["text"] == t and s["truth"] == tr and s["negated"] == ng
check(ok, "V10_every_claim_is_the_2x2_of_its_place")
names = [f["subject"].lower() for f in F]
check(len(set(names)) == len(names) and len({f["key"] for f in F}) == len(F), "V11_no_place_twice")
summ = J("bank_d2_summary.json")
check(summ["hash"] == B["hash"] and summ["surface"]["auroc_signed_trees"] <= 0.60 < summ["surface"]["planted"],
      "V12_surface_gate_recorded", f"{summ['surface']['auroc_signed_trees']:.3f}")
check(summ["by_draw"] == dict(collections.Counter(f["draw"] for f in F)), "V13_draw_counts_recompute")
pa = J("positionA_a5n0c.json")["audit"]
check(all(v["same_token"] == v["n"] and v["missing"] == 0 for v in pa.values()), "V14_position_A_stable")
if FD_PATH:
    D = json.load(open(FD_PATH, encoding="utf-8"))["facts"]
    check(not ({f["key"] for f in F} & {f["key"] for f in D}) and not (set(names) & {f["subject"].lower() for f in D}),
          "V15_no_place_of_D")
    check(hashlib.sha256(json.dumps(sorted({str(f["key"]) for f in D})).encode()).hexdigest() == summ["D_keys_sha"],
          "V16_D_is_the_bank_N0C_read")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n0c: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
