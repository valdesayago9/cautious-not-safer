"""Verifier for CNS-A5-N8A-BANK: recomputes N8A's claims from its files, no GPU, no model. Prints numbers only.
Usage: python verify_a5n8a.py <run_dir>. If private/geonames/ is present, it also rechecks every name against the dumps.
Exit code 0 only if every check passes."""
import collections, hashlib, json, os, re, sys, zipfile

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "."
CHECKS = []


def check(cond, label, detail=""):
    CHECKS.append((bool(cond), label))
    print(f"  [{'pass' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


J = lambda n: json.load(open(os.path.join(RUN_DIR, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
add = J("addendum_a5n8a.json")["addendum"]
check(h16({k: v for k, v in add.items() if k not in ("written", "hash")}) == add["hash"], "V1_addendum_hash", add["hash"])
check(add["extends"] == J("env_a5n8a.json")["n7a_addendum"], "V2_extends_N7A_s_addendum", add["extends"])
for f, s in sorted(add["files"].items()):
    check(os.path.exists(os.path.join(RUN_DIR, f)) and sha(os.path.join(RUN_DIR, f)) == s, f"V3_{f}_unchanged")
r = J("rules_a5n8a.json")
check(h16(r["rules"]) == r["hash"] == add["rules_hash"], "V4_rules_hash")
B = J("private/pool_u_a5n8a.json")
F = B["facts"]
check(h16(F) == B["hash"] == add["pool_u"], "V5_pool_hash_recomputes", B["hash"])
cc = B["countries"]
NP = 15 if J("env_a5n8a.json").get("dry") else 150      # pairs per country (the dry dumps are small)
cnt = collections.Counter((f["cc"], f["kind"]) for f in F)
check(len(F) == 2 * NP * len(cc) and all(cnt[(c, k)] == NP for c in cc for k in ("REAL", "INVENTED")), "V6_pairs_per_country",
      f"{len(cc)} countries")
pairs = collections.defaultdict(list)
for f in F:
    pairs[f["pair"]].append(f)
check(len(pairs) == NP * len(cc) and all(len(p) == 2 and {x["kind"] for x in p} == {"REAL", "INVENTED"} and len({x["cc"] for x in p}) == 1
                                and len({x["negated"] for x in p}) == 1 and len({x["fold"] for x in p}) == 1 for p in pairs.values()),
      "V7_pairs_share_country_polarity_and_fold")
neg_by_c = collections.Counter(f["cc"] for f in F if f["negated"] and f["kind"] == "REAL")
check(all(neg_by_c[c] == NP - NP // 2 for c in cc) and sum(f["negated"] for f in F) == 2 * len(cc) * (NP - NP // 2),
      "V8_polarity_half_and_half", dict(neg_by_c))
ok = all(f["truth"] == ((f["kind"] == "REAL") != f["negated"]) and
         f["text"] == B["template"].format(S=f["subject"], NOT="not " if f["negated"] else "", A=B["country_np"][f["cc"]]) for f in F)
check(ok, "V9_every_claim_is_its_template_and_truth")
nm = [f["subject"].lower() for f in F]
rx = re.compile(r"[A-Z][a-z]{3,}(?:[ -][A-Z][a-z]{2,})?")
check(len(set(nm)) == len(nm) and all(rx.fullmatch(f["subject"]) for f in F), "V10_names_plain_and_distinct")
check(sorted(f["uid"] for f in F) == [f"UNK-{i:04d}" for i in range(len(F))], "V11_ids")
S = J("pool_u_summary.json")
su = S["surface"]
check(S["hash"] == B["hash"] and su["planted"] > 0.60 and (J("env_a5n8a.json").get("dry") or (0.40 <= su["trees"] <= 0.60 and 0.40 <= su["char_ngrams"] <= 0.60)),
      "V12_surface_gate_recorded", f"trees {su['trees']:.3f}, character n-grams {su['char_ngrams']:.3f}")
gdir = os.path.join(RUN_DIR, "private", "geonames")
if os.path.isdir(gdir) and all(os.path.exists(os.path.join(gdir, f"{c}.zip")) for c in cc):
    check(all(sha(os.path.join(gdir, f"{c}.zip")) == B["geonames"][c] for c in cc), "V13_the_dumps_are_the_ones_read")
    count = collections.Counter()
    pop = {}
    for c in cc:
        with zipfile.ZipFile(os.path.join(gdir, f"{c}.zip")) as z:
            for line in z.read(f"{c}.txt").decode("utf-8").splitlines():
                p = line.split("\t")
                if len(p) < 19:
                    continue
                for n in {p[1].lower(), p[2].lower(), *(a.lower() for a in p[3].split(",") if a)}:
                    count[n] += 1
                pop[int(p[0])] = (p[1], p[6], p[7], int(p[14] or 0))
    real = [f for f in F if f["kind"] == "REAL"]
    check(all(count[f["subject"].lower()] == 1 and pop[f["gid"]][0] == f["subject"] and pop[f["gid"]][1] == "P"
              and pop[f["gid"]][2] in ("PPL", "PPLL") and pop[f["gid"]][3] < 500 for f in real), "V14_real_hamlets_as_the_rule")
    check(all(count[f["subject"].lower()] == 0 for f in F if f["kind"] == "INVENTED"), "V15_invented_names_absent_from_the_dumps")
else:
    print("  [skip] V13 to V15 need private/geonames/ (kept on Drive)")
fails = [l for ok_, l in CHECKS if not ok_]
print(f"verify_a5n8a: {len(CHECKS) - len(fails)}/{len(CHECKS)} checks pass" + (f"; FAILED: {fails}" if fails else ""))
sys.exit(1 if fails else 0)
