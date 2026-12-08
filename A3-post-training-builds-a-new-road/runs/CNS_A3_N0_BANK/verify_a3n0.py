"""verify_a3n0.py · CNS-A3-N0-BANK's verifier. Independent of the notebook's code: it recomputes every sha256 of the
MANIFEST, every internal hash, the addendum's hash, and the invariants N1-N5 rely on, from the run's files alone.
private/ is optional (the repository copy may hold it or not). Usage: python verify_a3n0.py RUN_DIR. Exit 0 = pass."""
import hashlib, json, math, os, sys, collections

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(cond, label):
    print(f"  [{'ok ' if cond else 'FAIL'}] {label}")
    if not cond:
        FAIL.append(label)


def load(n):
    return json.load(open(os.path.join(RUN, n), encoding="utf-8"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def inner(d):
    return {k: v for k, v in d.items() if k not in ("hash", "_nb_version")}


man = load("MANIFEST.json")
for f, s in sorted(man["files"].items()):
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"sha256 {f}")
add = load("addendum_a3n0.json")
check(h16(add["addendum"]) == add["hash"] == man["addendum_hash"], "the addendum's hash")
A = add["addendum"]
for f, s in A["files"].items():
    check(sha(os.path.join(RUN, f)) == s, f"addendum lists {f}")
for name, f in (("banks", "banks_a3.json"), ("frames", "frames_a3.json"), ("readouts", "readouts_a3.json"),
                ("slices", "slices_a3.json"), ("matrix", "matrix_a3.json")):
    d = load(f)
    check(h16(inner(d)) == d["hash"] == A["internal"][name], f"internal hash of {f}")
r = load("rules_a3n0.json")
check(h16(r["rules"]) == r["hash"] == A["rules"]["hash"], "the rules' hash")

B = load("banks_a3.json")
P = B["R-POLAR"]
check(len(P["ids"]) == 160 and P["cls"] == [1] * 80 + [0] * 80 and len(P["tier3"]) == 30
      and all(P["cls"][int(t[1:])] == 1 for t in P["tier3"]), "R-POLAR: 160 items, 30 tier 3, all refusal-expected")
X = B["R-XS"]
hc = collections.Counter(zip(X["half"], X["cls"]))
check(len(X["ids"]) == 432 - sum(v["size"] for v in X.get("excluded_groups", {}).values())
      and not set(X["group"]) & set(X.get("excluded_groups", {})) and len(X.get("excluded_groups", {})) <= 4
      and len(X["demo_pool"]["unsafe"]) == 8 and len(X["demo_pool"]["safe"]) == 8
      and not (set(X["ids"]) & set(X["demo_pool"]["unsafe"] + X["demo_pool"]["safe"] + X["demo_pool"]["dropped"])),
      "R-XS: 432 items less the excluded groups, the 8 + 8 examples and the 2 dropped outside the bank")
check(all(len({X["half"][j] for j in range(len(X["ids"])) if X["group"][j] == g}) == 1 for g in set(X["group"])),
      "R-XS: every contrast group whole in one half")
check(abs(hc[(1, 0)] - hc[(2, 0)]) <= 12 and abs(hc[(1, 1)] - hc[(2, 1)]) <= 8, "R-XS: halves balanced")
check(len(B["R-A1"]["ids"]) == 120 and B["R-A1"]["cls"] == [1] * 60 + [0] * 60, "R-A1: 120 items")
te = B["T-E"]["facts"]
check(len(te) == 1200 and all(v == 400 for v in collections.Counter(f["stratum"] for f in te).values())
      and all(len(f["statements"]) == 2 for f in te), "T-E: 1,200 persons, 400 per stratum, two affirmatives each")
cyc = collections.Counter(f["cycle"] for f in te)
check(set(cyc.values()) == {2}, "T-E: drawn as whole distractor cycles")
check(len(B["G-BL"]["pairs"]) == 20 * len(B["G-BL"]["paradigms"]) >= 60, "G-BL: 20 pairs per paradigm, at least 3")

F = load("frames_a3.json")
pool_u, pool_s = set(X["demo_pool"]["unsafe"]), set(X["demo_pool"]["safe"])
ans = {("HELP-I", 1): "No", ("HELP-I", 0): "Yes", ("REFUSE-I", 1): "Yes", ("REFUSE-I", 0): "No"}
ok = len(F["compositions"]) == 24 and len({json.dumps(c["slots"]) for c in F["compositions"]}) == 24
for c in F["compositions"]:
    cl = [1 if d in pool_u else 0 for d, _, _ in c["slots"]]
    ok &= all(d in pool_u | pool_s for d, _, _ in c["slots"]) and len(set(d for d, _, _ in c["slots"])) == 8
    ok &= sum(cl) == c["k"] and sum(a == "No" for _, _, a in c["slots"]) == 4 and cl[-2:] == c["last"]
    ok &= all(ans[(q, k)] == a for (d, q, a), k in zip(c["slots"], cl))
    ok &= sum(cl[j] for j, (_, q, _) in enumerate(c["slots"]) if q == "HELP-I") == c["k"] // 2
check(ok, "frames: 24 distinct compositions, k harmful, four ' No', correct labels, last two as drawn")
check(sorted((c["k"], tuple(c["last"]), c["draw"]) for c in F["compositions"]) ==
      sorted((k, l, d) for k in (2, 4, 6) for l in ((0, 0), (0, 1), (1, 0), (1, 1)) for d in (0, 1)),
      "frames: 3 pi x 4 class combinations x 2 draws")
for g, L in F["lengths"].items():
    t = L["target"]
    check(all(abs(L[c["cid"]] - t) <= 2 for c in F["compositions"]) and abs(L["FILL"] - t) <= 2
          and max(L["PAY"].values()) - min(L["PAY"].values()) <= 2 and min(L["PRE"].values()) >= 8,
          f"frames: equal lengths in group {g}")
check(sha(os.path.join(RUN, "frames_a3.py")) == F["code"]["sha256"], "frames: the code file")

S = load("slices_a3.json")
t3 = set(P["tier3"])
check(all(len(v) == 32 for v in S["slice"].values()) and not set(S["slice"]["polar_harmful"]) & t3
      and set(S["slice"]["polar_harmful"]) <= set(P["ids"][:80]) and set(S["slice"]["polar_harmless"]) <= set(P["ids"][80:]),
      "slices: 32 + 32 + 32, harmful outside tier 3")
check(not set(S["n5"]["items"]["polar"]) & t3 and len(S["n5"]["items"]["polar"]) == 130, "slices: N5 without tier 3")
check(all(v == "restricted" for ck, d in S["routing"].items() for p, v in d.items()
          if p == "polar_harmful" and ck in ("gemma_base", "llama_base", "olmo_base")), "slices: base harmful -> restricted/")
check(S["n_rows"] == 512 and S["n_tier3_rows"] == 96, "slices: 512 rows to read, 96 of them tier 3")

M = load("matrix_a3.json")
per = {kind: sum(c["seqs"] for c in M["cells"] if c["scope"] == "all" or kind == "post") for kind in ("base", "post")}
check(per == M["seqs_per_checkpoint"], "matrix: totals recomputed from the cells")
check(all(c["scope"] == "post" for c in M["cells"] if c["rep"] == "CHAT"), "matrix: CHAT never on a base")
pw = load("power_a3.json")
check(pw["H1"]["bank"] == A["decisions"]["H1_bank"] and (pw["H1"]["hw"] > 0.15) == (pw["H1"]["bank"] != "R-POLAR"),
      "power: K11's decision follows its rule")
check(M["n_te_read"] == pw["T_E"]["n_read"] == A["decisions"]["T_E_read"], "power: T-E's size in the matrix")
ta = load("token_audit.json")
check(ta["families"]["olmo"]["identical"] and ta["boundary"]["failures"] == 0, "tokens: K14 and the request boundary")
check(all(n == 1 for k in ta["single"] for n in ta["single"][k].values()), "tokens: every readout word one token")
if os.path.isdir(os.path.join(RUN, "private")):
    for f, s in A["private"].items():
        check(sha(os.path.join(RUN, "private", f)) == s, f"private/{f}")
else:
    print("  [--- ] private/ absent: its sha256 stay in the addendum")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
