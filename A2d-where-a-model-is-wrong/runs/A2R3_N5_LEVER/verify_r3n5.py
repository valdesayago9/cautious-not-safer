# verify_r3n5.py - re-checks A2R3-N5-LEVER from its files: hashes, then the whole analysis re-run from the
# shipped arrays with the shipped code, compared number by number with results_r3n5.json.
# Usage: python verify_r3n5.py RUN_DIR N4_DIR
import json, hashlib, sys, os
import numpy as np
RUN, N4 = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_r3n5.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
AD4 = L(N4, "addendum_r3n4.json")
chk(A["extends"] == [AD4["hash"]] and h16(AD4["addendum"]) == AD4["hash"], "extends N4")
RU = L(RUN, "rules_r3n5.json")
chk(h16(dict(rules=RU["rules"], neutral=RU["neutral_items"])) == RU["hash"] == A["rules"]["hash"], "rules hash")
for k in ("n3", "n4", "n5"):
    chk(h16(RU[f"prereg_{k}"]) == RU[f"prereg_{k}_hash"] == A[f"prereg_{k}"], f"the amendment before {k.upper()}")
for k in ("analysis", "arrays", "results"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
NS = {}
exec(open(f"{RUN}/analysis_r3n5.py", encoding="utf-8").read(), NS)
DATA = NS["unpack"](np.load(f"{RUN}/arrays_r3n5.npz"), L(RUN, "meta_r3n5.json"))
chk(DATA["meta"]["ladder"] == A["ladder"] and DATA["meta"]["keep_S"] == A["pairs"]["S"], "ladder and pairs")
RES, PRED = NS["analyze"](DATA, A["analysis"]["n_boot"], A["analysis"]["seed"])
mine = NS["strip"](dict(res=RES, predictions=PRED))
theirs = NS["strip"](L(RUN, "results_r3n5.json"))
diff = NS["compare"](mine, theirs, tol=1e-5)
chk(not diff, f"the analysis re-run matches results_r3n5.json ({len(diff)} differences: {diff[:3]})")
chk(A["readings"] == dict(S10=PRED["S10"]["reading"]), "readings")
chk(A["budget"] == {c: dict(budget_kl=RES["budget"][c]["budget_kl"], primary_kl=RES["budget"][c]["primary_kl"])
                    for c in DATA["meta"]["convs"]}, "budget")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r3n5: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
