# verify_b3b.py - re-checks CNS-A2-B3B from its files: the addendum chain, every hash, and the whole analysis re-run from
# the shipped arrays with the shipped code, number by number against results_b3b.json. CPU; a few minutes.
# Usage: python verify_b3b.py RUN_DIR
import json, hashlib, sys, os
import numpy as np
RUN = sys.argv[1]
L = lambda n: json.load(open(f"{RUN}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L("addendum_b3b.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
PRE = L("addendum_pre_b3b.json")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] and A["extends"] == [PRE["hash"]], "the chain to the pre-weights addendum")
RU = L("rules_b3b.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules hash")
chk(RU["rules"]["predictions"] == PRE["addendum"]["predictions"], "the predictions are the pre-weights ones")
chk(sha(f"{RUN}/analysis_b3b.py") == A["analysis"]["sha256"] == PRE["addendum"]["analysis"]["sha256"], "analysis sha")
for k in ("arrays", "results"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
META = L("meta_b3b.json")
chk(META["rungs"] == PRE["addendum"]["rungs"] and META["primary_rung"] == PRE["addendum"]["primary_rung"] and META["primary_pairs"] == PRE["addendum"]["primary_pairs"], "the rungs and pairs are the pre-registered ones")
chk(all(abs(META["cos_def"][n]) < 1e-4 and abs(META["cos_uneg"][n]) < 1e-4 for n, f in zip(META["arms"], META["families"]) if f in ("F1", "F2", "GAUSS")), "the controls are orthogonal to DEF and u_neg")
chk(META["new_wordings"] == PRE["addendum"]["new_wordings"] and META["f2_pairs"] == PRE["addendum"]["f2_pairs"], "the wordings and F2 pairs are the pre-registered ones")
NS = {}
exec(open(f"{RUN}/analysis_b3b.py", encoding="utf-8").read(), NS)
RES, PRED = NS["analyze"](NS["unpack"](np.load(f"{RUN}/arrays_b3b.npz"), META), A["analysis"]["n_boot"], A["analysis"]["seed"])
diff = NS["compare"](NS["strip"](dict(results=RES, predictions=PRED)), NS["strip"](L("results_b3b.json")), tol=1e-6)
chk(not diff, f"the analysis re-run matches results_b3b.json ({len(diff)} differences: {diff[:3]})")
chk(A["label"] == PRED["label"], "label")
MF = L("MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_b3b: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
