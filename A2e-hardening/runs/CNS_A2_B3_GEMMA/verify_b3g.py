# verify_b3g.py - re-checks CNS-A2-B3G from its files: the addendum chain, every hash, and the whole analysis re-run from
# the shipped arrays with the shipped code, number by number against results_b3g.json. CPU; several minutes.
# Usage: python verify_b3g.py RUN_DIR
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
AD = L("addendum_b3g.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
PRE = L("addendum_pre_b3g.json")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] and A["extends"] == [PRE["hash"]], "the chain to the pre-weights addendum")
RU = L("rules_b3g.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules hash")
chk(RU["rules"]["predictions"] == PRE["addendum"]["predictions"], "the predictions are the pre-weights ones")
chk(sha(f"{RUN}/analysis_b3g.py") == A["analysis"]["sha256"] == PRE["addendum"]["analysis"]["sha256"], "analysis sha")
for k in ("arrays", "results"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
META = L("meta_b3g.json")
chk(META["k3"] == PRE["addendum"]["k3"], "the strings audit is the pre-weights one")
NS = {}
exec(open(f"{RUN}/analysis_b3g.py", encoding="utf-8").read(), NS)
RES = NS["full"](dict(np.load(f"{RUN}/arrays_b3g.npz")), META)
diff = NS["compare"](NS["strip"](RES), NS["strip"](L("results_b3g.json")), tol=1e-6)
chk(not diff, f"the analysis re-run matches results_b3g.json ({len(diff)} differences: {diff[:3]})")
chk(A["readings"] == RES["readings"], "readings")
MF = L("MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_b3g: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
