# verify_r3n4.py - re-checks A2R3-N4-TWINS from its files: hashes, then the whole analysis re-run from the
# shipped arrays with the shipped code, compared number by number with results_r3n4.json.
# Usage: python verify_r3n4.py RUN_DIR N1B_DIR
import json, hashlib, sys, os
import numpy as np
RUN, N1B = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_r3n4.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
ADB = L(N1B, "addendum_r3n1b.json")
chk(A["extends"] == [ADB["hash"]] and h16(ADB["addendum"]) == ADB["hash"], "extends N1b")
RU = L(RUN, "rules_r3n4.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"], "rules hash")
chk(h16(RU["prereg_n3"]) == RU["prereg_n3_hash"] == A["prereg_n3"], "the amendment before N3")
chk(h16(RU["prereg_n4"]) == RU["prereg_n4_hash"] == A["prereg_n4"], "the amendment before N4")
chk(A["pairs"] == ADB["addendum"]["pairs"]["kept"], "v2 pairs")
for k in ("analysis", "arrays", "results"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
NS = {}
exec(open(f"{RUN}/analysis_r3n4.py", encoding="utf-8").read(), NS)
DATA = NS["unpack"](np.load(f"{RUN}/arrays_r3n4.npz"), L(RUN, "meta_r3n4.json"))
RES, PRED = NS["analyze"](DATA, A["analysis"]["n_boot"], A["analysis"]["seed"])
mine = NS["strip"](dict(res=RES, predictions=PRED))
theirs = NS["strip"](L(RUN, "results_r3n4.json"))
diff = NS["compare"](mine, theirs, tol=1e-5)
chk(not diff, f"the analysis re-run matches results_r3n4.json ({len(diff)} differences: {diff[:3]})")
chk(A["readings"] == {k: PRED[k]["reading"] for k in ("S9",) if k in PRED}, "readings")
chk(A["gates"] == dict(K2=mine["res"]["sets"]["TK"]["k2"], K7=mine["res"]["sets"]["TK"]["k7"]), "gates")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r3n4: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
