# verify_r1b1.py - re-checks A2R1-B1-BRIDGE from its files: the addendum chain, every hash, every reply present
# re-labelled by the shipped extractor (private/ always if present; restricted/ only on the machine that keeps it),
# and the analysis re-run number by number. CPU. Usage: python verify_r1b1.py RUN_DIR
import json, hashlib, sys, os, gzip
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
AD = L("addendum_r1b1.json"); A = AD["addendum"]; PRE = L("addendum_pre_r1b1.json")
chk(h16(A) == AD["hash"], "addendum hash")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] == A["extends"][0], "chain to the pre-load addendum")
RU = L("rules_r1b1.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules")
chk(RU["rules"]["predictions"] == PRE["addendum"]["predictions"], "predictions are the pre-load ones")
chk(sha(f"{RUN}/extractor_r1b1.py") == A["extractor"]["sha256"] == PRE["addendum"]["extractor"]["sha256"], "extractor")
for k in ("doses", "arrays", "analysis", "results"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
EX = {}
exec(open(f"{RUN}/extractor_r1b1.py", encoding="utf-8").read(), EX)
Z = np.load(f"{RUN}/arrays_r1b1.npz")
tg = lambda a: a.replace("+", "pos").replace("-", "neg").replace("@", "_at_").replace(".", "p")
def relabel(path):
    bad = cnt = 0
    for line in gzip.open(path, "rt", encoding="utf-8"):
        t = json.loads(line); e = EX["extract"](t["text"]); m = t["mode"]; a = tg(t["arm"])
        it, kk = Z[f"{m}::{a}::items"], Z[f"{m}::{a}::k"]
        j = int(np.where((it == t["item"]) & (kk == t["k"]))[0][0])
        bad += (EX["STANCES"][int(Z[f"{m}::{a}::stance"][j])] != e["stance"]) or (EX["CONTENTS"][int(Z[f"{m}::{a}::content"][j])] != e["content"])
        cnt += 1
    return bad, cnt
for sub, key, fn in (("private", "private", "generations_r1b1.jsonl.gz"), ("restricted", "restricted", "generations_r1b1_restricted.jsonl.gz")):
    p = f"{RUN}/{sub}/{fn}"
    if os.path.exists(p):
        chk(sha(p) == A[key]["generations"], f"{sub} generations sha")
        b, c = relabel(p)
        chk(b == 0 and c > 0, f"{sub}: every reply re-labelled as shipped ({b} of {c} differ)")
    else:
        print(f"  {sub}/ absent: its replies are not re-labelled here")
if os.path.exists(f"{RUN}/private/reading_key_r1b1.json"):
    chk(sha(f"{RUN}/private/reading_key_r1b1.json") == A["private"]["reading_key"], "the sealed reading key")
NS = {}
exec(open(f"{RUN}/analysis_r1b1.py", encoding="utf-8").read(), NS)
RES, PRED = NS["analyze"](NS["unpack"](Z, L("meta_r1b1.json")), A["analysis"]["n_boot"], A["analysis"]["seed"])
diff = NS["compare"](NS["strip"](dict(results=RES, predictions=PRED)), NS["strip"](L("results_r1b1.json")), tol=1e-6)
chk(not diff, f"the analysis re-run matches results_r1b1.json ({len(diff)} differences: {diff[:3]})")
chk(A["readings"] == {k: v["reading"] for k, v in PRED.items()}, "readings")
MF = L("MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r1b1: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
