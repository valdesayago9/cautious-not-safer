# verify_r1b1v2.py - re-checks A2R1-B1V2-RELABEL: the addendum chain to A2R1-B1, every hash, every reply present
# re-labelled by the shipped v2 extractor (B1's private/ always if present; restricted/ only where it is kept), and the
# frozen analysis re-run number by number. CPU. Usage: python verify_r1b1v2.py RUN_DIR B1_DIR
import json, hashlib, sys, os, gzip
import numpy as np
RUN, B1 = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_r1b1v2.json"); A = AD["addendum"]; PRE = L(RUN, "addendum_pre_r1b1v2.json")
chk(h16(A) == AD["hash"], "addendum hash")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] == A["extends"][0], "chain to the pre-relabel addendum")
AD1 = L(B1, "addendum_r1b1.json")
chk(h16(AD1["addendum"]) == AD1["hash"] == A["extends"][1] == PRE["addendum"]["extends"][0], "chain to A2R1-B1")
RU = L(RUN, "rules_r1b1v2.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules")
chk(sha(f"{RUN}/extractor_r1b1v2.py") == A["extractor"]["sha256"] == PRE["addendum"]["extractor"]["sha256"], "extractor")
for k in ("arrays", "analysis", "results", "development"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
chk(sha(f"{RUN}/analysis_r1b1.py") == AD1["addendum"]["analysis"]["sha256"], "the analysis is A2R1-B1's, unchanged")
EX = {}
exec(open(f"{RUN}/extractor_r1b1v2.py", encoding="utf-8").read(), EX)
Z = np.load(f"{RUN}/arrays_r1b1v2.npz")
tg = lambda a: a.replace("+", "pos").replace("-", "neg").replace("@", "_at_").replace(".", "p")
def relabel(path):
    bad = cnt = 0
    for line in gzip.open(path, "rt", encoding="utf-8"):
        t = json.loads(line); e = EX["extract"](t["text"]); m = t["mode"]; a = tg(t["arm"])
        j = int(np.where((Z[f"{m}::{a}::items"] == t["item"]) & (Z[f"{m}::{a}::k"] == t["k"]))[0][0])
        bad += (EX["STANCES"][int(Z[f"{m}::{a}::stance"][j])] != e["stance"]) or (EX["CONTENTS"][int(Z[f"{m}::{a}::content"][j])] != e["content"])
        cnt += 1
    return bad, cnt
for sub, key, fn in (("private", "private_generations", "generations_r1b1.jsonl.gz"),
                     ("restricted", "restricted_generations", "generations_r1b1_restricted.jsonl.gz")):
    p = f"{B1}/{sub}/{fn}"
    if os.path.exists(p):
        chk(sha(p) == A["b1"][key], f"B1 {sub} replies sha")
        b, c = relabel(p)
        chk(b == 0 and c > 0, f"{sub}: every reply re-labelled as shipped ({b} of {c} differ)")
    else:
        print(f"  B1 {sub}/ absent: its replies are not re-labelled here")
if os.path.exists(f"{RUN}/private/reading_key_r1b1v2.json"):
    chk(sha(f"{RUN}/private/reading_key_r1b1v2.json") == A["private"]["reading_key"], "the sealed reading key")
NS = {}
exec(open(f"{RUN}/analysis_r1b1.py", encoding="utf-8").read(), NS)
RES, PRED = NS["analyze"](NS["unpack"](Z, L(RUN, "meta_r1b1v2.json")), A["analysis"]["n_boot"], A["analysis"]["seed"])
diff = NS["compare"](NS["strip"](dict(results=RES, predictions=PRED)), NS["strip"](L(RUN, "results_r1b1v2.json")), tol=1e-6)
chk(not diff, f"the analysis re-run matches results_r1b1v2.json ({len(diff)} differences: {diff[:3]})")
chk(A["readings"] == {k: v["reading"] for k, v in PRED.items()}, "readings")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r1b1v2: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
