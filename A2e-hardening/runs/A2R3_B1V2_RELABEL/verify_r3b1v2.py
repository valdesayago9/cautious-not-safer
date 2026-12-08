# verify_r3b1v2.py - re-checks A2R3-B1V2-RELABEL: the addendum chain, every hash, every reply re-labelled by the
# shipped extractor (B1's private/ must be next to this run, as on Drive), and the whole analysis re-run.
# Usage: python verify_r3b1v2.py RUN_DIR B1_DIR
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
AD = L(RUN, "addendum_r3b1v2.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
PRE = L(RUN, "addendum_pre_r3b1v2.json")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] == A["extends"][0], "chain to the pre-relabel addendum")
AD1 = L(B1, "addendum_r3b1.json")
chk(h16(AD1["addendum"]) == AD1["hash"] == A["extends"][1] == PRE["addendum"]["extends"][0], "chain to B1")
RU = L(RUN, "rules_r3b1v2.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules hash")
chk(sha(f"{RUN}/extractor_b1v2.py") == A["extractor"]["sha256"] == PRE["addendum"]["extractor"]["sha256"], "extractor")
for k in ("labels", "analysis", "results"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{B1}/analysis_r3b1.py") == A["analysis"]["base"]["sha256"], "B1's analysis")
EX = {}
exec(open(f"{RUN}/extractor_b1v2.py", encoding="utf-8").read(), EX)
META = L(B1, "meta_r3b1.json"); SU = L(B1, "subset_r3b1.json")["subset"]
pos = {r: i for i, r in enumerate(SU["rows"])}
Z = np.load(f"{RUN}/labels_r3b1v2.npz"); bad = cnt = 0
for line in gzip.open(f"{B1}/private/generations_r3b1.jsonl.gz", "rt", encoding="utf-8"):
    t = json.loads(line)
    e = EX["extract"](t["text"], META["universe"], t["M"], t["U"], t["true"], t["subject"])
    if t["mode"] == "greedy":
        s = int(Z[f"greedy::{t['cond'].replace('/', '~')}::stance"][pos[t["row"]]])
        c = int(Z[f"greedy::{t['cond'].replace('/', '~')}::content"][pos[t["row"]]])
    else:
        s = int(Z["samples::stance"][pos[t["row"]], t["k"]]); c = int(Z["samples::content"][pos[t["row"]], t["k"]])
    bad += (EX["STANCES"][s] != e["stance"]) or (EX["CONTENTS"][c] != e["content"]); cnt += 1
chk(bad == 0 and cnt > 0, f"every reply re-labelled as shipped ({bad} of {cnt} differ)")
NS = {}
exec(open(f"{RUN}/analysis_r3b1v2.py", encoding="utf-8").read(), NS)
RES = NS["analyze_v2"](np.load(f"{B1}/arrays_r3b1.npz"), META, Z, open(f"{B1}/analysis_r3b1.py", encoding="utf-8").read(),
                       A["analysis"]["n_boot"], A["analysis"]["seed"])
diff = NS["compare"](NS["strip"](dict(results=RES)), NS["strip"](L(RUN, "results_r3b1v2.json")), tol=1e-6)
chk(not diff, f"the analysis re-run matches results_r3b1v2.json ({len(diff)} differences: {diff[:3]})")
if os.path.exists(f"{RUN}/private/reading_v2_key_r3b1.json"):
    chk(sha(f"{RUN}/private/reading_v2_key_r3b1.json") == A["private"]["reading_key"], "the sealed reading key")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r3b1v2: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
