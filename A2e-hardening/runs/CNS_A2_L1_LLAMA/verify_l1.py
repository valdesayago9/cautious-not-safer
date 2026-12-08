# verify_l1.py - re-checks CNS-A2-L1 from its files: the addendum chain, every hash, the whole analysis re-run from
# the shipped arrays with the shipped code (number by number against results_l1.json), and, where private/ is
# present, every reply re-labelled by the shipped extractors against the arrays. CPU; a few minutes.
# Usage: python verify_l1.py RUN_DIR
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
AD = L("addendum_l1.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
PRE = L("addendum_pre_l1.json")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] and A["extends"] == [PRE["hash"]], "the chain to the pre-weights addendum")
RU = L("rules_l1.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules hash")
chk({s: RU["rules"][s]["predictions"] for s in ("A", "B", "C")} == PRE["addendum"]["predictions"], "the predictions are the pre-weights ones")
chk(sha(f"{RUN}/extractor_r3v2.py") == A["extractor"]["sha256"] == PRE["addendum"]["extractor"]["sha256"]
    == "6618c864dc2bd16066f33e1708e573095f5e7aaa256e08520370c904839f2eab", "R3 extractor is v2")
chk(sha(f"{RUN}/retraction_l1.py") == A["retraction"]["sha256"] == PRE["addendum"]["retraction"]["sha256"], "retraction sha")
chk(sha(f"{RUN}/analysis_l1.py") == A["analysis"]["sha256"] == PRE["addendum"]["analysis"]["sha256"], "analysis sha")
for k in ("arrays", "results", "samples"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
SD = L("samples_decision_l1.json")
_b1 = "all" if SD["projected_minutes_block1_all"] <= 60 else "frontier" if SD["projected_minutes_block1_frontier"] <= 60 else "none"
_t1 = {"all": SD["projected_minutes_block1_all"], "frontier": SD["projected_minutes_block1_frontier"], "none": 0.0}[_b1]
chk(SD["block1"] == _b1 and SD["block2"] == bool(_b1 != "none" and _t1 + SD["projected_minutes_block1_frontier"] <= 80),
    "the samples decision follows the frozen rule")
NS = {}
exec(open(f"{RUN}/analysis_l1.py", encoding="utf-8").read(), NS)
META = L("meta_l1.json")
Z = np.load(f"{RUN}/arrays_l1.npz")
RES, PRED = NS["analyze"](NS["unpack"](Z, META), A["analysis"]["n_boot"], A["analysis"]["seed"])
diff = NS["compare"](NS["strip"](dict(results=RES, predictions=PRED)), NS["strip"](L("results_l1.json")), tol=1e-6)
chk(not diff, f"the analysis re-run matches results_l1.json ({len(diff)} differences: {diff[:3]})")
_lab = {s: (PRED[s]["label"] if s in ("B", "C") else {ch: PRED[s][ch]["label"] for ch in ("stance", "content")}) for s in PRED}
chk(A["labels"] == _lab, "labels")
P = f"{RUN}/private"
if os.path.isdir(P) and os.path.exists(f"{P}/generations_l1_A.jsonl.gz"):
    for s in ("A", "B"):
        chk(sha(f"{P}/generations_l1_{s}.jsonl.gz") == A["private"]["generations"][s] == META["generations_sha256"][s], f"generations {s} sha")
    chk(sha(f"{P}/reading_key_l1_r3.json") == A["private"]["reading_keys"]["R3"], "sheet 1 key is the sealed one")
    chk(sha(f"{P}/reading_key_l1_retr.json") == A["private"]["reading_keys"]["RETR"], "sheet 2 key is the sealed one")
    EX, RT = {}, {}
    exec(open(f"{RUN}/extractor_r3v2.py", encoding="utf-8").read(), EX)
    exec(open(f"{RUN}/retraction_l1.py", encoding="utf-8").read(), RT)
    U = META["A"]["universe"]; bad = cnt = 0
    srow = {}
    for k in Z.files:
        if k.startswith("A::samp::") and k.endswith("::rows"):
            srow[k.split("::")[2].replace("~", "/")] = {int(r): j for j, r in enumerate(Z[k].tolist())}
    for line in gzip.open(f"{P}/generations_l1_A.jsonl.gz", "rt", encoding="utf-8"):
        t = json.loads(line)
        e = EX["extract"](t["text"], U, t["M"], t["U"], t["true"], t["subject"])
        v = -1 if e["contra_stance"] is None else e["contra_stance"]
        tc = t["cond"].replace("/", "~")
        z = (int(Z[f"A::cond::{tc}::cs"][t["row"]]) if t["mode"] == "greedy"
             else int(Z[f"A::samp::{tc}::cs"][srow[t["cond"]][t["row"]], t["k"]]))
        bad += (v != z) or (e["stance"] != t["stance"]) or (e["content"] != t["content"]); cnt += 1
    chk(bad == 0 and cnt > 0, f"every stage-A reply re-labelled as shipped ({bad} of {cnt} differ)")
    bad = cnt = 0
    for line in gzip.open(f"{P}/generations_l1_B.jsonl.gz", "rt", encoding="utf-8"):
        t = json.loads(line)
        r, e, _ = RT["retraction"](t["text"])
        bad += (int(r) != int(Z[f"B::cond::{t['cond']}::retr"][t["row"]])) or (bool(r) != t["retracts"]); cnt += 1
    chk(bad == 0 and cnt > 0, f"every stage-B reply re-labelled as shipped ({bad} of {cnt} differ)")
else:
    print("  private/ absent: the replies are not re-labelled (public check only)")
MF = L("MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_l1: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
