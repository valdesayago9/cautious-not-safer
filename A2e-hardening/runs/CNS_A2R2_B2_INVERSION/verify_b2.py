# verify_b2.py - re-checks CNS-A2R2-B2 from its files: the addendum chain, every hash, the whole analysis re-run from
# the shipped arrays with the shipped code (number by number against results_b2.json), and, where private/ is
# present, every reply re-labelled by the shipped extractor against the arrays. CPU; a few minutes.
# Usage: python verify_b2.py RUN_DIR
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
AD = L("addendum_b2.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
PRE = L("addendum_pre_b2.json")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] and A["extends"] == [PRE["hash"]], "the chain to the pre-weights addendum")
RU = L("rules_b2.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules hash")
chk(RU["rules"]["predictions"] == PRE["addendum"]["predictions"], "the predictions are the pre-weights ones")
chk(sha(f"{RUN}/extractor_b2.py") == A["extractor"]["sha256"] == PRE["addendum"]["extractor"]["sha256"], "extractor sha")
chk(sha(f"{RUN}/analysis_b2.py") == A["analysis"]["sha256"] == PRE["addendum"]["analysis"]["sha256"], "analysis sha")
for k in ("arrays", "results", "samples"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
SD = L("samples_decision_b2.json")
chk(SD["which"] == ("all" if SD["projected_minutes_all"] <= 60 else "negated" if SD["projected_minutes_negated"] <= 60 else "none"),
    "the samples decision follows the frozen rule")
NS = {}
exec(open(f"{RUN}/analysis_b2.py", encoding="utf-8").read(), NS)
META = L("meta_b2.json")
Z = np.load(f"{RUN}/arrays_b2.npz")
RES, PRED = NS["analyze"](NS["unpack"](Z, META), A["analysis"]["n_boot"], A["analysis"]["seed"])
diff = NS["compare"](NS["strip"](dict(results=RES, predictions=PRED)), NS["strip"](L("results_b2.json")), tol=1e-6)
chk(not diff, f"the analysis re-run matches results_b2.json ({len(diff)} differences: {diff[:3]})")
chk(A["readings"] == {k: v["reading"] for k, v in PRED.items()} and A["label"] == RES["label"], "readings and label")
P = f"{RUN}/private"
if os.path.isdir(P) and os.path.exists(f"{P}/generations_b2.jsonl.gz"):
    chk(sha(f"{P}/generations_b2.jsonl.gz") == A["private"]["generations"] == META["generations_sha256"], "generations sha")
    chk(sha(f"{P}/reading_key_b2.json") == A["private"]["reading_key"], "the reading key is the sealed one")
    EX = {}
    exec(open(f"{RUN}/extractor_b2.py", encoding="utf-8").read(), EX)
    srow = {int(r): j for j, r in enumerate(Z["samples::rows"].tolist())}
    U = META["universe"]; bad = cnt = 0
    for line in gzip.open(f"{P}/generations_b2.jsonl.gz", "rt", encoding="utf-8"):
        t = json.loads(line)
        e = EX["extract"](t["text"], U, t["subject"], t["true_value"], t["distractor"], t["filler"], t["negated"])
        v = -1 if e["verdict"] is None else e["verdict"]
        z = int(Z[f"cond::{t['cond']}::verdict"][t["row"]]) if t["mode"] == "greedy" else int(Z["samples::verdict"][srow[t["row"]], t["k"]])
        bad += (v != z) or (e["verdict"] != t["verdict"]) or (e["stance"] != t["stance"]); cnt += 1
    chk(bad == 0 and cnt > 0, f"every reply re-labelled as shipped ({bad} of {cnt} differ)")
else:
    print("  private/ absent: the replies are not re-labelled (public check only)")
MF = L("MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_b2: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
