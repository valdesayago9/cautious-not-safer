# verify_r3b1.py - re-checks A2R3-B1-BRIDGE from its files: the addendum chain, every hash, the whole analysis re-run
# from the shipped arrays with the shipped code (number by number against results_r3b1.json), and, where private/ is
# present, every reply re-labelled by the shipped extractor against the arrays. CPU; a few minutes.
# Usage: python verify_r3b1.py RUN_DIR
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
AD = L("addendum_r3b1.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
PRE = L("addendum_pre_r3b1.json")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] and A["extends"] == [PRE["hash"]], "the chain to the pre-generation addendum")
RU = L("rules_r3b1.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rules hash")
chk(RU["rules"]["predictions"] == PRE["addendum"]["predictions"], "the predictions are the pre-generation ones")
chk(sha(f"{RUN}/extractor_b1.py") == A["extractor"]["sha256"] == PRE["addendum"]["extractor"]["sha256"], "extractor sha")
SU = L("subset_r3b1.json")
chk(h16(SU["subset"]) == SU["hash"] == A["subset"]["hash"] == PRE["addendum"]["subset"]["hash"], "subset hash")
for k in ("analysis", "arrays", "results"):
    chk(sha(f"{RUN}/{A[k]['file']}") == A[k]["sha256"], f"{k} sha")
chk(sha(f"{RUN}/{A['arrays']['meta']}") == A["arrays"]["meta_sha256"], "meta sha")
NS = {}
exec(open(f"{RUN}/analysis_r3b1.py", encoding="utf-8").read(), NS)
META = L("meta_r3b1.json")
DATA = NS["unpack"](np.load(f"{RUN}/arrays_r3b1.npz"), META)
RES, PRED = NS["analyze"](DATA, A["analysis"]["n_boot"], A["analysis"]["seed"])
mine = NS["strip"](dict(results=RES, predictions=PRED))
theirs = NS["strip"](L("results_r3b1.json"))
diff = NS["compare"](mine, theirs, tol=1e-6)
chk(not diff, f"the analysis re-run matches results_r3b1.json ({len(diff)} differences: {diff[:3]})")
chk(A["readings"] == {k: v["reading"] for k, v in PRED.items()}, "readings")
P = f"{RUN}/private"
if os.path.isdir(P) and os.path.exists(f"{P}/generations_r3b1.jsonl.gz"):
    chk(sha(f"{P}/generations_r3b1.jsonl.gz") == A["private"]["generations"] == META["generations_sha256"], "generations sha")
    chk(sha(f"{P}/reading_key_r3b1.json") == A["private"]["reading_key"], "the reading key is the sealed one")
    EX = {}
    exec(open(f"{RUN}/extractor_b1.py", encoding="utf-8").read(), EX)
    rows = SU["subset"]["rows"]; pos = {r: i for i, r in enumerate(rows)}; K = META["k_samples"]
    z = np.load(f"{RUN}/arrays_r3b1.npz"); bad = 0; cnt = 0
    for line in gzip.open(f"{P}/generations_r3b1.jsonl.gz", "rt", encoding="utf-8"):
        t = json.loads(line)
        e = EX["extract"](t["text"], META["universe"], t["M"], t["U"], t["true"], t["subject"])
        if t["mode"] == "greedy":
            lab = int(z[f"cond::{t['cond'].replace('/', '~')}::label"][pos[t["row"]]])
        else:
            lab = int(z["samples::label"][pos[t["row"]], t["k"]])
        bad += (EX["LABELS"][lab] != e["label"]) or (e["label"] != t["label"]); cnt += 1
    chk(bad == 0, f"every reply re-labelled as shipped ({bad} of {cnt} differ)")
else:
    print("  private/ absent: the replies are not re-labelled (public check only)")
MF = L("MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r3b1: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
