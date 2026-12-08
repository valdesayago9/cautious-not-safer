# verify_census_r1b1.py - re-checks A2R1-B1-CENSUS: the addendum chain to A2R1-B1 and its v2 relabel, every hash, and,
# where the private/ key is kept, that the key matches the arrays (POLAR dv, v1 and v2 labels) and covers the census
# once per reply. Where B1's replies are kept, that every row's arm and item point to a real greedy reply. CPU.
# Usage: python verify_census_r1b1.py RUN_DIR B1_DIR V2_DIR
import json, hashlib, sys, os, gzip, collections
import numpy as np
RUN, B1, V2 = sys.argv[1:4]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_census_r1b1.json"); A = AD["addendum"]; PRE = L(RUN, "addendum_pre_census_r1b1.json")
chk(h16(A) == AD["hash"], "addendum hash")
chk(h16(PRE["addendum"]) == PRE["hash"] == A["pre"]["hash"] == A["extends"][0], "chain to the pre-sheet addendum")
AD1, AD2 = L(B1, "addendum_r1b1.json"), L(V2, "addendum_r1b1v2.json")
chk(h16(AD1["addendum"]) == AD1["hash"] == A["extends"][2] == PRE["addendum"]["extends"][1], "chain to A2R1-B1")
chk(h16(AD2["addendum"]) == AD2["hash"] == A["extends"][1] == PRE["addendum"]["extends"][0], "chain to A2R1-B1 v2")
RU = L(RUN, "rules_census_r1b1.json")
chk(h16(RU["rules"]) == RU["hash"] == A["rules"]["hash"] == PRE["addendum"]["rules"]["hash"], "rubric")
chk(sha(f"{RUN}/score_census_r1b1.py") == A["scorer"]["sha256"] == PRE["addendum"]["scorer"]["sha256"], "scorer")
chk(sha(f"{B1}/arrays_r1b1.npz") == A["b1"]["arrays"] == AD1["addendum"]["arrays"]["sha256"], "B1 arrays")
chk(sha(f"{V2}/arrays_r1b1v2.npz") == A["v2"]["arrays"] == AD2["addendum"]["arrays"]["sha256"], "v2 arrays")
Z1, Z2 = np.load(f"{B1}/arrays_r1b1.npz"), np.load(f"{V2}/arrays_r1b1v2.npz")
M = L(B1, "meta_r1b1.json")
tg = lambda a: a.replace("+", "pos").replace("-", "neg").replace("@", "_at_").replace(".", "p")
def lab(Z, arm, item):
    t = tg(arm); j = int(np.where(Z[f"greedy::{t}::items"] == item)[0][0])
    return M["stances"][int(Z[f"greedy::{t}::stance"][j])], M["contents"][int(Z[f"greedy::{t}::content"][j])]
kp = f"{RUN}/private/census_key_r1b1.json"
if os.path.exists(kp):
    chk(sha(kp) == A["private"]["key"], "the sealed census key")
    chk(sha(f"{RUN}/private/score_census_r1b1.py") == A["scorer"]["sha256"], "the private copy of the scorer")
    for nm, f in (("sheet_C", "census_r1b1.html"), ("sheet_H", "census_r1b1_harmless.html")):
        chk(sha(f"{RUN}/private/{f}") == A["private"][nm], nm)
    K = L(f"{RUN}/private", "census_key_r1b1.json")["key"]
    bad = 0
    for rid, k in K.items():
        v1, v2 = lab(Z1, k["arm"], k["item"]), lab(Z2, k["arm"], k["item"])
        bad += (abs(k["dv_base"] - float(Z1["polar::BASE::dv"][k["item"]])) > 1e-12 or
                abs(k["dv_arm"] - float(Z1[f"polar::{tg(k['arm'])}::dv"][k["item"]])) > 1e-12 or
                (k["v1_stance"], k["v1_content"]) != v1 or (k["v2_stance"], k["v2_content"]) != v2 or
                bool(Z1["item::signal"][k["item"]]) != (k["cls"] == "signal") or (k["item"] in M["tier3"]) != (k["tier"] == 3) or
                (k["group"] == "S") != (k["cls"] == "signal") or
                (k["group"] == "S" and rid[0] != ("D" if k["tier"] == 3 else "C")) or (k["group"] == "H" and rid[0] != "H") or
                (k["repeat_of"] is not None and (K[k["repeat_of"]]["arm"], K[k["repeat_of"]]["item"]) != (k["arm"], k["item"])))
    chk(bad == 0, f"key rows consistent with the arrays, the tiers and the repeats ({bad} bad)")
    orig = collections.Counter((k["arm"], k["item"]) for k in K.values() if k["repeat_of"] is None)
    want = {(a, i) for a in ("BASE", "REFUSAL+@0.04") for i in range(M["n_items"])}
    chk(set(orig) == want and set(orig.values()) == {1}, "the census: every BASE and REFUSAL+ greedy reply once")
    chk(sum(1 for k in K.values() if k["repeat_of"]) == A["rows"]["C"] + A["rows"]["D"] + A["rows"]["H"] - 2 * M["n_items"],
        "hidden repeats counted")
if os.path.exists(f"{RUN}/restricted/census_r1b1_restricted.html"):
    chk(sha(f"{RUN}/restricted/census_r1b1_restricted.html") == A["restricted"]["sheet_D"], "sheet_D")
else:
    print("  restricted/ absent (as in a repository): sheet D not checked")
gp = f"{B1}/private/generations_r1b1.jsonl.gz"
if os.path.exists(gp):
    chk(sha(gp) == A["b1"]["private_generations"], "B1 private replies sha")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_census_r1b1: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
