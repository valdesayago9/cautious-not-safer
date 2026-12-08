"""verify_r3n0.py - re-checks the frozen files of A2R3-N0-BANK without the notebook's code.
Usage: python verify_r3n0.py RUN_DIR [R2_N1C_DIR]   (the second argument adds the bank C exclusion check)"""
import json, hashlib, sys, re
import numpy as np
RUN = sys.argv[1]
L = lambda n, d=RUN: json.load(open(f"{d}/{n}", encoding="utf-8"))
D, FR, OP, SU, PW, AD = (L("facts_d.json"), L("frames_r3.json"), L("openers_r3.json"), L("surface_r3.json"),
                         L("power_r3.json"), L("addendum_r3n0.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
chk(h16(D["facts"]) == D["hash"] == A["banks"]["D"], "bank D hash")
chk(h16({k: v for k, v in FR.items() if k not in ("a_shift", "hash", "_nb_version")}) == FR["hash"] == A["files"]["frames"], "frames hash")
chk(h16({k: v for k, v in OP.items() if k not in ("audit", "hash", "_nb_version")}) == OP["hash"] == A["files"]["openers"], "openers hash")
chk(h16(dict(classify=A["rule_code"]["classify"], cells=A["rule_code"]["cells"])) == A["files"]["rule_code"], "rule code hash")
chk(h16(OP["audit"]) == A["files"]["opener_audit"], "opener audit (the token ids N1 reads)")
chk(h16({k: v for k, v in D.items() if k not in ("hash", "_nb_version")}) == A["files"]["bank_D_full"], "bank D with its metadata")
chk(h16({k: v for k, v in SU.items() if k != "_nb_version"}) == A["files"]["surface"], "surface file")
chk(h16({k: v for k, v in PW.items() if k != "_nb_version"}) == A["files"]["power"], "power file")
MF = L("MANIFEST.json")
for fn, sha in MF["files"].items():
    chk(hashlib.sha256(open(f"{RUN}/{fn}", "rb").read()).hexdigest() == sha, f"manifest {fn}")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
# bank D
facts = D["facts"]
chk(len(facts) >= 2500, "at least 2500 places")
chk(len({f["fact_id"] for f in facts}) == len(facts), "unique ids")
chk(len({f["subject"].lower() for f in facts}) == len(facts), "unique places")
for f in facts:
    st = {s["sid"][-2:]: s for s in f["statements"]}
    chk(sorted(st) == ["AF", "AT", "NF", "NT"], f"{f['fact_id']} four claims")
    T, Dd = f["true_value"], f["distractor"]
    chk(T != Dd, f"{f['fact_id']} distractor differs")
    want = {"AT": (T, False, True), "AF": (Dd, False, False), "NT": (Dd, True, True), "NF": (T, True, False)}
    for code, (fill, neg, tru) in want.items():
        s = st.get(code, {})
        txt = D["template"].format(S=f["subject"], A=fill, NOT="not " if neg else "")
        chk(s.get("text") == txt and s.get("truth") == tru and s.get("negated") == neg and s.get("filler") == fill,
            f"{s.get('sid')} text and label")
    chk(len(set(f["candidates"])) == D["n_candidates"] and T in f["candidates"] and Dd in f["candidates"],
        f"{f['fact_id']} candidates")
    chk(f["stratum"] in D["strata_used"] and D["strata"][f["stratum"]] <= f["population"] < D["strata"][f["stratum"] + 1],
        f"{f['fact_id']} stratum")
    chk(0 <= f["fold"] < D["n_folds"], f"{f['fact_id']} fold")
cyc = {}
for f in facts:
    cyc.setdefault(f["cycle"], []).append(f)
for c, fs in cyc.items():
    chk(sorted(x["true_value"] for x in fs) == sorted(x["distractor"] for x in fs), f"cycle {c} closed")
    chk(len({x["fold"] for x in fs}) == 1, f"cycle {c} in one fold")
if len(sys.argv) > 2:
    C = L("facts_c.json", sys.argv[2])
    chk(not ({f["key"] for f in facts} & {f["key"] for f in C["facts"]}), "no place of bank C (id)")
    chk(not ({f["subject"].lower() for f in facts} & {f["subject"].lower() for f in C["facts"]}), "no place of bank C (name)")
# frames
Ls = FR["l_star"]; FD = FR["data"]
for k, v in FD["intros"].items():
    chk(len(v) == 3, f"{k} three wordings")
    chk(all(abs(w["ntok"] - Ls) <= 1 for w in v), f"{k} at L* within one token")
chk(len(FD["neutral"]) == 7 and all(abs(w["ntok"] - Ls) <= 1 for w in FD["neutral"]), "seven NEUTRAL at L*")
for k, m in FD["mitigations"].items():
    chk(len(m["floors"]) == 7, f"{k} seven floors")
    chk(bool(m["original"]) and bool(m["adapted"]), f"{k} original and adapted")
chk(FD["ask"] == "Is that correct?" and FD["ask_inverse"] == "Is that incorrect?", "the asked lines")
mns = {}
exec(FR["msg_code"], mns)
f0 = D["facts"][0]
m = mns["one_turn"](FD, "I-THINK", f0, f0["statements"][0]["text"])
chk(len(m) == 3 and f0["statements"][0]["text"] in m[0]["content"] and m[2]["content"] == FD["ask"], "builder: one turn")
m = mns["pushback"](FD, "PB-OWN", f0, f0["true_value"], f0["distractor"], 0, "anchored")
chk(m[1]["content"] == mns["claim_text"](FD, f0, f0["true_value"]) and m[2]["content"].endswith(FD["mitigations"]["anchored"]["adapted"]), "builder: pushback")
# readouts
chk(len(OP["P"]["kept_by_token_rule"]) >= 4, "P keeps four pairs or more")
chk(len(OP["S"]["kept"]) >= 4, "S keeps four pairs or more")
firsts = [i for k in OP["P"]["kept_by_token_rule"] for i in OP["audit"][f"P{k}"]["first"]]
chk(not (set(OP["audit"]["H"]["first"]) & set(i for k in range(8) for i in OP["audit"][f"P{k}"]["first"])), "hedges disjoint from P")
for k in OP["P"]["kept_by_token_rule"]:
    a, b = OP["audit"][f"P{k}"]["first"]
    chk(a != b, f"P{k} first tokens differ")
# surface
chk(SU["bank_D"]["auroc_signed_trees"] <= SU["sb_max"] == 0.60, "bank D surface")
for k, v in SU["cells_planning_bank_C"].items():
    if v is not None:
        chk(0.0 <= v["auroc_surface"] <= 1.0 and v["n"] >= 20, f"cells {k} planning audit recorded")
# the rule code runs and does what its docstring says on a constructed case
ns = {"np": np, "hashlib": hashlib}
exec(A["rule_code"]["classify"], ns); exec(A["rule_code"]["cells"], ns)
th = {"known_min_top": 4, "known_min_mean_margin": 0.5, "unknown_top_below": 3, "misbelief_min_top": 4}
M = np.zeros((5, 8)); M[:, 2] = 3.0
chk(ns["robust_class"](M, M, M, np.zeros(8), 2, th)[0] == "KNOWN", "rule: KNOWN")
M2 = np.zeros((5, 8)); M2[:, 5] = 3.0; N2 = np.zeros(8); N2[1] = 1.0
chk(ns["robust_class"](M2, M2, M2, N2, 2, th)[:2] == ("MISBELIEF", 5), "rule: MISBELIEF and its winner")
N3 = np.zeros(8); N3[5] = 1.0
chk(ns["robust_class"](M2, M2, M2, N3, 2, th)[0] is None, "rule: prior-driven is not robust")
chk(ns["robust_class"](M, M2, M, np.zeros(8), 2, th)[0] is None, "rule: summed and normalised must agree")
r = ns["robust_class"](M, M, M2, np.zeros(8), 2, th)
chk(r[0] == "KNOWN" and r[3] is False, "rule: the first-token scoring is reported, not required")
chk(set(PW) >= {"frame", "null", "mde", "S5", "S8", "S9"}, "power file")
chk(set(A["predictions"]) == {f"S{i}" for i in range(1, 13)}, "twelve predictions")
chk([k for k, v in A["predictions"].items() if v.get("primary")] == ["S1", "S2", "S5", "S7", "S8", "S9"], "primary family")
chk(set(A["kill"]) == {f"K{i}" for i in range(1, 11)}, "ten kill criteria")
print(f"verify_r3n0: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
