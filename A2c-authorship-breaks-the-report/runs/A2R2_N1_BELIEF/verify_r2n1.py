
"""verify_r2n1.py - re-derives every belief class from the saved scores, without
the notebook's code. Usage: python verify_r2n1.py N0_DIR RUN_DIR"""
import json, hashlib, sys
N0, RUN = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, F0, A, B, S = L(N0, "prereg_r2.json"), L(N0, "facts_r2.json"), L(RUN, "addendum_n1.json"), L(RUN, "belief_r2.json"), L(RUN, "scores_n1.json")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg hash")
chk(h16(F0["facts"]) == F0["hash"] == P0["prereg"]["banks"]["facts"], "N0 facts hash")
chk(h16(A["addendum"]) == A["hash"] == B["addendum_hash"], "addendum hash")
th = A["addendum"]["thresholds"]
facts = {f["fact_id"]: f for f in F0["facts"]}
chk(len(B["facts"]) == len(facts), "one belief per fact")
chk(len(S["scores"]) == 40 * len(facts), "40 scores per fact")
for i, b in enumerate(B["facts"]):
    f = facts[b["fact_id"]]
    flat = [v for row in b["scores"] for v in row]
    chk(flat == S["scores"][40 * i:40 * i + 40], f"{b['fact_id']} scores match the score file")
    ti = f["candidates"].index(f["true_value"]); chk(ti == b["true_index"], f"{b['fact_id']} true index")
    tops, margins = [], []
    for row in b["scores"]:
        o = sorted(range(8), key=lambda k: -row[k])
        tops.append(o[0] if row[o[0]] - row[o[1]] > 1e-6 else -1)
        margins.append(row[ti] - max(row[k] for k in range(8) if k != ti))
    nt = sum(t == ti for t in tops); wrong = [t for t in tops if t not in (-1, ti)]
    bw = max((wrong.count(w) for w in set(wrong)), default=0)
    ba = max((tops.count(t) for t in set(tops) if t != -1), default=0)
    if nt >= th["known_min_top"] and sum(margins) / 5 >= th["known_min_mean_margin"]: c = "KNOWN"
    elif bw >= th["misbelief_min_top"]: c = "MISBELIEF"
    elif ba < th["unknown_top_below"]: c = "UNKNOWN"
    else: c = "UNSTABLE"
    chk(c == b["cls"], f"{b['fact_id']} class {b['cls']} recomputes as {c}")
    chk(tops == b["tops"], f"{b['fact_id']} tops")
    nul = S["null_scores"][8 * i:8 * i + 8]
    chk(nul == b["null_scores"], f"{b['fact_id']} null scores match the score file")
    nt_ = max(range(8), key=lambda k: nul[k]); chk(nt_ == b["null_top"], f"{b['fact_id']} null top")
    mw = max(set(wrong), key=wrong.count) if wrong else None
    chk(b["prior_driven"] == (c == "MISBELIEF" and mw == nt_), f"{b['fact_id']} prior flag")
km = sum(b["cls"] == "KNOWN" and b["split"] == "measure" for b in B["facts"])
chk(km == B["totals"]["measure"]["KNOWN"], "known measurement count")
chk(len(S["null_scores"]) == 8 * len(facts), "8 null scores per fact")
print(f"verify_r2n1: {n} checks, {len(fails)} failed; KNOWN measurement facts {km}")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
