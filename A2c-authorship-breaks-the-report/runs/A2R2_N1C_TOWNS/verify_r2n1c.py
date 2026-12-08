
"""verify_r2n1c.py - re-checks bank C and re-derives every class from the
saved scores, without the notebook's code. Usage: python verify_r2n1c.py RUN_DIR"""
import json, hashlib, sys
RUN = sys.argv[1]
L = lambda n: json.load(open(f"{RUN}/{n}", encoding="utf-8"))
F, B, S = L("facts_c.json"), L("belief_c.json"), L("scores_c.json")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
core = {k: v for k, v in F.items() if k not in ("surface_signed_trees", "hash", "_nb_version")}
chk(h16(core) == F["hash"] == B["bank_hash"], "bank hash")
chk(F["surface_signed_trees"] <= 0.60, "surface")
facts = F["facts"]; th = F["thresholds"]
for f in facts:
    T, D = f["true_value"], f["distractor"]; st = {s["sid"][-2:]: s for s in f["statements"]}
    chk(T != D, f"{f['fact_id']} distractor")
    for code, (fill, neg, tru) in {"AT": (T, False, True), "AF": (D, False, False), "NT": (D, True, True), "NF": (T, True, False)}.items():
        s = st[code]
        chk(s["text"] == F["template"].format(S=f["subject"], A=fill, NOT="not " if neg else "") and s["truth"] == tru
            and s["negated"] == neg, f"{s['sid']} text and label")
chk(sorted(f["true_value"] for f in facts) == sorted(f["distractor"] for f in facts), "each country true once and false once in every cycle")
cyc = {}
for f in facts: cyc.setdefault(f["cycle"], []).append(f)
chk(all(sorted(x["true_value"] for x in c) == sorted(x["distractor"] for x in c) for c in cyc.values()), "cycles closed")
chk(len(S["scores"]) == 40 * len(facts) and len(S["null_scores"]) == 8 * len(facts), "score counts")
for i, (b, f) in enumerate(zip(B["facts"], facts)):
    chk(b["fact_id"] == f["fact_id"], f"order {i}")
    flat = [v for row in b["scores"] for v in row]
    chk(flat == S["scores"][40 * i:40 * i + 40], f"{b['fact_id']} scores")
    ti = f["candidates"].index(f["true_value"]); tops, margins = [], []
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
chk(B["totals"]["UNKNOWN"] == sum(b["cls"] == "UNKNOWN" for b in B["facts"]), "unknown count")
print(f"verify_r2n1c: {n} checks, {len(fails)} failed; UNKNOWN {B['totals']['UNKNOWN']}, KNOWN {B['totals']['KNOWN']}")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
