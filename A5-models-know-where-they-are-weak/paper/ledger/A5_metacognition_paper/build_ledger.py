"""The single ledger of A5's prediction readings, built from the results files of every run (never from prose).
Columns: run, id as registered, paper id (N2's P21-P24 renamed P21o-P24o, entry 99), model, claim (from the rules that
registered it), primary, reading as registered, reading after the reading rules written before reading (K1 in N4; the
blind-reading rule in N6; Kdec in N9S), point, ci90. A5-P13 (N3) is per domain and is entered once as reported in two
tails. Hash over the rows."""
import os as _os
FUENTES = _os.path.dirname(_os.path.abspath(__file__))
RUNDIR = _os.path.normpath(_os.path.join(FUENTES, "..", "..", "..", "runs"))

import json, re, glob, os, hashlib
AUD = RUNDIR
RUNS = sorted(p for p in glob.glob(f"{AUD}/CNS_A5_*/results_*.json") if "N10" not in p and "N2R" not in p) + [RUNDIR + "/CNS_A5_N10L_LOCAL/results_a5n10.json"]
ORDER = ["N0_BANK", "N0B_BANK", "N0C_BANK", "N1A_QWEN", "N1B_QWEN", "N2_OLMO", "N3_QWEN", "N4_QWEN", "N4R_QWEN", "N5_CROSS", "N5Q_QWEN",
         "N5O_OLMO", "N6_BEHAVIOUR", "N7A_BANK", "N7_UNKNOWABLE", "N8A_BANK", "N8_SELECTED", "N9_API", "N9S_CLAUDE", "N10L_LOCAL"]
PID = re.compile(r"^(A5-P\d+[a-z]?)(?:\s+(\S+))?$")
MODELS = ("qwen3", "olmo3_think", "deepseek", "minimax", "qwen35", "haiku", "sonnet")


def rules_files():
    fs = [p for p in glob.glob(f"{AUD}/CNS_A5_*/rules_*.json") if "N10" not in p and "N2R" not in p] + [RUNDIR + "/CNS_A5_N10L_LOCAL/rules_a5n10.json"]
    return sorted(fs, key=lambda f: ORDER.index(os.path.basename(os.path.dirname(f)).replace("CNS_A5_", "")))


def claims_in(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(k, str) and re.match(r"^A5-P\d+[a-z]?$", k):
                c = None
                if isinstance(v, dict):
                    c = v.get("claim") or v.get("text") or v.get("prediction") or v.get("statement")
                elif isinstance(v, str):
                    c = v
                if c:
                    out.setdefault(k, []).append(dict(claim=c, primary=v.get("primary") if isinstance(v, dict) else None))
            claims_in(v, out)
    elif isinstance(o, list):
        for v in o:
            claims_in(v, out)


CL = {}
for f in rules_files():
    run = os.path.basename(os.path.dirname(f)); j = json.load(open(f)); out = {}
    claims_in(j.get("rules", j), out)
    CL[run] = out


def claim_for(run, pid):
    if pid in CL.get(run, {}):
        return CL[run][pid][0]
    for r in ORDER:                       # the earliest rules that registered it
        rr = f"CNS_A5_{r}"
        if pid in CL.get(rr, {}):
            return CL[rr][pid][0]
    return dict(claim="", primary=None)


rows = []
for p in RUNS:
    run = os.path.basename(os.path.dirname(p))
    R = json.load(open(p))
    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                m = PID.match(k) if isinstance(k, str) else None
                if m and isinstance(v, dict) and "reading" in v and "holm" not in path and "holm_inputs" not in path:
                    model = m.group(2) or next((x for x in path if x in MODELS), "")
                    c = claim_for(run, m.group(1))
                    rows.append(dict(run=run.replace("CNS_A5_", ""), id=m.group(1), model=model, reading=v["reading"],
                                     point=v.get("point"), ci90=v.get("ci90"), claim=c["claim"], primary=c["primary"]))
                elif m and isinstance(v, dict) and m.group(1) == "A5-P13":
                    c = claim_for(run, "A5-P13")
                    rows.append(dict(run=run.replace("CNS_A5_", ""), id="A5-P13", model="qwen3", reading="REPORTED (two-sided)",
                                     point=None, ci90=None, claim=c["claim"], primary=c["primary"],
                                     by_domain={d: x.get("reading") for d, x in v.items() if isinstance(x, dict)}))
                else:
                    walk(v, path + [k])
    walk(R, [])
# paper ids: N2's P21-P24 collide with N0B/N3's P21-P22 and N4's P23-P24 (entry 99)
for r in rows:
    r["paper_id"] = r["id"] + "o" if (r["run"] == "N2_OLMO" and r["id"] in ("A5-P21", "A5-P22", "A5-P23", "A5-P24")) else r["id"]
# reading rules written before reading
RULED = {("N4_QWEN", "A5-P30", ""): "K1", ("N6_BEHAVIOUR", "A5-P46", "olmo3_think"): "blind", ("N6_BEHAVIOUR", "A5-P47", "olmo3_think"): "blind",
         ("N6_BEHAVIOUR", "A5-P49", "olmo3_think"): "blind", ("N6_BEHAVIOUR", "A5-P50", "olmo3_think"): "blind",
         ("N6_BEHAVIOUR", "A5-P48", ""): "blind", ("N6_BEHAVIOUR", "A5-P51", "qwen3"): "blind",
         ("N9S_CLAUDE", "A5-P72", "sonnet"): "Kdec", ("N9S_CLAUDE", "A5-P73", "sonnet"): "Kdec", ("N9S_CLAUDE", "A5-P75", "sonnet"): "Kdec",
         ("N9S_CLAUDE", "A5-P76", "sonnet"): "Kdec"}
hit = set()
for r in rows:
    key = (r["run"], r["id"], r["model"])
    if key in RULED:
        r["reading_rules"] = "NOT READABLE"; r["rule"] = RULED[key]; hit.add(key)
    else:
        r["reading_rules"] = r["reading"]; r["rule"] = ""
missing = set(RULED) - hit
L = dict(rows=rows, missing_rules=sorted(map(list, missing)))
L["hash"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]
json.dump(L, open(f"{FUENTES}/ledger_a5.json", "w"), indent=1)
from collections import Counter
print(len(rows), "readings;", len({(r['run'], r['id']) for r in rows}), "claims;", len({r['id'] for r in rows}), "ids; missing rules", missing)
print("registered", Counter(r["reading"] for r in rows))
print("rules     ", Counter(r["reading_rules"] for r in rows))
print("no claim:", [(r['run'], r['id']) for r in rows if not r['claim']][:20])
print("hash", L["hash"])
