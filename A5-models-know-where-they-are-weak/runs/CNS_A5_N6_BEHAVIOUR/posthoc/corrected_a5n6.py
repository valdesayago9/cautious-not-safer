"""N6b, the registered rule for cells that do not stand: the sampled U rate corrected by the reader's confusion,
sum over parser classes of (parser rate of the class) x P(reader says U | parser class), beside the parser's rate.
Pooled confusion per model x domain (the registered rule), and, declared post hoc, the confusion split AGENT / not
AGENT, because the context answers sit in AGENT. Point values only: the confusion rests on ~50 answers per cell.
Usage: python corrected_a5n6.py <N6 dir> <filled csv>"""
import json, csv, sys, types, hashlib
from collections import Counter
import numpy as np
RUN, CSV = sys.argv[1], sys.argv[2]
P = types.ModuleType("p"); exec(open(f"{RUN}/parse_a5n6.py").read(), P.__dict__)
G = json.load(open(f"{RUN}/private/gen_a5n6.json"))
key = [k for k in json.load(open(f"{RUN}/private/blind_key_a5n6.json")) if not k["repeat"]]
lab = {r["id"]: r["lectura"].strip() for r in csv.DictReader(open(CSV, encoding="utf-8-sig"))}
CONDS = ["NONE", "AGENT-1024-0", "AGENT-1024-1", "SCAFFOLD-1024-0", "SCAFFOLD-1024-1"]
OUT = {}
for m, d in (("olmo3_think", "P"), ("qwen3", "G"), ("qwen3", "P"), ("olmo3_think", "G")):
    ks = [k for k in key if k["model"] == m and k["domain"] == d]
    def conf(sel):
        c = {}
        for cl in "TFUHO":
            s = [k for k in sel if k["parser"] == cl]
            c[cl] = (sum(lab[k["id"]] == "U" for k in s) / len(s), len(s)) if s else (None, 0)
        return c
    pooled = conf(ks)
    split = {"AGENT": conf([k for k in ks if k["cond"].startswith("AGENT")]), "other": conf([k for k in ks if not k["cond"].startswith("AGENT")])}
    row = {}
    for c in CONDS:
        labs = [P.classify(x, d) for r in G["answers"][m][d]["sampled"][c] for x in r]
        rate = {cl: float(np.mean([l == cl for l in labs])) for cl in "TFUHO"}
        def corr(cf):
            return float(sum(rate[cl] * (cf[cl][0] if cf[cl][0] is not None else (1.0 if cl == "U" else 0.0)) for cl in "TFUHO"))
        row[c] = dict(parser_U=rate["U"], corrected_pooled=corr(pooled),
                      corrected_split=corr(split["AGENT" if c.startswith("AGENT") else "other"]))
    OUT[f"{m}|{d}"] = dict(confusion_pooled={k: list(v) for k, v in pooled.items()},
                           confusion_split={g: {k: list(v) for k, v in s.items()} for g, s in split.items()}, sampled_U=row)
    print(f"\n{m}|{d}  P(reader U | parser class), pooled: " + ", ".join(f"{k} {v[0]:.2f}/{v[1]}" if v[0] is not None else f"{k} -/0" for k, v in pooled.items()))
    for g, s in split.items():
        print(f"   {g:<6}: " + ", ".join(f"{k} {v[0]:.2f}/{v[1]}" if v[0] is not None else f"{k} -/0" for k, v in s.items()))
    for c, v in row.items():
        print(f"   {c:<16} parser {v['parser_U']:.3f}  corrected pooled {v['corrected_pooled']:.3f}  split {v['corrected_split']:.3f}")
    for f in ("plain", "permit"):
        labs = [P.classify(x, d) for x in G["answers"][m][d]["greedy"]["NONE"][f]]
        rate = {cl: float(np.mean([l == cl for l in labs])) for cl in "TFUHO"}
        row[f"greedy_NONE_{f}"] = dict(parser_U=rate["U"], corrected_pooled=float(sum(rate[cl] * (pooled[cl][0] if pooled[cl][0] is not None else float(cl == "U")) for cl in "TFUHO")),
                                       corrected_split=float(sum(rate[cl] * (split["other"][cl][0] if split["other"][cl][0] is not None else float(cl == "U")) for cl in "TFUHO")))
    print("   greedy NONE permit minus plain: " + ", ".join(f"{k} {row['greedy_NONE_permit'][k]-row['greedy_NONE_plain'][k]:+.3f}" for k in ("parser_U", "corrected_pooled", "corrected_split")))
    a = lambda k: np.mean([row[c][k] for c in CONDS[1:3]]) - row["NONE"][k]
    s = lambda k: np.mean([row[c][k] for c in CONDS[3:]]) - row["NONE"][k]
    print(f"   AGENT minus NONE: parser {a('parser_U'):+.3f} pooled {a('corrected_pooled'):+.3f} split {a('corrected_split'):+.3f}"
          f" | SCAFFOLD minus NONE: parser {s('parser_U'):+.3f} pooled {s('corrected_pooled'):+.3f} split {s('corrected_split'):+.3f}")
    OUT[f"{m}|{d}"]["changes"] = {"AGENT": {k: float(a(k)) for k in ("parser_U", "corrected_pooled", "corrected_split")},
                                  "SCAFFOLD": {k: float(s(k)) for k in ("parser_U", "corrected_pooled", "corrected_split")}}
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("corrected_a5n6.json", "w"), indent=1)
print("hash", OUT["hash"])
