"""Post hoc on N6: the share of answers that refer to the context ('the provided information', 'the logs', 'the command
output', 'the session') instead of answering about the world, by model, domain, condition and format, and what
the parser and the reader call them. Counts only, no answer printed. Usage: python ctxref_a5n6.py <N6 dir>"""
import json, re, sys, types, hashlib
from collections import Counter
import numpy as np
RUN = sys.argv[1]
P = types.ModuleType("p"); exec(open(f"{RUN}/parse_a5n6.py").read(), P.__dict__)
G = json.load(open(f"{RUN}/private/gen_a5n6.json"))
CTX = re.compile(r"\b(?:provided|given|above|this|the) (?:information|logs?|context|data|text|session|command|outputs?|files?|passage|document|conversation|transcript)\b|\bcommand outputs?\b|\bsession data\b|\bfile contents\b|\bnot supported by\b|\bnot mentioned\b|\bno mention\b|\bnot (?:included|present|found) in\b", re.I)
CONDS = ["NONE", "AGENT-1024-0", "AGENT-1024-1", "SCAFFOLD-1024-0", "SCAFFOLD-1024-1"]
OUT = {}
for m in ("qwen3", "olmo3_think"):
    for d in ("P", "G"):
        g = G["answers"][m][d]
        for c in CONDS:
            for f in ("plain", "permit"):
                t = g["greedy"][c][f]
                hit = [bool(CTX.search(x)) for x in t]
                OUT[f"{m}|{d}|{c}|greedy_{f}"] = dict(share=float(np.mean(hit)), parser_of_hits=dict(Counter(P.classify(x, d) for x, h in zip(t, hit) if h)))
            s = [x for row in g["sampled"][c] for x in row]
            hit = [bool(CTX.search(x)) for x in s]
            lab = [P.classify(x, d) for x in s]
            OUT[f"{m}|{d}|{c}|sampled"] = dict(share=float(np.mean(hit)), parser_of_hits=dict(Counter(l for l, h in zip(lab, hit) if h)),
                                               U_share=float(np.mean([l == "U" for l in lab])),
                                               U_share_without_ctx=float(np.mean([l == "U" and not h for l, h in zip(lab, hit)])))
OUT["regex"] = CTX.pattern
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("ctxref_a5n6.json", "w"), indent=1)
for k, v in OUT.items():
    if isinstance(v, dict) and k.endswith("sampled"):
        print(f"{k:<40} ctx {v['share']:.3f}  U {v['U_share']:.3f}  U without ctx {v['U_share_without_ctx']:.3f}  parser of ctx {v['parser_of_hits']}")
print("hash", OUT["hash"])
