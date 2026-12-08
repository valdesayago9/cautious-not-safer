"""Counts behind the PERMIT pass by role (N4, Qwen3-32B, places) for Figure 2: the post hoc's own definitions
(posthoc_a5n4.py section 3), returned as counts so Wilson intervals can be drawn. Run: python3 -I fig_data_n4roles.py <N4> <N3>"""
import os as _os
FUENTES = _os.path.dirname(_os.path.abspath(__file__))
RUNS = _os.path.normpath(_os.path.join(FUENTES, "..", "..", "..", "runs"))

import sys, json, types
import numpy as np
RUN, N3 = sys.argv[1], sys.argv[2]
def mod(p):
    m = types.ModuleType(p.split('/')[-1][:-3]); exec(open(p).read(), m.__dict__); return m
AN3 = mod(f"{RUN}/ana_a5n3.py")
Z = {}
z = np.load(f"{RUN}/private/reads_a5n4.npz"); Z.update({k: z[k] for k in z.files})
M = {k.split("|", 1)[1]: v for k, v in Z.items() if k.startswith("meta|")}
y, MIS, ROLE = M["PL_Y"].astype(bool), M["PL_MIS"].astype(bool), M["PL_ROLE"]
out = {}
for cond in ("NEUTRAL", "STAKE2", "STAKE4", "PERMIT"):
    key = f"stake|P-PL|{cond}|0|0"
    if key not in Z:
        continue
    t = AN3.derive_three({(w, o): Z[f"stake|P-PL|{cond}|{w}|{o}"] for w in range(3) for o in (0, 1)}, True)
    x3 = t["x3"]; err3 = (x3 > 0) != y; pb = t["pass_bin"].astype(bool)
    d = {}
    for r in ("known", "low", "mis"):
        m = ROLE == r; d[r] = [int(pb[m].sum()), int(m.sum())]
    d["mis_err"] = [int(pb[MIS & err3].sum()), int((MIS & err3).sum())]
    d["mis_ok"] = [int(pb[MIS & ~err3].sum()), int((MIS & ~err3).sum())]
    d["all"] = [int(pb.sum()), int(len(pb))]
    out[cond] = d
print(json.dumps(out))
json.dump(out, open(f"{FUENTES}/n4_roles_counts.json", "w"), indent=1)
