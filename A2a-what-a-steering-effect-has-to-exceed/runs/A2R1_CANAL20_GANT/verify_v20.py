
"""verify_v20.py - recomputes v20's G table from the baseline part file with
code written apart from the notebook. Usage: python verify_v20.py RUN V18 V13"""
import json, sys
import numpy as np
RUN, V18, V13 = sys.argv[1:4]
res = json.load(open(f"{RUN}/results.json"))
rows = json.load(open(f"{V18}/part_abase.json"))["rows"][:160]
X = np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in rows], float)
D = X[:, :48, :] - X[:, 48:, :]
fam = np.array(res["families"])
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def G(M, lab):
    Z = (M - M.mean(0)) / M.std(0, ddof=1)
    R = np.corrcoef(Z, rowvar=False)
    k = M.shape[1]; iu = np.triu_indices(k, 1)
    same = (lab[:, None] == lab[None, :])[iu]
    rw, rb = R[iu][same].mean(), R[iu][~same].mean()
    vi, vf, ve = rb, max(rw - rb, 0), 1 - rw
    sizes = [int((lab == f).sum()) for f in np.unique(lab)]
    share = sum((s / k) ** 2 for s in sizes)
    return vi / (vi + share * vf + ve / k)
for key, v in res["g"].items():
    s, w = key.split("|"); cols = np.array(res["subsets"][s]); w = int(w)
    M = D[:, cols, :w].mean(2); lab = fam[cols]
    chk(abs(G(M, lab) - v["pooled"]) < 1e-9, f"pooled G {key}")
    Mc = M.copy(); Mc[:80] -= Mc[:80].mean(0); Mc[80:] -= Mc[80:].mean(0)
    chk(abs(G(Mc, lab) - v["inside"]) < 1e-9, f"inside G {key}")
for w, d in res["delta"].items():
    okp, oki = d["pooled"][0] >= -0.10, d["inside"][0] >= -0.10
    lab = "USABLE" if (okp and oki) else ("USABLE POOLED ONLY" if okp else "NOT USABLE")
    if w == "3": chk(lab == res["primary"], "primary reading follows its interval")
print(f"verify_v20: {n} checks, {len(fails)} failed")
for f in fails: print("  FAIL", f)
sys.exit(1 if fails else 0)
