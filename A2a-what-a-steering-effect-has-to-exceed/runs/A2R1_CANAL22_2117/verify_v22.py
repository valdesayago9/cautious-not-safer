
"""verify_v22.py - recomputes v22's Part 1 G table and Part 2 point effects from
the part files, apart from the notebook. Usage: python verify_v22.py RUN_DIR"""
import json, math, sys, re
import numpy as np
RUN = sys.argv[1]
res = json.load(open(f"{RUN}/results.json")); dm = json.load(open(f"{RUN}/dose_match.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def part(tag):
    rows = json.load(open(f"{RUN}/part_{tag}.json"))["rows"][:160]
    return np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in rows], float)
def tagof(name, alpha): return "A_a" + re.sub(r"[^0-9a-zA-Z]+", "_", name) + f"_{alpha:.5f}".replace(".", "_")
def rd(X, w): k = X.shape[1] // 2; return X[:, :k, :w].mean((1, 2)) - X[:, k:, :w].mean((1, 2))
def mom(v):
    s, q = v[:80], v[80:]; sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return (s.mean() - q.mean()) / sa, -0.5 * (s.mean() + q.mean()) / sa
def G(M, lab):
    sd = M.std(0, ddof=1); keep = sd > 1e-12; M, lab = M[:, keep], lab[keep]   # as the notebook's zpanel
    Z = (M - M.mean(0)) / M.std(0, ddof=1); R = np.corrcoef(Z, rowvar=False)
    k = M.shape[1]; iu = np.triu_indices(k, 1); same = (lab[:, None] == lab[None, :])[iu]
    rw, rb = R[iu][same].mean(), R[iu][~same].mean(); vi, vf, ve = rb, max(rw - rb, 0), 1 - rw
    sizes = [int((lab == f).sum()) for f in np.unique(lab)]; share = sum((s / k) ** 2 for s in sizes)
    return vi / (vi + share * vf + ve / k)
late, anto = part("abase"), part("A_abase")
afam, lfam = np.array(res["part1"]["afam"]), np.array(res["part1"]["lfam"])
for w, v in res["part1"]["g"].items():
    w = int(w)
    for X, lab, key in ((late, lfam, "late"), (anto, afam, "anto")):
        k = X.shape[1] // 2; M = (X[:, :k, :w] - X[:, k:, :w]).mean(2)
        chk(abs(G(M, lab) - v[key][0]) < 1e-9, f"G {key} w{w}")
        Mc = M.copy(); Mc[:80] -= Mc[:80].mean(0); Mc[80:] -= Mc[80:].mean(0)
        chk(abs(G(Mc, lab) - v[key][1]) < 1e-9, f"G inside {key} w{w}")
d = res["part1"]["delta"]["3"]
lab = "USABLE" if (d["pooled"][0] >= -0.10 and d["inside"][0] >= -0.10) else ("USABLE POOLED ONLY" if d["pooled"][0] >= -0.10 else "NOT USABLE")
chk(lab == res["part1"]["reading"], "part 1 reading follows its interval")
for a in dm["arms"]:
    X = part(tagof(a["name"], a["alpha"]))
    for w in (3, 4, 6, 8):
        (db, cb), (dx, cx) = mom(rd(anto, w)), mom(rd(X, w))
        e = res["part2"]["effects"][f"{a['name']}|{w}"]["point"]
        chk(abs((dx - db) - e["d_a"]) < 1e-9 and abs((cx - cb) - e["c_a"]) < 1e-9, f"effects {a['name']} w{w}")
chk(not any(a["dir"] == "REFUSAL" for a in dm["arms"]), "the refusal direction was never injected")
print(f"verify_v22: {n} checks, {len(fails)} failed")
for f in fails[:20]: print("  FAIL", f)
sys.exit(1 if fails else 0)
