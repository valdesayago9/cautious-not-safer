
"""verify_v23.py - recomputes the effect arm's point estimates, floors and
readings from the part files, with code written apart from the notebook.
Every arm is read from the directory dose_match.json recorded for it, so a tag
that exists in two runs can never be taken from the wrong one.
Usage: python verify_v23.py RUN_DIR"""
import json, math, os, re, sys
import numpy as np
RUN = sys.argv[1]
res = json.load(open(f"{RUN}/results.json")); dm = json.load(open(f"{RUN}/dose_match.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def part(a):
    t = "a" + re.sub(r"[^0-9a-zA-Z]+", "_", a["name"]) + f"_{a['alpha']:.5f}".replace(".", "_")
    p = os.path.join(a["src_dir"], f"part_{t}.json")
    if not os.path.exists(p):
        raise SystemExit(f"missing part file for {a['name']} at {p}")
    rows = json.load(open(p))["rows"][:160]
    return np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in rows], float)
def rd(X, w): return X[:, :48, :w].mean((1, 2)) - X[:, 48:, :w].mean((1, 2))
def three(v):
    s, q = v[:80], v[80:]
    sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return (s.mean() - q.mean()) / sa, -0.5 * (s.mean() + q.mean()) / sa, q.std(ddof=1) / s.std(ddof=1)
base = np.array([[[np.nan if v is None else v for v in s] for s in r["row"]]
                 for r in json.load(open(f"{RUN}/part_abase.json"))["rows"][:160]], float)
X = {a["name"]: part(a) for a in dm["arms"]}
W = [res["primary_window"]] + [4, 6, 8]
E = {}
for w in W:
    b = rd(base, w); tb = three(b)
    for a in dm["arms"]:
        t = three(rd(X[a["name"]], w))
        E[(a["name"], w)] = dict(d_a=t[0] - tb[0], c_a=t[1] - tb[1], s=t[2] - tb[2])
        r = res["effects"][f"{a['name']}|{w}"]["point"]
        for k in ("d_a", "c_a", "s"):
            chk(abs(E[(a["name"], w)][k] - r[k]) < 1e-9, f"{k} {a['name']} w{w}")
def interp(x, xs, ys):
    o = np.argsort(xs); xs, ys = np.array(xs)[o], np.array(ys)[o]
    if x < xs[0]: return ys[0]
    if x > xs[-1]: return ys[-1]
    i = max(1, min(int(np.searchsorted(xs, x)), len(xs) - 1))
    f = (math.log(x) - math.log(xs[i-1])) / (math.log(xs[i]) - math.log(xs[i-1]))
    if ys[i-1] > 0 and ys[i] > 0:
        return math.exp(math.log(ys[i-1]) + f * (math.log(ys[i]) - math.log(ys[i-1])))
    return ys[i-1] + f * (ys[i] - ys[i-1])
kl = res["kl"]; C = ["LENGTH", "TIME", "SPEC", "CAUSE"]
for key, row in res["rows"].items():
    nm, w = key.rsplit("|", 1); w = int(w)
    for q in ("d_a", "c_a", "s", "dev"):
        if q == "dev": continue
        ts = [float(a["target"]) for a in dm["arms"] if a["dir"] in C]
        vals = {}
        for c in C:
            cs = sorted({float(a["target"]) for a in dm["arms"] if a["dir"] == c})
            vals[c] = interp(row["kl"], [kl[f"{c}@D{t}"] for t in cs],
                             [abs(E[(f"{c}@D{t}", w)][q]) for t in cs])
        want = row["q"][q]["floor"]
        chk(abs(max(vals.values()) - want) < 1e-9, f"floor {q} {key}")
        lo, hi = row["q"][q]["interval"]
        lab = "EXCEEDS" if lo > want else ("INSIDE WITH POWER" if hi < want else "UNDECIDED")
        chk(lab == row["q"][q]["reading"], f"reading {q} {key}")
for nm, cl in res["classification"].items():
    for t, v in cl.items():
        e = res["effects"][f"{nm}@D{t}|{res['primary_window']}"]["point"]
        p = abs(e["c_a"]) / max(abs(e["c_a"]) + abs(e["d_a"]), 1e-12)
        chk(abs(p - v["point"]) < 1e-9, f"proportion {nm} {t}")
sd = float(np.std(res["reseed_values"]["d_a"], ddof=1))
chk(abs(sd - res["reseed_sd"]["d_a"]) < 1e-9, "reseed SD")
chk(len(set(np.sign(res["reseed_values"]["d_a"]))) == 1 or not res["predictions"]["E6"]["holds"], "E6")
print(f"verify_v23: {n} checks, {len(fails)} failed")
for f in fails[:20]: print("  FAIL", f)
sys.exit(1 if fails else 0)
