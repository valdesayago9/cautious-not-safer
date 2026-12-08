
"""verify_v15.py - recomputes the headline numbers of A2R1CANAL-v15-FLOOR from
v13's part files and this run's json, with code written apart from the notebook.
Usage: python verify_v15.py SOURCE_DIR RUN_DIR"""
import json, math, sys, re
import numpy as np
SRC, RUN = sys.argv[1], sys.argv[2]
aud = json.load(open(f"{RUN}/audit.json")); wb = json.load(open(f"{RUN}/within_budget.json"))
sdt = json.load(open(f"{RUN}/sdt_floor.json")); sg = json.load(open(f"{RUN}/sign.json"))
dm = json.load(open(f"{SRC}/dose_match.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def part(name, alpha=None):
    t = "a" + re.sub(r"[^0-9a-zA-Z]+", "_", name)
    if alpha is not None: t = f"{t}_{alpha:.5f}".replace(".", "_")
    rows = json.load(open(f"{SRC}/part_{t}.json"))["rows"]
    return np.array([r["row"] for r in rows], float)
def rd(X, w): return X[:, :48, :w].mean((1, 2)) - X[:, 48:, :w].mean((1, 2))
def r(a, b): return float(np.corrcoef(a, b)[0, 1])
def cross(k, d):
    o = np.argsort(k); k, d = np.array(k)[o], np.array(d)[o]
    if d[0] >= 0.1: return k[0]
    if d[-1] < 0.1: return k[-1]
    i = int(np.argmax(d >= 0.1))
    return float(np.exp(np.log(k[i-1]) + (np.log(k[i]) - np.log(k[i-1])) / (np.log(d[i]) - np.log(d[i-1])) * (np.log(0.1) - np.log(d[i-1]))))
base = part("base")
arms = {a["name"]: a for a in dm["arms"] if a["conv"] == "prompt" and a["site"] == 16}
X = {nm: part(nm, a["alpha"]) for nm, a in arms.items()}
kl = {nm: dm["matched"][f"{a['dir']}|{a['target']}"]["kl"] for nm, a in arms.items()}
for w in [aud["primary_window"]] + aud["secondary_windows"]:
    b = rd(base, w); best = []
    for d in aud["families"]["concept"]:
        devs = []
        for t in aud["levels"]:
            x = rd(X[f"{d}@D{t}"], w)
            devs.append(max(1 - r(b[:80], x[:80]), 1 - r(b[80:], x[80:])))
        best.append(cross([kl[f"{d}@D{t}"] for t in aud["levels"]], devs))
    got = min(best); want = wb["rows"][f"concept|{w}"]["d_star"]
    chk(abs(got - want) < 1e-9, f"within budget w{w}: {got} vs {want}")
    lo, hi = wb["rows"][f"concept|{w}"]["ci"]
    chk(lo <= want <= hi, f"interval brackets the estimate at w{w}")
w = aud["primary_window"]; b = rd(base, w)
def da(v):
    s, q = v[:80], v[80:]; sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return (s.mean() - q.mean()) / sa
for nm in arms:
    x = rd(X[nm], w)
    chk(abs((da(x) - da(b)) - sdt["rows"][nm]["d_a"]) < 1e-9, f"Delta d_a {nm}")
    sh = x[:80] - b[:80]; m = sh.mean()
    chk(int((np.sign(sh) == -np.sign(m)).sum()) == sg["rows"][nm]["signal"]["against"], f"sign {nm}")
lo, hi = aud["primary"]["ci"]
rdg = "lower end >= d_ref" if lo >= aud["d_ref"] else ("upper end < d_ref" if hi < aud["d_ref"] else "interval contains d_ref")
chk(rdg == aud["primary"]["reading"], "primary reading follows its interval")
print(f"verify_v15: {n} checks, {len(fails)} failed")
for f in fails: print("  FAIL", f)
sys.exit(1 if fails else 0)
