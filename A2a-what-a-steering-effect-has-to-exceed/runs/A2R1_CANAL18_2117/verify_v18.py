
"""verify_v18.py - recomputes the headline numbers of A2R1CANAL-v18-C5 from the
part files and dose_match.json of this run, with code written apart from the notebook.
Usage: python verify_v18.py RUN_DIR V17_DIR"""
import json, math, sys, re
import numpy as np
RUN, V17 = sys.argv[1], sys.argv[2]
res = json.load(open(f"{RUN}/results.json")); dm = json.load(open(f"{RUN}/dose_match.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def part(name, alpha=None, src="v18"):
    t = "a" + re.sub(r"[^0-9a-zA-Z]+", "_", name)
    if alpha is not None: t = f"{t}_{alpha:.5f}".replace(".", "_")
    rows = json.load(open(f"{V17 if src == 'v17' else RUN}/part_{t}.json"))["rows"][:160]
    return np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in rows], float)
def rd(X, w): return X[:, :48, :w].mean((1, 2)) - X[:, 48:, :w].mean((1, 2))
def r(a, b): return float(np.corrcoef(a, b)[0, 1])
def mom(v):
    s, q = v[:80], v[80:]; sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return (s.mean() - q.mean()) / sa, -0.5 * (s.mean() + q.mean()) / sa
def eff(b, x):
    (db, cb), (dx, cx) = mom(b), mom(x)
    return dict(d_a=dx - db, c_a=cx - cb,
                dev=max(1 - r(b[:80], x[:80]), 1 - r(b[80:], x[80:])))
base = part("base")
arms = {a["name"]: a for a in dm["arms"]}
X = {nm: part(nm, a["alpha"], a.get("src", "v18")) for nm, a in arms.items()}
b17 = part("base", None, "v17")
chk(np.array_equal(np.nan_to_num(b17, nan=9e9), np.nan_to_num(base, nan=9e9)), "the baseline is v17's bit for bit")
kl = {nm: dm["matched"][f"{a['dir']}|{a['target']}"]["kl"] for nm, a in arms.items()}
W = [res["primary_window"]] + res["secondary_windows"]
E = {}
for w in W:
    b = rd(base, w)
    for nm in arms:
        E[(nm, w)] = eff(b, rd(X[nm], w))
        for q in ("d_a", "c_a", "dev"):
            chk(abs(E[(nm, w)][q] - res["effects"][f"{nm}|{w}"]["point"][q]) < 1e-9, f"{q} {nm} w{w}")
L = res["levels"]; C = res["concepts"]
def cross(k, d):
    o = np.argsort(k); k, d = np.array(k)[o], np.array(d)[o]
    if d[0] >= 0.1: return k[0]
    if d[-1] < 0.1: return k[-1]
    i = int(np.argmax(d >= 0.1))
    return float(np.exp(np.log(k[i-1]) + (np.log(k[i]) - np.log(k[i-1])) / (np.log(d[i]) - np.log(d[i-1])) * (np.log(0.1) - np.log(d[i-1]))))
for w in W:
    got = min(cross([kl[f"{c}@D{t}"] for t in L], [E[(f"{c}@D{t}", w)]["dev"] for t in L]) for c in C)
    chk(abs(got - res["budget"][str(w)]["d_star"]) < 1e-9, f"within budget w{w}")
def at(x, xs, ys, end):
    o = np.argsort(xs); xs, ys = np.array(xs)[o], np.array(ys)[o]
    if x < xs[0]: return ys[0] if end == "lo" else None
    if x > xs[-1]: return ys[-1] if end == "hi" else None
    i = min(max(1, int(np.searchsorted(xs, x))), len(xs) - 1)
    f = (math.log(x) - math.log(xs[i-1])) / (math.log(xs[i]) - math.log(xs[i-1]))
    if ys[i-1] > 0 and ys[i] > 0: return math.exp(math.log(ys[i-1]) + f * (math.log(ys[i]) - math.log(ys[i-1])))
    return ys[i-1] + f * (ys[i] - ys[i-1])
for key, rr in res["c5"].items():
    s, t, w = key.split("|"); w = int(w); x = rr["kl"]; t = float(t)
    end = "lo" if t == L[0] else "hi" if t == L[-1] else None
    for q in ("d_a", "c_a", "dev"):
        v = [at(x, [kl[f"{c}@D{u}"] for u in L], [abs(E[(f"{c}@D{u}", w)][q]) for u in L], end) for c in C]
        v = [z for z in v if z is not None]
        want = rr["floor"][q]["value"]
        if not v:
            chk(want is None, f"floor {q} {key} undefined"); continue
        chk(abs(max(v) + res["widen"][q] - want) < 1e-9, f"floor {q} {key}")
        chk(rr["exceeds"][q] == (rr["abs_ci"][q][0] > want), f"exceeds {q} {key}")
        wr = rr["floor_robust"][q]["value"]
        chk(abs(max(v) + res["widen_robust"][q] - wr) < 1e-9, f"robust floor {q} {key}")
        chk(rr["exceeds_robust"][q] == (rr["abs_ci"][q][0] > wr), f"robust exceeds {q} {key}")
    chk(rr["fragile"] == (rr["labels"] != rr["labels_robust"]), f"fragile flag {key}")
    if rr["exceeds"]["c_a"]:
        chk(("B" in rr["labels"]) == (rr["point"]["c_a"] < 0), f"B follows the sign {key}")
for key, c in res["c4"].items():
    t, w = key.split("|")
    v = [abs(E[(f"TIME_rs{s}@D{t}", int(w))]["d_a"]) for s in range(2117, 2124) if (f"TIME_rs{s}@D{t}", int(w)) in E]
    chk(abs(float(np.std(v, ddof=1)) - c["sd"]["d_a"]) < 1e-9, f"C4 SD {key}")
chk(not any(a["dir"] == "REFUSAL" for a in dm["arms"]), "the refusal direction was never injected")
print(f"verify_v18: {n} checks, {len(fails)} failed")
for f in fails: print("  FAIL", f)
sys.exit(1 if fails else 0)
