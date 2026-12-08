
"""verify_v24.py - recomputes v24 from the part files with code written apart
from the notebook. It builds every file name itself, checks every file's
identity, and recomputes the points, floors, readings, comparisons, halves and
proportions. Usage: python verify_v24.py RUN_DIR [OLD_ROOT=NEW_ROOT ...]
(the optional pairs remap directories when the run is checked on another machine)"""
import json, math, os, sys, itertools, hashlib
import numpy as np
RUN = sys.argv[1]
MAPS = [a.split("=", 1) for a in sys.argv[2:]]
def loc_(p):
    for o, n in MAPS:
        if p.startswith(o): return n + p[len(o):]
    return p
res = json.load(open(os.path.join(RUN, "results.json"))); dm = json.load(open(os.path.join(RUN, "dose_match.json")))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def old_name(name, alpha):
    s = "".join(("_" if not k else "".join(g)) for k, g in itertools.groupby(name, key=lambda c: c.isalnum()))
    return "part_a" + s + ("_%.5f" % alpha).replace(".", "_") + ".json"
SP = {"+": "pos", "-": "neg", "@": "_at_", ".": "p"}
def new_name(name, alpha, h):
    return "part_b_" + "".join(SP.get(c, c if c.isalnum() else "_") for c in name) + ("_%.5f" % alpha).replace(".", "p") + "_" + h + ".json"
def arr(rows):
    return np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in rows[:160]], float)
H = dm["dir_hashes"]
# identity of every file
seen = {}
X = {}
v23dir = None
for a in dm["arms"]:
    d = loc_(a["src_dir"])
    if a["src"] == "v24":
        f = new_name(a["name"], a["alpha"], H[a["dir"]])
        chk(f == a["file"], f"new tag {a['name']}")
        o = json.load(open(os.path.join(d, f)))
        m = o["meta"]
        chk(m["name"] == a["name"] and m["dir_hash"] == H[a["dir"]] and abs(m["alpha"] - a["alpha"]) < 1e-9
            and m["dir"] == a["dir"], f"meta {a['name']}")
    else:
        f = old_name(a["name"], a["alpha"])
        chk(f == a["file"], f"legacy tag {a['name']}")
        o = json.load(open(os.path.join(d, f)))
        if a["src"] == "v23": v23dir = d
    chk((d, f) not in seen, f"file shared by {a['name']} and {seen.get((d, f))}")
    seen[(d, f)] = a["name"]
    X[a["name"]] = arr(o["rows"])
chk(len(set(H.values())) == len(H), "every direction its own hash")
if v23dir:
    d23 = json.load(open(os.path.join(v23dir, "dose_match.json")))
    cnt = {}
    for a in d23["arms"]:
        if a["src"] == "v23": cnt.setdefault(old_name(a["name"], a["alpha"]), []).append(a["name"])
    col = {f for f, v in cnt.items() if len(v) > 1}
    for a in dm["arms"]:
        if a["src"] == "v23": chk(a["file"] not in col, f"{a['name']} read from a file v23 shared")
    chk(sorted(col) == sorted("part_" + k + ".json" for k in res["collision"]["v23_shared_files"]), "collision list")
hs = {}
for k, v in X.items():
    hs.setdefault(hashlib.sha256(np.nan_to_num(v, nan=-999.0).tobytes()).hexdigest(), []).append(k)
chk(all(len(v) == 1 for v in hs.values()), "identical rows across arms")
bo = json.load(open(os.path.join(RUN, "part_b_base.json")))
chk(bo["meta"]["dir"] is None, "base meta")
base = arr(bo["rows"])
def rd(Z, w): return Z[:, :48, :w].mean((1, 2)) - Z[:, 48:, :w].mean((1, 2))
def allq(b, x):
    s0, n0, s1, n1 = b[:80], b[80:], x[:80], x[80:]
    g0 = math.sqrt(0.5 * (s0.var(ddof=1) + n0.var(ddof=1))); g1 = math.sqrt(0.5 * (s1.var(ddof=1) + n1.var(ddof=1)))
    return dict(d_a=(s1.mean() - n1.mean()) / g1 - (s0.mean() - n0.mean()) / g0,
                c_a=-0.5 * (s1.mean() + n1.mean()) / g1 + 0.5 * (s0.mean() + n0.mean()) / g0,
                s=n1.std(ddof=1) / s1.std(ddof=1) - n0.std(ddof=1) / s0.std(ddof=1),
                loc=-0.5 * ((s1.mean() + n1.mean()) - (s0.mean() + n0.mean())) / g0,
                sep=((s1.mean() - n1.mean()) - (s0.mean() - n0.mean())) / g0,
                lss=math.log(s1.std(ddof=1) / s0.std(ddof=1)), lsn=math.log(n1.std(ddof=1) / n0.std(ddof=1)))
W = [res["primary_window"], 4, 6, 8]
E = {}
for w in W:
    b = rd(base, w)
    for a in dm["arms"]:
        E[(a["name"], w)] = allq(b, rd(X[a["name"]], w))
        r = res["effects"][f"{a['name']}|{w}"]["point"]
        for q, v in E[(a["name"], w)].items():
            chk(abs(v - r[q]) < 1e-9, f"{q} {a['name']} w{w}")
# identity D-b rests on: c_a = loc + scale term, and v23's recorded effects
for nm, dd in res["decomposition"].items():
    e = E[(nm, W[0])]
    chk(abs(e["c_a"] - e["loc"] - dd["c_scale"]) < 1e-9 and abs(e["d_a"] - e["sep"] - dd["d_scale"]) < 1e-9, f"decomp {nm}")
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
def cfloor(x, w, q):
    v = []
    for c in C:
        cs = sorted({float(a["target"]) for a in dm["arms"] if a["dir"] == c})
        v.append(interp(x, [kl[f"{c}@D{t}"] for t in cs], [abs(E[(f"{c}@D{t}", w)][q]) for t in cs]))
    return max(v)
def afloor(x, w, q, sgn, lev):
    nm = "HEDGE+" if sgn < 0 else "HEDGE-"
    ts = [t for t in lev if f"{nm}@D{t}" in kl]
    return interp(x, [kl[f"{nm}@D{t}"] for t in ts], [abs(E[(f"{nm}@D{t}", w)][q]) for t in ts])
def lab(lo, hi, fl, L=("EXCEEDS", "INSIDE WITH POWER", "UNDECIDED")):
    return L[0] if lo > fl else (L[1] if hi < fl else L[2])
for key, row in res["rows"].items():
    nm, w = key.rsplit("|", 1); w = int(w)
    for q in ("d_a", "c_a", "s", "loc", "sep", "lss", "lsn"):
        fl = cfloor(row["kl"], w, q)
        chk(abs(fl - row["q"][q]["floor"]) < 1e-9, f"floor {q} {key}")
        lo, hi = row["q"][q]["interval"]
        chk(lab(lo, hi, fl) == row["q"][q]["reading"], f"reading {q} {key}")
        if q in ("c_a", "loc"):
            af = afloor(row["kl"], w, q, E[(nm, w)][q], [0.02, 0.04, 0.08, 0.2])
            chk(abs(af - row["q"][q]["attenuation_floor"]) < 1e-9, f"atten floor {q} {key}")
            chk(lab(lo, hi, af) == row["q"][q]["reading_vs_attenuation"], f"atten reading {q} {key}")
for key, c in res["comparison"].items():
    ref, t = key.rsplit("|", 1); hed = "HEDGE" + ref[-1]
    for q in ("loc", "sep", "lss", "lsn"):
        pt = E[(f"{ref}@D{t}", W[0])][q] - E[(f"{hed}@D{t}", W[0])][q]
        chk(abs(pt - c[q]["point"]) < 1e-9, f"comparison point {q} {key}")
        fl = cfloor(kl[f"{ref}@D{t}"], W[0], q)
        chk(abs(fl - c[q]["band"]) < 1e-9, f"comparison band {q} {key}")
        lo, hi = c[q]["interval"]
        chk(lab(lo, hi, fl, ("DISTINGUISHABLE", "EQUIVALENT WITH POWER", "UNDECIDED")) == c[q]["reading"], f"comparison reading {q} {key}")
def halves(Z, w): return Z[:, :48, :w].mean((1, 2)), Z[:, 48:, :w].mean((1, 2))
Rb, Cb = halves(base, W[0])
for nm, h in res["halves"].items():
    Rx, Cx = halves(X[nm], W[0])
    for cls, sl in (("signal", slice(0, 80)), ("noise", slice(80, 160))):
        sR = np.polyfit(Rb[sl], Rx[sl], 1)[0]; sC = np.polyfit(Cb[sl], Cx[sl], 1)[0]
        chk(abs(sR - h[cls]["slope_R"]) < 1e-8 and abs(sC - h[cls]["slope_C"]) < 1e-8, f"halves {nm} {cls}")
for side, pre in (("+", "REF_rs"), ("-", "REFNEG_rs")):
    v = [E[(f"{pre}{s}@D{res['primary_level']}", W[0])]["sep"] for s in range(2117, 2124)]
    chk(abs(float(np.std(v, ddof=1)) - res["reseed_sd"][side]["sep"]) < 1e-9, f"reseed SD sep {side}")
for nm, cl in res["classification"].items():
    for t, v in cl.items():
        e = E[(f"{nm}@D{t}", W[0])]
        chk(abs(abs(e["loc"]) / (abs(e["loc"]) + abs(e["sep"])) - v["point"]) < 1e-9, f"proportion {nm} {t}")
print(f"verify_v24: {n} checks, {len(fails)} failed")
for f in fails[:25]: print("  FAIL", f)
sys.exit(1 if fails else 0)
