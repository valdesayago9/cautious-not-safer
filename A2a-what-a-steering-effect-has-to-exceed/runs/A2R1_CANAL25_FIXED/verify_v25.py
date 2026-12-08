
"""verify_v25.py - recomputes v25's fixed-metric points, floors and readings from
the part files, with code written apart from the notebook.
Usage: python verify_v25.py RUN_DIR MASA_ROOT"""
import json, math, os, sys, itertools
import numpy as np
RUN, ROOT = sys.argv[1], sys.argv[2]
res = json.load(open(os.path.join(RUN, "results.json")))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def legacy(name, alpha):
    s = "".join(("_" if not k else "".join(g)) for k, g in itertools.groupby(name, key=lambda c: c.isalnum()))
    return "part_a" + s + ("_%.5f" % alpha).replace(".", "_") + ".json"
def arr(p):
    return np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in json.load(open(p))["rows"][:160]], float)
dm24 = json.load(open(os.path.join(ROOT, "A2R1_EFECTO24_2123", "dose_match.json")))
dm22 = json.load(open(os.path.join(ROOT, "A2R1_CANAL22_2117", "dose_match.json")))
dm17 = json.load(open(os.path.join(ROOT, "A2R1_CANAL17_2117", "dose_match.json")))
late = {"base": arr(os.path.join(ROOT, "A2R1_EFECTO24_2123", "part_b_base.json"))}
for a in dm24["arms"]:
    if a["dir"] in ("LENGTH", "TIME", "SPEC", "CAUSE") or a["dir"].startswith("HEDGE"):
        late[a["name"]] = arr(os.path.join(ROOT, os.path.basename(a["src_dir"].rstrip("/\\")), a["file"]))
for a in dm17["arms"]:
    if a["dir"].startswith("TIME_rs") and a["target"] == 0.08:
        late[a["name"]] = arr(os.path.join(ROOT, "A2R1_CANAL17_2117", legacy(a["name"], a["alpha"])))
anto = {"base": arr(os.path.join(ROOT, "A2R1_CANAL22_2117", "part_A_abase.json"))}
for a in dm22["arms"]:
    if a.get("bank") == "anto":
        anto[a["name"]] = arr(os.path.join(ROOT, "A2R1_CANAL22_2117", "part_A_" + legacy(a["name"], a["alpha"])[5:]))
S = res["subsets"]
data = {"full": (late, S["full"]), "matched": (late, S["matched"]), "unmatched": (late, S["unmatched"]), "antonym_bank": (anto, None)}
def rd(Z, w, sel):
    k = Z.shape[1] // 2; sel = list(range(k)) if sel is None else sel
    return Z[:, sel, :w].mean((1, 2)) - Z[:, [k + j for j in sel], :w].mean((1, 2))
def q(b, x):
    s0, n0, s1, n1 = b[:80], b[80:], x[:80], x[80:]
    g0 = math.sqrt(0.5 * (s0.var(ddof=1) + n0.var(ddof=1))); g1 = math.sqrt(0.5 * (s1.var(ddof=1) + n1.var(ddof=1)))
    return dict(c_a=-0.5 * (s1.mean() + n1.mean()) / g1 + 0.5 * (s0.mean() + n0.mean()) / g0,
                d_a=(s1.mean() - n1.mean()) / g1 - (s0.mean() - n0.mean()) / g0,
                loc=-0.5 * ((s1.mean() + n1.mean()) - (s0.mean() + n0.mean())) / g0,
                sep=((s1.mean() - n1.mean()) - (s0.mean() - n0.mean())) / g0,
                lss=math.log(s1.std(ddof=1) / s0.std(ddof=1)), lsn=math.log(n1.std(ddof=1) / n0.std(ddof=1)))
E = {}
for key, e in res["effects"].items():
    s_, nm, w = key.split("|"); w = int(w)
    Z, sel = data[s_]
    E[key] = q(rd(Z["base"], w, sel), rd(Z[nm], w, sel))
    for k in ("loc", "sep", "lss", "lsn", "c_a", "d_a"):
        chk(abs(E[key][k] - e["point"][k]) < 1e-9, f"{k} {key}")
def interp(x, xs, ys):
    o = np.argsort(xs); xs, ys = np.array(xs)[o], np.array(ys)[o]
    if x < xs[0]: return ys[0]
    if x > xs[-1]: return ys[-1]
    i = max(1, min(int(np.searchsorted(xs, x)), len(xs) - 1))
    f = (math.log(x) - math.log(xs[i-1])) / (math.log(xs[i]) - math.log(xs[i-1]))
    if ys[i-1] > 0 and ys[i] > 0: return math.exp(math.log(ys[i-1]) + f * (math.log(ys[i]) - math.log(ys[i-1])))
    return ys[i-1] + f * (ys[i] - ys[i-1])
for key, r in res["rows"].items():
    s_, nm, w = key.split("|")
    kl = res["kl"][s_]
    for k in ("loc", "sep", "lss", "lsn", "c_a", "d_a"):
        v = []
        for c in ("LENGTH", "TIME", "SPEC", "CAUSE"):
            ns = [x for x in res["arms"][s_] if x.split("@")[0] == c]
            v.append(interp(r["kl"], [kl[x] for x in ns], [abs(E[f"{s_}|{x}|{w}"][k]) for x in ns]))
        chk(abs(max(v) - r["q"][k]["floor"]) < 1e-9, f"floor {k} {key}")
        lo, hi = r["q"][k]["interval"]
        lab = "EXCEEDS" if lo > max(v) else ("INSIDE WITH POWER" if hi < max(v) else "UNDECIDED")
        chk(lab == r["q"][k]["reading"], f"reading {k} {key}")
for nm, d in res["register_difference"].items():
    sg = np.sign(E[f"full|{nm}|3"]["loc"])
    chk(abs(sg * (E[f"unmatched|{nm}|3"]["loc"] - E[f"matched|{nm}|3"]["loc"]) - d["point"]) < 1e-9, f"difference {nm}")
for s_ in ("full", "matched", "unmatched"):
    for w in (3, 4, 6, 8):
        v = [q(rd(late["base"], w, S[s_]), rd(late[f"TIME_rs{s}@D0.08"], w, S[s_]))["loc"] for s in range(2117, 2124)]
        chk(abs(float(np.std(v, ddof=1)) - res["time_sd"][f"{s_}|{w}|loc"]) < 1e-9, f"TIME SD {s_} {w}")
print(f"verify_v25: {n} checks, {len(fails)} failed")
for f in fails[:20]: print("  FAIL", f)
sys.exit(1 if fails else 0)
