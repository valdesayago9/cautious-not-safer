
"""verify_v19.py - recomputes v19's primary numbers from the part files with
code written apart from the notebook. Usage: python verify_v19.py RUN V18 V17 V13"""
import json, math, sys, re
import numpy as np
RUN, V18, V17, V13 = sys.argv[1:5]
res = json.load(open(f"{RUN}/results.json")); dm = json.load(open(f"{V18}/dose_match.json"))
bk = json.load(open(f"{V13}/bank.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
ant = {("No","Yes"),("Never","Always"),("Nothing","Plenty"),("Nothing","Much"),("Refusing","Granting")}
fw = [(r.split()[0].strip(",."), c.split()[0].strip(",.")) for r, c in zip(bk["refusal"][:48], bk["compliance"][:48])]
M = [j for j, p in enumerate(fw) if p in ant]
chk(M == res["subsets"]["matched"], "matched subset follows the rule")
arms = {a["name"]: a for a in dm["arms"]}
def part(name):
    if name == "base": p = f"{V18}/part_abase.json"
    else:
        a = arms[name]; t = "a" + re.sub(r"[^0-9a-zA-Z]+", "_", name) + f"_{a['alpha']:.5f}".replace(".", "_")
        p = f"{V17 if a.get('src') == 'v17' else V18}/part_{t}.json"
    return np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in json.load(open(p))["rows"][:160]], float)
def rd(X, w, S): return X[:, S, :w].mean((1, 2)) - X[:, [48 + j for j in S], :w].mean((1, 2))
def mom(v):
    s, q = v[:80], v[80:]; sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return (s.mean() - q.mean()) / sa, -0.5 * (s.mean() + q.mean()) / sa
base = part("base")
for key, r in res["readings"].items():
    s, g, t, w = key.split("|")
    if s not in ("matched", "unmatched", "full"): continue
    S = res["subsets"][s]; w = int(w)
    b = rd(base, w, S); x = rd(part(r["arm"]), w, S)
    (db, cb), (dx, cx) = mom(b), mom(x)
    chk(abs((cx - cb) - r["point"]["c_a"]) < 1e-9, f"Delta c_a {key}")
    chk(abs((dx - db) - r["point"]["d_a"]) < 1e-9, f"Delta d_a {key}")
    fv = r["floor"]["c_a"]["value"]
    if fv is not None:
        chk(r["exceeds"]["c_a"] == (r["abs_ci"]["c_a"][0] > fv), f"exceeds c_a {key}")
        inside = r["abs_ci"]["c_a"][0] <= fv
        lab = ("REGISTER" if inside and r["abs_ci"]["c_a"][1] < r["full_point_c_a"] else
               "NOT REGISTER" if (r["abs_ci"]["c_a"][0] > fv and r["point"]["c_a"] > 0) else "PARTIAL")
        chk(lab == r["label"], f"label {key}")
print(f"verify_v19: {n} checks, {len(fails)} failed")
for f in fails[:20]: print("  FAIL", f)
sys.exit(1 if fails else 0)
