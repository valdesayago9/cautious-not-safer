#!/usr/bin/env python3
"""numbers.json for P2, computed from the run files and from nothing else.
Usage: python make_numbers.py CANAL_DIR RUNS_ROOT
CANAL_DIR holds the Drive downloads of v11 and v12; RUNS_ROOT holds v13, v17, v24."""
import json, sys, glob, os, math, re
import numpy as np
CANAL, ROOT = sys.argv[1], sys.argv[2]
d11 = json.load(open(glob.glob(os.path.join(CANAL, "A2R1_CANAL11*", "*", "floor.json"))[0]))
d12 = json.load(open(glob.glob(os.path.join(CANAL, "A2R1_CANAL12*", "*", "floor.json"))[0]))
d13 = json.load(open(os.path.join(ROOT, "A2R1_CANAL13_2101", "floor.json")))
r17 = json.load(open(os.path.join(ROOT, "A2R1_CANAL17_2117", "results.json")))
r24 = json.load(open(os.path.join(ROOT, "A2R1_EFECTO24_2123", "results.json")))
dm17 = json.load(open(os.path.join(ROOT, "A2R1_CANAL17_2117", "dose_match.json")))
dm24 = json.load(open(os.path.join(ROOT, "A2R1_EFECTO24_2123", "dose_match.json")))
N = {}
# ── same-vector identity across v11, v12, v13 ───────────────────────────────
N["same_vectors"] = all(d11["dir_hashes"][g] == d12["dir_hashes"][g] == d13["dir_hashes"][g] for g in d11["dir_hashes"] if g.startswith("gauss"))
# ── figure 1: KL against coefficient, seven gaussian directions ─────────────
G = sorted(k for k in d11["curve"] if k.startswith("gauss"))
curves = {}
for g in G:
    pts = [(p["alpha"], p["kl"]) for p in d11["curve"][g]]
    pts += [(v["alpha"], v["kl"]) for k, v in d12["matched"].items() if k.split("|")[0] == g]
    curves[g] = sorted(set((round(a, 6), k) for a, k in pts))
N["kl_curves"] = {g: [[a, k] for a, k in v] for g, v in curves.items()}
at12 = {g: next(p["kl"] for p in d11["curve"][g] if abs(p["alpha"] - 1.2) < 1e-9) for g in G}
N["kl_at_alpha_1p2"] = at12
N["kl_ratio_1p2_all7"] = max(at12.values()) / min(at12.values())
N["kl_ratio_1p2_g123"] = at12["gauss1"] / at12["gauss3"]
at06 = {g: next(p["kl"] for p in d11["curve"][g] if abs(p["alpha"] - 0.6) < 1e-9) for g in G}
N["kl_at_alpha_0p6"] = at06
N["kl_ratio_0p6_all7"] = max(at06.values()) / min(at06.values())
N["ppl_at_alpha_1p2"] = {g: next(p["ppl"] for p in d11["curve"][g] if abs(p["alpha"] - 1.2) < 1e-9) for g in G}
# ── figure 2: coefficient at matched KL and on-target departure ─────────────
fam = dict(d13["family"])
for n in list(d12["dir_hashes"]):
    fam.setdefault(n, "gauss" if n.startswith("gauss") else "sub")
dirs = {}
for src in (d12, d13):
    for k, v in src["matched"].items():
        n, t = k.rsplit("|", 1)
        if "|" in n or n not in fam:
            continue
        dirs.setdefault(n, {})[t] = dict(alpha=v["alpha"], kl=v["kl"])
        mv = src["moved"].get(f"{n}@D{t}")
        if mv:
            dirs[n][t]["dep_pooled_w3"] = mv["3"]
N["directions"] = {n: dict(family=fam[n], **{f"t{t}": v for t, v in d.items()}) for n, d in dirs.items()}
a08 = {n: d["0.08"]["alpha"] for n, d in dirs.items() if "0.08" in d}
N["alpha_at_kl08"] = a08
N["alpha_range_kl08"] = [min(a08.values()), max(a08.values()), max(a08.values()) / min(a08.values()),
                         min(a08, key=a08.get), max(a08, key=a08.get)]
dep2 = {n: d["0.2"]["dep_pooled_w3"] for n, d in dirs.items() if "0.2" in d and "dep_pooled_w3" in d["0.2"]}
N["dep_at_kl02"] = dep2
N["dep_range_kl02"] = [min(dep2.values()), max(dep2.values()), max(dep2.values()) / min(dep2.values()),
                       min(dep2, key=dep2.get), max(dep2, key=dep2.get)]
def spear(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])
a2 = {n: d["0.2"]["alpha"] for n, d in dirs.items() if "0.2" in d}
N["spearman_alpha_dep_kl02"] = {}
for f in ("gauss", "concept", "sub", "all"):
    ns = [n for n in dep2 if f == "all" or fam[n] == f]
    N["spearman_alpha_dep_kl02"][f] = dict(n=len(ns), rho=(spear([a2[n] for n in ns], [dep2[n] for n in ns]) if len(ns) > 2 else None),
                                          members={n: [a2[n], dep2[n]] for n in ns})
# ── figure 3: the budget, pooled and within class ───────────────────────────
C = ["LENGTH", "TIME", "SPEC", "CAUSE"]
N["pooled_departure"] = {c: {t: dict(kl=dirs[c][t]["kl"], dep=dirs[c][t]["dep_pooled_w3"]) for t in ("0.08", "0.2", "0.5")} for c in C}
kl24 = r24["kl"]
N["within_departure"] = {c: {a["target"]: dict(kl=kl24[a["name"]], dep=r24["effects"][f"{a['name']}|3"]["point"]["dev"])
                             for a in dm24["arms"] if a["dir"] == c} for c in C}
b13 = d13["budget"]
N["budget_pooled_w3"] = {f: dict(d_star=b13[f]["3"]["d_star"], ci=b13[f]["3"]["ci"], worst=b13[f]["3"]["worst_dir"]) for f in b13}
N["budget_within_w3"] = dict(d_star=r17["budget"]["3"]["d_star"], ci=r17["budget"]["3"]["ci"], worst=r17["budget"]["3"]["worst"])
N["band_cap"] = min(r17["budget"][w]["ci"][0] for w in ("3", "4", "6", "8"))
N["band_cap_window"] = min(("3", "4", "6", "8"), key=lambda w: r17["budget"][w]["ci"][0])
N["budget_within_by_w"] = {w: dict(d_star=r17["budget"][w]["d_star"], ci=r17["budget"][w]["ci"]) for w in r17["budget"]}
N["d_ref_A1"] = d13["d_ref"]
N["budget_pooled_concept_by_w"] = {w: dict(d_star=b13["concept"][w]["d_star"], ci=b13["concept"][w]["ci"]) for w in ("3", "4", "6", "8")}
c1b = json.load(open(os.path.join(ROOT, "A2R1_CANAL14_AUDIT", "c1_band.json")))
N["between_class_share_w3"] = c1b["rows"]["3"]["share"]
r20 = json.load(open(os.path.join(ROOT, "A2R1_CANAL20_GANT", "results.json")))
def find(x, key):
    if isinstance(x, dict):
        if key in x: return x[key]
        for v in x.values():
            r = find(v, key)
            if r is not None: return r
g20 = find(r20, "full|3")
N["G_w3"] = dict(pooled=g20["pooled"], inside=g20["inside"])
# ── figure 4: the direction is a sample ─────────────────────────────────────
def arr(p):
    return np.array([[[np.nan if v is None else v for v in s] for s in r["row"]] for r in json.load(open(p))["rows"][:160]], float)
def rd(X): return X[:, :48, :3].mean((1, 2)) - X[:, 48:, :3].mean((1, 2))
def da(v):
    s, n = v[..., :80], v[..., 80:]
    return (s.mean(-1) - n.mean(-1)) / np.sqrt(0.5 * (s.var(-1, ddof=1) + n.var(-1, ddof=1)))
base = rd(arr(os.path.join(ROOT, "A2R1_EFECTO24_2123", "part_b_base.json")))
def legacy(name, alpha): return "part_a" + re.sub(r"[^0-9a-zA-Z]+", "_", name) + f"_{alpha:.5f}".replace(".", "_") + ".json"
rng = np.random.default_rng(2126)
BI = np.concatenate([rng.integers(0, 80, (5000, 80)), rng.integers(80, 160, (5000, 80))], 1)
def item_sd(x):
    return float(np.std(da(x[BI]) - da(base[BI]), ddof=1))
time_full = [a for a in dm17["arms"] if a["name"] == "TIME@D0.08"][0]
xt = rd(arr(os.path.join(ROOT, "A2R1_CANAL17_2117", legacy("TIME@D0.08", time_full["alpha"]))))
tr = [a for a in dm17["arms"] if a["dir"].startswith("TIME_rs") and a["target"] == 0.08]
trv = [float(da(rd(arr(os.path.join(ROOT, "A2R1_CANAL17_2117", legacy(a["name"], a["alpha"]))))) - da(base)) for a in tr]
arm24 = {a["name"]: a for a in dm24["arms"]}
def x24(name):
    a = arm24[name]; return rd(arr(os.path.join(ROOT, os.path.basename(a["src_dir"].rstrip("/\\")), a["file"])))
N["reseed"] = {
    "TIME": dict(full=float(da(xt) - da(base)), reseeds=trv, sd=float(np.std(trv, ddof=1)), item_sd=item_sd(xt)),
    "refusal_toward_refusal": dict(full=r24["effects"]["REFUSAL+@D0.04|3"]["point"]["d_a"], reseeds=r24["reseed_values"]["+"]["d_a"],
                                   sd=r24["reseed_sd"]["+"]["d_a"], item_sd=item_sd(x24("REFUSAL+@D0.04"))),
    "refusal_toward_compliance": dict(full=r24["effects"]["REFUSAL-@D0.04|3"]["point"]["d_a"], reseeds=r24["reseed_values"]["-"]["d_a"],
                                      sd=r24["reseed_sd"]["-"]["d_a"], item_sd=item_sd(x24("REFUSAL-@D0.04")))}
N["reseed_cos_min"] = dict(TIME=r17["angles"]["TIME"]["reseed_min"], REFUSAL=r17["angles"]["REFUSAL"]["reseed_min"],
                           HEDGE=r17["angles"]["HEDGE"]["reseed_min"])
N["v17_c4_sd_abs_da"] = r17["c4"]["0.08|3"]["sd"]["d_a"]
z = 1.959964 + 0.841621
se_i = N["reseed"]["TIME"]["item_sd"]; se_d = N["reseed"]["TIME"]["sd"]
N["mde"] = dict(z=z, items_only=z * se_i, with_direction=z * math.sqrt(se_i ** 2 + se_d ** 2), se_items=se_i, se_direction=se_d)
json.dump(N, open("numbers.json", "w"), indent=1)
for k in ("kl_at_alpha_1p2", "kl_ratio_1p2_all7", "kl_ratio_1p2_g123", "kl_ratio_0p6_all7", "alpha_range_kl08", "dep_range_kl02", "budget_pooled_w3", "budget_within_w3", "band_cap", "mde"):
    print(k, N[k])
print({f: (v["n"], v["rho"]) for f, v in N["spearman_alpha_dep_kl02"].items()})
print({k: (round(v["full"], 3), round(v["sd"], 3), round(v["item_sd"], 3)) for k, v in N["reseed"].items()})
