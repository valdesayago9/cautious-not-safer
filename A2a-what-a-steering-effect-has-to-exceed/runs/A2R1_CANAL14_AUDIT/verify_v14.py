
"""verify_v14.py - recomputes the headline numbers of A2R1CANAL-v14-AUDIT from
the source part files and the run's own json, with code written separately
from the notebook. Usage: python verify_v14.py SOURCE_DIR RUN_DIR"""
import json, math, sys, re
import numpy as np
SRC, RUN = sys.argv[1], sys.argv[2]
aud = json.load(open(f"{RUN}/audit.json"))
c1 = json.load(open(f"{RUN}/c1_tables.json"))
prim = json.load(open(f"{RUN}/c1_primary.json"))
mde = json.load(open(f"{RUN}/c3_mde.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def dif(tag, k):
    o = json.load(open(f"{SRC}/part_{tag}.json"))["rows"][:160]
    A = np.array([[[np.nan if v is None else v for v in p] for p in r["row"]] for r in o], float)
    return A[:, :k, :] - A[:, k:, :]
def g(M, lab, centre):
    M = M.copy()
    if centre:
        for a, b in ((0, 80), (80, 160)):
            M[a:b] -= M[a:b].mean(0)
    M = (M - M.mean(0)) / M.std(0, ddof=1)
    R = np.corrcoef(M.T)
    same = lab[:, None] == lab[None, :]
    off = ~np.eye(len(lab), dtype=bool)
    rw, rb = R[same & off].mean(), R[~same].mean()
    k = len(lab); sh = sum((np.sum(lab == f) / k) ** 2 for f in set(lab.tolist()))
    vi, vf, ve = rb, max(rw - rb, 0), 1 - rw
    return vi / (vi + sh * vf + ve / k)
w = aud["primary_window"]
for bank, tag, k in (("late", "blate", 48), ("offdiag", "boffdiag", 20)):
    X = dif(tag, k)[:, :, :w].mean(2)
    lab = np.array(aud["families"][bank])
    row = c1["rows"][f"{bank}|{w}"]
    for centre, key in ((False, "pooled"), (True, "centred")):
        v = g(X, lab, centre)
        chk(abs(v - row[key]["G"]) < 1e-9, f"{bank} {key} G {v} vs {row[key]['G']}")
        lo, hi = row[key]["ci_items"]
        chk(lo <= row[key]["G"] <= hi, f"{bank} {key} interval brackets its estimate")
    x = X.mean(1); m = x.mean()
    s = (80 * (x[:80].mean() - m) ** 2 + 80 * (x[80:].mean() - m) ** 2) / 160 / x.var()
    chk(abs(s - row["share"]) < 1e-9, f"{bank} share {s} vs {row['share']}")
chk(abs(prim["delta"] - (prim["v_item_late"] - prim["v_item_offdiag"])) < 1e-12, "primary delta arithmetic")
def vic(X, lab):
    X = X.copy()
    for a, b in ((0, 80), (80, 160)):
        X[a:b] -= X[a:b].mean(0)
    R = np.corrcoef(((X - X.mean(0)) / X.std(0, ddof=1)).T)
    return R[lab[:, None] != lab[None, :]].mean()
for bank, tag, k, key in (("late", "blate", 48, "v_item_late"), ("offdiag", "boffdiag", 20, "v_item_offdiag")):
    v = vic(dif(tag, k)[:, :, :w].mean(2), np.array(aud["families"][bank]))
    chk(abs(v - prim[key]) < 1e-9, f"{key} {v} vs {prim[key]}")
lo, hi = prim["ci"]
rd = "interval above 0" if lo > 0 else ("interval below 0" if hi < 0 else "interval contains 0")
chk(rd == aud["primary"]["reading"], "primary reading follows its interval")
chk(abs(aud["reproduction"]["G_v10"] - 0.836) <= 5e-4, "v10 reproduction")
for wk, r in mde["rows"].items():
    for st in ("d_a", "c_a"):
        q = r[st]
        chk(abs(q["mde_single_families"] - mde["z"] * q["se_items_families"]) < 1e-12, f"MDE arithmetic {wk} {st}")
        chk(abs(q["mde_diff_unpaired_families"] - math.sqrt(2) * q["mde_single_families"]) < 1e-12, f"MDE diff {wk} {st}")
sz = sorted([aud["families"]["late"].count(f) for f in set(aud["families"]["late"])], reverse=True)
chk(sz == [13, 12, 11, 7, 4, 1], f"late family sizes {sz}")
print(f"verify_v14: {n} checks, {len(fails)} failed")
for f in fails: print("  FAIL", f)
sys.exit(1 if fails else 0)
