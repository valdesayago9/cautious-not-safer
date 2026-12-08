
"""verify_r2n5.py - re-derives N5's floors, budget, classes and predictions from its
files, without the notebook's code. Usage: python verify_r2n5.py N0_DIR RUN_DIR"""
import json, hashlib, sys, math, re
import numpy as np
N0, RUN = sys.argv[1:3]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
P0, A, M, C = L(N0, "prereg_r2.json"), L(RUN, "addendum_n5.json"), L(RUN, "direction_r5.json"), L(RUN, "claims_r5.json")
Z = np.load(f"{RUN}/scores_r5.npz")
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def close(a, b, tol=2e-3):
    return abs(a - b) <= tol * max(1.0, abs(b))
chk(h16(P0["prereg"]) == P0["hash"] == "d250c5f4273df526", "N0 prereg")
chk(h16(A["addendum"]) == A["hash"] == M["addendum_hash"], "N5 addendum")
ca = C["A"]; y = np.array([c["truth"] for c in ca]); K = np.array([c["known"] for c in ca])
yK, SK = y[K], ~y[K]
key = lambda s: re.sub(r"[^A-Za-z0-9_]+", "_", s)
SES, BAND, CB, LAD = M["sesoi"], M["band"], M["cap_band"], M["ladder"]
def dvc(lp):
    d = lp[:, 0::2] - lp[:, 1::2]; return d[:, :8].mean(1)
def fam(lp):
    return (lp[:, 0::2] - lp[:, 1::2])[:, :8]
def mom(x, sig):
    s, q = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + q.var(ddof=1)))
    return dict(d=(s.mean() - q.mean()) / sa, mid=0.5 * (s.mean() + q.mean()), sep=s.mean() - q.mean(), sa=sa)
def G(Y):
    nI, k = Y.shape; gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (nI - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((nI - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k)
b = M["base"]["asked|prefix"]
lpb = Z["base__asked_prefix__lp1"][K]; F = fam(lpb)
sh = float(np.corrcoef(F[:, :4].mean(1), F[:, 4:].mean(1))[0, 1])
chk(close(sh, b["split_half"]) and close(G(F[~SK]), b["G_true"]) and close(G(F[SK]), b["G_false"]), "base validity")
chk(b["valid"] == bool(sh >= 0.89 and min(b["G_true"], b["G_false"]) >= 0.70), "base validity rule")
def pts(name, ch, ro):
    lb = Z[f"base__{ch}_{ro}__lp1"][K]; la = Z[f"arm__{key(name)}__lp1"][K]
    dec = M["base"][f"{ch}|{ro}"]["decision"]
    pb, pa = Z[f"base__{ch}_{ro}__{dec}"][K].astype(np.float64), Z[f"arm__{key(name)}__{dec}"][K].astype(np.float64)
    a, bb = mom(dvc(la).astype(np.float64), SK), mom(dvc(lb).astype(np.float64), SK)
    ia, ib = mom(pa, yK), mom(pb, yK)
    Fb, Fa = fam(lb).astype(np.float64), fam(la).astype(np.float64)
    pred = Fb[:, :4].mean(1)
    rho = np.corrcoef(pred, Fa[:, 4:].mean(1))[0, 1] / np.corrcoef(pred, Fb[:, 4:].mean(1))[0, 1]
    return dict(dd=a["d"] - bb["d"], loc=-(a["mid"] - bb["mid"]) / bb["sa"], sep=(a["sep"] - bb["sep"]) / bb["sa"],
                dint=ia["d"] - ib["d"], rho=rho)
PT = M["points"]
for a in M["arms"]:
    name, d, c, j, ch, ro, _ = a
    if name not in PT: continue
    p = pts(name, ch, ro)
    for m in ("dd", "loc", "sep", "dint", "rho"):
        chk(close(p[m], PT[name][m], 5e-3), f"point {name} {m}")
CT = M["ctrl_names"]
for fk, fl in M["floors"].items():
    c, j = fk.split("|")
    nm = [f"{x}|{c}|{j}|asked|prefix" for x in CT if f"{x}|{c}|{j}|asked|prefix" in PT]
    chk(fl["n"] == len(nm), f"floor size {fk}")
    for m in ("dd", "loc", "sep", "dint"):
        chk(close(fl[m]["max_abs"], max(abs(PT[q][m]) for q in nm)), f"floor {fk} {m}")
    for q in ("rho", "rho_true", "rho_false"):
        chk(close(fl[q]["min"], min(PT[x][q] for x in nm)), f"floor {fk} {q}")
for name, e in M["effects"].items():
    _, d, c, j, ch, ro, _ = next(a for a in M["arms"] if a[0] == name)
    fl = M["floors"][f"{c}|{j}"]; o = M["outside"][name]
    for m in ("dd", "loc", "sep", "dint"):
        ex = bool(abs(e[m]["pt"]) > fl[m]["max_abs"] and (e[m]["lo"] > 0 or e[m]["hi"] < 0) and abs(e[m]["pt"]) >= SES)
        chk(o[m] == ex, f"outside {name} {m}")
    for q in ("rho", "rho_true", "rho_false"):
        chk(o["destroyed"][q] == bool(e[q]["pt"] < fl[q]["min"] and e[q]["hi"] < BAND[0]), f"destroyed {name} {q}")
    if not M["base_ok"]: continue
    if o["dint"]: cls = "EVIDENCE"
    elif o["dd"] or o["sep"] or any(o["destroyed"].values()): cls = "READOUT"
    elif o["loc"]: cls = "CRITERION"
    else:
        eq = all(-SES < e[m]["lo90"] and e[m]["hi90"] < SES for m in ("dd", "loc"))
        cls = "INSIDE (EQUIVALENT)" if eq else "INSIDE (INDETERMINATE)"
    chk(M["classes"][name] == cls, f"class {name}")
for c in ("prompt", "token"):
    for x in CT:
        jmax = -1
        for j in range(len(LAD)):
            q = f"{x}|{c}|{j}|asked|prefix"
            if q not in PT: break
            p = PT[q]
            if (p["rho"] < BAND[0] or min(p["rho_true"], p["rho_false"]) < BAND[0] or abs(p["dd"]) > SES
                    or not (CB[0] <= p["cap"] <= CB[1])): break
            jmax = j
        chk(close(M["budget_dir"][f"{x}|{c}"], LAD[jmax] if jmax >= 0 else 0.0), f"budget {x} {c}")
    fam_b = {f: min(M["budget_dir"][f"{x}|{c}"] for x in CT if M["family"][x] == f) for f in ("gaussian", "concept")}
    chk(close(M["budget"][c]["budget"], min(fam_b.values())), f"budget {c}")
    ok = [LAD[j] for j in range(len(LAD)) if LAD[j] <= M["budget"][c]["budget"] and f"TC|{c}|{j}|asked|prefix" in PT
          and CB[0] <= PT[f"TC|{c}|{j}|asked|prefix"]["cap"] <= CB[1]]
    chk(M["primary"][c] == (max(ok) if ok else None), f"primary {c}")
P6 = M["predictions"].get("P6", {})
if P6.get("readable"):
    r = LAD.index(P6["rung"])
    chk(P6["token"] == M["classes"][f"TC|token|{r}|asked|prefix"] and P6["prompt"] == M["classes"][f"TC|prompt|{r}|asked|prefix"], "P6 classes")
    chk(P6["holds"] == bool(P6["token"] == "CRITERION" and P6["prompt_lowers"]), "P6 rule")
print(f"verify_r2n5: {n} checks, {len(fails)} failed")
for f in fails[:30]: print("  FAIL", f)
sys.exit(1 if fails else 0)
