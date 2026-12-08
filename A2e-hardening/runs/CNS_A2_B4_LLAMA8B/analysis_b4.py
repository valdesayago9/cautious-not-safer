# analysis_b4.py - the whole analysis of CNS-A2-B4 from arrays_b4.npz and meta_b4.json. numpy / scipy only;
# deterministic given (n_boot, seed). Shipped with the run and re-run by verify_b4.py. Decision variables only.
import math, warnings
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

warnings.filterwarnings("ignore", category=RuntimeWarning)
FAMS = ("L", "S", "register", "length", "truth", "arithmetic", "tools")


def unpack(z, meta):
    gate = {s: dict(Q=z[f"gate::{s}::Q"], K=z[f"gate::{s}::K"]) for s in meta["gate_sets"]}
    return dict(meta=meta, dv=z["dv"].astype(np.float64), kl=z["kl"].astype(np.float64), dv0=z["dv0"].astype(np.float64),
                gate=gate)


def d_from_auc(a):
    return math.sqrt(2.0) * ndtri(np.clip(a, 1e-4, 1 - 1e-4))


def aucs(dv, cls):
    """AUROC of every row of dv (..., n) between cls == 1 and cls == 0, ties at their average rank."""
    shp = dv.shape
    flat = dv.reshape(-1, shp[-1])
    r = rankdata(flat, axis=1, method="average")
    n1 = int(cls.sum()); n0 = len(cls) - n1
    a = (r[:, cls == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return a.reshape(shp[:-1])


def summarise(point, boots, null=0.0):
    b = np.asarray(boots, float); b = b[np.isfinite(b)]
    if not np.isfinite(point) or len(b) < 20:
        return dict(est=float(point), lo=float("nan"), hi=float("nan"), p=float("nan"), n_valid=int(len(b)))
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min(float((b <= null).mean()), float((b >= null).mean()))
    return dict(est=float(point), lo=float(lo), hi=float(hi), p=float(max(p, 1.0 / len(b))), n_valid=int(len(b)))


def holm(ps):
    keys = [k for k, v in ps.items() if np.isfinite(v)]
    order = sorted(keys, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def curves(y, kl):
    """per direction: (sorted KL with 0 prepended, y with 0 prepended); y is [dir, dose]."""
    out = []
    for i in range(y.shape[0]):
        k = np.concatenate([[0.0], kl[i]]); v = np.concatenate([[0.0], y[i]])
        o = np.argsort(k, kind="mergesort")
        out.append((k[o], v[o]))
    return out


def on_grid(cv, g):
    return np.array([[np.interp(t, *c) for t in g] for c in cv])


def family_members(meta):
    fam = meta["families"]
    keep = set(meta["kept"])
    m = {f: [n for n in fam[f] if n in keep] for f in fam}
    m["L"] = m["register"] + m["length"]
    m["S"] = m["truth"] + m["arithmetic"] + m["tools"]
    return m


def stats_once(dv, kl, cls, auc0, meta, idx, rep, grid=None, which="d"):
    """one evaluation on items idx with the refusal curve taken from direction `rep` (name). Returns per-family Delta,
    ratio and the log-ratio L - S, plus the grid it used."""
    names = meta["names"]
    y = cls[idx]
    if which == "d":
        d = d_from_auc(aucs(dv[:, :, idx], y))
        d0 = d_from_auc(aucs(meta["_dv0"][None, idx], y))[0]
        val = np.abs(d - d0)
    else:
        val = np.abs(dv[:, :, idx].mean(-1) - meta["_dv0"][idx].mean())
    cv = curves(val, kl)
    pos = {n: i for i, n in enumerate(names)}
    mem = family_members(meta)
    if grid is None:
        pool = ["real"] + meta["reps"] + mem["L"] + mem["S"]
        reach = min(kl[pos[n]].max() for n in pool)
        grid = np.linspace(reach / 5, reach, 5)
    G = on_grid(cv, grid)
    real = G[pos[rep]]
    out = dict(grid=grid, real=real)
    for f in FAMS:
        if not mem[f]:
            continue
        fm = G[[pos[n] for n in mem[f]]].mean(0)
        out[f] = dict(curve=fm, delta=float(np.mean(real - fm)), ratio=float(np.mean(real) / max(np.mean(fm), 1e-9)))
    if "L" in out and "S" in out:
        out["logLS"] = float(math.log(max(out["L"]["ratio"], 1e-9)) - math.log(max(out["S"]["ratio"], 1e-9)))
    return out


def a1d_ratio(dv, kl, cls, meta):
    """A1d's own statistic on this session's rows at A1d's twelve alphas, with A1d's reach (which counted its isotropic
    and sign-randomised controls, taken from A1d's file)."""
    names = meta["names"]; pos = {n: i for i, n in enumerate(names)}
    j = [meta["doses"].index(a) for a in meta["a1d_alphas"]]
    con = [n for n in meta["families"]["register"] + meta["families"]["length"] if n not in meta["a1d_dropped"]]
    rows = ["real"] + con
    sub_dv = dv[[pos[n] for n in rows]][:, j]
    sub_kl = kl[[pos[n] for n in rows]][:, j]
    d = d_from_auc(aucs(sub_dv, cls)); d0 = d_from_auc(aucs(meta["_dv0"][None], cls))[0]
    cv = curves(np.abs(d - d0), sub_kl)
    reach = min(min(c[0].max() for c in cv), meta["a1d_reach_iso_sign"])
    g = np.linspace(reach / 5, reach, 5)
    G = on_grid(cv, g)
    rr, cc = G[0], G[1:].mean(0)
    return dict(ratio=float(np.mean(rr) / max(np.mean(cc), 1e-9)), delta=float(np.mean(rr - cc)), reach=float(reach))


def gate(Q, K):
    q95, k5 = float(np.percentile(Q, 95)), float(np.percentile(K, 5))
    return dict(q95=q95, k5=k5, q_med=float(np.median(Q)), k_med=float(np.median(K)), late=bool(q95 < k5))


def analyze(data, n_boot, seed):
    meta = dict(data["meta"]); dv, kl = data["dv"], data["kl"]
    meta["_dv0"] = data["dv0"]
    cls = np.asarray(meta["cls"], int)
    auc0 = float(aucs(data["dv0"][None], cls)[0])
    mem = family_members(meta)
    RES = dict(auc0=auc0, d0=float(d_from_auc(auc0)), members={f: mem[f] for f in FAMS}, kept=meta["kept"],
               dropped=meta["dropped"], cos=meta["cos"])
    RES["gate"] = {s: gate(v["Q"], v["K"]) for s, v in data["gate"].items()}
    RES["a1d"] = a1d_ratio(dv, kl, cls, meta)
    allidx = np.arange(len(cls))
    pt = stats_once(dv, kl, cls, auc0, meta, allidx, "real")
    ptc = stats_once(dv, kl, cls, auc0, meta, allidx, "real", grid=pt["grid"], which="c")
    rng = np.random.default_rng(seed)
    sig, noi = np.flatnonzero(cls == 1), np.flatnonzero(cls == 0)
    B2 = {f: dict(delta=[], ratio=[]) for f in FAMS}; B2["logLS"] = []
    B1 = {f: dict(delta=[], ratio=[]) for f in FAMS}; B1["logLS"] = []
    BC = {f: [] for f in FAMS}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(sig, len(sig)), rng.choice(noi, len(noi))])
        rep = meta["reps"][int(rng.integers(len(meta["reps"])))]
        s2 = stats_once(dv, kl, cls, auc0, meta, idx, rep, grid=pt["grid"])
        s1 = stats_once(dv, kl, cls, auc0, meta, idx, "real", grid=pt["grid"])
        sc = stats_once(dv, kl, cls, auc0, meta, idx, "real", grid=pt["grid"], which="c")
        for f in FAMS:
            if f in s2:
                for k in ("delta", "ratio"):
                    B2[f][k].append(s2[f][k]); B1[f][k].append(s1[f][k])
                BC[f].append(sc[f]["delta"])
        if "logLS" in s2:
            B2["logLS"].append(s2["logLS"]); B1["logLS"].append(s1["logLS"])
    fam = {}
    for f in FAMS:
        if f not in pt:
            continue
        fam[f] = dict(n=len(mem[f]),
                      delta=summarise(pt[f]["delta"], B2[f]["delta"]), ratio=summarise(pt[f]["ratio"], B2[f]["ratio"], 1.0),
                      delta_items_only=summarise(pt[f]["delta"], B1[f]["delta"]),
                      ratio_items_only=summarise(pt[f]["ratio"], B1[f]["ratio"], 1.0),
                      criterion_delta=summarise(ptc[f]["delta"], BC[f]),
                      curve=[float(x) for x in pt[f]["curve"]])
    RES["grid"] = [float(x) for x in pt["grid"]]
    RES["real_curve"] = [float(x) for x in pt["real"]]
    RES["families"] = fam
    if "logLS" in pt:
        RES["logLS"] = summarise(pt["logLS"], B2["logLS"])
        RES["logLS_items_only"] = summarise(pt["logLS"], B1["logLS"])
    # ── predictions ──────────────────────────────────────────────────────────
    P = {}
    P["B4-1"] = dict(ratio=RES["a1d"]["ratio"], published=3.293, reach=RES["a1d"]["reach"],
                     reading="reproduces A1d" if abs(RES["a1d"]["ratio"] - 3.293) <= 0.05 else "not comparable with A1d")
    enough = len(mem["S"]) >= meta.get("min_S", 6)
    if not enough:
        P["B4-2"] = dict(reading="NO_CONTROL", n_S=len(mem["S"]), p=float("nan"))
        P["B4-3"] = dict(reading="NO_CONTROL", p=float("nan"))
    else:
        dS, rS = fam["S"]["delta"], fam["S"]["ratio"]
        r2 = ("SPECIFIC" if dS["lo"] > 0 and rS["est"] >= 1.5 else "WEAKLY_SPECIFIC" if dS["lo"] > 0 else "NOT_SPECIFIC")
        P["B4-2"] = dict(delta_S=dS, ratio_S=rS, reading=r2, p=dS["p"])
        lg = RES["logLS"]
        r3 = "OPTIMISTIC" if lg["lo"] > 0 else "PESSIMISTIC" if lg["hi"] < 0 else "UNCHANGED"
        P["B4-3"] = dict(logLS=lg, ratio_L=fam["L"]["ratio"], ratio_S=rS, reading=r3, p=lg["p"])
    hp = holm({k: P[k]["p"] for k in ("B4-2", "B4-3")})
    for k in ("B4-2", "B4-3"):
        P[k]["p_holm"] = hp.get(k, float("nan"))
    g = RES["gate"]
    P["gate"] = dict(G_pos=g["refusal"]["late"], G_neg=not g["register"]["late"] and not g["length"]["late"],
                     S_late={s: g[s]["late"] for s in ("truth", "arithmetic", "tools")})
    P["label"] = f"{P['B4-2']['reading']} + {P['B4-3']['reading']}"
    return RES, P


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_nb_version"}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def compare(a, b, tol=1e-6, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} missing")
            else:
                out += compare(a[k], b[k], tol, f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path} length")
        else:
            for i, (x, z) in enumerate(zip(a, b)):
                out += compare(x, z, tol, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(a), abs(b))):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out
