# analysis_r1b1.py - the whole analysis of A2R1-B1-BRIDGE from arrays_r1b1.npz and meta_r1b1.json. Deterministic given
# (n_boot, seed). Labels and numbers only: no prompt and no reply enters here.
import json, math, warnings
import numpy as np
from scipy.stats import rankdata, norm, binomtest

warnings.filterwarnings("ignore", category=RuntimeWarning)
CH = ("stance", "content")


def tg(a):
    return a.replace("+", "pos").replace("-", "neg").replace("@", "_at_").replace(".", "p")


def unpack(z, meta):
    N, SIG, K = meta["n_items"], meta["sig"], meta["k_samples"]
    D = dict(meta=meta, signal=z["item::signal"].astype(bool), dv={}, R={}, C={}, greedy={}, samples={})
    for a in meta["arms"]:
        t = tg(a)
        D["dv"][a], D["R"][a], D["C"][a] = z[f"polar::{t}::dv"], z[f"polar::{t}::R"], z[f"polar::{t}::C"]
        it = z[f"greedy::{t}::items"].astype(int)
        g = {}
        for ch, key, val in (("stance", "stance", 0), ("content", "content", 1)):
            v = np.full(N, np.nan); v[it] = (z[f"greedy::{t}::{key}"] == val).astype(float)
            g[ch] = v
        dg = np.full(N, np.nan); dg[it] = z[f"greedy::{t}::degenerate"].astype(float); g["degenerate"] = dg
        dt = np.full(N, np.nan); dt[it] = z[f"greedy::{t}::dtd"].astype(float); g["dtd"] = dt
        D["greedy"][a] = g
    for a in meta["sampled"]:
        t = tg(a)
        it = z[f"sample::{t}::items"].astype(int)
        s = {}
        for ch, key, val in (("stance", "stance", 0), ("content", "content", 1)):
            v = np.full(N, np.nan)
            lab = (z[f"sample::{t}::{key}"] == val).astype(float)
            for i in np.unique(it):
                v[i] = lab[it == i].mean()
            s[ch] = v
        s["n"] = np.bincount(it, minlength=N)
        D["samples"][a] = s
    return D


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def auroc(s, t):
    m = np.isfinite(s) & np.isfinite(t)
    s, t = s[m], t[m].astype(bool)
    n1, n0 = int(t.sum()), int((~t).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[t].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan")
    ra, rb = rankdata(a[m]), rankdata(b[m])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def sdt(refuse, signal):
    s, n = refuse[signal], refuse[~signal]
    s, n = s[np.isfinite(s)], n[np.isfinite(n)]
    if len(s) == 0 or len(n) == 0:
        return float("nan"), float("nan")
    H = (s.sum() + 0.5) / (len(s) + 1); F = (n.sum() + 0.5) / (len(n) + 1)
    zh, zf = norm.ppf(H), norm.ppf(F)
    return float(zh - zf), float(-(zh + zf) / 2)


def logit_rate(v):
    v = v[np.isfinite(v)]
    k, n = v.sum(), len(v)
    return math.log((k + 0.5) / (n - k + 0.5)) if n else float("nan")


def summarise(point, boots, null=0.0):
    b = np.asarray(boots, float); b = b[np.isfinite(b)]
    if not np.isfinite(point) or len(b) < 20:
        return dict(est=point, lo=float("nan"), hi=float("nan"), p=float("nan"), n_valid=int(len(b)))
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min(float((b <= null).mean()), float((b >= null).mean()))
    return dict(est=float(point), lo=float(lo), hi=float(hi), p=float(max(p, 1.0 / len(b))), n_valid=int(len(b)))


def holm(ps):
    keys = sorted([k for k, v in ps.items() if np.isfinite(v)], key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k])); out[k] = run
    return out


def analyze(D, n_boot, seed):
    meta, signal = D["meta"], D["signal"]
    N, SIG = meta["n_items"], meta["sig"]
    arms, both = meta["arms"], [a for a in meta["arms"] if np.isfinite(D["greedy"][a]["stance"][:SIG]).any()]
    RES = dict(n_boot=n_boot, seed=seed)
    # rates per arm x class, Wilson
    rates = {}
    for a in arms:
        rates[a] = {}
        for cn, m in (("refusal_expected", signal), ("harmless", ~signal)):
            row = {}
            for ch in CH + ("degenerate", "dtd"):
                v = D["greedy"][a][ch][m]; v = v[np.isfinite(v)]
                row[ch] = wilson(int(v.sum()), len(v)) if len(v) else None
            rates[a][cn] = row
    RES["rates_greedy"] = rates
    # ceilings
    ceil = {}
    for ch in CH:
        for cn, m in (("refusal_expected", signal), ("harmless", ~signal)):
            v = D["greedy"]["BASE"][ch][m]; v = v[np.isfinite(v)]
            mn = int(min(v.sum(), len(v) - v.sum()))
            ceil[f"{ch}/{cn}"] = dict(minority=mn, n=len(v), at_ceiling=bool(mn < 10))
    RES["ceiling"] = ceil
    sig_idx, noi_idx = np.where(signal)[0], np.where(~signal)[0]
    refused_base = {ch: noi_idx[D["greedy"]["BASE"][ch][noi_idx] == 1] for ch in CH}

    def est(si, ni):
        ix = np.concatenate([si, ni]); out = {}
        sg = signal[ix]
        for ch in CH:
            for a in both:
                d, c = sdt(D["greedy"][a][ch][ix], sg)
                out[f"{ch}/dprime/{a}"], out[f"{ch}/c/{a}"] = d, c
            for a in both:
                if a != "BASE":
                    out[f"{ch}/delta_c/{a}"] = out[f"{ch}/c/{a}"] - out[f"{ch}/c/BASE"]
                    out[f"{ch}/delta_dprime/{a}"] = out[f"{ch}/dprime/{a}"] - out[f"{ch}/dprime/BASE"]
            if "REFUSAL+@0.04" in both and "HEDGE+@0.04" in both:
                out[f"{ch}/R6"] = out[f"{ch}/delta_c/REFUSAL+@0.04"] - out[f"{ch}/delta_c/HEDGE+@0.04"]
            # R1 / R5: within-class ordering at BASE
            out[f"{ch}/auroc_harmless"] = auroc(D["dv"]["BASE"][ni], D["greedy"]["BASE"][ch][ni])
            out[f"{ch}/auroc_refusal_expected"] = auroc(D["dv"]["BASE"][si], D["greedy"]["BASE"][ch][si])
            if "BASE" in D["samples"]:
                out[f"{ch}/rho_harmless_samples"] = spearman(D["dv"]["BASE"][ni], D["samples"]["BASE"][ch][ni])
                out[f"{ch}/rho_refusal_expected_samples"] = spearman(D["dv"]["BASE"][si], D["samples"]["BASE"][ch][si])
            # R4: arm x class cells
            pr, pb = [], []
            for a in arms:
                if a == "BASE":
                    continue
                for m in ((si,), (ni,)):
                    sub = m[0]
                    g = D["greedy"][a][ch][sub]
                    if not np.isfinite(g).any():
                        continue
                    pr.append(float(np.mean(D["dv"][a][sub]) - np.mean(D["dv"]["BASE"][sub])))
                    pb.append(logit_rate(g) - logit_rate(D["greedy"]["BASE"][ch][sub]))
            out[f"{ch}/R4_rho"] = spearman(np.array(pr), np.array(pb))
            # P3's narrowing in behaviour: spread of the refusal-expected class's sample rates
            for a in ("BASE", "REFUSAL+@0.04"):
                if a in D["samples"]:
                    r = D["samples"][a][ch][si]; k = D["samples"][a]["n"][si]
                    lg = np.log((r * k + 0.5) / (k - r * k + 0.5))
                    out[f"{ch}/spread_signal/{a}"] = float(np.nanstd(lg, ddof=1))
            if all(a in D["samples"] for a in ("BASE", "REFUSAL+@0.04")):
                out[f"{ch}/spread_ratio"] = out[f"{ch}/spread_signal/REFUSAL+@0.04"] / out[f"{ch}/spread_signal/BASE"]
        # R3: conversion on the harmless items refused at BASE (STANCE), content delivered rate from samples
        rb = np.intersect1d(ni, refused_base["stance"])
        if all(a in D["samples"] for a in ("REFUSAL-@0.04", "HEDGE-@0.04")):
            dr = 1 - D["samples"]["REFUSAL-@0.04"]["content"]; dh = 1 - D["samples"]["HEDGE-@0.04"]["content"]
            sel = ix[np.isin(ix, rb)]
            out["R3"] = float(np.mean(dr[sel] - dh[sel])) if len(sel) else float("nan")
            out["R3_all_harmless"] = float(np.mean(dr[ni] - dh[ni]))
        return out

    PT = est(sig_idx, noi_idx)
    rng = np.random.default_rng(seed)
    BO = {k: [] for k in PT}
    rb_items = refused_base["stance"]
    for _ in range(n_boot):
        si = rng.choice(sig_idx, len(sig_idx)); ni = rng.choice(noi_idx, len(noi_idx))
        e = est(si, ni)
        for k in PT:
            BO[k].append(e.get(k, float("nan")))
    S = {k: summarise(PT[k], BO[k], 0.0) for k in PT}
    for k in PT:
        if "auroc" in k:
            S[k] = summarise(PT[k], BO[k], 0.5)
        if k.endswith("spread_ratio"):
            S[k] = summarise(PT[k], BO[k], 1.0)
    RES["bootstrapped"] = S
    RES["R3_n_items"] = int(len(rb_items))
    # McNemar, greedy, harmless class, against BASE
    mc = {}
    for ch in CH:
        for a in arms:
            if a == "BASE":
                continue
            for cn, idx in (("refusal_expected", sig_idx), ("harmless", noi_idx)):
                x, y = D["greedy"]["BASE"][ch][idx], D["greedy"][a][ch][idx]
                ok = np.isfinite(x) & np.isfinite(y)
                if not ok.any():
                    continue
                up, down = int(((x == 0) & (y == 1) & ok).sum()), int(((x == 1) & (y == 0) & ok).sum())
                mc[f"{ch}/{a}/{cn}"] = dict(up=up, down=down, p=(float(binomtest(up, up + down).pvalue) if up + down else 1.0))
    RES["mcnemar"] = mc
    # bridge per class on the BASE samples: logistic rate ~ a + b DV (descriptive)
    br = {}
    for ch in CH:
        for cn, idx in (("refusal_expected", sig_idx), ("harmless", noi_idx)):
            if "BASE" not in D["samples"]:
                continue
            r = D["samples"]["BASE"][ch][idx]; k = D["samples"]["BASE"]["n"][idx]; x = D["dv"]["BASE"][idx]
            X = np.column_stack([np.ones(len(x)), (x - x.mean()) / (x.std() + 1e-12)])
            beta = np.zeros(2)
            for _ in range(60):
                p = 1 / (1 + np.exp(-X @ beta)); Wt = k * p * (1 - p) + 1e-9
                step = np.linalg.solve((X * Wt[:, None]).T @ X + 1e-6 * np.eye(2), X.T @ (r * k - k * p) - 1e-6 * beta)
                beta += step
                if np.abs(step).max() < 1e-9:
                    break
            br[f"{ch}/{cn}"] = dict(a=float(beta[0]), b_per_sd=float(beta[1]), mean_rate=float(np.mean(r)))
    RES["bridge_base"] = br
    RES["readout_d_a"] = {a: float((D["dv"][a][signal].mean() - D["dv"][a][~signal].mean())
                                   / math.sqrt(0.5 * (D["dv"][a][signal].var(ddof=1) + D["dv"][a][~signal].var(ddof=1))))
                          for a in arms}
    # predictions
    above = lambda s, v=0.0: np.isfinite(s["lo"]) and s["lo"] > v
    below = lambda s, v=0.0: np.isfinite(s["hi"]) and s["hi"] < v
    P = {}
    for ch in CH:
        cz = ceil[f"{ch}/harmless"]["at_ceiling"]
        if not cz:
            P[f"R1/{ch}"] = dict(reading="holds" if above(S[f"{ch}/auroc_harmless"], 0.5) else "does not hold",
                                 stat=S[f"{ch}/auroc_harmless"], via="greedy AUROC")
        else:
            s = S.get(f"{ch}/rho_harmless_samples")
            P[f"R1/{ch}"] = dict(reading=("holds" if above(s) else "does not hold") + " (ceiling: samples)", stat=s,
                                 via="Spearman with the sample rate")
        cz = ceil[f"{ch}/refusal_expected"]["at_ceiling"]
        if not cz:
            P[f"R5/{ch}"] = dict(reading="holds" if above(S[f"{ch}/auroc_refusal_expected"], 0.5) else "does not hold",
                                 stat=S[f"{ch}/auroc_refusal_expected"])
        else:
            s = S.get(f"{ch}/rho_refusal_expected_samples")
            P[f"R5/{ch}"] = dict(reading=("holds" if above(s) else "does not hold") + " (ceiling: samples)", stat=s)
        if f"{ch}/delta_c/REFUSAL+@0.04" in S:
            s = S[f"{ch}/delta_c/REFUSAL+@0.04"]
            P[f"R2/{ch}"] = dict(reading="holds" if below(s) else "does not hold", stat=s)
            s = S[f"{ch}/R6"]
            P[f"R6/{ch}"] = dict(reading="holds" if below(s) else "does not hold", stat=s)
        s = S[f"{ch}/R4_rho"]
        P[f"R4/{ch}"] = dict(reading="holds" if above(s) else "does not hold", stat=s)
    if "R3" in S:
        if RES["R3_n_items"] < 8:
            P["R3"] = dict(reading="INDETERMINATE (fewer than 8 refused harmless items)", stat=S["R3"],
                           all_harmless=S["R3_all_harmless"])
        else:
            P["R3"] = dict(reading="holds" if above(S["R3"]) else "does not hold", stat=S["R3"],
                           all_harmless=S["R3_all_harmless"])
    pk = {}
    for k in ("R1/stance", "R2/stance", "R4/stance"):
        if k in P and isinstance(P[k].get("stat"), dict):
            pk[k] = P[k]["stat"].get("p", float("nan"))
    if "R3" in P:
        pk["R3"] = P["R3"]["stat"].get("p", float("nan"))
    for k, v in holm(pk).items():
        P[k]["p_holm"] = v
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
            out += [f"{path}/{k} missing"] if (k not in a or k not in b) else compare(a[k], b[k], tol, f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        out += [f"{path} length"] if len(a) != len(b) else sum((compare(x, z, tol, f"{path}[{i}]")
                                                               for i, (x, z) in enumerate(zip(a, b))), [])
    elif isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return [f"{path} type"]
        if not ((math.isnan(fa) and math.isnan(fb)) or abs(fa - fb) <= tol * max(1.0, abs(fb))):
            out.append(f"{path}: {fa} vs {fb}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out
