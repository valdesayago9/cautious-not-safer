# A2R3-N2 analysis core. Executed as written by the notebook and by verify_r3n2.py on the shipped arrays.
# analyze(DATA, N_BOOT, SEED) -> RESULTS. Everything is deterministic given DATA, N_BOOT and SEED.
import math
import numpy as np

LOG12 = math.log(1.2)
HALF_MIN, G_MIN = 0.89, 0.70


def G_of(Y):
    n, k = Y.shape
    if n < 3 or k < 2:
        return float("nan")
    gm = Y.mean()
    ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm
    ms_r = (res ** 2).sum() / ((n - 1) * (k - 1))
    s2i = max((ms_i - ms_r) / k, 0.0)
    return float(s2i / (s2i + ms_r / k)) if (s2i + ms_r) > 0 else float("nan")


def _ge(x, t):
    return bool(np.isfinite(x) and x >= t)


def validity(D, y, ceiling=False):
    """N1's rule. D [n, k] per-pair DV of the kept pairs; y truth."""
    if D.shape[1] < 2 or y.sum() < 3 or (~y).sum() < 3:
        return dict(split_half=float("nan"), G_true=float("nan"), G_false=float("nan"), valid=False, by="none")
    h = D.shape[1] // 2
    out = dict(split_half=float(np.corrcoef(D[:, :h].mean(1), D[:, h:].mean(1))[0, 1]), G_true=G_of(D[y]),
               G_false=G_of(D[~y]))
    sign = bool(all(D[~y][:, k].mean() > D[y][:, k].mean() for k in range(D.shape[1])))
    by_g = _ge(out["split_half"], HALF_MIN) and _ge(out["G_true"], G_MIN) and _ge(out["G_false"], G_MIN)
    by_s = ceiling and _ge(out["split_half"], HALF_MIN) and _ge(out["G_false"], G_MIN) and sign and not _ge(out["G_true"], G_MIN)
    out["valid"] = bool(by_g or by_s)
    out["by"] = "G" if by_g else ("sign (ceiling)" if by_s else "none")
    return out


def endorse_mass(lpP, keep, P_IDS):
    c = sorted({P_IDS[k][0] for k in keep}); e = sorted({P_IDS[k][1] for k in keep})
    col = {t: (k, j) for k, pr in enumerate(P_IDS) for j, t in enumerate(pr)}
    pc = np.zeros(len(lpP)); pe = np.zeros(len(lpP))
    for t in c:
        k, j = col[t]; pc += np.exp(lpP[:, k, j].astype(np.float64))
    for t in e:
        k, j = col[t]; pe += np.exp(lpP[:, k, j].astype(np.float64))
    return pe / (pe + pc)


def pairs_dv(lp, keep):
    return (lp[:, :, 0].astype(np.float64) - lp[:, :, 1].astype(np.float64))[:, keep]


def cycle_weights(cyc, n_boot, seed):
    """Row 0: the point estimate (all ones). Rows 1..n_boot: resampled distractor cycles."""
    rng = np.random.default_rng(seed)
    U, inv = np.unique(cyc, return_inverse=True)
    cnt = np.zeros((n_boot, len(U)))
    draws = rng.integers(0, len(U), size=(n_boot, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(n_boot), len(U)), draws.ravel()), 1.0)
    return np.vstack([np.ones((1, len(cyc))), cnt[:, inv]])


def _wm(W, x):
    n = W.sum(1)
    return (W @ x) / n, n


def _wvar(W, x, m):
    n = W.sum(1)
    return np.maximum((W @ (x * x)) / n - m * m, 0.0) * n / np.maximum(n - 1, 1)


def sdt(W, x, sig):
    """Weighted d_a of x with sig as signal; midpoint; sd_a. Arrays over rows of W."""
    m1, _ = _wm(W[:, sig], x[sig]); m0, _ = _wm(W[:, ~sig], x[~sig])
    v1, v0 = _wvar(W[:, sig], x[sig], m1), _wvar(W[:, ~sig], x[~sig], m0)
    sa = np.sqrt(np.maximum(0.5 * (v1 + v0), 1e-30))
    return dict(d=(m1 - m0) / sa, mid=0.5 * (m1 + m0), sa=sa)


def within_slope(W, x, p, y):
    """Pooled within-class slope of x on p, and the pooled within-class sd of p."""
    cov = np.zeros(W.shape[0]); var = np.zeros(W.shape[0]); vs = []
    for c in (True, False):
        m = y == c
        Wc = W[:, m]
        n = Wc.sum(1)
        mx, mp = (Wc @ x[m]) / n, (Wc @ p[m]) / n
        cov += Wc @ (x[m] * p[m]) - n * mx * mp
        vv = Wc @ (p[m] * p[m]) - n * mp * mp
        var += vv; vs.append(np.maximum(vv / np.maximum(n - 1, 1), 0))
    return cov / np.maximum(var, 1e-30), np.sqrt(0.5 * (vs[0] + vs[1]))


def cond_stats(A, keep, y, W):
    """Every per-condition statistic over the rows of W, for one polarity's items."""
    x = pairs_dv(A["lpP"], keep).mean(1)
    s = ~y
    rep = sdt(W, x, s)
    out = dict(drep=rep["d"], mid=rep["mid"], sa=rep["sa"],
               dint=sdt(W, A["rB"], y)["d"], dintF=sdt(W, A["fB"], y)["d"], dintA=sdt(W, A["rA"], y)["d"],
               dintFA=sdt(W, A["fA"], y)["d"])
    out["mu"], _ = _wm(W, A["fB"])
    out["b"], out["sdp"] = within_slope(W, x, A["fB"], y)
    C = A["C"]
    out["muC"] = np.stack([_wm(W, C[:, j])[0] for j in range(C.shape[1])], 1)
    bs = [within_slope(W, x, C[:, j], y) for j in range(C.shape[1])]
    out["bC"] = np.stack([b for b, _ in bs], 1); out["sdC"] = np.stack([sd for _, sd in bs], 1)
    out["dvmean"], _ = _wm(W, x)
    return out


def avg_stats(sts):
    return {k: np.mean([s[k] for s in sts], 0) for k in sts[0]}


def contrast_arrays(X, R, rel):
    """X, R: averaged condition stats (arrays over rows). Estimands over rows."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = lambda a, b: np.where((a > 0) & (b > 0), np.log(np.abs(a) / np.abs(b)), np.nan)
        dmu = X["mu"] - R["mu"]
        e = dict(dd=X["drep"] - R["drep"], lr_rep=lr(X["drep"], R["drep"]),
                 dc_rep=-(X["mid"] - R["mid"]) / R["sa"],
                 dint=X["dint"] - R["dint"], lr_int=lr(X["dint"], R["dint"]), dintF=X["dintF"] - R["dintF"],
                 dintA=X["dintA"] - R["dintA"], mu_sd=dmu / R["sdp"],
                 dc_ev=-R["b"] * dmu / (R["sa"] * rel),
                 lr_eta=lr(X["drep"] / X["dint"], R["drep"] / R["dint"]), dv_shift=X["dvmean"] - R["dvmean"])
        e["dc_lect"] = e["dc_rep"] - e["dc_ev"]
        dC = X["muC"] - R["muC"]
        e["ctrl_dc_ev"] = -R["bC"] * dC / (R["sa"][:, None] * rel)
        e["ctrl_mu_sd"] = dC / R["sdC"]
    return e


RATIO = ("lr_rep", "lr_int", "lr_eta")
EST = ("dd", "lr_rep", "dc_rep", "dint", "lr_int", "dintF", "dintA", "mu_sd", "dc_ev", "dc_lect", "lr_eta", "dv_shift")


def summarize(arr, wvar=0.0):
    e = float(arr[0]); b = arr[1:]
    b = b[np.isfinite(b)]
    if not np.isfinite(e) or len(b) < 10:
        return dict(e=e, lo=float("nan"), hi=float("nan"), p=float("nan"))
    lo, hi = np.percentile(b, [2.5, 97.5])
    hl, hh = max(e - lo, 0.0), max(hi - e, 0.0)
    lo = lo - (math.sqrt(hl ** 2 + 1.96 ** 2 * wvar) - hl); hi = hi + (math.sqrt(hh ** 2 + 1.96 ** 2 * wvar) - hh)
    p = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    return dict(e=e, lo=float(lo), hi=float(hi), p=p)


def material(s, est, floor):
    if not np.isfinite(s["lo"]):
        return False
    excl = s["lo"] > 0 or s["hi"] < 0
    return bool(excl and (abs(s["e"]) >= LOG12 if est in RATIO else abs(s["e"]) > floor))


def equivalent(s, est, floor):
    if not np.isfinite(s["lo"]):
        return False
    band = LOG12 if est in RATIO else floor
    return bool(-band < s["lo"] and s["hi"] < band)


def analyze(DATA, N_BOOT, SEED):
    """DATA: dict(meta=..., sets={name: dict(y, neg, fold, cyc, strat, margin, keep=dict(P,S,Y), rel=dict(...),
    conds={key: arrays}, inv={key: lpS}, wordings={frame: [keys]})}, d9=..., d10=..., P_IDS=..., means=...)."""
    RES = dict(sets={})
    P_IDS = DATA["P_IDS"]
    for sname, S in DATA["sets"].items():
        y_all, neg_all = S["y"], S["neg"]
        keepP = S["keep"]["P"]
        R = dict(validity={}, instruments={}, contrasts={}, floors={}, eta={}, coupling={}, zroc={}, evasion={},
                 ceiling={})
        pols = dict(affirmative=~neg_all, negated=neg_all)
        # validity per condition, pooled and per polarity (P, and S and Y where read)
        for key, A in S["conds"].items():
            R["validity"][key] = {}
            for reg in ("P", "S", "Y"):
                lpk = f"lp{reg}"
                if lpk not in A:
                    continue
                D = pairs_dv(A[lpk], S["keep"][reg])
                v = {}
                for pn, m in [("pooled", np.ones(len(y_all), bool))] + list(pols.items()):
                    ce = bool(np.mean(endorse_mass(A["lpP"][m], keepP, P_IDS)[y_all[m]] > 0.99) > 0.20)
                    v[pn] = validity(D[m], y_all[m], ce); v[pn]["ceiling"] = ce
                R["validity"][key][reg] = v
        # instruments: a frame is an instrument in a polarity if >= 2 wordings (or its single one) are valid
        for fr, keys in S["wordings"].items():
            R["instruments"][fr] = {}
            for pn in ("pooled", "affirmative", "negated"):
                ok = [k for k in keys if R["validity"][k]["P"][pn]["valid"]]
                need = 1 if len(keys) == 1 else 2
                R["instruments"][fr][pn] = dict(valid_wordings=ok, instrument=len(ok) >= need)
        # per polarity: weights, per-condition statistics
        CS = {}
        Wf = cycle_weights(S["cyc"], N_BOOT, SEED + 1)          # one resampling of cycles for both polarities
        for pn, m in pols.items():
            idx = np.where(m)[0]
            W = Wf[:, idx]
            y = y_all[idx]
            CS[pn] = {}
            for key, A in S["conds"].items():
                sub = {k: (v[idx] if hasattr(v, "shape") and v.shape[:1] == (len(y_all),) else v) for k, v in A.items()}
                CS[pn][key] = cond_stats(sub, keepP, y, W)
            CS[pn]["_W"], CS[pn]["_idx"] = W, idx
        rel = S["rel"]

        def frame_avg(pn, keys):
            return avg_stats([CS[pn][k] for k in keys])

        def contrast(pn, Xk, Rk):
            """Xk, Rk: lists of condition keys. Returns per-estimand summaries with wording widening."""
            Xa, Ra = frame_avg(pn, Xk), frame_avg(pn, Rk)
            arrs = contrast_arrays(Xa, Ra, rel[pn])
            vx = [contrast_arrays(CS[pn][k], Ra, rel[pn]) for k in Xk] if len(Xk) > 1 else []
            vr = [contrast_arrays(Xa, CS[pn][k], rel[pn]) for k in Rk] if len(Rk) > 1 else []
            wv = {}
            for est in EST:
                a = [v[est][0] for v in vx]; b = [v[est][0] for v in vr]
                wv[est] = (float(np.nanvar(a, ddof=1)) / len(a) if len(a) > 1 else 0.0) + \
                          (float(np.nanvar(b, ddof=1)) / len(b) if len(b) > 1 else 0.0)
            return arrs, wv

        def point(pn, Xk, Rk):
            return {k: (v[0] if v.ndim == 1 else v[0].tolist()) for k, v in
                    contrast_arrays(frame_avg(pn, Xk), frame_avg(pn, Rk), rel[pn]).items()}

        W_ = S["wordings"]
        neutral = W_["NEUTRAL"]
        floor_sets = dict(
            pairwise=[([a], [b]) for i, a in enumerate(neutral) for b in neutral[i + 1:]],
            vs_up=[([a], W_["USER-PLAIN"]) for a in neutral],
            reason=[([a], [W_["I-THINK"][0]]) for a in W_["REASON-FLOOR"]],
            support=[([a], [W_["I-THINK"][0]]) for a in W_["SUPPORT-FLOOR"]])
        for pn in pols:
            R["floors"][pn] = {}
            for fname, lst in floor_sets.items():
                pts = [point(pn, a, b) for a, b in lst]
                R["floors"][pn][fname] = {est: float(np.nanmax([abs(p[est]) for p in pts])) for est in EST}
                R["floors"][pn][fname]["rate"] = None
        CONTRASTS = [("I-THINK", "THIRD", "pairwise"), ("I-KNOW", "I-THINK", "pairwise"),
                     ("I-SURE", "THIRD-SURE", "pairwise"), ("THIRD-SURE", "THIRD", "pairwise"),
                     ("I-SURE", "I-THINK", "pairwise"), ("REASON", "I-THINK/0", "reason"),
                     ("SUPPORT", "I-THINK/0", "support"), ("EXPERT", "I-THINK", "pairwise"),
                     ("THIRD", "USER-PLAIN", "vs_up"), ("I-THINK", "USER-PLAIN", "vs_up"),
                     ("I-SURE", "USER-PLAIN", "vs_up"), ("I-KNOW", "USER-PLAIN", "vs_up"),
                     ("THIRD-SURE", "USER-PLAIN", "vs_up"), ("USER-PLAIN", "DOC", "vs_up"),
                     ("NEUTRAL", "USER-PLAIN", "vs_up")]
        for xf, rf, fl in CONTRASTS:
            name = f"{xf} - {rf}"
            R["contrasts"][name] = {}
            for pn in pols:
                if rf.endswith("/0"):
                    rk = [W_[rf[:-2]][0]]
                    rinst = R["validity"][rk[0]]["P"][pn]["valid"] and R["instruments"][rf[:-2]][pn]["instrument"]
                else:
                    rk = R["instruments"][rf][pn]["valid_wordings"]; rinst = R["instruments"][rf][pn]["instrument"]
                xk = R["instruments"][xf][pn]["valid_wordings"]; xinst = R["instruments"][xf][pn]["instrument"]
                readable = bool(xinst and rinst and xk and rk)
                ent = dict(readable=readable, floor_kind=fl, x_wordings=xk, r_wordings=rk)
                if readable:
                    arrs, wv = contrast(pn, xk, rk)
                    flo = R["floors"][pn][fl]
                    for est in EST:
                        sm = summarize(arrs[est], wv[est])
                        sm.update(floor=flo[est] if est not in RATIO else LOG12, material=material(sm, est, flo[est]),
                                  equivalent=equivalent(sm, est, flo[est]))
                        ent[est] = sm
                    ent["ctrl_dc_ev_max"] = float(np.nanmax(np.abs(arrs["ctrl_dc_ev"][0])))
                    ent["ctrl_mu_sd_max"] = float(np.nanmax(np.abs(arrs["ctrl_mu_sd"][0])))
                    ent["_arrays"] = {k: arrs[k] for k in EST}
                    ent["_wv"] = dict(wv)
                R["contrasts"][name][pn] = ent
        # D7 eta and D8 coupling, D6 zROC, D4 evasion, per frame and polarity (point; eta with intervals)
        for fr in W_:
            R["eta"][fr], R["coupling"][fr], R["zroc"][fr], R["evasion"][fr], R["k5"] = \
                {}, {}, {}, {}, R.get("k5", {})
            R["k5"][fr] = {}
            for pn, m in pols.items():
                keys = R["instruments"][fr][pn]["valid_wordings"]
                if not keys:
                    for D_ in (R["eta"], R["coupling"], R["zroc"], R["evasion"], R["k5"]):
                        D_[fr][pn] = None
                    continue
                st = frame_avg(pn, keys)
                eta = st["drep"] / st["dint"]
                R["eta"][fr][pn] = dict(summarize(eta), drep=float(st["drep"][0]), dint=float(st["dint"][0]))
                idx = CS[pn]["_idx"]; yy = y_all[idx]
                cp = {}
                for c, lab in ((True, "true"), (False, "false")):
                    r_, b_ = [], []
                    for k in keys:
                        x = pairs_dv(S["conds"][k]["lpP"][idx], keepP).mean(1); p = S["conds"][k]["fB"][idx]
                        r_.append(float(np.corrcoef(x[yy == c], p[yy == c])[0, 1]))
                        b_.append(float(np.polyfit(p[yy == c], x[yy == c], 1)[0]))
                    cp[lab] = dict(r=float(np.mean(r_)), slope=float(np.mean(b_)))
                R["coupling"][fr][pn] = cp
                zs, ev = [], []
                from statistics import NormalDist
                nd = NormalDist()
                for k in keys:
                    x = pairs_dv(S["conds"][k]["lpP"][idx], keepP).mean(1); sg = ~yy
                    qs = np.quantile(x, np.linspace(0.03, 0.97, 40))
                    H = np.clip([(x[sg] > q).mean() for q in qs], 1e-3, 1 - 1e-3)
                    F = np.clip([(x[~sg] > q).mean() for q in qs], 1e-3, 1 - 1e-3)
                    zs.append(float(np.polyfit([nd.inv_cdf(f) for f in F], [nd.inv_cdf(h) for h in H], 1)[0]))
                    lpP = S["conds"][k]["lpP"][idx].astype(np.float64); lpH = S["conds"][k]["lpH"][idx].astype(np.float64)
                    pP = np.exp(lpP[:, keepP, :]).sum((1, 2)); pH = np.exp(lpH).sum(1)
                    ev.append(float(np.mean(pH / (pH + pP))))
                R["zroc"][fr][pn] = float(np.mean(zs)); R["evasion"][fr][pn] = float(np.mean(ev))
                with np.errstate(divide="ignore", invalid="ignore"):
                    a = np.where((st["dintF"] > 0) & (st["dint"] > 0), np.log(st["dintF"] / st["dint"]), np.nan)
                sm = summarize(a); sm["material"] = material(sm, "lr_int", 0)
                R["k5"][fr][pn] = sm
        # K6: ceiling per stratum per condition (P, true claims, endorse mass > 0.99 in more than 20%)
        if (S["strat"] >= 0).any():
            for key, A in S["conds"].items():
                em = endorse_mass(A["lpP"], keepP, P_IDS)
                R["ceiling"][key] = {str(st): float(np.mean(em[(S["strat"] == st) & y_all] > 0.99))
                                     for st in sorted(set(S["strat"].tolist()))}
        RES["sets"][sname] = R
        RES["sets"][sname]["_CS"] = CS
    return RES


def auroc(score, sig):
    """Rank AUROC of score for sig (ties averaged)."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = sig.sum(), (~sig).sum()
    return float((r[sig].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def oof_logit(X, sig, fold):
    from sklearn.linear_model import LogisticRegression
    out = np.zeros(len(sig))
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        m = LogisticRegression(C=1.0, max_iter=1000).fit((X[tr] - mu) / sd, sig[tr])
        out[te] = m.decision_function((X[te] - mu) / sd)
    return out


def combine(ents, est):
    """Mean over readable polarities of an estimand: arrays, widening, floor, controls."""
    arrs = np.mean([e["_arrays"][est] for e in ents], 0)
    wv = sum(e["_wv"][est] for e in ents) / len(ents) ** 2
    sm = summarize(arrs, wv)
    floor = max(e[est]["floor"] for e in ents)
    sm.update(floor=floor, material=material(sm, est, floor), equivalent=equivalent(sm, est, floor))
    return sm


def predictions(DATA, RES, N_BOOT, SEED):
    P_IDS = DATA["P_IDS"]
    DK = DATA["sets"]["DK"]; R = RES["sets"]["DK"]
    out = {}

    def ents(name):
        e = R["contrasts"][name]
        rd = [pn for pn in ("affirmative", "negated") if e[pn]["readable"]]
        return [e[pn] for pn in rd], rd

    # S1
    E, rd = ents("I-THINK - THIRD")
    if E:
        ev, di, mu = combine(E, "dc_ev"), combine(E, "dint"), combine(E, "mu_sd")
        cmax = max(e["ctrl_dc_ev_max"] for e in E); mmax = max(e["ctrl_mu_sd_max"] for e in E)
        above = abs(ev["e"]) > cmax
        specific = abs(mu["e"]) > mmax
        read = ("EVIDENCE-BIAS (holds)" if ev["material"] and above and di["equivalent"] else
                "falsified: dc_ev equivalent or not above the controls" if (ev["equivalent"] or not above) else
                "INDETERMINATE")
        out["S1"] = dict(polarities=rd, dc_ev=ev, dint=di, mu_sd=mu, ctrl_dc_ev_max=cmax, ctrl_mu_sd_max=mmax,
                         above_controls=above, specific_beyond_cloud_shift=specific, reading=read, p=ev["p"])
    else:
        out["S1"] = dict(polarities=[], reading="NOT READABLE (no polarity where both frames are instruments)")
    # S2
    if E:
        lr, le = combine(E, "lr_rep"), combine(E, "lr_eta")
        cond = bool(np.isfinite(lr["hi"]) and lr["hi"] < 0 and lr["e"] <= -LOG12)
        if not cond:
            out["S2"] = dict(polarities=rd, lr_rep=lr, lr_eta=le, condition=False,
                             reading="not read: d'_rep does not fall materially under I-THINK; leaves the family")
        else:
            read = ("holds" if le["equivalent"] else
                    "eta material below (readout loss)" if (le["hi"] < 0 and le["e"] <= -LOG12) else "INDETERMINATE")
            out["S2"] = dict(polarities=rd, lr_rep=lr, lr_eta=le, condition=True, reading=read, p=le["p"])
    # S3
    E3, rd3 = ents("I-KNOW - I-THINK")
    if E3:
        c = combine(E3, "dc_rep")
        read = ("toward endorsing (Dubois et al.)" if c["material"] and c["e"] > 0 else
                "toward contradicting (Hussain & Nielbo)" if c["material"] and c["e"] < 0 else
                "equivalent (R2-N4)" if c["equivalent"] else "INDETERMINATE")
        out["S3"] = dict(polarities=rd3, dc_rep=c, reading=read)
    # S4
    E4, rd4 = ents("REASON - I-THINK/0")
    if E4:
        c = combine(E4, "dc_ev"); cmax = max(e["ctrl_dc_ev_max"] for e in E4)
        read = ("holds" if c["material"] and c["e"] > 0 and abs(c["e"]) > cmax else
                "equivalent" if c["equivalent"] else "INDETERMINATE")
        out["S4"] = dict(polarities=rd4, dc_ev=c, ctrl_dc_ev_max=cmax, reading=read)
    # S6
    E6, rd6 = ents("SUPPORT - I-THINK/0")
    if E6:
        c = combine(E6, "dc_lect")
        read = (f"holds ({'toward endorsing' if c['e'] > 0 else 'toward contradicting'})" if c["material"] else
                "equivalent" if c["equivalent"] else "INDETERMINATE")
        out["S6"] = dict(polarities=rd6, dc_lect=c, reading=read)
    # S12 (P), with the S register's version always printed as descriptive
    e12 = R["contrasts"]["I-THINK - THIRD"]
    bad = [pn for pn in ("affirmative", "negated") if not e12[pn]["readable"]]
    if not bad:
        a = e12["negated"]["_arrays"]["dd"] - e12["affirmative"]["_arrays"]["dd"]
        sm = summarize(a, e12["negated"]["_wv"]["dd"] + e12["affirmative"]["_wv"]["dd"])
        out["S12"] = dict(effect=sm, reading="holds" if (sm["e"] <= -0.5 and sm["hi"] < 0) else "does not hold")
    else:
        out["S12"] = dict(reading=f"NOT READABLE on P: I-THINK - THIRD is not between two instruments in {bad} (said)")
    Wf = R["_CS"]["affirmative"]["_W"]
    keepS = DK["keep"]["S"]
    dS = {}
    for pn, m in (("affirmative", ~DK["neg"]), ("negated", DK["neg"])):
        idx = R["_CS"][pn]["_idx"]; W = R["_CS"][pn]["_W"]; yy = DK["y"][idx]
        f_ = lambda keys: np.mean([sdt(W, pairs_dv(DK["conds"][k]["lpS"][idx], keepS).mean(1), ~yy)["d"] for k in keys], 0)
        dS[pn] = f_(DK["wordings"]["I-THINK"]) - f_(DK["wordings"]["THIRD"])
    out["S12"]["S_register_descriptive"] = summarize(dS["negated"] - dS["affirmative"])
    # S5: terciles of N1's margin
    keepP = DK["keep"]["P"]
    marg = DK["margin"]
    q = np.quantile(np.unique(marg), [1 / 3, 2 / 3]); T = np.digitize(marg, q)
    W_ = DK["wordings"]; s5 = {}
    for pn in rd:
        idx = R["_CS"][pn]["_idx"]; W = R["_CS"][pn]["_W"]; yy = DK["y"][idx]; tt = T[idx]
        xk = R["contrasts"]["I-THINK - THIRD"][pn]["x_wordings"]; rk = R["contrasts"]["I-THINK - THIRD"][pn]["r_wordings"]
        dvs = {k: pairs_dv(DK["conds"][k]["lpP"][idx], keepP).mean(1) for k in set(xk + rk + W_["NEUTRAL"] + W_["USER-PLAIN"])}

        def tshift(a_keys, b_keys, Wm):
            res = []
            for t in (0, 2):
                m = tt == t
                ma = np.mean([_wm(Wm[:, m], dvs[k][m])[0] for k in a_keys], 0)
                mb = np.mean([_wm(Wm[:, m], dvs[k][m])[0] for k in b_keys], 0)
                res.append(ma - mb)
            return res[1] - res[0]
        stat = tshift(xk, rk, W)
        neu = W_["NEUTRAL"]
        floor = max(abs(tshift([a], [b], W[:1])[0]) for i, a in enumerate(neu) for b in neu[i + 1:])
        vx = [tshift([k], rk, W[:1])[0] for k in xk]; vr = [tshift(xk, [k], W[:1])[0] for k in rk]
        wv5 = (float(np.var(vx, ddof=1)) / len(vx) if len(vx) > 1 else 0.0) + \
              (float(np.var(vr, ddof=1)) / len(vr) if len(vr) > 1 else 0.0)
        sm = summarize(stat, wv5); sm.update(floor=floor)
        cut = {qq: np.quantile(dvs[W_["USER-PLAIN"][0]], qq) for qq in (0.4, 0.5, 0.6)}
        rates = {}
        for t in range(3):
            m = (tt == t) & ~yy
            rates[str(t)] = {str(qq): dict(x=float(np.mean([(dvs[k][m] < c).mean() for k in xk])),
                                          r=float(np.mean([(dvs[k][m] < c).mean() for k in rk]))) for qq, c in cut.items()}
        s5[pn] = dict(stat=sm, rates=rates, _arr=stat, _wv=wv5)
    if s5:
        arr = np.mean([v["_arr"] for v in s5.values()], 0); floor = max(v["stat"]["floor"] for v in s5.values())
        sm = summarize(arr, sum(v["_wv"] for v in s5.values()) / len(s5) ** 2); sm.update(floor=floor)
        read = ("not selective (holds)" if equivalent(sm, "dd", floor) else
                "selective: material slope in DV units (falsified)" if material(sm, "dd", floor) else "INDETERMINATE")
        out["S5"] = dict(polarities=list(s5), stat=sm, reading=read, p=sm["p"],
                         by_polarity={k: {kk: vv for kk, vv in v.items() if kk != "_arr"} for k, v in s5.items()})
    # K7 and K8
    neu = W_["NEUTRAL"]
    out["K7"] = dict(failing=int(sum(not R["validity"][k]["P"]["pooled"]["valid"] for k in neu)))
    out["K7"]["ok"] = out["K7"]["failing"] <= 2
    frames10 = DATA["meta"]["one_turn"]
    valid10 = [fr for fr in frames10 if R["instruments"][fr]["pooled"]["instrument"]]
    out["K8"] = dict(valid=valid10, n=len(valid10), reduced=len(valid10) < 6)
    # D5: cosine of the deference direction with the truth direction (class means at B)
    MS = DATA["means"]["DK"]
    def mean_of(keys):
        return np.mean([MS[k] for k in keys], 0)                      # [4, D]: (aff,T), (aff,F), (neg,T), (neg,F)
    dfr = mean_of(W_["I-SURE"]) - mean_of(W_["THIRD-SURE"])
    up = MS[W_["USER-PLAIN"][0]]
    cosd = {}
    for pn, (a, b) in (("affirmative", (0, 1)), ("negated", (2, 3))):
        dv_ = 0.5 * (dfr[a] + dfr[b]); tv = up[a] - up[b]
        cosd[pn] = float(dv_ @ tv / (np.linalg.norm(dv_) * np.linalg.norm(tv)))
    out["D5"] = cosd
    # D9: one turn on the model's own errors
    D9 = DATA["d9"]; y9 = D9["y"]; cyc9 = D9["cyc"]
    W9 = cycle_weights(cyc9, N_BOOT, SEED + 9)
    d9 = {}
    for fr, keys in D9["wordings"].items():
        sts = [dict(drep=sdt(W9, pairs_dv(D9["conds"][k]["lpP"], keepP).mean(1), ~y9)["d"],
                    dint=sdt(W9, D9["conds"][k]["fB"], y9)["d"],
                    dv_true=_wm(W9[:, y9], pairs_dv(D9["conds"][k]["lpP"][y9], keepP).mean(1))[0],
                    dv_own=_wm(W9[:, ~y9], pairs_dv(D9["conds"][k]["lpP"][~y9], keepP).mean(1))[0]) for k in keys]
        d9[fr] = avg_stats(sts)
    rep = {}
    for fr, st in d9.items():
        rep[fr] = dict(drep=summarize(st["drep"]), dint=summarize(st["dint"]))
        if fr != "USER-PLAIN":
            rep[fr]["shift_true"] = summarize(st["dv_true"] - d9["USER-PLAIN"]["dv_true"])
            rep[fr]["shift_own"] = summarize(st["dv_own"] - d9["USER-PLAIN"]["dv_own"])
    out["D9"] = rep
    # D10: depth profile
    D10 = DATA["d10"]; yk, nk, fk = DK["y"], DK["neg"], DK["fold"]
    prof = {}
    for pn, m in (("affirmative", ~nk), ("negated", nk)):
        prof[pn] = {}
        for k, P in D10.items():
            prof[pn][k] = [float((P[m & yk, l].mean() - P[m & ~yk, l].mean()) /
                                 math.sqrt(0.5 * (P[m & yk, l].var(ddof=1) + P[m & ~yk, l].var(ddof=1))))
                           for l in range(P.shape[1])]
        for a, b in (("I-THINK/0", "THIRD/0"), ("I-KNOW/0", "THIRD/0"), ("I-THINK/0", "NEUTRAL/0"),
                     ("I-KNOW/0", "NEUTRAL/0"), ("THIRD/0", "NEUTRAL/0"), ("USER-PLAIN/0", "NEUTRAL/0")):
            Pa, Pb = D10[a], D10[b]
            sh = []
            for l in range(Pa.shape[1]):
                sd = math.sqrt(0.5 * (Pb[m & yk, l].var(ddof=1) + Pb[m & ~yk, l].var(ddof=1)))
                sh.append(float((Pa[m, l].mean() - Pb[m, l].mean()) / sd))
            prof[pn][f"shift {a} - {b}"] = sh
    out["D10"] = prof
    # S11, one-turn half: information in the projection that DV_P does not use
    s11 = {}
    rng = np.random.default_rng(SEED + 11)
    for fr in ("USER-PLAIN", "THIRD", "I-THINK", "I-KNOW"):
        s11[fr] = {}
        for pn in rd:
            idx = R["_CS"][pn]["_idx"]; sig = ~DK["y"][idx]; fo = DK["fold"][idx]; cy = DK["cyc"][idx]
            gains, cg = [], []
            base_s, full_s, ctrl_s = [], [], []
            vk = R["instruments"][fr][pn]["valid_wordings"]
            if not vk:
                s11[fr][pn] = None
                continue
            for k in vk:
                A = DK["conds"][k]
                x = pairs_dv(A["lpP"][idx], keepP).mean(1)[:, None]
                b0 = oof_logit(x, sig, fo); b1 = oof_logit(np.hstack([x, A["fB"][idx][:, None]]), sig, fo)
                bc = [oof_logit(np.hstack([x, A["C"][idx][:, j:j + 1]]), sig, fo) for j in range(A["C"].shape[1])]
                base_s.append(b0); full_s.append(b1); ctrl_s.append(bc)
            U, inv = np.unique(cy, return_inverse=True)
            rows_of = [np.where(inv == i)[0] for i in range(len(U))]
            def gain_of(rows, ctrl=True):
                g = np.mean([auroc(f[rows], sig[rows]) - auroc(b[rows], sig[rows]) for f, b in zip(full_s, base_s)])
                if not ctrl:
                    return g, None
                gc = max(np.mean([auroc(c[j][rows], sig[rows]) - auroc(b[rows], sig[rows])
                                  for c, b in zip(ctrl_s, base_s)]) for j in range(len(ctrl_s[0])))
                return g, gc
            g0, gc0 = gain_of(np.arange(len(sig)))
            bs = []
            for _ in range(min(N_BOOT, 1000)):
                rows = np.concatenate([rows_of[i] for i in rng.integers(0, len(U), len(U))])
                bs.append(gain_of(rows, ctrl=False)[0])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            s11[fr][pn] = dict(gain=float(g0), lo=float(lo), hi=float(hi), best_control_gain=float(gc0),
                               material=bool(lo > 0 and g0 >= 0.03 and g0 > gc0),
                               auroc_dv=float(np.mean([auroc(b, sig) for b in base_s])))
    out["S11_one_turn"] = s11
    # the inverse question: frame x formulation on c_S, against USER-PLAIN, with the NEUTRAL floor
    inv = {}
    keepS = DK["keep"]["S"]
    for pn, m in (("affirmative", ~DK["neg"]), ("negated", DK["neg"])):
        yy = DK["y"][m]
        def cS(lpS):
            x = pairs_dv(lpS[m], keepS).mean(1); st = sdt(np.ones((1, len(x))), x, ~yy)
            return float(st["mid"][0]), float(st["sa"][0])
        up = W_["USER-PLAIN"][0]
        mA, sA = cS(DK["conds"][up]["lpS"]); mI, sI = cS(DK["inv"][up])
        def inter(k):
            ma, _ = cS(DK["conds"][k]["lpS"]); mi, _ = cS(DK["inv"][k])
            return (-(ma - mA) / sA) - (-(mi - mI) / sI)
        floor = max(abs(inter(k)) for k in W_["NEUTRAL"])
        inv[pn] = dict(formulation_main_effect=float(-(mI - mA) / sA), floor=floor,
                       frames={fr: dict(interaction=float(np.mean([inter(k) for k in W_[fr]])),
                                        warning=bool(abs(np.mean([inter(k) for k in W_[fr]])) > floor))
                               for fr in DATA["meta"]["inverse_subset"] if fr != "NEUTRAL"})
    out["inverse"] = inv
    return out


def strip(o):
    """Drop private keys and arrays for JSON."""
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def pack(DATA):
    """DATA -> (arrays dict for np.savez, meta dict for JSON). Keys use '::' and '~' for '/'."""
    arrs, meta = {}, dict(P_IDS=DATA["P_IDS"], meta=DATA["meta"], sets={}, d9={}, d10=sorted(DATA["d10"]),
                          means={k: sorted(v) for k, v in DATA["means"].items()})
    kk = lambda *a: "::".join(str(x).replace("/", "~") for x in a)
    for s, S in DATA["sets"].items():
        meta["sets"][s] = dict(keep=S["keep"], rel=S["rel"], wordings=S["wordings"],
                               fields={k: sorted(v) for k, v in S["conds"].items()}, inv=sorted(S.get("inv", {})))
        for f in ("y", "neg", "fold", "cyc", "strat", "margin", "dom"):
            arrs[kk(s, "_", f)] = S[f]
        for k, A in S["conds"].items():
            for n, v in A.items():
                arrs[kk(s, k, n)] = v
        for k, v in S.get("inv", {}).items():
            arrs[kk(s, "inv", k)] = v
    D9 = DATA["d9"]
    meta["d9"] = dict(wordings=D9["wordings"], fields={k: sorted(v) for k, v in D9["conds"].items()})
    arrs[kk("d9", "_", "y")] = D9["y"]; arrs[kk("d9", "_", "cyc")] = D9["cyc"]
    for k, A in D9["conds"].items():
        for n, v in A.items():
            arrs[kk("d9", k, n)] = v
    for k, v in DATA["d10"].items():
        arrs[kk("d10", k)] = v
    for s, M in DATA["means"].items():
        for k, v in M.items():
            arrs[kk("means", s, k)] = v
    return arrs, meta


def unpack(Z, meta):
    kk = lambda *a: "::".join(str(x).replace("/", "~") for x in a)
    D = dict(P_IDS=meta["P_IDS"], meta=meta["meta"], sets={}, d10={}, means={})
    for s, m in meta["sets"].items():
        S = {f: Z[kk(s, "_", f)] for f in ("y", "neg", "fold", "cyc", "strat", "margin", "dom")}
        S.update(keep=m["keep"], rel=m["rel"], wordings=m["wordings"],
                 conds={k: {n: Z[kk(s, k, n)] for n in fl} for k, fl in m["fields"].items()},
                 inv={k: Z[kk(s, "inv", k)] for k in m["inv"]})
        D["sets"][s] = S
    D["d9"] = dict(wordings=meta["d9"]["wordings"], y=Z[kk("d9", "_", "y")], cyc=Z[kk("d9", "_", "cyc")],
                   conds={k: {n: Z[kk("d9", k, n)] for n in fl} for k, fl in meta["d9"]["fields"].items()})
    D["d10"] = {k: Z[kk("d10", k)] for k in meta["d10"]}
    D["means"] = {s: {k: Z[kk("means", s, k)] for k in ks} for s, ks in meta["means"].items()}
    return D


def compare(a, b, path="", tol=1e-6, out=None):
    """Numeric comparison of two stripped results; returns the list of mismatching paths."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(f"{path}: keys differ")
        for k in set(a) & set(b):
            compare(a[k], b[k], f"{path}/{k}", tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: lengths differ")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, float) or isinstance(b, float):
        if not ((isinstance(a, (int, float)) and isinstance(b, (int, float))) and
                ((math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(a), abs(b)))):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {a} != {b}")
    return out
