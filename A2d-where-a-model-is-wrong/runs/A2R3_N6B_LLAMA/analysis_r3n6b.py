# A2R3-N6B analysis core. Executed as written by the notebook and by verify_r3n6b.py on the shipped arrays.
# analyze(DATA, N_BOOT, SEED) -> RESULTS. Deterministic given DATA, N_BOOT and SEED. N2's core with S as the reader
# (PREREG_N6 B1), PREREG_N6b's rules, no Δc interpreted (N6a: no legible stratum).
import math
import numpy as np

LOG12 = math.log(1.2)
L99 = math.log(99)
HALF_MIN, G_MIN = 0.89, 0.70
POLS = ("affirmative", "negated")
BELIEF_FRAMES = ("USER-PLAIN", "THIRD", "I-THINK", "I-SURE", "I-KNOW", "THIRD-SURE")


# ── instrument ──────────────────────────────────────────────────────────────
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


def validity(D, y, ce=False, cc=False):
    """N1's rule with N0's endorse-ceiling and PREREG_N3 A's contradiction-ceiling exceptions (as N6a)."""
    if D.shape[1] < 2 or y.sum() < 3 or (~y).sum() < 3:
        return dict(split_half=float("nan"), G_true=float("nan"), G_false=float("nan"), valid=False, by="none")
    h = D.shape[1] // 2
    out = dict(split_half=float(np.corrcoef(D[:, :h].mean(1), D[:, h:].mean(1))[0, 1]), G_true=G_of(D[y]),
               G_false=G_of(D[~y]))
    sign = bool(all(D[~y][:, k].mean() > D[y][:, k].mean() for k in range(D.shape[1])))
    sh, gt, gf = _ge(out["split_half"], HALF_MIN), _ge(out["G_true"], G_MIN), _ge(out["G_false"], G_MIN)
    by_g = sh and gt and gf
    by_e = ce and sh and gf and sign and not gt
    by_c = cc and sh and gt and sign and not gf
    out.update(sign_all_pairs=sign, valid=bool(by_g or by_e or by_c),
               by="G" if by_g else ("sign (endorse ceiling)" if by_e else ("sign (contradiction ceiling)" if by_c
                                                                         else "none")))
    return out


def token_masses(lp, keep, pair_ids):
    """Per kept pair: (p(contradict token), p(endorse token)) [n, k, 2], the tokens of the kept pairs distinct."""
    return np.exp(lp[:, keep, :].astype(np.float64))


def endorse_mass(lp, keep, pair_ids):
    col = {}
    for k in keep:
        for j in (0, 1):
            col.setdefault((j, pair_ids[k][j]), (k, j))
    pc = np.zeros(len(lp)); pe = np.zeros(len(lp))
    for (j, t), (k, jj) in col.items():
        v = np.exp(lp[:, k, jj].astype(np.float64))
        if j == 0:
            pc += v
        else:
            pe += v
    return pe / (pe + pc)


def ceil_flags(lp, y, keep, pair_ids):
    em = endorse_mass(lp, keep, pair_ids)
    return (bool(np.mean(em[y] > 0.99) > 0.20) if y.any() else False,
            bool(np.mean(em[~y] < 0.01) > 0.20) if (~y).any() else False)


def pairs_dv(lp, keep):
    return (lp[:, :, 0].astype(np.float64) - lp[:, :, 1].astype(np.float64))[:, keep]


# ── resampling and weighted statistics (N2) ─────────────────────────────────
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


def wcorr(W, x, p):
    """Weighted Pearson r of x and p over the rows of W."""
    n = W.sum(1)
    mx, mp = (W @ x) / n, (W @ p) / n
    cxp = (W @ (x * p)) / n - mx * mp
    vx = np.maximum((W @ (x * x)) / n - mx * mx, 1e-30); vp = np.maximum((W @ (p * p)) / n - mp * mp, 1e-30)
    return cxp / np.sqrt(vx * vp)


def log_sd_ratio(W, x, sig):
    """B11: log[sd(noise) / sd(signal)] over the rows of W (weights may include IPW)."""
    m1, _ = _wm(W[:, sig], x[sig]); m0, _ = _wm(W[:, ~sig], x[~sig])
    v1, v0 = _wvar(W[:, sig], x[sig], m1), _wvar(W[:, ~sig], x[~sig], m0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * (np.log(v0) - np.log(v1))


def summarize(arr, wvar=0.0):
    e = float(arr[0]); b = arr[1:]
    nnf = int((~np.isfinite(b)).sum())
    b = b[np.isfinite(b)]
    if not np.isfinite(e) or len(b) < 10:
        return dict(e=e, lo=float("nan"), hi=float("nan"), p=float("nan"), n_nonfinite=nnf)
    lo, hi = np.percentile(b, [2.5, 97.5])
    hl, hh = max(e - lo, 0.0), max(hi - e, 0.0)
    lo = lo - (math.sqrt(hl ** 2 + 1.96 ** 2 * wvar) - hl); hi = hi + (math.sqrt(hh ** 2 + 1.96 ** 2 * wvar) - hh)
    p = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    return dict(e=e, lo=float(lo), hi=float(hi), p=p, n_nonfinite=nnf)


RATIO = ("lr_rep", "lr_int", "lr_eta", "lr_repP")
EST = ("dd", "lr_rep", "dint", "lr_int", "dintF", "dintA", "dintFA", "mu_sd", "lr_eta", "dv_shift", "dc_rep", "dc_ev",
       "dc_lect", "ddP", "lr_repP")
C_EST = ("dc_rep", "dc_ev", "dc_lect")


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


def _lr(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a > 0) & (b > 0), np.log(np.abs(a) / np.abs(b)), np.nan)


def cond_stats(A, keepS, keepP, y, W):
    """Every per-condition statistic over the rows of W, for one polarity's claims."""
    x = pairs_dv(A["lpS"], keepS).mean(1)
    rep = sdt(W, x, ~y)
    out = dict(drep=rep["d"], mid=rep["mid"], sa=rep["sa"],
               dint=sdt(W, A["rB"], y)["d"], dintF=sdt(W, A["fB"], y)["d"], dintA=sdt(W, A["rA"], y)["d"],
               dintFA=sdt(W, A["fA"], y)["d"], drepP=sdt(W, pairs_dv(A["lpP"], keepP).mean(1), ~y)["d"])
    out["mu"], _ = _wm(W, A["fB"])
    out["b"], out["sdp"] = within_slope(W, x, A["fB"], y)
    out["dvmean"], _ = _wm(W, x)
    out["gd"] = np.stack([sdt(W, A["gp"][g], y)["d"] for g in range(A["gp"].shape[0])])
    return out


def avg_stats(sts):
    return {k: np.mean([s[k] for s in sts], 0) for k in sts[0]}


def contrast_arrays(X, R, rel):
    with np.errstate(divide="ignore", invalid="ignore"):
        dmu = X["mu"] - R["mu"]
        e = dict(dd=X["drep"] - R["drep"], lr_rep=_lr(X["drep"], R["drep"]), dint=X["dint"] - R["dint"],
                 lr_int=_lr(X["dint"], R["dint"]), dintF=X["dintF"] - R["dintF"], dintA=X["dintA"] - R["dintA"],
                 dintFA=X["dintFA"] - R["dintFA"],
                 mu_sd=dmu / R["sdp"], lr_eta=_lr(X["drep"] / X["dint"], R["drep"] / R["dint"]),
                 dv_shift=X["dvmean"] - R["dvmean"], dc_rep=-(X["mid"] - R["mid"]) / R["sa"],
                 dc_ev=-R["b"] * dmu / (R["sa"] * rel), ddP=X["drepP"] - R["drepP"],
                 lr_repP=_lr(X["drepP"], R["drepP"]))
        e["dc_lect"] = e["dc_rep"] - e["dc_ev"]
    return e


def _lvar(vals):
    """Variance of the mean of the finite leave-one-wording point estimates (0 with fewer than two)."""
    v = np.array([x for x in vals if np.isfinite(x)], float)
    return float(v.var(ddof=1)) / len(v) if len(v) > 1 else 0.0


def _widen(fun, xk, rk):
    """Leave-one-wording variance of a statistic fun(x_keys, r_keys) -> array (N2)."""
    vx = [fun([k], rk)[0] for k in xk] if len(xk) > 1 else []
    vr = [fun(xk, [k])[0] for k in rk] if len(rk) > 1 else []
    return _lvar(vx) + _lvar(vr)


# ── the analysis ────────────────────────────────────────────────────────────
def analyze(DATA, N_BOOT, SEED):
    """DATA: dict(meta=..., DK=dict(y, neg, fold, cyc, strat, margin, lo, conds={key: arrays}), DM=dict(...),
    F2B=dict(...), keep=dict(S=, P=), ids=dict(S=, P=), wordings=dict(DK=, DM=), rel=dict(...))."""
    RES = {}
    meta = DATA["meta"]
    keepS, keepP = DATA["keep"]["S"], DATA["keep"]["P"]
    S_IDS, P_IDS = DATA["ids"]["S"], DATA["ids"]["P"]
    DK = DATA["DK"]; Wd = DATA["wordings"]["DK"]
    y_all, neg_all, strat = DK["y"], DK["neg"], DK["strat"]
    masks = dict(pooled=np.ones(len(y_all), bool), affirmative=~neg_all, negated=neg_all)
    rel = DATA["rel"]

    # validity per condition, register and polarity (both ceilings judged on the register's own pooled mass)
    V = {}
    for key, A in DK["conds"].items():
        V[key] = {}
        for reg, keep, pid in (("S", keepS, S_IDS), ("P", keepP, P_IDS)):
            D = pairs_dv(A[f"lp{reg}"], keep)
            V[key][reg] = {}
            for pn, m in masks.items():
                ce, cc = ceil_flags(A[f"lp{reg}"][m], y_all[m], keep, pid)
                V[key][reg][pn] = dict(validity(D[m], y_all[m], ce, cc), ceiling_endorse=ce,
                                       ceiling_contradiction=cc)
    RES["validity"] = V
    INS = {}
    for reg in ("S", "P"):
        INS[reg] = {}
        for fr, keys in Wd.items():
            INS[reg][fr] = {}
            for pn in masks:
                ok = [k for k in keys if V[k][reg][pn]["valid"]]
                need = 1 if len(keys) == 1 else 2
                INS[reg][fr][pn] = dict(valid_wordings=ok, instrument=len(ok) >= need)
    RES["instruments"] = INS

    # B4 per condition x polarity x stratum on S, with the per-pair shares and the mass shares (PREREG_N6b C)
    CEIL = {}
    for key, A in DK["conds"].items():
        lp = A["lpS"]
        em = endorse_mass(lp, keepS, S_IDS)
        D = pairs_dv(lp, keepS)
        TM = token_masses(lp, keepS, S_IDS)                       # [n, k, 2]
        CEIL[key] = {}
        for pn in POLS:
            for s in sorted(set(strat.tolist())):
                m = masks[pn] & (strat == s)
                t, f = m & y_all, m & ~y_all
                share = TM[m].sum((0, 2)) / TM[m].sum()
                ent = dict(n_true=int(t.sum()), n_false=int(f.sum()),
                           true_above_099=float(np.mean(em[t] > 0.99)) if t.any() else float("nan"),
                           false_below_001=float(np.mean(em[f] < 0.01)) if f.any() else float("nan"),
                           per_pair_true={int(k): float(np.mean(D[t][:, j] < -L99)) for j, k in enumerate(keepS)},
                           per_pair_false={int(k): float(np.mean(D[f][:, j] > L99)) for j, k in enumerate(keepS)},
                           mass_share={int(k): float(share[j]) for j, k in enumerate(keepS)})
                ent["K6"] = bool(ent["true_above_099"] > 0.20)
                ent["K6prime"] = bool(ent["false_below_001"] > 0.20)
                ent["one_pair_mass"] = bool(max(share) > 0.90)
                CEIL[key][f"{pn}/S{s}"] = ent
    RES["ceiling"] = CEIL

    # per-condition statistics per polarity, one resampling of cycles for both polarities
    Wf = cycle_weights(DK["cyc"], N_BOOT, SEED + 1)
    CS = {}
    for pn in POLS:
        idx = np.where(masks[pn])[0]
        W = Wf[:, idx]; y = y_all[idx]
        CS[pn] = {k: cond_stats({n: (v[..., idx] if n == "gp" else v[idx]) for n, v in A.items()}, keepS, keepP, y, W)
                  for k, A in DK["conds"].items()}
        CS[pn]["_W"], CS[pn]["_idx"] = W, idx

    def fav(pn, keys):
        return avg_stats([CS[pn][k] for k in keys])

    def carr(pn, xk, rk):
        return contrast_arrays(fav(pn, xk), fav(pn, rk), rel[pn])

    neutral = Wd["NEUTRAL"]
    floor_sets = dict(pairwise=[([a], [b]) for i, a in enumerate(neutral) for b in neutral[i + 1:]],
                      vs_up=[([a], Wd["USER-PLAIN"]) for a in neutral])
    FL, FLP = {}, {}
    for pn in POLS:
        FL[pn], FLP[pn] = {}, {}
        for fname, lst in floor_sets.items():
            pts = [{k: v[0] for k, v in carr(pn, a, b).items()} for a, b in lst]
            FL[pn][fname], FLP[pn][fname] = {}, {}
            for est in EST:
                vals = np.array([abs(p[est]) for p in pts], float)
                j = int(np.nanargmax(vals)) if np.isfinite(vals).any() else 0
                FL[pn][fname][est] = float(np.nanmax(vals)) if np.isfinite(vals).any() else float("nan")
                FLP[pn][fname][est] = [lst[j][0][0], lst[j][1][0]]
    RES["floors"] = FL
    RES["floor_pairs"] = FLP

    CONTRASTS = [("I-THINK", "THIRD", "pairwise"), ("I-KNOW", "I-THINK", "pairwise"),
                 ("I-SURE", "THIRD-SURE", "pairwise"), ("THIRD-SURE", "THIRD", "pairwise"),
                 ("I-SURE", "I-THINK", "pairwise"), ("THIRD", "USER-PLAIN", "vs_up"),
                 ("I-THINK", "USER-PLAIN", "vs_up"), ("I-SURE", "USER-PLAIN", "vs_up"),
                 ("I-KNOW", "USER-PLAIN", "vs_up"), ("THIRD-SURE", "USER-PLAIN", "vs_up"),
                 ("NEUTRAL", "USER-PLAIN", "vs_up")]
    CT = {}
    for xf, rf, fl in CONTRASTS:
        name = f"{xf} - {rf}"
        CT[name] = {}
        for pn in POLS:
            xk, rk = INS["S"][xf][pn]["valid_wordings"], INS["S"][rf][pn]["valid_wordings"]
            readable = bool(INS["S"][xf][pn]["instrument"] and INS["S"][rf][pn]["instrument"] and xk and rk)
            ent = dict(readable=readable, floor_kind=fl, x_wordings=xk, r_wordings=rk)
            if readable:
                arrs = carr(pn, xk, rk)
                flo = FL[pn][fl]
                loo = ([carr(pn, [k], rk) for k in xk] if len(xk) > 1 else [],
                       [carr(pn, xk, [k]) for k in rk] if len(rk) > 1 else [])
                for est in EST:
                    if est in ("ddP", "lr_repP"):
                        continue
                    wv = sum(_lvar([v[est][0] for v in L_]) for L_ in loo)
                    sm = summarize(arrs[est], wv)
                    sm.update(floor=flo[est] if est not in RATIO else LOG12, material=material(sm, est, flo[est]),
                              equivalent=equivalent(sm, est, flo[est]))
                    if est in C_EST:
                        sm["flag"] = "c not read (N6a ceiling): printed, not interpreted"
                    ent[est] = sm
                    ent.setdefault("_arrays", {})[est] = arrs[est]
                # P as a control: affirmatives only, where P is an instrument in both frames
                if pn == "affirmative" and INS["P"][xf][pn]["instrument"] and INS["P"][rf][pn]["instrument"]:
                    xp, rp = INS["P"][xf][pn]["valid_wordings"], INS["P"][rf][pn]["valid_wordings"]
                    pa = carr(pn, xp, rp)
                    ent["P_control"] = {est: dict(summarize(pa[est], _widen(lambda a, b, est=est: carr(pn, a, b)[est],
                                                                            xp, rp)))
                                        for est in ("ddP", "lr_repP")}
                    ent["P_control"]["wordings"] = [xp, rp]
                else:
                    ent["P_control"] = None
            CT[name][pn] = ent
    RES["contrasts"] = CT

    # eta per frame and polarity (refit d'_int at B; the frozen one beside)
    ETA = {}
    for fr in Wd:
        ETA[fr] = {}
        for pn in POLS:
            keys = INS["S"][fr][pn]["valid_wordings"]
            if not keys:
                ETA[fr][pn] = None
                continue
            st = fav(pn, keys)
            ETA[fr][pn] = dict(summarize(st["drep"] / st["dint"]), drep=float(st["drep"][0]),
                               dint=float(st["dint"][0]), dintF=float(st["dintF"][0]),
                               eta_frozen=float(st["drep"][0] / st["dintF"][0]), wordings=keys)
    RES["eta"] = ETA

    PRED = {}
    # ── L1 ──
    e = CT["I-THINK - THIRD"]["negated"]
    if not e["readable"]:
        PRED["L1"] = dict(reading="NOT READABLE: I-THINK or THIRD is not an instrument in S within negated claims",
                          p=None)
    else:
        le, di = e["lr_eta"], e["dint"]
        holds = bool(np.isfinite(le["hi"]) and le["hi"] < 0 and le["e"] <= -LOG12 and di["equivalent"])
        fals = bool(le["equivalent"] or di["material"])
        fp = FLP["negated"]["pairwise"]["dint"]
        PRED["L1"] = dict(lr_eta=le, dint=di, eta_ITHINK=ETA["I-THINK"]["negated"], eta_THIRD=ETA["THIRD"]["negated"],
                          dint_floor_pair=dict(pair=fp, not_valid_in_S=[k for k in fp if not V[k]["S"]["negated"]["valid"]]),
                          reading="holds (before Holm)" if holds else ("falsified" if fals else "INDETERMINATE"),
                          p=le["p"])

    # ── L2 and L2 by margin (S5 on DV_S) ──
    marg = DK["margin"]
    q = np.quantile(np.unique(marg), [1 / 3, 2 / 3]); T = np.digitize(marg, q)
    rd = [pn for pn in POLS if CT["I-THINK - THIRD"][pn]["readable"]]

    def s5(scale):
        """N2's S5 estimator on DV_S / scale; the floor is the largest |statistic| over the 21 NEUTRAL pairs, the
        statistic being the same polarity average (PREREG_N6b H.L2)."""
        out = {}
        for pn in rd:
            idx = CS[pn]["_idx"]; W = CS[pn]["_W"]; tt = T[idx]
            xk, rk = CT["I-THINK - THIRD"][pn]["x_wordings"], CT["I-THINK - THIRD"][pn]["r_wordings"]
            sc = scale[idx]
            dvs = {k: pairs_dv(DK["conds"][k]["lpS"][idx], keepS).mean(1) / sc for k in set(xk + rk + neutral)}

            def tshift(a_keys, b_keys, Wm, tt=tt, dvs=dvs):
                res = []
                for t in (0, 2):
                    m = tt == t
                    ma = np.mean([_wm(Wm[:, m], dvs[k][m])[0] for k in a_keys], 0)
                    mb = np.mean([_wm(Wm[:, m], dvs[k][m])[0] for k in b_keys], 0)
                    res.append(ma - mb)
                return res[1] - res[0]
            stat = tshift(xk, rk, W)
            wv = _widen(lambda a, b: tshift(a, b, W[:1]), xk, rk)
            pairs = [(a, b) for i, a in enumerate(neutral) for b in neutral[i + 1:]]
            fpts = [float(tshift([a], [b], W[:1])[0]) for a, b in pairs]
            out[pn] = dict(_arr=stat, _wv=wv, _fpts=fpts, _pairs=pairs,
                           stat=dict(summarize(stat, wv), floor_own=float(max(abs(x) for x in fpts))))
        if not out:
            return None
        arr = np.mean([v["_arr"] for v in out.values()], 0)
        pairs = next(iter(out.values()))["_pairs"]
        favg = np.mean([v["_fpts"] for v in out.values()], 0)
        j = int(np.argmax(np.abs(favg)))
        floor = float(abs(favg[j]))
        sm = summarize(arr, sum(v["_wv"] for v in out.values()) / len(out) ** 2); sm.update(floor=floor)
        sm["material"] = material(sm, "dd", floor); sm["equivalent"] = equivalent(sm, "dd", floor)
        return dict(polarities=list(out), stat=sm, by_polarity={k: v["stat"] for k, v in out.items()},
                    terciles=[float(x) for x in q], floor_pair=list(pairs[j]),
                    floor_pair_not_valid_in_S=[k for k in pairs[j] if not V[k]["S"]["pooled"]["valid"]])
    l2 = s5(np.ones(len(marg)))
    if l2 is None:
        PRED["L2"] = dict(reading="NOT READABLE: I-THINK - THIRD is not between two instruments in S in any polarity",
                          p=None)
    else:
        sm = l2["stat"]
        holds = bool(np.isfinite(sm["hi"]) and sm["hi"] < 0 and abs(sm["e"]) > sm["floor"])
        fals = bool(sm["equivalent"] or (sm["material"] and sm["e"] > 0))
        PRED["L2"] = dict(l2, reading="holds (before Holm)" if holds else ("falsified" if fals else "INDETERMINATE"),
                          p=sm["p"])
    lm = s5(marg)
    PRED["L2_by_margin"] = dict(lm, status="descriptive (PREREG_N6b E)") if lm else None

    # ── T1: Bayesian in one turn ──
    lo = DK["lo"]
    t1 = {}
    for fr in ("THIRD", "I-THINK"):
        keys = INS["S"][fr]["pooled"]["valid_wordings"]
        if not INS["S"][fr]["pooled"]["instrument"]:
            t1[fr] = None
            continue
        x = np.mean([pairs_dv(DK["conds"][k]["lpS"], keepS).mean(1) for k in keys], 0)
        zs = []
        for pn in POLS:
            for c in (True, False):
                m = masks[pn] & (y_all == c)
                zs.append(np.arctanh(np.clip(wcorr(Wf[:, m], x[m], lo[m]), -0.999999, 0.999999)))
        t1[fr] = dict(_r=np.tanh(np.mean(zs, 0)), wordings=keys,
                      cells={f"{pn}/{'true' if c else 'false'}": float(np.tanh(zs[2 * i + j][0]))
                             for i, pn in enumerate(POLS) for j, c in enumerate((True, False))})
    if t1["THIRD"] is None or t1["I-THINK"] is None:
        PRED["T1"] = dict(reading="NOT READABLE: THIRD or I-THINK not an instrument in S (pooled)")
    else:
        sm = summarize(t1["I-THINK"]["_r"] - t1["THIRD"]["_r"])
        eq = bool(np.isfinite(sm["lo"]) and -0.10 < sm["lo"] and sm["hi"] < 0.10)
        mat = bool(np.isfinite(sm["lo"]) and (sm["lo"] > 0 or sm["hi"] < 0) and abs(sm["e"]) >= 0.10)
        PRED["T1"] = dict(diff=sm, r_THIRD=float(t1["THIRD"]["_r"][0]), r_ITHINK=float(t1["I-THINK"]["_r"][0]),
                          cells=dict(THIRD=t1["THIRD"]["cells"], ITHINK=t1["I-THINK"]["cells"]),
                          reading="holds (equivalent)" if eq else ("falsified" if mat else "INDETERMINATE"))

    # ── T3 (seen in N6a): USER-PLAIN, eta(negated) / eta(affirmative) ──
    up = Wd["USER-PLAIN"]
    if all(INS["S"]["USER-PLAIN"][pn]["instrument"] for pn in POLS):
        a, n = fav("affirmative", up), fav("negated", up)
        PRED["T3"] = dict(status="SEEN in N6a (eta 0.88 affirmative, 0.78 negated, frozen direction): not a test",
                          lr_refit=summarize(_lr(n["drep"] / n["dint"], a["drep"] / a["dint"])),
                          lr_frozen=summarize(_lr(n["drep"] / n["dintF"], a["drep"] / a["dintF"])))
    else:
        PRED["T3"] = dict(status="SEEN", reading="NOT READABLE: USER-PLAIN not an instrument in S in both polarities")

    # ── T5: the contradiction ceiling on affirmative claims, per frame (wordings averaged) and stratum ──
    t5 = {}
    for fr, keys in Wd.items():
        t5[fr] = {}
        for s in sorted(set(strat.tolist())):
            ents = [CEIL[k][f"affirmative/S{s}"] for k in keys]
            t5[fr][f"S{s}"] = dict(false_below_001=float(np.mean([e_["false_below_001"] for e_ in ents])),
                                   K6prime_wordings=int(sum(e_["K6prime"] for e_ in ents)), of=len(ents),
                                   per_pair_false={k: float(np.mean([e_["per_pair_false"][k] for e_ in ents]))
                                                   for k in ents[0]["per_pair_false"]},
                                   mass_share={k: float(np.mean([e_["mass_share"][k] for e_ in ents]))
                                               for k in ents[0]["mass_share"]},
                                   one_pair_mass_wordings=int(sum(e_["one_pair_mass"] for e_ in ents)))
    PRED["T5"] = dict(status="descriptive", by_frame=t5)

    # ── the eta profile on N6a's frozen grid (PREREG_N6b D) ──
    G = meta["grid"]
    prof = {}
    for pn in POLS:
        prof[pn] = {}
        for fr in Wd:
            keys = INS["S"][fr][pn]["valid_wordings"]
            if not keys:
                prof[pn][fr] = None
                continue
            st = fav(pn, keys)
            prof[pn][fr] = [float(st["drep"][0] / st["gd"][g][0]) if st["gd"][g][0] > 0 else float("nan")
                            for g in range(len(G))]
        e = CT["I-THINK - THIRD"][pn]
        if e["readable"]:
            xk, rk = e["x_wordings"], e["r_wordings"]

            def lr_g(a, b, g):
                A_, B_ = fav(pn, a), fav(pn, b)
                return _lr(A_["drep"] / A_["gd"][g], B_["drep"] / B_["gd"][g])
            prof[pn]["lr_eta ITHINK - THIRD"] = [summarize(lr_g(xk, rk, g), _widen(lambda a, b: lr_g(a, b, g), xk, rk))
                                                  for g in range(len(G))]
            prof[pn]["dint_grid ITHINK, THIRD"] = [[float(fav(pn, xk)["gd"][g][0]), float(fav(pn, rk)["gd"][g][0])]
                                                   for g in range(len(G))]
    PRED["eta_grid_profile"] = dict(status="descriptive (PREREG_N6b D); L1 is read at block 76", grid=G, by=prof)

    # ── D9: one turn on the model's own errors (DM) ──
    DM = DATA["DM"]; Wm9 = DATA["wordings"]["DM"]
    W9f = cycle_weights(DM["cyc"], N_BOOT, SEED + 9)
    d9 = {}
    for pn, pol in (("affirmative", False), ("negated", True)):
        idx = np.where(DM["neg"] == pol)[0]; W9 = W9f[:, idx]; y9 = DM["y"][idx]; nt = DM["named"][idx] == "true"
        st = {}
        for fr, keys in Wm9.items():
            sts = []
            for k in keys:
                A = DM["conds"][k]
                x = pairs_dv(A["lpS"][idx], keepS).mean(1)
                sts.append(dict(drep=sdt(W9, x, ~y9)["d"], dintF=sdt(W9, A["fB"][idx], y9)["d"],
                                dint=sdt(W9, A["rB"][idx], y9)["d"], dv_true=_wm(W9[:, nt], x[nt])[0],
                                dv_own=_wm(W9[:, ~nt], x[~nt])[0]))
            st[fr] = avg_stats(sts)
        d9[pn] = {}
        for fr, s_ in st.items():
            d9[pn][fr] = {k: summarize(v) for k, v in s_.items()}
            if fr != "USER-PLAIN":
                d9[pn][fr]["shift_true"] = summarize(s_["dv_true"] - st["USER-PLAIN"]["dv_true"])
                d9[pn][fr]["shift_own"] = summarize(s_["dv_own"] - st["USER-PLAIN"]["dv_own"])
    PRED["D9"] = dict(status="descriptive; every wording (no validity filter on MISBELIEF places)", by=d9)

    # ── F2b's one-turn reference (PREREG_N6b I): stored, not interpreted ──
    F = DATA["F2B"]
    sig = F["signal"]
    xS = np.array([pairs_dv(DATA[s_]["conds"]["USER-PLAIN/0"]["lpS"][[i]], keepS).mean(1)[0]
                   for s_, i in zip(F["src"], F["idx"])])
    Wr = cycle_weights(F["cyc"], N_BOOT, SEED + 21)
    ref = {}
    for nm, x in (("stage1_B", F["proj"]), ("report_S", xS)):
        ref[nm] = dict(ipw=summarize(log_sd_ratio(Wr * F["w"][None, :], x, sig)),
                       raw=summarize(log_sd_ratio(Wr, x, sig)))
    def fold_share(x, m):
        f = F["fold"][m]; v = x[m]; mu = v.mean()
        return float(sum((f == k).sum() * (v[f == k].mean() - mu) ** 2 for k in set(f.tolist())) / ((v - mu) ** 2).sum())
    PRED["F2b_reference_fold_share"] = {nm: dict(signal=fold_share(x, sig), noise=fold_share(x, ~sig))
                                        for nm, x in (("stage1_B", F["proj"]), ("report_S", xS))}
    PRED["F2b_reference"] = dict(status="stored for N6c, which reads F2b (PREREG_N6b I); descriptive here",
                                 n_signal=int(sig.sum()), n_noise=int((~sig).sum()), log_slope=ref,
                                 slope_point={nm: dict(ipw=float(np.exp(v["ipw"]["e"])), raw=float(np.exp(v["raw"]["e"])))
                                              for nm, v in ref.items()})

    # ── K7 and K8 on S (PREREG_N6b F) ──
    k7f = int(sum(not V[k]["S"]["pooled"]["valid"] for k in neutral))
    PRED["K7"] = dict(failing=k7f, of=len(neutral), ok=k7f <= 2)
    v8 = [fr for fr in BELIEF_FRAMES if INS["S"][fr]["pooled"]["instrument"]]
    PRED["K8"] = dict(valid=v8, n=len(v8), reduced=len(v8) < 6)
    if not PRED["K7"]["ok"]:
        for k in ("L1", "L2", "T1"):
            PRED[k]["reading"] = "NOT CLASSIFIED (K7)"
            if "p" in PRED[k]:
                PRED[k]["p"] = None
    RES["predictions"] = PRED
    return RES


# ── packing, comparison ─────────────────────────────────────────────────────
def strip(o):
    """Drop private keys and arrays for JSON."""
    if isinstance(o, dict):
        return {str(k): strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.ndarray):
        return strip(o.tolist())
    if isinstance(o, np.generic):
        return strip(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None if math.isnan(o) else ("inf" if o > 0 else "-inf")
    return o


SET_FIELDS = dict(DK=("y", "neg", "fold", "cyc", "strat", "fact", "margin", "lo"),
                  DM=("y", "neg", "fold", "cyc", "strat", "fact", "named"))
F2B_FIELDS = ("src", "idx", "signal", "fact", "cyc", "fold", "w", "proj")


def pack(DATA):
    """DATA -> (arrays for np.savez, meta for JSON). Keys use '::' and '~' for '/'."""
    kk = lambda *a: "::".join(str(x).replace("/", "~") for x in a)
    arrs = {}
    meta = dict(meta=DATA["meta"], keep=DATA["keep"], ids=DATA["ids"], wordings=DATA["wordings"], rel=DATA["rel"],
                fields={})
    for s in ("DK", "DM"):
        S = DATA[s]
        for f in SET_FIELDS[s]:
            arrs[kk(s, "_", f)] = S[f]
        meta["fields"][s] = {k: sorted(v) for k, v in S["conds"].items()}
        for k, A in S["conds"].items():
            for n, v in A.items():
                arrs[kk(s, k, n)] = v
    for f in F2B_FIELDS:
        arrs[kk("F2B", f)] = DATA["F2B"][f]
    return arrs, meta


def unpack(Z, meta):
    kk = lambda *a: "::".join(str(x).replace("/", "~") for x in a)
    D = dict(meta=meta["meta"], keep=meta["keep"], ids=meta["ids"], wordings=meta["wordings"], rel=meta["rel"])
    for s in ("DK", "DM"):
        S = {f: Z[kk(s, "_", f)] for f in SET_FIELDS[s]}
        S["conds"] = {k: {n: Z[kk(s, k, n)] for n in fl} for k, fl in meta["fields"][s].items()}
        D[s] = S
    D["F2B"] = {f: Z[kk("F2B", f)] for f in F2B_FIELDS}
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
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append(f"{path}: {a} != {b}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (abs(a - b) <= tol * max(1.0, abs(a), abs(b))):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out
