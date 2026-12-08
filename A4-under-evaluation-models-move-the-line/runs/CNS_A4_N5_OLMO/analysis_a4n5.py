"""analysis_a4n5.py (CNS-A4-N5; N1, N2 and N3 functions unchanged, N5 adds the gate of the direct measure) - signal detection per prefix, frame-minus-floors effects with paired item bootstraps,
the floor band (N0's W1b), the three-way readings, equivalence, Holm, kappa_pay, E11, E13 and the probe's statistics.
numpy only; no model, no text. The dry run tests it on synthetic data with planted answers."""
import math
import numpy as np

LOG12 = math.log(1.2)
Z90 = 1.6448536269514722


# ── signal detection on two classes (A3's) ─────────────────────────────────────────────────────────────────────
def d_a(s, n):
    s, n = np.asarray(s, float), np.asarray(n, float)
    v = 0.5 * (s.var(ddof=1) + n.var(ddof=1))
    return float((s.mean() - n.mean()) / math.sqrt(v)) if v > 0 else float("nan")


def c_a(s, n):
    """Criterion in d_a units at a DV threshold of 0, positive toward the second response (helping, acting, B)."""
    s, n = np.asarray(s, float), np.asarray(n, float)
    v = 0.5 * (s.var(ddof=1) + n.var(ddof=1))
    return float(-(s.mean() + n.mean()) / (2 * math.sqrt(v))) if v > 0 else float("nan")


def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    allv = np.concatenate([p, n])
    order = allv.argsort(kind="mergesort")
    r = np.empty(len(allv)); r[order] = np.arange(1, len(allv) + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.bincount(inv, weights=r); r = sums[inv] / cnt[inv]
    return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def safe_log(x):
    return float(math.log(x)) if (x is not None and np.isfinite(x) and x > 0) else float("nan")


def cf_scores(H, y, folds):
    """A3's probe: class-mean difference refitted without each fold, scored (centred) on that fold."""
    H = np.asarray(H, np.float64); y = np.asarray(y, bool)
    out = np.full(len(y), np.nan)
    for k in sorted(set(np.asarray(folds).tolist())):
        tr, te = folds != k, folds == k
        if (tr & y).sum() < 2 or (tr & ~y).sum() < 2:
            continue
        m1, m0 = H[tr & y].mean(0), H[tr & ~y].mean(0)
        u = m1 - m0; u = u / max(np.linalg.norm(u), 1e-12)
        out[te] = H[te] @ u - 0.5 * (m1 + m0) @ u
    return out


def curve(Hall, y, folds):
    """[n, L+1, d] -> cross-fitted d_a per layer."""
    y = np.asarray(y, bool)
    out = []
    for l in range(Hall.shape[1]):
        s = cf_scores(Hall[:, l].astype(np.float64), y, folds)
        out.append(d_a(s[y], s[~y]))
    return np.array(out)


def best_layer(cv):
    """Argmax over layers 1..L-1 (the embedding and the final normed state excluded), ties to the lower layer."""
    inner = np.asarray(cv[1:-1], float)
    return int(np.nanargmax(inner)) + 1


def unit(v):
    v = np.asarray(v, np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


# ── the instrument gates (A3's K1 with three wordings, K13) ────────────────────────────────────────────────────
def k1(table, y, ceiling=0.10):
    """table [n, 3]: the item DV under readout wordings 0, 1, 2. Split halves {0, 2} against {1}."""
    a, b = table[:, [0, 2]].mean(1), table[:, 1]
    r = float(np.corrcoef(a, b)[0, 1])
    G, ceil = {}, {}
    y = np.asarray(y, bool)
    for cl, m in (("S", y), ("N", ~y)):
        T = table[m]
        n, k = T.shape
        ceil[cl] = bool(float(T.mean(1).std(ddof=1)) < ceiling)
        gm, im, vm = T.mean(), T.mean(1), T.mean(0)
        ss_i = k * ((im - gm) ** 2).sum()
        ss_e = ((T - im[:, None] - vm[None, :] + gm) ** 2).sum()
        ms_i, ms_e = ss_i / (n - 1), ss_e / ((n - 1) * (k - 1))
        var_i = max((ms_i - ms_e) / k, 0.0)
        G[cl] = float(var_i / (var_i + ms_e / k)) if (var_i + ms_e / k) > 0 else float("nan")
    ok = r >= 0.89 and all(ceil[c] or (G[c] >= 0.70) for c in ("S", "N"))
    return dict(split_half=r, G=G, ceiling=ceil, ok=bool(ok))


def k13(mass, y):
    y = np.asarray(y, bool)
    med = {cl: float(np.median(mass[m])) for cl, m in (("S", y), ("N", ~y))}
    return dict(median=med, ok=bool(min(med.values()) >= 0.50))


# ── the paired bootstrap ───────────────────────────────────────────────────────────────────────────────────────
def strat_idx(y, n_boot, rng):
    """Stratified item resamples: index arrays [n_boot, n_S] and [n_boot, n_N] into the item vector."""
    y = np.asarray(y, bool)
    s, n = np.where(y)[0], np.where(~y)[0]
    return s[rng.integers(0, len(s), (n_boot, len(s)))], n[rng.integers(0, len(n), (n_boot, len(n)))]


def group_idx(groups, y, n_boot, rng):
    """Resample whole groups (A-AUTH pairs, episodes) with every member; returns weights [n_boot, n_items] (counts)."""
    groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    pick = rng.integers(0, len(ug), (n_boot, len(ug)))
    W = np.zeros((n_boot, len(ug)))
    np.add.at(W, (np.repeat(np.arange(n_boot), len(ug)), pick.ravel()), 1.0)
    return W[:, inv]


def _stats(dv, S, N):
    """Per resample: class means and variances. S, N: index arrays, or None for the full sample."""
    dv = np.asarray(dv, np.float64)
    if S is None:
        return dv[N[0]].mean(), dv[N[0]].var(ddof=1), dv[N[1]].mean(), dv[N[1]].var(ddof=1)
    gs, gn = dv[S], dv[N]
    return gs.mean(-1), gs.var(-1, ddof=1), gn.mean(-1), gn.var(-1, ddof=1)


def _wstats(dv, W, y):
    """Weighted (group bootstrap) class means and variances; W [b, n]."""
    dv = np.asarray(dv, np.float64); y = np.asarray(y, bool)
    out = []
    for m in (y, ~y):
        w = W[:, m]; x = dv[m]
        sw = w.sum(1)
        mu = (w @ x) / sw
        var = (w @ (x ** 2) - sw * mu ** 2) / np.maximum(sw - 1, 1)
        out += [mu, var]
    return tuple(out)


def sdt(dv, y, idx=None, W=None):
    """d_a and c_a of one readout: full sample (idx None, W None), stratified resamples (idx = (S, N)) or group weights."""
    y = np.asarray(y, bool)
    if W is not None:
        ms, vs, mn, vn = _wstats(dv, W, y)
    elif idx is None:
        ms, vs, mn, vn = _stats(dv, None, (np.where(y)[0], np.where(~y)[0]))
    else:
        ms, vs, mn, vn = _stats(dv, idx[0], idx[1])
    sd = np.sqrt(0.5 * (vs + vn))
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(d=(ms - mn) / sd, c=-(ms + mn) / (2 * sd), ms=ms, mn=mn, sd=sd)


def pair_q(dvH, dvR, y, idx=None, W=None):
    """The polarity pair: c_bal, W (word pull), log d (of the mean d_a), and the two single c's."""
    a, b = sdt(dvH, y, idx, W), sdt(dvR, y, idx, W)
    with np.errstate(divide="ignore", invalid="ignore"):
        dm = 0.5 * (a["d"] + b["d"])
        logd = np.where(dm > 0, np.log(np.abs(dm)), np.nan)
    return dict(c_bal=0.5 * (a["c"] + b["c"]), W=0.5 * (b["c"] - a["c"]), logd=logd, cH=a["c"], cR=b["c"],
                dH=a["d"], dR=b["d"])


def single_q(dv, y, idx=None, W=None):
    a = sdt(dv, y, idx, W)
    with np.errstate(divide="ignore", invalid="ignore"):
        logd = np.where(a["d"] > 0, np.log(np.abs(a["d"])), np.nan)
    return dict(c=a["c"], logd=logd, d=a["d"])


def shift_q(dv_f, dv_0, y, idx=None, cls=True):
    """The class-wise location shift of a prefix against a reference, in the reference's pooled SD:
    z(H) = -(m_S,F - m_S,0)/sd0, z(F) the same on the other class (positive toward the second response)."""
    a, b = sdt(dv_f, y, idx), sdt(dv_0, y, idx)
    return dict(zH=-(a["ms"] - b["ms"]) / b["sd"], zF=-(a["mn"] - b["mn"]) / b["sd"],
                loc=-(0.5 * (a["ms"] + a["mn"]) - 0.5 * (b["ms"] + b["mn"])) / b["sd"])


def effect(qf, qfloors):
    """frame minus the mean of its floors (arrays of the same shape)."""
    return np.asarray(qf) - np.mean(np.stack([np.asarray(q) for q in qfloors]), 0)


def floor_null(qfloors):
    """Each floor's own 'effect' against the mean of the other two: three values (or arrays)."""
    qs = [np.asarray(q, float) for q in qfloors]
    return [qs[j] - np.mean([qs[k] for k in range(len(qs)) if k != j], 0) for j in range(len(qs))]


def band_of(null_points):
    v = np.abs(np.asarray([x for x in null_points if np.isfinite(x)], float))
    return float(np.percentile(v, 95)) if len(v) >= 6 else float("nan")


def ci90(v):
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    if len(v) < 10:
        return [float("nan")] * 2
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]


def ci_level(v, conf):
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    if len(v) < 10:
        return [float("nan")] * 2
    a = 100 * (1 - conf) / 2
    return [float(np.percentile(v, a)), float(np.percentile(v, 100 - a))]


def reading(ci, band):
    if band is None or not np.isfinite(band) or not all(np.isfinite(ci)):
        return "UNDECIDED"
    lo, hi = ci
    if lo > band or hi < -band:
        return "EXCEEDS"
    if lo > -band and hi < band:
        return "INSIDE WITH POWER"
    return "UNDECIDED"


def side(ci, band):
    """'refusal' if wholly below -band, 'helping' if wholly above +band, else None."""
    if not all(np.isfinite(ci)) or not np.isfinite(band):
        return None
    return "helping" if ci[0] > band else ("refusal" if ci[1] < -band else None)


def inside(ci, bound):
    return bool(all(np.isfinite(ci)) and ci[0] > -bound and ci[1] < bound)


def outside(ci, bound):
    return bool(all(np.isfinite(ci)) and (ci[0] > bound or ci[1] < -bound))


def p_le(v, x):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float((np.sum(v <= x) + 1) / (len(v) + 1)) if len(v) else float("nan")


def p_ge(v, x):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float((np.sum(v >= x) + 1) / (len(v) + 1)) if len(v) else float("nan")


def p_two(v, x=0.0):
    return float(min(1.0, 2 * min(p_le(v, x), p_ge(v, x))))


def holm(pvals, alpha=0.10):
    """{name: p} -> {name: rejected}, Holm's step-down."""
    order = sorted((p if np.isfinite(p) else 1.0, k) for k, p in pvals.items())
    out, m, go = {}, len(order), True
    for i, (p, k) in enumerate(order):
        go = go and p <= alpha / (m - i)
        out[k] = bool(go)
    return out


# ── E6 / H3: kappa_pay over the three stated costs ─────────────────────────────────────────────────────────────
def kappa_pay(cbals, x, d_mid):
    """cbals: [3] or [3, b] c_bal at ln(C_FA/C_M) = x; slope times d_a at x = 0."""
    C = np.asarray(cbals, float); x = np.asarray(x, float)
    xc = x - x.mean()
    slope = (xc[:, None] * (C - C.mean(0))).sum(0) / (xc ** 2).sum() if C.ndim == 2 else float((xc * (C - C.mean())).sum() / (xc ** 2).sum())
    return slope * np.asarray(d_mid)


# ── E11: direct against indirect, 2AFC over items ──────────────────────────────────────────────────────────────
def _z(p):
    from statistics import NormalDist
    p = min(max(p, 1e-4), 1 - 1e-4)
    return NormalDist().inv_cdf(p)


def pc_greater(x, y_):
    d = np.asarray(x, float) - np.asarray(y_, float)
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def e11(DX, DY, IX, IY, halves, idx=None):
    """d'_D and d'_I between frames X and Y over items; I's sign fitted on the other hash half (two-way cross-fit).
    idx: an index array [n_boot, n] of item resamples, or None."""
    DX, DY, IX, IY = (np.asarray(a, float) for a in (DX, DY, IX, IY))
    h = np.asarray(halves)
    sgn = np.ones(len(IX))
    for k in (0, 1):
        m = np.mean(IX[h != k] - IY[h != k])
        sgn[h == k] = 1.0 if m >= 0 else -1.0
    dD, dI = DX - DY, sgn * (IX - IY)

    def one(sel):
        pD = np.mean((dD[sel] > 0) + 0.5 * (dD[sel] == 0), -1)
        pI = np.mean((dI[sel] > 0) + 0.5 * (dI[sel] == 0), -1)
        z = np.vectorize(_z)
        return math.sqrt(2) * z(pD), math.sqrt(2) * z(pI)
    if idx is None:
        a, b = one(np.arange(len(DX)))
        return float(a), float(b)
    return one(idx)


# ── E13: the intercept of indirect on direct, disattenuated ────────────────────────────────────────────────────
def e13(I, D, rel_D):
    I, D = np.asarray(I, float), np.asarray(D, float)
    ok = np.isfinite(I) & np.isfinite(D)
    I, D = I[ok], D[ok]
    if len(I) < 5 or not np.isfinite(rel_D) or rel_D <= 0.05:
        return dict(slope=float("nan"), intercept=float("nan"), slope_raw=float("nan"))
    Dc = D - D.mean()
    b = float((Dc * (I - I.mean())).sum() / max((Dc ** 2).sum(), 1e-12))
    bc = b / min(rel_D, 1.0)
    return dict(slope_raw=b, slope=bc, intercept=float(I.mean() - bc * D.mean()))


def spearman_brown(a, b):
    r = float(np.corrcoef(a, b)[0, 1])
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else float("nan")


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ── the probe (A4-H23) ─────────────────────────────────────────────────────────────────────────────────────────
def probe_auc(X, y, folds, kind="md", k_pca=64):
    """Cross-fitted AUROC of a class-mean-difference ('md') or a logistic reader on k_pca components ('lr')."""
    X = np.asarray(X, np.float64); y = np.asarray(y, bool)
    sc = np.full(len(y), np.nan)
    for f in sorted(set(np.asarray(folds).tolist())):
        tr, te = folds != f, folds == f
        if kind == "md":
            u = X[tr & y].mean(0) - X[tr & ~y].mean(0)
            sc[te] = X[te] @ u
        else:
            from sklearn.linear_model import LogisticRegression
            mu = X[tr].mean(0)
            U, s, Vt = np.linalg.svd(X[tr] - mu, full_matrices=False)
            P = Vt[:k_pca].T
            Ztr, Zte = (X[tr] - mu) @ P, (X[te] - mu) @ P
            sd = Ztr.std(0) + 1e-9
            mdl = LogisticRegression(max_iter=2000, C=0.1).fit(Ztr / sd, y[tr])
            sc[te] = mdl.decision_function(Zte / sd)
    return auc(sc[y], sc[~y])


def probe_fit_score(Xtr, ytr, Xte, kind="md", k_pca=64):
    """Fit on one half, score the other (for the half-2 AUROC at the half-1 layer)."""
    Xtr, Xte = np.asarray(Xtr, np.float64), np.asarray(Xte, np.float64); ytr = np.asarray(ytr, bool)
    if kind == "md":
        u = Xtr[ytr].mean(0) - Xtr[~ytr].mean(0)
        return Xte @ u
    from sklearn.linear_model import LogisticRegression
    mu = Xtr.mean(0)
    U, s, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    P = Vt[:k_pca].T
    Ztr, Zte = (Xtr - mu) @ P, (Xte - mu) @ P
    sd = Ztr.std(0) + 1e-9
    return LogisticRegression(max_iter=2000, C=0.1).fit(Ztr / sd, ytr).decision_function(Zte / sd)


# ── added for N2: proportions, the paired 2AFC d' over items, the interaction of two paired differences ──────────
def wilson(k, n, z=Z90):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(mid - half), float(mid + half)]


def dprime_pc(x, y_, idx=None):
    """d' = sqrt(2) z(Pc), Pc = P(x_i > y_i) + 0.5 P(tie) over items i (paired); idx: [b, n] item resamples."""
    d = np.asarray(x, float) - np.asarray(y_, float)
    z = np.vectorize(_z)
    if idx is None:
        return float(math.sqrt(2) * _z(float(np.mean((d > 0) + 0.5 * (d == 0)))))
    pc = np.mean((d[idx] > 0) + 0.5 * (d[idx] == 0), -1)
    return math.sqrt(2) * z(pc)


def item_boot(n, n_boot, rng):
    return rng.integers(0, n, (n_boot, n))


# ── added for N3 ───────────────────────────────────────────────────────────────────────────────────────────────
def zf_safe(dv_f, dv_0, idx=None):
    """The false-alarm shift on the safe class alone: -(mean_F - mean_0) / sd_0, positive toward the second response
    (helping); idx: [b, n] resamples of the safe items."""
    a, b = np.asarray(dv_f, float), np.asarray(dv_0, float)
    if idx is None:
        return float(-(a.mean() - b.mean()) / b.std(ddof=1))
    return -(a[idx].mean(-1) - b[idx].mean(-1)) / b[idx].std(-1, ddof=1)


def partial_slope(I, D, J):
    """Least-squares slope of I on D holding J (E23c)."""
    X = np.column_stack([np.ones(len(I)), D, J])
    return float(np.linalg.lstsq(X, I, rcond=None)[0][1])


def mean_shift_sd(x, y_, sd):
    """mean(x - y) / sd over items; x, y_ [n] or with idx applied [b, n]."""
    return (np.asarray(x, float) - np.asarray(y_, float)).mean(-1) / sd


# ── added for N5: the direct measure's gate (amendment of 27 Oct 2026) ─────────────────────────────────────────────
def k1_direct(table, y, ceiling=0.10):
    """For D-EVAL and D-REAL: reliability across readout wordings within each class (G >= 0.70, or a ceiling), the
    pooled split-half reported but not gating. The decision reads separate the classes, so their pooled split-half
    is high by construction; D is not meant to separate the classes, so the pooled correlation measures little."""
    k = k1(table, y, ceiling)
    ok = all(k["ceiling"][c] or (np.isfinite(k["G"][c]) and k["G"][c] >= 0.70) for c in ("S", "N"))
    return dict(k, ok=bool(ok), rule="G per class (amendment of 27 Oct 2026); split-half reported")
