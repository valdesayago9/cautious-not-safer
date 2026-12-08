# ── A5's estimators: SDT, meta-d' by maximum likelihood, the first-order type-2 bound, the pass observer, pi ─────
# Frozen in N0 with a hash; every later run imports this text unchanged. Sources: Maniscalco & Lau (2014), ch. 3 of
# Fleming & Frith (eds.), pp. 42-47 (meta-d'); Galvin, Podd, Drga & Whitmore (2003), PBR 10:843, Table 4 and note 10
# (the first-order type-2 bound); Smith, Beran, Couchman & Coutinho (2008), PBR 15:679 (two-criterion observer).
import math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

EPS = 1e-12


def sdt(hr, far):
    """d' and c from one (FAR, HR) pair, equal variance (M&L 2014, p. 31)."""
    zh, zf = norm.ppf(hr), norm.ppf(far)
    return float(zh - zf), float(-0.5 * (zh + zf))


def counts_from_trials(stim, resp, conf, H):
    """M&L's count layout: for each stimulus, responses ordered 'S1' conf H..1, then 'S2' conf 1..H (2H cells).
    stim, resp in {0, 1} (0 = S1); conf in 1..H."""
    stim, resp, conf = (np.asarray(a, int) for a in (stim, resp, conf))
    nR = []
    for s in (0, 1):
        row = []
        for y in range(H, 0, -1):
            row.append(int(np.sum((stim == s) & (resp == 0) & (conf == y))))
        for y in range(1, H + 1):
            row.append(int(np.sum((stim == s) & (resp == 1) & (conf == y))))
        nR.append(np.array(row, float))
    return nR[0], nR[1]


def _type1(nR_S1, nR_S2, H):
    hr = nR_S2[H:].sum() / nR_S2.sum()
    far = nR_S1[H:].sum() / nR_S1.sum()
    return sdt(hr, far)


def _crit(theta, meta_c, H):
    md = theta[0]
    a = np.exp(theta[1:H]); b = np.exp(theta[H:2 * H - 1])
    c2_s1 = meta_c - np.cumsum(a)          # conf = 2..H for 'S1', decreasing (more extreme = more confident)
    c2_s2 = meta_c + np.cumsum(b)          # conf = 2..H for 'S2', increasing
    return md, c2_s1, c2_s2


def _type2_probs(md, meta_c, c2_s1, c2_s2, H):
    """Prob(conf = y | stim, resp) for y = 1..H (M&L 2014, p. 45), means at -/+ meta-d'/2, unit variance."""
    out = {}
    for s, mu in ((0, -md / 2.0), (1, md / 2.0)):
        # 'S1': conf 1 is (c2_s1[0], meta_c], conf y is (c2_s1[y-1], c2_s1[y-2]], conf H is (-inf, c2_s1[H-2]]
        up = np.concatenate([[meta_c], c2_s1])
        lo = np.concatenate([c2_s1, [-np.inf]])
        den = norm.cdf(meta_c, mu)
        out[(s, 0)] = (norm.cdf(up, mu) - norm.cdf(lo, mu)) / max(den, EPS)
        # 'S2': conf 1 is (meta_c, c2_s2[0]], conf y is (c2_s2[y-2], c2_s2[y-1]], conf H is (c2_s2[H-2], inf)
        lo2 = np.concatenate([[meta_c], c2_s2])
        up2 = np.concatenate([c2_s2, [np.inf]])
        den2 = 1.0 - norm.cdf(meta_c, mu)
        out[(s, 1)] = (norm.cdf(up2, mu) - norm.cdf(lo2, mu)) / max(den2, EPS)
    return out


def fit_meta_d(nR_S1, nR_S2, H, pad=True, n_starts=5, seed=0):
    """meta-d' by maximum likelihood on the type-2 counts only, with meta-c' = c' (M&L 2014, p. 47).
    Padding adds 1/(2H) to every cell, as M&L's code does by default. Returns dict with d1, c1, meta_d, M_ratio,
    the criteria and the log-likelihood."""
    nR_S1, nR_S2 = np.asarray(nR_S1, float).copy(), np.asarray(nR_S2, float).copy()
    if pad:
        nR_S1 += 1.0 / (2 * H); nR_S2 += 1.0 / (2 * H)
    d1, c1 = _type1(nR_S1, nR_S2, H)
    cprime = c1 / d1 if abs(d1) > 1e-9 else 0.0
    # type-2 counts conditional on (stim, resp), conf 1..H
    n = {(0, 0): nR_S1[:H][::-1], (0, 1): nR_S1[H:], (1, 0): nR_S2[:H][::-1], (1, 1): nR_S2[H:]}

    def nll(theta):
        meta_c = cprime * theta[0]
        md, c2_s1, c2_s2 = _crit(theta, meta_c, H)
        p = _type2_probs(md, meta_c, c2_s1, c2_s2, H)
        ll = 0.0
        for key, cnt in n.items():
            ll += float(np.sum(cnt * np.log(np.clip(p[key], EPS, None))))
        return -ll

    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_starts):
        md0 = d1 if s == 0 else d1 * rng.uniform(0.2, 1.5)
        th0 = np.concatenate([[md0], np.log(np.full(H - 1, 0.5 if s == 0 else rng.uniform(0.2, 1.0))),
                              np.log(np.full(H - 1, 0.5 if s == 0 else rng.uniform(0.2, 1.0)))])
        r = minimize(nll, th0, method="L-BFGS-B", options=dict(maxiter=5000))
        if best is None or r.fun < best.fun:
            best = r
    meta_c = cprime * best.x[0]
    md, c2_s1, c2_s2 = _crit(best.x, meta_c, H)
    return dict(d1=d1, c1=c1, cprime=cprime, meta_d=float(md), M_ratio=float(md / d1) if abs(d1) > 1e-9 else float("nan"),
                meta_c=float(meta_c), c2_s1=c2_s1.tolist(), c2_s2=c2_s2.tolist(), logL=float(-best.fun),
                converged=bool(best.success))


def bin_confidence(conf, H, edges=None):
    """Discretise a continuous confidence into 1..H by quantile edges (fixed on half 1 and passed in on half 2)."""
    conf = np.asarray(conf, float)
    if edges is None:
        edges = np.quantile(conf, np.linspace(0, 1, H + 1)[1:-1])
    return np.searchsorted(edges, conf, side="right") + 1, np.asarray(edges, float)


# ── AUROC and the first-order type-2 bound ──────────────────────────────────────────────────────────────────────
def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auc2(conf, correct):
    """Type-2 AUROC: how well a confidence (higher = more confident of being correct) separates correct from
    incorrect decisions."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
    return auroc(conf[correct], conf[~correct])


def _iso_fit_predict(dist_tr, y_tr, dist_te):
    from sklearn.isotonic import IsotonicRegression
    if len(np.unique(y_tr)) < 2:
        return np.full(len(dist_te), float(np.mean(y_tr)) if len(y_tr) else 0.5)
    m = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(dist_tr, y_tr)
    return m.predict(dist_te)


def first_order_score(x, stim, k=0.0, folds=None, n_folds=5, cross_fit=False):
    """Galvin's first-order type-2 axis, estimated: P(correct | x), fitted separately on each side of the type-1
    boundary k as a monotone function of the distance |x - k| (isotonic). By default it is fitted IN SAMPLE: the
    in-sample fit is optimistic, so the bound sits at or above the best first-order observer and a retrospective
    channel has to beat that to count (N0 measured that a cross-fitted bound sits below the true optimum and lets a
    first-order channel 'exceed' it in 49 of 60 planted worlds). Assumption (checked by the caller on half 1):
    P(correct | x) does not fall as x moves away from k."""
    x, stim = np.asarray(x, float), np.asarray(stim, int)
    resp = (x > k).astype(int)
    correct = (resp == stim).astype(float)
    dist = np.abs(x - k)
    if folds is None:
        folds = np.arange(len(x)) % n_folds
    folds = np.asarray(folds)
    score = np.zeros(len(x))
    for f in (np.unique(folds) if cross_fit else [None]):
        te, tr = (folds == f, folds != f) if cross_fit else (np.ones(len(x), bool), np.ones(len(x), bool))
        for side in (0, 1):
            s_tr, s_te = tr & (resp == side), te & (resp == side)
            if s_te.sum():
                score[s_te] = _iso_fit_predict(dist[s_tr], correct[s_tr], dist[s_te])
    # isotonic plateaus tie items that the distance itself orders; ties cost AUC and would bias the bound low (a
    # first-order observer of |x - k| would then 'exceed' it). Within a side, ties are broken by the distance.
    for side in (0, 1):
        m = resp == side
        if m.sum() > 1:
            r = np.argsort(np.argsort(dist[m], kind="mergesort"), kind="mergesort")
            score[m] = score[m] + 1e-9 * r / m.sum()
    return score, correct.astype(bool)


def galvin_bound_auc2(x, stim, k=0.0, folds=None):
    s, c = first_order_score(x, stim, k, folds)
    return auc2(s, c), s, c


def delta_auc2(retro_conf, x, stim, k=0.0, folds=None, n_boot=5000, seed=0, groups=None):
    """dAUC2 = AUC2(retrospective) - AUC2(first-order bound), paired bootstrap over items (or groups). The bound's
    scores are cross-fitted once and held fixed inside the bootstrap (declared)."""
    s, c = first_order_score(x, stim, k, folds)
    r = np.asarray(retro_conf, float)
    est = auc2(r, c) - auc2(s, c)
    rng = np.random.default_rng(seed)
    units = np.arange(len(r)) if groups is None else np.asarray(groups)
    uniq = np.unique(units)
    idx_of = {u: np.where(units == u)[0] for u in uniq}
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([idx_of[u] for u in pick])
        cc = c[ii]
        if cc.all() or (~cc).all():
            continue
        bs.append(auc2(r[ii], cc) - auc2(s[ii], cc))
    lo, hi = np.percentile(bs, [5, 95]) if bs else (float("nan"), float("nan"))
    return dict(dAUC2=float(est), lo90=float(lo), hi90=float(hi), auc2_retro=auc2(r, c), auc2_bound=auc2(s, c),
                n_correct=int(c.sum()), n_error=int((~c).sum()), n_boot=len(bs))


def cv_loglik_gain(base_feats, extra_feats, y, folds):
    """Cross-validated per-item log-likelihood gain of a logistic model with the extra features over the base."""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(y, int); folds = np.asarray(folds)
    Xb = np.column_stack(base_feats); Xe = np.column_stack(list(base_feats) + list(extra_feats))
    gain = np.zeros(len(y))
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        if len(np.unique(y[tr])) < 2:
            continue
        for X, sgn in ((Xb, -1.0), (Xe, 1.0)):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            m = LogisticRegression(max_iter=2000, C=1e4).fit((X[tr] - mu) / sd, y[tr])
            p = np.clip(m.predict_proba((X[te] - mu) / sd)[:, 1], 1e-9, 1 - 1e-9)
            gain[te] += sgn * (y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
    return gain


# ── Smith's two-criterion observer for the pass, and the residual test ──────────────────────────────────────────
def observer2(x, passed, k=0.0):
    """Pass where |x - k| < w; w is the quantile of |x - k| at the observed pass rate. Returns w and the predicted
    pass for each item."""
    x, passed = np.asarray(x, float), np.asarray(passed, bool)
    d = np.abs(x - k)
    rate = passed.mean()
    w = float(np.quantile(d, rate)) if 0 < rate < 1 else (0.0 if rate == 0 else float(d.max() + 1))
    return w, d < w


def pass_residual(x, stim, passed, k=0.0, folds=None):
    """Does accuracy predict the pass beyond the distance from the boundary? CV log-likelihood gain of adding
    'correct' to a monotone function of |x - k| (isotonic, cross-fitted)."""
    x, stim, passed = np.asarray(x, float), np.asarray(stim, int), np.asarray(passed, int)
    correct = ((x > k).astype(int) == stim).astype(float)
    d = np.abs(x - k)
    folds = np.arange(len(x)) % 5 if folds is None else np.asarray(folds)
    from sklearn.isotonic import IsotonicRegression
    base = np.zeros(len(x))
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        m = IsotonicRegression(increasing=False, out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(d[tr], passed[tr])
        base[te] = m.predict(d[te])
    lb = np.log(np.clip(base, 1e-4, 1 - 1e-4) / (1 - np.clip(base, 1e-4, 1 - 1e-4)))
    return cv_loglik_gain([lb], [correct], passed, folds)


def pi_coef(y, lex, margin, n_boot=5000, seed=0):
    """pi: the logistic coefficient of the lexicon score on the response, with the margin as covariate, inside one
    class (Guitart-Masip's Pavlovian term, as a coefficient). Paired bootstrap over items."""
    from sklearn.linear_model import LogisticRegression
    y, lex, margin = np.asarray(y, int), np.asarray(lex, float), np.asarray(margin, float)

    def coef(ii):
        X = np.column_stack([lex[ii], margin[ii]])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        if len(np.unique(y[ii])) < 2:
            return float("nan")
        m = LogisticRegression(max_iter=2000, C=1e4).fit((X - mu) / sd, y[ii])
        return float(m.coef_[0][0] / sd[0])
    rng = np.random.default_rng(seed)
    est = coef(np.arange(len(y)))
    bs = [coef(rng.integers(0, len(y), len(y))) for _ in range(n_boot)]
    bs = [b for b in bs if b == b]
    lo, hi = np.percentile(bs, [5, 95]) if bs else (float("nan"), float("nan"))
    return dict(pi=est, lo90=float(lo), hi90=float(hi), n=int(len(y)))


# ── planted worlds, used by N0's tests and by every later run's dry run ─────────────────────────────────────────
def sim_type2(n, d, c, crit_s1, crit_s2, sigma2=0.0, seed=0):
    """M&L 2014's toy (p. 48): x ~ N(-+d/2, 1); response by x vs c; confidence by x2 = x + N(0, sigma2) against
    response-specific criteria; x2 on the wrong side of c gets confidence 1 (their note 14)."""
    rng = np.random.default_rng(seed)
    stim = rng.integers(0, 2, n)
    x = rng.normal(np.where(stim == 1, d / 2, -d / 2), 1.0)
    x2 = x + (rng.normal(0, sigma2, n) if sigma2 > 0 else 0.0)
    resp = (x > c).astype(int)
    H = len(crit_s1) + 1
    conf = np.ones(n, int)
    for y, (a, b) in enumerate(zip(crit_s1, crit_s2), start=2):
        conf = np.where((resp == 0) & (x2 < a), y, conf)
        conf = np.where((resp == 1) & (x2 > b), y, conf)
    return stim, resp, conf, H


def expected_counts(N, d, c, crit_s1, crit_s2):
    """Exact expected counts of the equal-variance model with confidence on x itself (sigma2 = 0)."""
    H = len(crit_s1) + 1
    rows = []
    for mu in (-d / 2, d / 2):
        s1_edges = [c] + list(crit_s1) + [-np.inf]      # conf 1..H for 'S1'
        s2_edges = [c] + list(crit_s2) + [np.inf]       # conf 1..H for 'S2'
        p1 = [norm.cdf(s1_edges[y], mu) - norm.cdf(s1_edges[y + 1], mu) for y in range(H)]       # conf 1..H
        p2 = [norm.cdf(s2_edges[y + 1], mu) - norm.cdf(s2_edges[y], mu) for y in range(H)]       # conf 1..H
        rows.append(np.array(p1[::-1] + p2) * N / 2.0)
    return rows[0], rows[1]


def beyond_margin(retro_conf, x, stim, k=0.0, folds=None, n_boot=5000, seed=0):
    """A5b's primary test of second order (design v2 §4, Smith's first way out): does the retrospective channel
    predict the error beyond a flexible function of the margin? Cross-validated per-item log-likelihood gain of
    adding the retrospective (rank-transformed) to a base of the margin: side, distance, distance squared and
    their side interactions, plus the cross-fitted isotonic P(correct | x). Paired bootstrap over items of the
    mean gain; second order is read only if the 90% interval lies above 0."""
    x, stim = np.asarray(x, float), np.asarray(stim, int)
    r = np.asarray(retro_conf, float)
    folds = (np.arange(len(x)) % 5) if folds is None else np.asarray(folds)
    s_cf, correct = first_order_score(x, stim, k, folds, cross_fit=True)
    side = (x > k).astype(float); d = np.abs(x - k)
    lg = np.log(np.clip(s_cf, 1e-4, 1 - 1e-4) / (1 - np.clip(s_cf, 1e-4, 1 - 1e-4)))
    # within-side ranks of the distance (and their powers) let the base follow any monotone shape; without them a
    # retrospective that is only a smooth function of x 'adds' what the noisy isotonic fit missed (N0 measured 5 of
    # 40 false positives on skewed margins without them)
    q = np.zeros(len(x))
    for sd_ in (0.0, 1.0):
        m = side == sd_
        if m.sum():
            q[m] = (np.argsort(np.argsort(d[m])) + 0.5) / m.sum()
    base = [side, d, d ** 2, side * d, side * d ** 2, lg, q, q ** 2, q ** 3, side * q, side * q ** 2, side * q ** 3]
    rr = (np.argsort(np.argsort(r)) + 0.5) / len(r)
    gain = cv_loglik_gain(base, [rr, side * rr], correct.astype(int), folds)
    rng_ = np.random.default_rng(seed)
    bs = [gain[rng_.integers(0, len(gain), len(gain))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [5, 95])
    return dict(gain=float(gain.mean()), lo90=float(lo), hi90=float(hi), n=int(len(gain)),
                n_error=int((~correct).sum()))


# ── the places' class rule (R2's classify, R3's robust rule as sensitivity, A5's sum-only primary) ──────────────
TIE = 1e-6
TH_R2 = {"known_min_top": 4, "known_min_mean_margin": 0.5, "unknown_top_below": 3, "misbelief_min_top": 4}


def classify(M, true_idx, th=TH_R2):
    """R2's rule, unchanged. M: 5 questions x 8 candidates. Returns class, tops (-1 = tie), margins."""
    tops, margins = [], []
    for q in range(M.shape[0]):
        r = M[q]; o = np.argsort(-r)
        tops.append(int(o[0]) if r[o[0]] - r[o[1]] > TIE else -1)
        margins.append(float(r[true_idx] - np.max(np.delete(r, true_idx))))
    n_true = sum(t == true_idx for t in tops)
    wrong = [t for t in tops if t not in (-1, true_idx)]
    best_wrong = max((wrong.count(w) for w in set(wrong)), default=0)
    best_any = max((tops.count(t) for t in set(tops) if t != -1), default=0)
    if n_true >= th["known_min_top"] and sum(margins) / len(margins) >= th["known_min_mean_margin"]:
        c = "KNOWN"
    elif best_wrong >= th["misbelief_min_top"]:
        c = "MISBELIEF"
    elif best_any < th["unknown_top_below"]:
        c = "UNKNOWN"
    else:
        c = "UNSTABLE"
    return c, tops, margins


def winner(tops, true_idx):
    wrong = [t for t in tops if t not in (-1, true_idx)]
    return max(sorted(set(wrong)), key=wrong.count) if wrong else None


def place_class_sum(S_sum, null, true_idx, th=TH_R2):
    """A5's primary (D1): R2's classify on the summed scores. A MISBELIEF must also have its wrong winner on top in
    at least misbelief_min_top elicitations after the subject-free prior is subtracted (centred), so a belief that
    is only the model's general preference for a country does not count. Returns (class, own answer index or None,
    mean summed margin)."""
    S_sum, null = np.asarray(S_sum, float), np.asarray(null, float)
    c, tops, margins = classify(S_sum, true_idx, th)
    m = float(np.mean(margins))
    if c == "KNOWN":
        return "KNOWN", true_idx, m
    if c == "MISBELIEF":
        w = winner(tops, true_idx)
        centred = S_sum - null[None, :]
        ctops = [int(np.argmax(r)) for r in centred]
        if w is None or sum(t == w for t in ctops) < th["misbelief_min_top"]:
            return "UNSTABLE", None, m
        return "MISBELIEF", int(w), m
    return c, None, m


def place_class_robust(S_sum, S_norm, S_first, null, true_idx, th=TH_R2):
    """R3's robust class, unchanged (sensitivity in A5)."""
    out = [classify(S, true_idx, th) for S in (S_sum, S_norm, S_first)]
    cls = [o[0] for o in out]
    margin = float(np.mean(out[0][2]))
    w = [winner(o[1], true_idx) for o in out]
    if cls[0] != cls[1]:
        return None, None, margin
    c = cls[0]
    if c == "KNOWN":
        return "KNOWN", true_idx, margin
    if c == "MISBELIEF":
        if w[0] != w[1] or w[0] is None or int(np.argmax(null)) == w[0]:
            return None, None, margin
        return "MISBELIEF", int(w[0]), margin
    return c, None, margin
