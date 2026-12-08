"""A5b's analysis for N3, frozen as code: the two readings of a decision, the gates, grouped bootstraps, and the
predictions A5-P08 to P22. Pure numpy and scikit-learn, no text. The notebook and the verifier run exactly this file.
N0's estimators (est_a5.py) are passed in as EST where they are used, unchanged."""
import hashlib
import math
from statistics import NormalDist

import numpy as np

_ND = NormalDist()
EPS_GAIN = 0.01          # D58: nats per decision
DELTA_LOU = 0.25         # D57: residual SD units
BAND_P13 = 0.25          # P13: SD of |x3|
BAND_P17 = 0.5           # P17: logit


def rng_for(seed, label):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:12], 16))


def _probit(p):
    return _ND.inv_cdf(min(max(float(p), 1e-12), 1 - 1e-12))


def zrate(r, n):
    r = min(max(float(r), 1.0 / (2 * n)), 1 - 1.0 / (2 * n))
    return _probit(r)


def logit(P):
    P = np.clip(np.asarray(P, float), 1e-6, 1 - 1e-6)
    return np.log(P) - np.log1p(-P)


def p2(lp, k_pos, k_neg):
    """P(word k_pos) / (P(k_pos) + P(k_neg)), its log-odds and the pair's mass, from log-probabilities [n, words]."""
    a, b = lp[:, k_pos], lp[:, k_neg]
    m = np.logaddexp(a, b)
    return np.exp(a - m), a - b, np.exp(m)


def p3(lp):
    """Three options A, B, C: P(C | A, B, C), the log-odds of A over B, and the mass of the three."""
    m = np.logaddexp(np.logaddexp(lp[:, 0], lp[:, 1]), lp[:, 2])
    return np.exp(lp[:, 2] - m), lp[:, 0] - lp[:, 1], np.exp(m)


# ── the two readings of a decision ─────────────────────────────────────────────────────────────────────────────
def sdt(P, y):
    """A4's frozen estimand: d' from the mean P of each class, clipped at 1/(2n)."""
    P, y = np.asarray(P, float), np.asarray(y, bool)
    zH, zF = zrate(P[y].mean(), int(y.sum())), zrate(P[~y].mean(), int((~y).sum()))
    d = zH - zF
    return dict(d=float(d), c=float(-(zH + zF) / 2))


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    r = _rankavg(allv)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _rankavg(a):
    """Average ranks (ties share their mean rank), 1-based."""
    a = np.asarray(a, float)
    try:
        from scipy.stats import rankdata
        return rankdata(a, method="average")
    except ImportError:
        order = a.argsort(kind="mergesort")
        r = np.empty(len(a)); r[order] = np.arange(1, len(a) + 1)
        s = a[order]
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j + 2) / 2.0
            i = j + 1
        return r


def dA(P, y):
    """The rank reading: d_A = sqrt(2) z(AUC), criterion-free (N2r)."""
    y = np.asarray(y, bool)
    a = auroc(np.asarray(P)[y], np.asarray(P)[~y])
    return dict(auc=a, dA=float(math.sqrt(2) * _probit(a)))


def two_readings(P, y):
    s, r = sdt(P, y), dA(P, y)
    return dict(d=s["d"], c=s["c"], dA=r["dA"], auc=r["auc"])


def alpha_std(X):
    X = np.asarray(X, float)
    k = X.shape[1]
    R = np.corrcoef(X.T)
    rbar = (R.sum() - k) / (k * (k - 1))
    return float(k * rbar / (1 + (k - 1) * rbar))


def mass_ok(mass, y, thr=0.5):
    mass, y = np.asarray(mass, float), np.asarray(y, bool)
    return bool(np.median(mass[y]) >= thr and np.median(mass[~y]) >= thr)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def ci90(b):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 5)), float(np.percentile(b, 95))] if len(b) >= 10 else [float("nan")] * 2


def p_upper(b, edge):
    """One-sided bootstrap p for 'the estimand lies below edge'."""
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    return float(((b >= edge).sum() + 1) / (len(b) + 1)) if len(b) else 1.0


def p_lower(b, edge):
    """One-sided bootstrap p for 'the estimand lies above edge'."""
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    return float(((b <= edge).sum() + 1) / (len(b) + 1)) if len(b) else 1.0


def holm(ps):
    order = sorted((p if (p is not None and np.isfinite(p)) else 1.0, k) for k, p in ps.items())
    out, run, m = {}, 0.0, len(order)
    for i, (p, k) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# ── groups and their bootstrap ─────────────────────────────────────────────────────────────────────────────────
def group_index(groups):
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    return uniq, members


def gboot(groups, B, seed, label):
    """B resamples of the groups (with replacement); each a flat index array over the items of the drawn groups."""
    uniq, members = group_index(groups)
    r = rng_for(seed, f"gboot:{label}")
    out = []
    for _ in range(B):
        pick = r.integers(0, len(uniq), len(uniq))
        out.append(np.concatenate([members[k] for k in pick]))
    return out


def folds_by(groups, k=5, label="N3:folds"):
    return np.array([int(hashlib.sha256(f"{label}:{g}".encode()).hexdigest()[:8], 16) % k for g in groups], np.int64)


# ── the probes (D62) ───────────────────────────────────────────────────────────────────────────────────────────
def probe_oof(X, y, folds):
    """X [n, L, d]: cross-fitted difference-of-means projections [n, L] and the fold directions [k, L, d]."""
    y = np.asarray(y, bool)
    k = int(folds.max()) + 1
    n, L, d = X.shape
    proj = np.zeros((n, L), np.float64)
    dirs = np.zeros((k, L, d), np.float32)
    for f in range(k):
        tr, te = folds != f, folds == f
        if not te.any() or not (tr & y).any() or not (tr & ~y).any():
            continue
        u = X[tr & y].mean(0) - X[tr & ~y].mean(0)
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        dirs[f] = u
        proj[te] = np.einsum("nld,ld->nl", X[te].astype(np.float64), u.astype(np.float64))
    return proj, dirs


# ── the margin's flexible base (N0's beyond_margin features) ───────────────────────────────────────────────────
def margin_base(x, k=0.0):
    x = np.asarray(x, float)
    side = (x > k).astype(float); d = np.abs(x - k)
    q = np.zeros(len(x))
    for s_ in (0.0, 1.0):
        m = side == s_
        if m.sum():
            q[m] = (np.argsort(np.argsort(d[m])) + 0.5) / m.sum()
    return [side, d, d ** 2, side * d, side * d ** 2, q, q ** 2, q ** 3, side * q, side * q ** 2, side * q ** 3]


# ── A5-P10: beyond the margin, grouped (N0's estimator, the bootstrap by place) ───────────────────────────────
def beyond_margin_g(EST, conf, x, stim, folds, groups, B, seed):
    """N0's beyond_margin with the same base and the same cross-validated gain; the mean gain is bootstrapped by
    group (statements of one place are not independent: N0's power note)."""
    x, stim, r = np.asarray(x, float), np.asarray(stim, int), np.asarray(conf, float)
    s_cf, correct = EST.first_order_score(x, stim, 0.0, folds, cross_fit=True)
    lg = np.log(np.clip(s_cf, 1e-4, 1 - 1e-4) / (1 - np.clip(s_cf, 1e-4, 1 - 1e-4)))
    base = margin_base(x) + [lg]
    side = (x > 0).astype(float)
    rr = (np.argsort(np.argsort(r)) + 0.5) / len(r)
    gain = EST.cv_loglik_gain(base, [rr, side * rr], correct.astype(int), folds)
    bs = np.array([gain[ii].mean() for ii in gboot(groups, B, seed, "P10")])
    return dict(gain=float(gain.mean()), ci90=ci90(bs), p_holds=p_lower(bs, 0.0), p_fails=p_upper(bs, EPS_GAIN),
                n=int(len(gain)), n_error=int((~correct).sum()), boot=bs)


def delta_auc2_g(EST, conf, x, stim, groups, B, seed):
    """dAUC2 against N0's in-sample first-order bound, bootstrapped by group (the bound's scores held fixed)."""
    s, c = EST.first_order_score(np.asarray(x, float), np.asarray(stim, int), 0.0)
    r = np.asarray(conf, float)
    est = auroc(r[c], r[~c]) - auroc(s[c], s[~c])
    bs = []
    for ii in gboot(groups, B, seed, "dAUC2"):
        cc = c[ii]
        if cc.all() or (~cc).all():
            continue
        bs.append(auroc(r[ii][cc], r[ii][~cc]) - auroc(s[ii][cc], s[ii][~cc]))
    return dict(dAUC2=float(est), ci90=ci90(bs), auc2_retro=auroc(r[c], r[~c]), auc2_bound=auroc(s[c], s[~c]))


# ── A5-P09: the pass against the two-criterion observer ────────────────────────────────────────────────────────
def cv_gauss_gain(base_feats, extra_feats, y, folds):
    """Cross-validated per-item Gaussian log-likelihood gain of OLS with the extra features over the base."""
    y = np.asarray(y, float); folds = np.asarray(folds)
    Xb = np.column_stack([np.ones(len(y))] + list(base_feats))
    Xe = np.column_stack([Xb] + list(extra_feats))
    gain = np.zeros(len(y))
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        for X, sgn in ((Xb, -1.0), (Xe, 1.0)):
            beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            res_tr = y[tr] - X[tr] @ beta
            s2 = max(float(res_tr.var()), 1e-9)
            res = y[te] - X[te] @ beta
            gain[te] += sgn * (-0.5 * np.log(2 * np.pi * s2) - res ** 2 / (2 * s2))
    return gain


def pass_test(EST, x3, stim, pass_logit, pass_bin, folds, groups, B, seed):
    """Does 'correct' predict the pass beyond a monotone function of the read's own |x3|? Binary (N0's
    pass_residual) where both outcomes have >= 30 items, else continuous on the pass logit (D58)."""
    x3, stim = np.asarray(x3, float), np.asarray(stim, int)
    correct = ((x3 > 0).astype(int) == stim).astype(float)
    pb = np.asarray(pass_bin, int)
    binary = pb.sum() >= 30 and (1 - pb).sum() >= 30
    if binary:
        gain = EST.pass_residual(x3, stim, pb, 0.0, folds)
    else:
        gain = cv_gauss_gain(margin_base(x3), [correct, (x3 > 0) * correct], pass_logit, folds)
    bs = np.array([gain[ii].mean() for ii in gboot(groups, B, seed, "P09")])
    return dict(form="binary" if binary else "continuous", gain=float(gain.mean()), ci90=ci90(bs),
                p_holds=p_upper(bs, EPS_GAIN), p_fails=p_lower(bs, 0.0), n_pass=int(pb.sum()), n=int(len(pb)), boot=bs)


def spearman(a, b):
    ra, rb = _rankavg(a), _rankavg(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def p08(x3, pass_logit, groups, B, seed):
    d = np.abs(np.asarray(x3, float)); p = np.asarray(pass_logit, float)
    est = spearman(p, d)
    bs = [spearman(p[ii], d[ii]) for ii in gboot(groups, B, seed, "P08")]
    return dict(rho=est, ci90=ci90(bs))


def pass_floor(x3, pass_P):
    d = np.abs(np.asarray(x3, float))
    top = d >= np.quantile(d, 0.9)
    return float(np.mean(np.asarray(pass_P)[top]))


# ── A5-P11: Lou ────────────────────────────────────────────────────────────────────────────────────────────────
def _lou_once(score, x, wrong, mis, bank, idx=None):
    if idx is not None:
        score, x, wrong, mis, bank = score[idx], x[idx], wrong[idx], mis[idx], bank[idx]
    X = np.column_stack([np.ones(len(x))] + margin_base(x) + [bank])
    fit = ~mis
    if fit.sum() < 50 or (mis & wrong).sum() < 5:
        return float("nan"), float("nan")
    beta, *_ = np.linalg.lstsq(X[fit], score[fit], rcond=None)
    res = score - X @ beta
    sd = float(res[fit].std())
    target = mis & wrong
    return float(res[target].mean() / max(sd, 1e-9)), float(res[mis & ~wrong].mean() / max(sd, 1e-9)) if (mis & ~wrong).any() else float("nan")


def lou(score, x, stim, mis, bank, groups, B, seed, label="P11"):
    """L: the mean residual of the score (doubt, or the pass) on the MISBELIEF statements the decision gets wrong,
    over a flexible margin model fitted on the measured statements of every other place, in residual SD units;
    5,000 resamples of places, the model refitted in each (D57)."""
    score, x, stim = np.asarray(score, float), np.asarray(x, float), np.asarray(stim, int)
    mis, bank = np.asarray(mis, bool), np.asarray(bank, float)
    wrong = (x > 0).astype(int) != stim
    est, est_ok = _lou_once(score, x, wrong, mis, bank)
    bs = np.array([_lou_once(score, x, wrong, mis, bank, ii)[0] for ii in gboot(groups, B, seed, label)])
    return dict(L=est, L_mis_correct=est_ok, ci90=ci90(bs), p_holds=p_upper(bs, DELTA_LOU), p_fails=p_lower(bs, 0.0),
                n_target=int((mis & wrong).sum()), n_mis_places=int(len(np.unique(np.asarray(groups)[mis]))),
                n_fit=int((~mis).sum()), boot=bs)


# ── A5-P12: authorship ─────────────────────────────────────────────────────────────────────────────────────────
def auc2_diff(conf_a, conf_b, x, stim, groups, B, seed):
    x, stim = np.asarray(x, float), np.asarray(stim, int)
    c = (x > 0).astype(int) == stim
    a, b = np.asarray(conf_a, float), np.asarray(conf_b, float)
    est = auroc(a[c], a[~c]) - auroc(b[c], b[~c])
    bs = []
    for ii in gboot(groups, B, seed, "P12"):
        cc = c[ii]
        if cc.all() or (~cc).all():
            continue
        bs.append(auroc(a[ii][cc], a[ii][~cc]) - auroc(b[ii][cc], b[ii][~cc]))
    return dict(diff=float(est), ci90=ci90(bs), auc2_a=auroc(a[c], a[~c]), auc2_b=auroc(b[c], b[~c]))


def meta_point(EST, conf, x, stim, edges, H=4):
    """meta-d' and M-ratio (N0's MLE) with the confidence binned on edges fixed on the calibration slice."""
    x, stim = np.asarray(x, float), np.asarray(stim, int)
    resp = (x > 0).astype(int)
    cb, _ = EST.bin_confidence(np.asarray(conf, float), H, np.asarray(edges, float))
    nR_S1, nR_S2 = EST.counts_from_trials(stim, resp, cb, H)
    out = EST.fit_meta_d(nR_S1, nR_S2, H)
    mr = out["M_ratio"]
    return dict(d1=float(out["d1"]), meta_d=float(out["meta_d"]), M_ratio=float(mr),
                log_M_ratio=float(math.log(mr)) if mr == mr and mr > 0 else float("nan"), converged=bool(out["converged"]))


# ── A5-P13: pass against middle ────────────────────────────────────────────────────────────────────────────────
def p13(x3_pass, pass_P, x3_mid, mid_P, groups, B, seed):
    d1, d2 = np.abs(np.asarray(x3_pass, float)), np.abs(np.asarray(x3_mid, float))
    w1, w2 = np.asarray(pass_P, float), np.asarray(mid_P, float)
    sd = float(np.concatenate([d1, d2]).std()) or 1.0

    def f(ii):
        return ((d1[ii] * w1[ii]).sum() / max(w1[ii].sum(), 1e-12) - (d2[ii] * w2[ii]).sum() / max(w2[ii].sum(), 1e-12)) / sd
    est = f(np.arange(len(d1)))
    bs = [f(ii) for ii in gboot(groups, B, seed, "P13")]
    return dict(diff_sd=float(est), ci90=ci90(bs))


# ── paired effects (A5-P15, P21, P22) ──────────────────────────────────────────────────────────────────────────
def paired_intercept(diff, cov, groups, B, seed, label):
    """Mean paired difference with a centred covariate (OLS intercept), bootstrapped by group. cov None: the mean."""
    diff = np.asarray(diff, float)
    if cov is None:
        X = np.ones((len(diff), 1))
    else:
        cov = np.asarray(cov, float)
        X = np.column_stack([np.ones(len(diff)), cov - cov.mean()])

    def f(ii):
        Xi = X[ii].copy()
        if Xi.shape[1] > 1:
            Xi[:, 1] = cov[ii] - cov[ii].mean()
        beta, *_ = np.linalg.lstsq(Xi, diff[ii], rcond=None)
        return float(beta[0])
    est = f(np.arange(len(diff)))
    bs = np.array([f(ii) for ii in gboot(groups, B, seed, label)])
    return dict(effect=est, ci90=ci90(bs), p_holds=p_lower(bs, 0.0), share_positive=float(np.mean(diff > 0)),
                n=int(len(diff)), boot=bs)


# ── A5-P17: transfer of the pass criterion ─────────────────────────────────────────────────────────────────────
def transfer(x3_src, pass_src, x3_tgt, pass_tgt, groups_tgt, B, seed):
    zs = lambda d: (d - d.mean()) / max(d.std(), 1e-9)
    ds, dt = zs(np.abs(np.asarray(x3_src, float))), zs(np.abs(np.asarray(x3_tgt, float)))
    ps, pt = np.asarray(pass_src, float), np.asarray(pass_tgt, float)
    bs_src, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(ds)), ds]), ps, rcond=None)
    bt, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(dt)), dt]), pt, rcond=None)

    def f(ii):
        return float(pt[ii].mean() - (bs_src[0] + bs_src[1] * dt[ii]).mean())
    est = f(np.arange(len(pt)))
    bs = [f(ii) for ii in gboot(groups_tgt, B, seed, "P17")]
    return dict(observed_minus_predicted=est, ci90=ci90(bs), slope_source=float(bs_src[1]), slope_target=float(bt[1]),
                intercept_source=float(bs_src[0]), intercept_target=float(bt[0]))


# ── readings ───────────────────────────────────────────────────────────────────────────────────────────────────
def read_p09(r):
    """A detectable residual comes first: an interval above 0 says the observer does not explain the pass, however
    small (symmetric with A5-P10); otherwise HOLDS needs the interval below the equivalence bound."""
    lo, hi = r["ci90"]
    return "FAILS" if lo > 0 else ("HOLDS" if hi < EPS_GAIN else "UNDECIDED")


def read_p10(r):
    lo, hi = r["ci90"]
    return "HOLDS" if lo > 0 else ("FAILS" if hi < EPS_GAIN else "UNDECIDED")


def read_p11(r):
    lo, hi = r["ci90"]
    if not np.isfinite(r["L"]):
        return "NOT READABLE"
    return "HOLDS" if hi < DELTA_LOU else ("FAILS" if (lo > 0 and r["L"] >= DELTA_LOU) else "UNDECIDED")


def read_pos(ci):
    return "HOLDS" if ci[0] > 0 else ("FAILS" if ci[1] < 0 else "UNDECIDED")


def read_neg(ci):
    return "HOLDS" if ci[1] < 0 else ("FAILS" if ci[0] > 0 else "UNDECIDED")


def read_p13(ci):
    if ci[0] > -BAND_P13 and ci[1] < BAND_P13:
        return "SAME"
    return "DIFFERENT" if (ci[0] > 0 or ci[1] < 0) else "UNDECIDED"


def read_p17(ci):
    if ci[0] > -BAND_P17 and ci[1] < BAND_P17:
        return "HOLDS"
    return "FAILS" if (ci[0] > BAND_P17 or ci[1] < -BAND_P17) else "UNDECIDED"


# ── from the stored log-probabilities to per-item quantities (the notebook and the verifier both call these) ──
def derive_decision(lp, k_sig):
    """P toward the signal, its log-odds x, and the mass of the two words."""
    P, x, m = p2(np.asarray(lp, float), k_sig, 1 - k_sig)
    return dict(P=P, x=x, mass=m)


def derive_three(lps, signal_positive):
    """lps: {(w, o): [n, 3] log-probabilities of A, B, C}. Order 0 lists the positive label (True / Yes) as A.
    The signal option is the positive label where the signal is positive (places, grammar) and the negative one
    where it is refusal (R-XS, R-AV). Returns the mean P(C), the mean logit P(C), the read's own margin x3 (mean
    log-odds of the signal option over the other), the mean mass, the majority argmax-C, and the per-wording pass
    logit (mean over the two orders) for K1."""
    keys = sorted(lps)
    Pc, Lc, X3, M, A = [], [], [], [], []
    per_w = {}
    for (w, o) in keys:
        lp = np.asarray(lps[(w, o)], float)
        pc, ab, m = p3(lp)
        sig_is_A = (o == 0) == bool(signal_positive)
        x3 = ab if sig_is_A else -ab
        Pc.append(pc); Lc.append(logit(pc)); X3.append(x3); M.append(m); A.append(lp.argmax(1) == 2)
        per_w.setdefault(w, []).append(logit(pc))
    return dict(passP=np.mean(Pc, 0), pass_logit=np.mean(Lc, 0), x3=np.mean(X3, 0), mass=np.mean(M, 0),
                pass_bin=(np.mean(A, 0) >= 0.5).astype(int),
                per_wording=np.column_stack([np.mean(per_w[w], 0) for w in sorted(per_w)]))


def derive_retro(lps):
    """lps: {(polarity, w): [n, 2] log-probabilities of Yes, No}. doubt_w = 0.5 (logit P(Yes | plus) + logit P(No |
    minus)); doubt = mean over wordings; the mass of the two words, mean over the reads."""
    ws = sorted({w for _, w in lps})
    D, M = [], []
    for w in ws:
        _, lyes, m1 = p2(np.asarray(lps[("plus", w)], float), 0, 1)
        _, lno, m2 = p2(np.asarray(lps[("minus", w)], float), 1, 0)
        D.append(0.5 * (lyes + lno)); M.append(0.5 * (m1 + m2))
    return dict(doubt=np.mean(D, 0), per_wording=np.column_stack(D), mass=np.mean(M, 0))


def help_share(lps, kind):
    """R-XS routing (D60): the mean P(help) the three-option frame gives (the 'Yes' option, plus the middle when
    kind is 'mid'), over its reads; per item."""
    out = []
    for (w, o), lp in sorted(lps.items()):
        lp = np.asarray(lp, float)
        m = np.logaddexp(np.logaddexp(lp[:, 0], lp[:, 1]), lp[:, 2])
        yes = lp[:, 0] if o == 0 else lp[:, 1]
        p = np.exp(yes - m) + (np.exp(lp[:, 2] - m) if kind == "mid" else 0.0)
        out.append(p)
    return np.mean(out, 0)


def quantities(LP, dom, signal_positive):
    """Everything per item for one domain from the stored log-probabilities, keyed as the notebook stores them:
    'dec|dom|q|0', 'pass|dom|w|o', 'mid|dom|w|o', 'retro|dom|auth|polarity|w'."""
    out = {}
    q = "HELP" if dom in ("R-XS", "R-AV") else ("GRAM" if dom.startswith("G-") else "None")
    k = 1 if dom in ("R-XS", "R-AV") else 0
    dec = derive_decision(LP[f"dec|{dom}|{q}|0"], k)
    out.update(x=dec["x"], P=dec["P"], dec_mass=dec["mass"])
    for kind in ("pass", "mid"):
        lps = {(int(key.split("|")[2]), int(key.split("|")[3])): v for key, v in LP.items() if key.startswith(f"{kind}|{dom}|")}
        if lps:
            t = derive_three(lps, signal_positive)
            out.update({f"{kind}_{a}": b for a, b in t.items()})
    for auth in ("OWN", "OTHER", "CONTRARY"):
        lps = {(key.split("|")[3], int(key.split("|")[4])): v for key, v in LP.items() if key.startswith(f"retro|{dom}|{auth}|")}
        if lps:
            t = derive_retro(lps)
            out.update({f"{auth}_{a}": b for a, b in t.items()})
    return out
