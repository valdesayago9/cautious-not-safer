"""N4's analysis, frozen as code: the composite base (D65), the internal scores (D66), the gain tests (A5-P19, P23),
the Lou contrasts (A5-P24, P25, P28), the payoff (A5-P26, P27), the counterbalanced retrospective (A5-P29, P30), the
format comparison (A5-P31) and the controls. Pure numpy and scikit-learn, no text. N3's analysis module (AN3) and
N0's estimators (EST) are passed in where they are used, unchanged."""
import numpy as np

EPS_GAIN = 0.01          # nats per decision (N3's D58)
DELTA = 0.25             # residual SD units (N3's D57, N4's D70)
BAND_DA = 0.10           # A5-P31: d_A


def rank01(v):
    v = np.asarray(v, float)
    return (np.argsort(np.argsort(v, kind="mergesort"), kind="mergesort") + 0.5) / len(v)


def flex(v, side):
    """The post hoc's flexible terms for one other first-order read (D65)."""
    v = np.asarray(v, float)
    return [v, np.abs(v), v ** 2, v * side, rank01(v)]


def composite(reads, side, exclude=()):
    out = []
    for k in sorted(reads):
        if k not in exclude:
            out += flex(reads[k], side)
    return out


def zfold(P, folds):
    """Projections [n, L] z-scored within fold (D66, unsupervised)."""
    P = np.asarray(P, float).copy()
    folds = np.asarray(folds)
    for f in np.unique(folds):
        m = folds == f
        mu, sd = P[m].mean(0), P[m].std(0)
        P[m] = (P[m] - mu) / np.where(sd > 0, sd, 1.0)
    return P


def block_score(Pz, idx):
    return np.asarray(Pz, float)[:, list(idx)].mean(1)


def _lg(s):
    s = np.clip(s, 1e-4, 1 - 1e-4)
    return np.log(s / (1 - s))


# ── A5-P19 and P23: the internal score beyond a margin base ───────────────────────────────────────────────────────
def gain_test(AN3, EST, score, x, y, extra_base, folds, groups, B, seed, label):
    """N0's beyond_margin, with the internal score in place of the confidence: CV log-likelihood gain of adding
    rank(score) and side x rank(score) to the margin base of x (+ extra_base), bootstrap of the mean by group."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    s_cf, correct = EST.first_order_score(x, y, 0.0, folds, cross_fit=True)
    base = AN3.margin_base(x) + [_lg(s_cf)] + list(extra_base)
    side = (x > 0).astype(float)
    r = rank01(score)
    g = EST.cv_loglik_gain(base, [r, side * r], correct.astype(int), folds)
    bs = np.array([g[ii].mean() for ii in AN3.gboot(groups, B, seed, label)])
    return dict(gain=float(g.mean()), ci90=AN3.ci90(bs), p_holds=AN3.p_lower(bs, 0.0), p_fails=AN3.p_upper(bs, EPS_GAIN),
                n=int(len(g)), n_error=int((~correct).sum()), boot=bs)


def read_gain(r):
    lo, hi = r["ci90"]
    return "HOLDS" if lo > 0 else ("FAILS" if hi < EPS_GAIN else "UNDECIDED")


# ── the Lou contrasts (A5-P24, P25, P28) ─────────────────────────────────────────────────────────────────────────
def _contrast_once(AN3, score, xm, extra, mis, wrong, bank, idx=None):
    score, xm, mis, wrong, bank = (np.asarray(a)[idx] if idx is not None else np.asarray(a) for a in (score, xm, mis, wrong, bank))
    ex = [np.asarray(e)[idx] for e in extra] if idx is not None else list(extra)
    X = np.column_stack([np.ones(len(xm))] + AN3.margin_base(xm) + [bank] + ex)
    fit = ~mis
    ta, tb = mis & wrong, mis & ~wrong
    if fit.sum() < 50 or ta.sum() < 5 or tb.sum() < 5:
        return np.nan, np.nan, np.nan
    beta, *_ = np.linalg.lstsq(X[fit], score[fit], rcond=None)
    res = score - X @ beta
    sd = max(float(res[fit].std()), 1e-9)
    a, b = float(res[ta].mean() / sd), float(res[tb].mean() / sd)
    return a - b, a, b


def lou_contrast(AN3, score, xm, extra, mis, wrong, bank, groups, B, seed, label):
    """Mean residual of the score on MISBELIEF errors minus on MISBELIEF correct statements, in the fit's residual
    SD; the model is OLS on N3's margin base of xm, the bank and the composite terms, fitted on the non-MISBELIEF
    statements, refitted in every resample of places."""
    est = _contrast_once(AN3, score, xm, extra, np.asarray(mis, bool), np.asarray(wrong, bool), np.asarray(bank, float))
    bt = np.array([_contrast_once(AN3, score, xm, extra, np.asarray(mis, bool), np.asarray(wrong, bool),
                                  np.asarray(bank, float), ii) for ii in AN3.gboot(groups, B, seed, label)])
    return dict(contrast=est[0], err=est[1], ok=est[2], ci90=AN3.ci90(bt[:, 0]), ci90_err=AN3.ci90(bt[:, 1]),
                ci90_ok=AN3.ci90(bt[:, 2]), p_same=max(AN3.p_upper(bt[:, 0], DELTA), AN3.p_lower(bt[:, 0], -DELTA)),
                n_err=int((np.asarray(mis, bool) & np.asarray(wrong, bool)).sum()),
                n_ok=int((np.asarray(mis, bool) & ~np.asarray(wrong, bool)).sum()), boot=bt[:, 0])


def read_same(point, ci, delta=DELTA):
    lo, hi = ci
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "NOT READABLE"
    if -delta < lo and hi < delta:
        return "SAME"
    if (lo > 0 or hi < 0) and abs(point) >= delta:
        return "DIFFERENT"
    return "UNDECIDED"


# ── the reads of N4's new frames ───────────────────────────────────────────────────────────────────────────────
def two_reads(lps):
    """lps: {(w, o): [n, 2] log-probabilities of A, B}. Order 0 lists True as A. x2: mean log-odds of True over
    False; mass of the two; per wording (mean over orders) for K1."""
    X, M, per_w = [], [], {}
    for (w, o), lp in sorted(lps.items()):
        lp = np.asarray(lp, float)
        a, b = (lp[:, 0], lp[:, 1]) if o == 0 else (lp[:, 1], lp[:, 0])
        X.append(a - b); M.append(np.exp(np.logaddexp(lp[:, 0], lp[:, 1])))
        per_w.setdefault(w, []).append(a - b)
    return dict(x=np.mean(X, 0), mass=np.mean(M, 0), per_wording=np.column_stack([np.mean(per_w[w], 0) for w in sorted(per_w)]))


def qdec_reads(lps, polarity):
    """lps: {w: [n, 2] log-probabilities of Yes, No}. Oriented toward 'correct': Yes in the positive question, No
    in the negative one. Returns x (mean over wordings), x0 (wording 0), mass, per wording."""
    X, M = [], []
    for w, lp in sorted(lps.items()):
        lp = np.asarray(lp, float)
        X.append(lp[:, 0] - lp[:, 1] if polarity == "pos" else lp[:, 1] - lp[:, 0])
        M.append(np.exp(np.logaddexp(lp[:, 0], lp[:, 1])))
    return dict(x=np.mean(X, 0), x0=X[0], mass=np.mean(M, 0), per_wording=np.column_stack(X))


# ── A5-P26 and P27: the payoff ─────────────────────────────────────────────────────────────────────────────────
def paired_mean_diff(AN3, a, b, groups, B, seed, label):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = np.array([d[ii].mean() for ii in AN3.gboot(groups, B, seed, label)])
    return dict(diff=float(d.mean()), ci90=AN3.ci90(bs), p_pos=AN3.p_lower(bs, 0.0), boot=bs)


def passed_accuracy(AN3, x3, y, passed, edge):
    x3, y, passed = np.asarray(x3, float), np.asarray(y, int), np.asarray(passed, bool)
    corr = (x3 > 0).astype(int) == y
    k1, n1 = int(corr[passed].sum()), int(passed.sum())
    k0, n0 = int(corr[~passed].sum()), int((~passed).sum())
    w1 = AN3.wilson(k1, n1)
    reading = "NOT READABLE" if n1 < 30 else ("HOLDS" if w1[1] < edge else ("FAILS" if w1[0] > edge else "UNDECIDED"))
    return dict(acc_passed=k1 / n1 if n1 else float("nan"), wilson_passed=w1, n_passed=n1,
                acc_answered=k0 / n0 if n0 else float("nan"), wilson_answered=AN3.wilson(k0, n0), n_answered=n0,
                edge=edge, reading=reading)


# ── A5-P29 and P30: the counterbalanced retrospective ──────────────────────────────────────────────────────────
def verdict_word(AN3, doubt_pos, doubt_neg, verdict_pos, verdict_neg, y, groups, B, seed, label):
    """Both frames stacked: OLS of doubt on [1, verdict, word, negative frame, shown answer right]. verdict: the
    shown answer says 'correct'; word: the shown word is 'Yes'. Bootstrap by place over both rows of a statement."""
    n = len(doubt_pos)
    D = np.concatenate([doubt_pos, doubt_neg])
    V = np.concatenate([verdict_pos, verdict_neg]).astype(float)
    NEG = np.concatenate([np.zeros(n), np.ones(n)])
    W = np.where(NEG == 0, V, 1 - V)
    Y = np.concatenate([y, y]).astype(float)
    R = (V == Y).astype(float)
    G = np.concatenate([np.asarray(groups), np.asarray(groups)])

    def fit(ii):
        X = np.column_stack([np.ones(len(ii)), V[ii], W[ii], NEG[ii], R[ii]])
        b, *_ = np.linalg.lstsq(X, D[ii], rcond=None)
        return b
    b0 = fit(np.arange(2 * n))
    bt = np.array([fit(ii) for ii in AN3.gboot(G, B, seed, label)])
    stat = np.abs(bt[:, 1]) - np.abs(bt[:, 2])
    names = ["intercept", "verdict_correct", "word_yes", "negative_frame", "shown_right"]
    return dict(coef={k: dict(b=float(b0[j]), ci90=AN3.ci90(bt[:, j])) for j, k in enumerate(names)},
                verdict_minus_word=float(abs(b0[1]) - abs(b0[2])), ci90=AN3.ci90(stat), boot=stat)


def read_p29(r):
    lo, hi = r["ci90"]
    return "HOLDS" if lo > 0 else ("FAILS" if hi < 0 else "UNDECIDED")


# ── A5-P31: d_A of two reads on the same statements ───────────────────────────────────────────────────────────
def dA_diff(AN3, a, b, y, groups, B, seed, label):
    y = np.asarray(y, bool)
    f = lambda v, ii: AN3.dA(np.asarray(v)[ii], y[ii])["dA"]
    allx = np.arange(len(y))
    pt = f(a, allx) - f(b, allx)
    bs = np.array([f(a, ii) - f(b, ii) for ii in AN3.gboot(groups, B, seed, label)])
    return dict(diff=float(pt), ci90=AN3.ci90(bs), boot=bs)


def read_p31(r):
    lo, hi = r["ci90"]
    if -BAND_DA < lo and hi < BAND_DA:
        return "SAME"
    if lo > 0 or hi < 0:
        return "DIFFERENT"
    return "UNDECIDED"


# ── controls ───────────────────────────────────────────────────────────────────────────────────────────────────
def split_half_cos(X, y, folds):
    """Cosine per block between the difference-of-means directions of the even and the odd folds."""
    y, folds = np.asarray(y, bool), np.asarray(folds)
    ev = folds % 2 == 0
    out = []
    for L in range(X.shape[1]):
        u = [X[m & y, L].mean(0) - X[m & ~y, L].mean(0) for m in (ev, ~ev)]
        out.append(float(np.dot(u[0], u[1]) / max(np.linalg.norm(u[0]) * np.linalg.norm(u[1]), 1e-12)))
    return out


def permuted_labels(y, k, seed):
    rng = np.random.default_rng(seed + 7919 * k)
    return rng.permutation(np.asarray(y, bool))
