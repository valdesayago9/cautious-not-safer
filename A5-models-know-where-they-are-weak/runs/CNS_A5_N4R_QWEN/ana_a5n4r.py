"""N4r's analysis, frozen as code: the permuted family of directions on the saved activations (oriented toward truth,
D78), the floor (D77), the gains of many scores over one base with the base fitted once (N0's cv_loglik_gain, the same
calls), their resampled means from per-place sums with N3's gboot draws (D82), the Lou contrast for many scores at once,
the perp family (D80) and N4's readings re-derived with every gate (D79). Pure numpy and scikit-learn, no text. N3's
analysis (AN3), N0's estimators (EST) and N4's analysis (A4) are passed in where they are used, unchanged."""
import numpy as np

K_PERM = 100             # permutations (D77); the first five are N4's
N_PC = 16                # the perp family (D80)
Q_FLOOR = 0.95           # the floor: the 95th percentile of the permuted statistic
DELTA = 0.25             # residual SD units (N3's D57, N4's D70)
K1_MIN = 0.89            # N0's K1, as N3 and N4 read it
PC_SEED = 5411


def _lg(s):
    s = np.clip(s, 1e-4, 1 - 1e-4)
    return np.log(s / (1 - s))


# ── the families of directions ─────────────────────────────────────────────────────────────────────────────────
def family(X, y, Yperm, folds, n_pc=N_PC, seed=PC_SEED):
    """X [n, L, d] (the saved activations, any float dtype); y [n] the truth; Yperm [n, K] permuted labels.
    Cross-fitted difference-of-means directions for the truth and for every permutation, on the same folds.
    Returns the out-of-fold projections [m, n, L] (m = 1 + K; row 0 is the truth's), the orientation signs
    [folds, L, m] (the sign of each direction's separation of the TRUE labels on its training statements; row 0
    is +1 by construction), the share of each direction's squared norm in the top n_pc principal components of
    its fold's training activations [folds, L, m], and the projections with those components removed [m, n, L]
    with their own signs."""
    from sklearn.utils.extmath import randomized_svd
    y = np.asarray(y, bool)
    Y = np.column_stack([y, np.asarray(Yperm, bool)])
    folds = np.asarray(folds)
    n, L, d = X.shape
    m = Y.shape[1]
    kf = int(folds.max()) + 1
    P = np.zeros((m, n, L)); Pp = np.zeros((m, n, L))
    sign = np.zeros((kf, L, m)); sign_p = np.zeros((kf, L, m)); share = np.zeros((kf, L, m))
    for f in range(kf):
        tr, te = folds != f, folds == f
        Yt = Y[tr].astype(np.float64)
        n1 = Yt.sum(0); n0 = len(Yt) - n1
        W = (Yt / n1 - (1 - Yt) / n0).astype(np.float32)            # [m_tr, m]: the difference of means as one product
        yt = y[tr]
        for l in range(L):
            Xtr = np.asarray(X[tr, l], np.float32)
            Xte = np.asarray(X[te, l], np.float32)
            U = (Xtr.T @ W).astype(np.float64)                      # [d, m]
            U /= np.maximum(np.linalg.norm(U, axis=0, keepdims=True), 1e-12)
            Ptr = Xtr.astype(np.float64) @ U
            s = np.sign(Ptr[yt].mean(0) - Ptr[~yt].mean(0))
            s[s == 0] = 1.0
            sign[f, l] = s
            P[:, te, l] = (Xte.astype(np.float64) @ U).T
            Xc = Xtr - Xtr.mean(0, keepdims=True)
            _, _, Vt = randomized_svd(Xc, n_components=min(n_pc, min(Xc.shape) - 1), random_state=seed + 97 * f + l)
            Vt = Vt.astype(np.float64)
            VU = Vt @ U
            share[f, l] = (VU ** 2).sum(0)
            Up = U - Vt.T @ VU
            Up /= np.maximum(np.linalg.norm(Up, axis=0, keepdims=True), 1e-12)
            Pptr = Xtr.astype(np.float64) @ Up
            sp = np.sign(Pptr[yt].mean(0) - Pptr[~yt].mean(0))
            sp[sp == 0] = 1.0
            sign_p[f, l] = sp
            Pp[:, te, l] = (Xte.astype(np.float64) @ Up).T
    return dict(P=P, Pperp=Pp, sign=sign, sign_perp=sign_p, share=share)


def oriented(P, sign, folds):
    """Multiply each fold's projections by that fold's sign, per block and direction."""
    P = np.array(P, float, copy=True)
    folds = np.asarray(folds)
    for f in range(sign.shape[0]):
        te = folds == f
        P[:, te, :] *= sign[f].T[:, None, :]
    return P


def scores(A4, P, folds):
    """[m, n, L] projections -> [m, n] scores: z-scored within fold, mean over the given blocks (all of them)."""
    return np.stack([A4.block_score(A4.zfold(P[j], folds), range(P.shape[2])) for j in range(P.shape[0])])


# ── the gains of many scores over one base ─────────────────────────────────────────────────────────────────────
def _cv_ll(X, y, folds):
    """Per-item CV log-likelihood of N0's logistic model (N0's cv_loglik_gain, the same calls)."""
    from sklearn.linear_model import LogisticRegression
    ll = np.zeros(len(y))
    for f in np.unique(folds):
        te, tr = folds == f, folds != f
        if len(np.unique(y[tr])) < 2:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        mdl = LogisticRegression(max_iter=2000, C=1e4).fit((X[tr] - mu) / sd, y[tr])
        p = np.clip(mdl.predict_proba((X[te] - mu) / sd)[:, 1], 1e-9, 1 - 1e-9)
        ll[te] = y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)
    return ll


def gain_many(AN3, EST, A4, S, x, y, extra_base, folds):
    """A4.gain_test's per-item gain for every row of S [m, n], with the base fitted once. Returns [n, m] and the
    error indicator."""
    x, y, folds = np.asarray(x, float), np.asarray(y, int), np.asarray(folds)
    s_cf, correct = EST.first_order_score(x, y, 0.0, folds, cross_fit=True)
    base = AN3.margin_base(x) + [_lg(s_cf)] + list(extra_base)
    side = (x > 0).astype(float)
    yy = correct.astype(int)
    llb = _cv_ll(np.column_stack(base), yy, folds)
    G = np.zeros((len(x), S.shape[0]))
    for j in range(S.shape[0]):
        r = A4.rank01(S[j])
        G[:, j] = (0.0 - llb) + _cv_ll(np.column_stack(list(base) + [r, side * r]), yy, folds)
    return G, ~correct


def boot_means(AN3, V, groups, B, seed, label):
    """[B, m]: the mean of every column of V [n, m] over the items of each resample of groups, with the draws of
    N3's gboot(groups, B, seed, label)."""
    V = np.asarray(V, float)
    uniq, members = AN3.group_index(groups)
    G = len(uniq)
    S = np.stack([V[mem].sum(0) for mem in members])
    C = np.array([len(mem) for mem in members], float)
    r = AN3.rng_for(seed, f"gboot:{label}")
    W = np.zeros((B, G))
    for b in range(B):
        W[b] = np.bincount(r.integers(0, G, G), minlength=G)
    return (W @ S) / (W @ C)[:, None]


def _summ(v):
    v = np.asarray(v, float)
    q = np.quantile(v, [0.0, 0.25, 0.5, 0.75, Q_FLOOR, 1.0])
    return dict(min=float(q[0]), q25=float(q[1]), median=float(q[2]), q75=float(q[3]), q95=float(q[4]), max=float(q[5]),
                mean=float(v.mean()), sd=float(v.std()))


def floor_read(AN3, real_pt, perm_pt, real_bt, perm_bt):
    """real_pt scalar, perm_pt [K], real_bt [B], perm_bt [B, K]: the real minus the floor (the 95th percentile of
    the permuted values in the same resample)."""
    perm_pt, perm_bt = np.asarray(perm_pt, float), np.asarray(perm_bt, float)
    fl_pt = float(np.quantile(perm_pt, Q_FLOOR))
    d = np.asarray(real_bt, float) - np.quantile(perm_bt, Q_FLOOR, axis=1)
    ci = AN3.ci90(d)
    word = "ABOVE FLOOR" if ci[0] > 0 else ("WITHIN FLOOR" if ci[1] < 0 else "UNDECIDED")
    dm = np.asarray(real_bt, float) - perm_bt.mean(1)
    k_ge = int((perm_pt >= real_pt).sum())
    return dict(real=float(real_pt), floor=fl_pt, minus_floor=float(real_pt - fl_pt), ci90=ci, floor_word=word,
                reading={"ABOVE FLOOR": "HOLDS", "WITHIN FLOOR": "FAILS"}.get(word, "UNDECIDED"),
                p_above=AN3.p_lower(d, 0.0), minus_mean=float(real_pt - perm_pt.mean()), ci90_minus_mean=AN3.ci90(dm),
                n_perm_ge_real=k_ge, p_perm=(k_ge + 1) / (len(perm_pt) + 1), perm=_summ(perm_pt), boot_minus_floor=d)


# ── the Lou contrast for many scores at once ───────────────────────────────────────────────────────────────────
def contrast_many(AN3, S, xm, extra, mis, wrong, bank, idx=None, target=None):
    """A4._contrast_once for every row of S [m, n] (one design matrix, the same fit for all): returns the contrast,
    the error mean and the correct mean, each [m]. target: the statements contrasted (default MISBELIEF); the fit
    is always on the non-MISBELIEF statements."""
    S = np.asarray(S, float)
    n = S.shape[1]
    idx = np.arange(n) if idx is None else np.asarray(idx)
    xm_, mis_, wr_, bk_ = (np.asarray(a)[idx] for a in (xm, mis, wrong, bank))
    mis_, wr_ = mis_.astype(bool), wr_.astype(bool)
    tg = mis_ if target is None else np.asarray(target, bool)[idx]
    X = np.column_stack([np.ones(len(idx))] + AN3.margin_base(xm_) + [bk_.astype(float)] + [np.asarray(e)[idx] for e in extra])
    fit = ~mis_
    ta, tb = tg & wr_, tg & ~wr_
    m = S.shape[0]
    if fit.sum() < 50 or ta.sum() < 5 or tb.sum() < 5:
        return np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    Si = S[:, idx].T                                                  # [len(idx), m]
    beta, *_ = np.linalg.lstsq(X[fit], Si[fit], rcond=None)
    res = Si - X @ beta
    sd = np.maximum(res[fit].std(0), 1e-9)
    a, b = res[ta].mean(0) / sd, res[tb].mean(0) / sd
    return a - b, a, b


def lou_many(AN3, S, xm, extra, mis, wrong, bank, groups, B, seed, label, target=None):
    """Point contrasts [m] and resampled contrasts [B, m], every model refitted in each resample of places."""
    pt = contrast_many(AN3, S, xm, extra, mis, wrong, bank, target=target)
    bt = np.stack([contrast_many(AN3, S, xm, extra, mis, wrong, bank, idx=ii, target=target)[0]
                   for ii in AN3.gboot(groups, B, seed, label)])
    return dict(point=pt[0], err=pt[1], ok=pt[2], boot=bt)


def read_lou_floor(AN3, real_pt, perm_pt, real_bt, perm_bt):
    """The real contrast's place among the permuted ones (descriptive, D83)."""
    perm_pt = np.asarray(perm_pt, float)
    lo, hi = np.quantile(perm_pt, [0.05, 0.95])
    med = float(np.median(perm_pt))
    if lo <= real_pt <= hi:
        word = "WITHIN FLOOR"
    elif abs(real_pt - med) >= DELTA:
        word = "BEYOND FLOOR"
    else:
        word = "UNDECIDED"
    dm = np.asarray(real_bt, float) - np.nanmean(np.asarray(perm_bt, float), 1)
    below = int((perm_pt < real_pt).sum())
    return dict(real=float(real_pt), perm=_summ(perm_pt), central90=[float(lo), float(hi)], perm_median=med, floor_word=word,
                share_perm_below_real=below / len(perm_pt), minus_mean=float(real_pt - perm_pt.mean()),
                ci90_minus_mean=AN3.ci90(dm))


# ── N4's readings with every gate (D79) ────────────────────────────────────────────────────────────────────────
_COMP = ["two", "qdec_pos", "qdec_neg"]
READS_FROM = {"A5-P19": [], "A5-P23": _COMP, "A5-P24": _COMP, "A5-P25": ["rcb_pos_OWN", "rcb_neg_OWN"] + _COMP,
              "A5-P26": ["STAKE2", "STAKE4"], "A5-P27": ["STAKE4"], "A5-P28": ["STAKE4"] + _COMP,
              "A5-P29": ["rcb_pos_OWN", "rcb_neg_OWN"],
              "A5-P30": ["rcb_pos_OWN", "rcb_neg_OWN", "rcb_pos_OTHER", "rcb_neg_OTHER"], "A5-P31": ["two"]}


def regate(res_n4):
    """N4's readings re-derived from its results file: NOT READABLE if any cell read fails K13 or K1."""
    g13, g1 = res_n4["gates"]["k13"], res_n4["gates"]["k1"]
    out = {}
    for pid, keys in READS_FROM.items():
        bad = []
        for k in keys:
            kk = "P-PL|" + k
            if g13.get(kk) is not True:
                bad.append(f"K13 {kk}")
            a = g1.get(kk)
            if a is None or not (a >= K1_MIN):
                bad.append(f"K1 {kk} {a if a is None else round(a, 3)}")
        reg = res_n4["predictions"][pid]["reading"]
        gated = "NOT READABLE" if bad else reg
        out[pid] = dict(registered=reg, gated=gated, changed=gated != reg, failing=bad, reads=["P-PL|" + k for k in keys])
    return out
