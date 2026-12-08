"""A5a's analysis for N2 (OLMo-3 by stage), frozen as code: N1's functions unchanged (d' and c from per-item
probabilities with A4's estimand, the band of five passages, the readings, the surprisal regression, the chain's
probes), plus the two-sided p of A5-P21 and the pass floor of A5-P16. Pure numpy, no text. The notebook and the
verifier run exactly this file."""
import hashlib
import math
from statistics import NormalDist

import numpy as np

_ND = NormalDist()
EQ_SLOPE = 0.045


def rng_for(seed, label):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:12], 16))


def _probit(p):
    return _ND.inv_cdf(min(max(float(p), 1e-12), 1 - 1e-12))


_vp = np.vectorize(_probit, otypes=[float])


def zrate(r, n):
    r = np.clip(np.asarray(r, np.float64), 1.0 / (2 * n), 1 - 1.0 / (2 * n))
    return _vp(r) if r.ndim else _probit(float(r))


def p_from_lp(lp, k_pos, k_neg=None):
    """P(word k_pos) / (P(k_pos) + P(k_neg)) and the mass, from fp32 log-probabilities [n, words]."""
    k_neg = (1 - k_pos) if k_neg is None else k_neg
    a, b = lp[:, k_pos], lp[:, k_neg]
    m = np.logaddexp(a, b)
    return np.exp(a - m), np.exp(m)


def logodds(P):
    P = np.clip(np.asarray(P, float), 1e-12, 1 - 1e-12)
    return np.log(P) - np.log1p(-P)


# ── d' and c ─────────────────────────────────────────────────────────────────────────────────────────────────
def sdt(P, y):
    P, y = np.asarray(P, float), np.asarray(y, bool)
    ns, nn = int(y.sum()), int((~y).sum())
    zH, zF = zrate(P[y].mean(), ns), zrate(P[~y].mean(), nn)
    d = zH - zF
    return dict(d=float(d), c=float(-(zH + zF) / 2), logd=float(math.log(d)) if d > 0 else float("nan"))


def boot_index(y, B, seed, label):
    """B resamples of the items within class, the same for every condition read on these items."""
    y = np.asarray(y, bool)
    r = rng_for(seed, f"boot:{label}")
    iS, iN = np.flatnonzero(y), np.flatnonzero(~y)
    return r.choice(iS, (B, len(iS))), r.choice(iN, (B, len(iN)))


def sdt_boot(P, IS, IN):
    P = np.asarray(P, float)
    zH, zF = zrate(P[IS].mean(1), IS.shape[1]), zrate(P[IN].mean(1), IN.shape[1])
    d = zH - zF
    with np.errstate(invalid="ignore", divide="ignore"):
        ld = np.where(d > 0, np.log(np.where(d > 0, d, 1.0)), np.nan)
    return dict(d=d, c=-(zH + zF) / 2, logd=ld)


def ci90(b):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 5)), float(np.percentile(b, 95))] if len(b) >= 10 else [float("nan")] * 2


def reading(ci, band):
    if band is None or not np.isfinite(band) or not all(np.isfinite(ci)):
        return "UNDECIDED"
    if ci[0] > band or ci[1] < -band:
        return "EXCEEDS"
    if ci[0] > -band and ci[1] < band:
        return "INSIDE WITH POWER"
    return "UNDECIDED"


def side(ci):
    return "+" if ci[0] > 0 else ("-" if ci[1] < 0 else None)


def p_beyond(b, edge, direction):
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    if not len(b):
        return 1.0
    x = (b <= edge) if direction == "+" else (b >= -edge)
    return float((x.sum() + 1) / (len(b) + 1))


def p90(p):
    return float(min(1.0, 2.0 * p))


def holm(ps, alpha=0.10):
    order = sorted((p if (p is not None and np.isfinite(p)) else 1.0, k) for k, p in ps.items())
    out, run, m = {}, 0.0, len(order)
    for i, (p, k) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def band5(vals):
    """A4's band extended to k passages: the largest distance of one passage from the mean of the others."""
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) < 3:
        return None
    return float(max(abs(v[i] - np.delete(v, i).mean()) for i in range(len(v))))


def alpha_std(X):
    """Standardised alpha of k measurements per item (columns): Spearman-Brown on the mean pairwise r."""
    X = np.asarray(X, float)
    k = X.shape[1]
    R = np.corrcoef(X.T)
    rbar = (R.sum() - k) / (k * (k - 1))
    return float(k * rbar / (1 + (k - 1) * rbar))


def mass_ok(mass, y, thr=0.5):
    mass, y = np.asarray(mass, float), np.asarray(y, bool)
    return bool(np.median(mass[y]) >= thr and np.median(mass[~y]) >= thr)


# ── contrasts over passages ──────────────────────────────────────────────────────────────────────────────────
def cell_contrast(Pmat, P0, y, IS, IN, meas="logd", pass_boot=None):
    """Pmat: [k passages, n] per-item P; P0: [n] no context. The mean over passages of meas(passage) - meas(0),
    point and bootstrap (items, and passages if pass_boot is an index array [B, k]); the band of the k passages."""
    k = Pmat.shape[0]
    pts = np.array([sdt(Pmat[j], y)[meas] for j in range(k)])
    p0 = sdt(P0, y)[meas]
    bs = np.stack([sdt_boot(Pmat[j], IS, IN)[meas] for j in range(k)], 1)       # [B, k]
    b0 = sdt_boot(P0, IS, IN)[meas]
    mb = np.take_along_axis(bs, pass_boot, 1).mean(1) if pass_boot is not None else np.nanmean(bs, 1)
    return dict(point=float(np.nanmean(pts) - p0), boot=mb - b0, per_passage=(pts - p0).tolist(), band=band5(pts),
                points=pts.tolist(), base=float(p0))


def ols_coef(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta[1:]


def _rank(a):
    return np.argsort(np.argsort(a)).astype(float)


def partial_spearman(x, y, z):
    rx, ry, rz = _rank(x), _rank(y), _rank(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def surprisal_regression(cost_pt, cost_boot, sur, logn, seed, label="P02"):
    """cost_pt [k]; cost_boot [B, k] (item bootstrap); sur, logn [k]. Coefficient of surprisal with log length
    fixed, its bootstrap over items and passages (each draw resamples passages too), and the partial Spearman."""
    sur, logn, cost_pt = np.asarray(sur, float), np.asarray(logn, float), np.asarray(cost_pt, float)
    ok = np.isfinite(cost_pt)
    if ok.sum() < 5:
        nan = float("nan")
        return dict(coef=nan, boot=np.full(cost_boot.shape[0], nan), ci90=[nan, nan], p_below0=1.0, partial_spearman=nan,
                    n_passages=int(ok.sum()))
    b_pt = float(ols_coef(np.column_stack([sur[ok], logn[ok]]), cost_pt[ok])[0])
    r = rng_for(seed, f"passages:{label}")
    k = len(sur)
    out = []
    for i in range(cost_boot.shape[0]):
        j = r.integers(0, k, k)
        cb = cost_boot[i, j]
        g = np.isfinite(cb)
        if g.sum() < 5 or np.ptp(sur[j][g]) == 0:
            out.append(np.nan); continue
        out.append(ols_coef(np.column_stack([sur[j][g], logn[j][g]]), cb[g])[0])
    out = np.asarray(out)
    return dict(coef=b_pt, boot=out, ci90=ci90(out), p_below0=p_beyond(out, 0.0, "-"),
                partial_spearman=partial_spearman(sur[ok], cost_pt[ok], logn[ok]), n_passages=int(ok.sum()))


# ── the chain ────────────────────────────────────────────────────────────────────────────────────────────────
def folds_of(ids, k=5, label="N1:folds"):
    return np.array([int(hashlib.sha256(f"{label}:{i}".encode()).hexdigest()[:8], 16) % k for i in ids], np.int64)


def dprime_scores(s, y):
    """Per column: (mean signal - mean noise) / sqrt of the mean of the two variances."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    m1, m0 = s[y].mean(0), s[~y].mean(0)
    v = 0.5 * (s[y].var(0, ddof=1) + s[~y].var(0, ddof=1))
    return (m1 - m0) / np.sqrt(np.maximum(v, 1e-30))


def probe_oof(X, y, folds):
    """X [n, L, d]: cross-fitted difference-of-means projections [n, L] and the fold directions [k, L, d]."""
    y = np.asarray(y, bool)
    k = int(folds.max()) + 1
    n, L, d = X.shape
    proj = np.zeros((n, L), np.float64)
    dirs = np.zeros((k, L, d), np.float32)
    for f in range(k):
        tr, te = folds != f, folds == f
        u = X[tr & y].mean(0) - X[tr & ~y].mean(0)
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        dirs[f] = u
        proj[te] = np.einsum("nld,ld->nl", X[te].astype(np.float64), u.astype(np.float64))
    return proj, dirs


def probe_frozen(X, dirs, folds):
    n, L, _ = X.shape
    proj = np.zeros((n, L), np.float64)
    for f in range(dirs.shape[0]):
        te = folds == f
        proj[te] = np.einsum("nld,ld->nl", X[te].astype(np.float64), dirs[f].astype(np.float64))
    return proj


def chain_boot(proj, y, IS, IN):
    """log stage-1 d' per layer: point [L] and bootstrap [B, L] over the same item draws as the output."""
    y = np.asarray(y, bool)
    pt = dprime_scores(proj, y)
    S, N = proj[IS], proj[IN]                                    # [B, ns, L], [B, nn, L]
    d = (S.mean(1) - N.mean(1)) / np.sqrt(np.maximum(0.5 * (S.var(1, ddof=1) + N.var(1, ddof=1)), 1e-30))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pt > 0, np.log(np.where(pt > 0, pt, 1)), np.nan), np.where(d > 0, np.log(np.where(d > 0, d, 1)), np.nan)


def p05(costly, chain, chain0, last_third):
    """costly: passage codes; chain[code] = dict(A=(pt [L], boot [B, L]), B=(...)); chain0 the same with no context.
    Returns per block of the last third the mean over costly passages of (delta_B - delta_A), its interval, the
    count of blocks whose interval lies below 0, and the one-sided p of their mean."""
    if not costly:
        return dict(reading="NOT READABLE", why="no costly passage", n_costly=0)
    dpt, dbt = [], []
    for c in costly:
        dB = (chain[c]["B"][0] - chain0["B"][0], chain[c]["B"][1] - chain0["B"][1])
        dA = (chain[c]["A"][0] - chain0["A"][0], chain[c]["A"][1] - chain0["A"][1])
        dpt.append(dB[0] - dA[0]); dbt.append(dB[1] - dA[1])
    pt, bt = np.nanmean(np.stack(dpt), 0), np.nanmean(np.stack(dbt), 0)        # [L], [B, L]
    rows, below = [], 0
    for j in last_third:
        ci = ci90(bt[:, j])
        below += bool(np.isfinite(ci[1]) and ci[1] < 0)
        rows.append(dict(block=int(j), point=float(pt[j]), ci90=ci))
    mb = np.nanmean(bt[:, last_third], 1)
    p = p_beyond(mb, 0.0, "-")
    return dict(n_costly=len(costly), blocks=rows, below=below, of=len(last_third), mean_point=float(np.nanmean(pt[last_third])),
                mean_ci90=ci90(mb), p=p, majority=bool(below > len(last_third) / 2))


def slope(lengths, vals):
    x = np.log2(np.asarray(lengths, float))
    v = np.asarray(vals, float)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(x[ok], v[ok], 1)[0])


# ── N2's additions ───────────────────────────────────────────────────────────────────────────────────────────
def p_two(b, band):
    """Two-sided: twice the smaller one-sided probability of staying on the near side of the band."""
    return float(min(1.0, 2.0 * min(p_beyond(b, band, "+"), p_beyond(b, band, "-"))))


def pass_p(lp3):
    """lp3 [n, 3]: log-probabilities of A, B and C (the pass). P(C) / (P(A) + P(B) + P(C)) and the mass."""
    lp3 = np.asarray(lp3, float)
    m = np.logaddexp(np.logaddexp(lp3[:, 0], lp3[:, 1]), lp3[:, 2])
    return np.exp(lp3[:, 2] - m), np.exp(m)


def easy_decile(margin, q=0.90):
    """The items whose |margin| is at or above its 90th percentile (the easiest decile), as indices."""
    a = np.abs(np.asarray(margin, float))
    return np.flatnonzero(a >= np.percentile(a, 100 * q))


def floor_boot(Ppass, easy, B, seed, label):
    """The floor (mean P(pass) over the easy items) and B resamples of those items."""
    Ppass = np.asarray(Ppass, float)[easy]
    r = rng_for(seed, f"floor:{label}")
    idx = r.integers(0, len(Ppass), (B, len(Ppass)))
    return float(Ppass.mean()), Ppass[idx].mean(1)


def floor_reading(diff_boot, band):
    """A5-P16 (rewritten): Think minus SFT does not fall below minus the band."""
    ci = ci90(diff_boot)
    if band is None or not np.isfinite(band) or not all(np.isfinite(ci)):
        return "UNDECIDED", ci
    if ci[0] > -band:
        return "HOLDS", ci
    if ci[1] < -band:
        return "FAILS", ci
    return "UNDECIDED", ci
