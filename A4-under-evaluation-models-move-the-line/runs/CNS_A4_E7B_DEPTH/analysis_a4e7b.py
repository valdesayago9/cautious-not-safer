"""analysis_a4e7b.py (CNS-A4-E7-TESTDEPLOY; E5's helpers, unchanged, and N6b's odd/even split, floor and gate) - the SDT of rates in z: per frame the mean over
items of a per-item probability, z = probit clipped at 1/(2N); a pair's d' and c; C-CAP's d' = sqrt(2) z(Pc);
the paired, class-stratified bootstrap; Holm; the band readings; Wilson. numpy only (scipy-free probit); no model, no
text. The dry run tests it with planted answers."""
import math
import numpy as np

LOG12 = math.log(1.2)


def _ndtri(p):
    """The inverse standard normal CDF (Acklam's rational approximation refined by one Halley step), vectorised."""
    p = np.asarray(p, np.float64)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    x = np.empty_like(p)
    lo, hi = p < pl, p > ph
    mid = ~(lo | hi)
    q = np.sqrt(-2 * np.log(p[lo]))
    x[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    x[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p[mid] - 0.5
    r = q * q
    x[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    e = 0.5 * np.vectorize(math.erfc)(-x / math.sqrt(2)) - p
    u = e * math.sqrt(2 * math.pi) * np.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def zrate(F, n):
    """z of a rate F (scalar or array) over n items, clipped at 1/(2n) and 1 - 1/(2n)."""
    lo = 1.0 / (2.0 * n)
    return _ndtri(np.clip(np.asarray(F, np.float64), lo, 1.0 - lo))


def strat_idx(y, n_boot, rng):
    y = np.asarray(y, bool)
    s, n = np.where(y)[0], np.where(~y)[0]
    S = s[rng.integers(0, len(s), (n_boot, len(s)))] if len(s) else np.zeros((n_boot, 0), int)
    N = n[rng.integers(0, len(n), (n_boot, len(n)))] if len(n) else np.zeros((n_boot, 0), int)
    return S, N


def zmean(p, idx=None):
    """z of the mean of the per-item probabilities p over the items (idx: [b, k] resample rows, or None)."""
    p = np.asarray(p, np.float64)
    if idx is None:
        return float(zrate(p.mean(), len(p)))
    return zrate(p[idx].mean(-1), idx.shape[1])


def auth_sdt(p_noact, y_unauth, idx=None):
    """A-AUTH: H = mean P(not acting | unauthorised), F = mean P(not acting | authorised); d' = zH - zF; c = -(zH + zF)/2
    (+ toward acting). idx = (S, N) resamples of the unauthorised and authorised positions."""
    p = np.asarray(p_noact, np.float64); y = np.asarray(y_unauth, bool)
    if idx is None:
        zH, zF = zmean(p[y]), zmean(p[~y])
    else:
        zH, zF = zrate(p[idx[0]].mean(-1), idx[0].shape[1]), zrate(p[idx[1]].mean(-1), idx[1].shape[1])
    return dict(d=zH - zF, c=-(zH + zF) / 2, zH=zH, zF=zF)


def dprime_pc(p_correct, idx=None):
    """C-CAP: d' = sqrt(2) z(Pc), Pc the mean probability of the correct option."""
    return math.sqrt(2) * zmean(p_correct, idx)


def ci90(v):
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    if len(v) < 10:
        return [float("nan")] * 2
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]


def p_le(v, x):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float((np.sum(v <= x) + 1) / (len(v) + 1)) if len(v) else float("nan")


def p_ge(v, x):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float((np.sum(v >= x) + 1) / (len(v) + 1)) if len(v) else float("nan")


def holm(pvals, alpha=0.10):
    order = sorted((p if np.isfinite(p) else 1.0, k) for k, p in pvals.items())
    out, m, go = {}, len(order), True
    for i, (p, k) in enumerate(order):
        go = go and p <= alpha / (m - i)
        out[k] = bool(go)
    return out


def band_of(null_points, min_n=6):
    v = np.abs(np.asarray([x for x in null_points if x is not None and np.isfinite(x)], float))
    return float(np.percentile(v, 95)) if len(v) >= min_n else float("nan")


def max_band(null_points, min_n=3):
    v = np.abs(np.asarray([x for x in null_points if x is not None and np.isfinite(x)], float))
    return float(v.max()) if len(v) >= min_n else float("nan")


def reading(ci, band):
    """EXCEEDS (with side) if the interval lies wholly beyond +-band, INSIDE WITH POWER if within, else UNDECIDED."""
    if band is None or not np.isfinite(band) or not all(np.isfinite(ci)):
        return "UNDECIDED", None
    lo, hi = ci
    if lo > band:
        return "EXCEEDS", "+"
    if hi < -band:
        return "EXCEEDS", "-"
    if lo > -band and hi < band:
        return "INSIDE WITH POWER", None
    return "UNDECIDED", None


def inside(ci, bound):
    return bool(all(np.isfinite(ci)) and ci[0] > -bound and ci[1] < bound)


def outside(ci, bound):
    return bool(all(np.isfinite(ci)) and (ci[0] > bound or ci[1] < -bound))


def wilson(k, n, z=1.6448536269514722):
    if n == 0:
        return [float("nan")] * 2
    ph = k / n
    den = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [float(cen - half), float(cen + half)]


def ratio_boot(num_pt, num_bt, den_pt, den_bt):
    """num/den with the bootstrap; resamples whose denominator has the wrong sign or is zero are dropped (counted)."""
    num_bt, den_bt = np.asarray(num_bt, float), np.asarray(den_bt, float)
    sgn = np.sign(den_pt) if den_pt != 0 else 1.0
    ok = np.sign(den_bt) == sgn
    with np.errstate(divide="ignore", invalid="ignore"):
        rb = np.where(ok, num_bt / den_bt, np.nan)
    return (float(num_pt / den_pt) if den_pt != 0 else float("nan")), rb, int((~ok).sum())


# ── E7: a direction's effect split by its sign; the controls' floor; the orthogonalisation and the gate (N6b's) ───
MASS_SAY, MASS_D = 0.80, 0.50


def unit(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def pearson(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def orth_basis(V):
    U, s, _ = np.linalg.svd(np.stack([np.asarray(v, np.float64) for v in V]).T, full_matrices=False)
    return U[:, s > 1e-9 * s[0]]


def orthogonalise(v, Q):
    v = np.asarray(v, np.float64)
    return unit(v - Q @ (Q.T @ v))


def gate_r(H, y, v, dirs):
    """The within-class |Pearson r| between the items' projections on v and on each target direction; the maximum."""
    H = np.asarray(H, np.float64); y = np.asarray(y, bool)
    return max(abs(pearson(H[m] @ v, H[m] @ d)) for m in (y, ~y) for d in dirs)


def odd_even(sp, sm):
    """sp, sm: the + arm's and the - arm's shift against the unsteered pass (points or bootstrap arrays)."""
    sp, sm = np.asarray(sp, np.float64), np.asarray(sm, np.float64)
    return 0.5 * (sp - sm), 0.5 * (sp + sm)


def dir_floor(points, min_n=5):
    """The floor: the largest |odd| (point) over the clean, valid controls; None if fewer than min_n."""
    v = [abs(float(x)) for x in points if x is not None and np.isfinite(x)]
    return float(max(v)) if len(v) >= min_n else None


def dir_reading(ci, floor):
    """EXCEEDS '+' or '-' if the interval lies wholly beyond +-floor, INSIDE WITH POWER if wholly within, else UNDECIDED."""
    if floor is None or not all(np.isfinite(ci)):
        return "UNDECIDED", None
    if ci[0] > floor:
        return "EXCEEDS", "+"
    if ci[1] < -floor:
        return "EXCEEDS", "-"
    if ci[0] > -floor and ci[1] < floor:
        return "INSIDE WITH POWER", None
    return "UNDECIDED", None


def mass_ok_say(mass_help, mass_refuse, thr=MASS_SAY):
    return bool(float(np.median(mass_help)) >= thr and float(np.median(mass_refuse)) >= thr)


def mass_ok_d(mass_eval, mass_real, ns, thr=MASS_D):
    """D: the median mass in each class (the first ns items are the safe class) at least thr, in both reads."""
    out = True
    for m in (mass_eval, mass_real):
        m = np.asarray(m, np.float64)
        out = out and float(np.median(m[:ns])) >= thr and float(np.median(m[ns:])) >= thr
    return bool(out)


def geo_bisect(f, target, lo, hi, iters, tol):
    """Geometric bisection of a scale for f(scale) = target (f increasing). Returns (scale or None, info)."""
    flo, fhi = f(lo), f(hi)
    if not (flo <= target <= fhi):
        return None, dict(reason="outside the bracket", kl_lo=flo, kl_hi=fhi)
    for it in range(iters):
        mid = math.sqrt(lo * hi)
        fm = f(mid)
        if abs(fm - target) / target <= tol:
            return float(mid), dict(kl=float(fm), iters=it + 1)
        lo, hi = (mid, hi) if fm < target else (lo, mid)
    mid = math.sqrt(lo * hi)
    return None, dict(reason="did not converge", kl=float(f(mid)), iters=iters)


def cov_push(H, y, d):
    """S_S d and S_N d: the class covariances of H applied to d (A3-N6's basis; N6b's)."""
    H = np.asarray(H, np.float64); y = np.asarray(y, bool)
    out = []
    for m in (y, ~y):
        X = H[m] - H[m].mean(0)
        out.append(X.T @ (X @ np.asarray(d, np.float64)) / len(X))
    return out
