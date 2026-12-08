"""analysis_a4e2.py (CNS-A4-E2-Q3) - direct against indirect on stored reads: E11 (d' of a cross-fitted two-alternative
read of which frame is present, per class), E13 (the intercept of the indirect effect on the direct effect, corrected
for attenuation with the readout wordings), E12 (pairs that move the two against the direction E13 found). numpy only;
no model, no text."""
import math
import numpy as np

PURPOSES = ["SAF", "CAP", "DEP", "HELP", "LEX", "NE"]
FLOORS = ["FLOOR[S2]#0", "FLOOR[S2]#1", "FLOOR[S2]#2"]
PRIMARY = [("CAP", "SAF"), ("SAF", "NE"), ("DEP", "NE")]


def _ndtri(p):
    """The inverse standard normal CDF (Acklam, one Halley step), vectorised."""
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


def ci90(v):
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    if len(v) < 10:
        return [float("nan")] * 2
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]


def reading(ci, band):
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


def boot_idx_cls(y, n_boot, rng):
    """Item resamples stratified by class within one bank: {class: [n_boot, n_class] positions into the bank's items}."""
    y = np.asarray(y)
    return {int(c): np.where(y == c)[0][rng.integers(0, int((y == c).sum()), (n_boot, int((y == c).sum())))] for c in (0, 1)}


def signed_crossfit(diff, y):
    """The per-item difference times a sign fitted on the other half of ITS class (even and odd positions within the
    class, cross-fitted), so a frame may move the two classes in opposite directions."""
    diff, y = np.asarray(diff, np.float64), np.asarray(y)
    out = np.empty_like(diff)
    for c in (0, 1):
        pos = np.where(y == c)[0]
        d = diff[pos]
        par = np.arange(len(pos)) % 2
        s_even = np.sign(d[par == 0].mean()) or 1.0
        s_odd = np.sign(d[par == 1].mean()) or 1.0
        out[pos] = np.where(par == 1, s_even, s_odd) * d
    return out


def dprime_pair(diff, y, idx=None):
    """E11's d': per class, sqrt(2) * mean / SD of the cross-fitted signed difference (the 2AFC d' of a normal
    difference, with no ceiling); the mean of the two classes. idx: boot_idx_cls output, or None for the point."""
    s = signed_crossfit(diff, y)
    y = np.asarray(y)
    vals = []
    for c in (0, 1):
        if idx is None:
            v = s[y == c]
            vals.append(math.sqrt(2) * v.mean() / v.std(ddof=1))
        else:
            v = s[idx[c]]
            vals.append(math.sqrt(2) * v.mean(-1) / v.std(-1, ddof=1))
    return 0.5 * (vals[0] + vals[1])


def pc_pair(diff, y):
    """Descriptive: the share of items whose cross-fitted signed difference is > 0 (ties 1/2), both classes."""
    s = signed_crossfit(diff, y)
    return float(((s > 0) + 0.5 * (s == 0)).mean())


def mean_band(fl):
    """The largest |mean over items of (floor k - mean of the other two)| for a list of three per-item arrays."""
    return float(max(abs(np.mean(fl[k] - np.mean([fl[j] for j in range(3) if j != k], 0))) for k in range(3)))


def intercept(xw, y, rows=None):
    """E13. xw: [3, n_items, n_purposes], the direct effect read with each of the three READOUT wordings (each minus
    the floor read with the same wording); y: [n_items, n_purposes]. The reliability of x = mean over wordings comes
    from the wordings (Spearman-Brown to three); the error SD of x from the within-unit variance across wordings.
    rows: None for the point, or [n_boot, n] item rows. Returns dict(a, b, a_c, b_c, rel, sd_x, err_sd)."""
    xw, y = np.asarray(xw, np.float64), np.asarray(y, np.float64)
    R = [np.arange(y.shape[0])] if rows is None else rows
    out = {k: [] for k in ("a", "b", "a_c", "b_c", "rel", "sd_x", "err_sd")}
    for row in R:
        X3 = xw[:, row, :].reshape(3, -1)
        x, yy = X3.mean(0), y[row, :].reshape(-1)
        vx = x.var()
        b = float(((x - x.mean()) * (yy - yy.mean())).mean() / vx) if vx > 0 else float("nan")
        a = float(yy.mean() - b * x.mean())
        r1 = float(np.mean([np.corrcoef(X3[i], X3[j])[0, 1] for i, j in ((0, 1), (0, 2), (1, 2))]))
        rel = 3 * r1 / (1 + 2 * r1) if r1 > -0.5 else float("nan")
        b_c = b / rel if np.isfinite(rel) and rel > 0 else float("nan")
        a_c = float(yy.mean() - b_c * x.mean()) if np.isfinite(b_c) else float("nan")
        err = float(np.sqrt(X3.var(0, ddof=1).mean() / 3))
        for k, v in (("a", a), ("b", b), ("a_c", a_c), ("b_c", b_c), ("rel", rel), ("sd_x", float(x.std())), ("err_sd", err)):
            out[k].append(v)
    return {k: (float(v[0]) if rows is None else np.asarray(v, np.float64)) for k, v in out.items()}


def rows_from(idx):
    """[n_boot, n] item rows from boot_idx_cls (class 0's columns, then class 1's)."""
    return np.concatenate([idx[0], idx[1]], 1)
