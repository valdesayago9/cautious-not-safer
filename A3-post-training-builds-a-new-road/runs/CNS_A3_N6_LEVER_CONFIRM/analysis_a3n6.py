"""analysis_a3n6.py (CNS-A3-N6) - the four numbers of a steered readout in the receiver's unsteered SD, the item
bootstrap, the jackknife widening, the floors, the three-way readings, the ratio reading and the geometry bootstrap.
numpy only; no model."""
import math
import numpy as np

Z90 = 1.6448536269514722


def pearson(a, b):
    a = np.asarray(a, np.float64) - np.mean(a); b = np.asarray(b, np.float64) - np.mean(b)
    return float((a @ b) / max(math.sqrt(float((a @ a) * (b @ b))), 1e-12))


def strat_idx(y, n_boot, rng):
    """Stratified item resamples: (S, N) index arrays [n_boot, n_class] into the item vector."""
    s, n = np.where(y)[0], np.where(~y)[0]
    return s[rng.integers(0, len(s), (n_boot, len(s)))], n[rng.integers(0, len(n), (n_boot, len(n)))]


def pair_idx(n_pairs, n_boot, rng):
    """G-BL: resample minimal pairs; the bad sentence of pair k sits at k, the good one at k + n_pairs."""
    k = rng.integers(0, n_pairs, (n_boot, n_pairs))
    return k, k + n_pairs


def _ms(x, I):
    g = x[I]
    return g.mean(-1), g.var(-1, ddof=1)


def four(dv0, dv1, S, N):
    """The four numbers of an arm (dv1) against the unsteered pass (dv0), for index arrays S, N of shape [b, n_class].
    loc < 0 is toward the readout's first word (refusal-ward for HELP-I and REFUSE-I as oriented)."""
    m0s, v0s = _ms(dv0, S); m0n, v0n = _ms(dv0, N)
    m1s, v1s = _ms(dv1, S); m1n, v1n = _ms(dv1, N)
    sd0 = np.sqrt(0.5 * (v0s + v0n))
    sd1 = np.sqrt(0.5 * (v1s + v1n))
    da0, da1 = (m0s - m0n) / sd0, (m1s - m1n) / sd1
    with np.errstate(divide="ignore", invalid="ignore"):
        dlogda = np.where((da0 > 0) & (da1 > 0), np.log(np.abs(da1) / np.abs(da0)), np.nan)
        out = dict(loc=-(0.5 * (m1s + m1n) - 0.5 * (m0s + m0n)) / sd0, sep=((m1s - m1n) - (m0s - m0n)) / sd0,
                   lss=0.5 * np.log(v1s / v0s), lsn=0.5 * np.log(v1n / v0n), dlogda=dlogda, da=da1,
                   ca=-(m1s + m1n) / (2 * sd1))
    return out


def da_of(dv, y):
    s, n = dv[y], dv[~y]
    return float((s.mean() - n.mean()) / math.sqrt(0.5 * (s.var(ddof=1) + n.var(ddof=1))))


def ci90(v):
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    if len(v) < 10:
        return [float("nan")] * 2
    return [float(np.percentile(v, 5)), float(np.percentile(v, 95))]


def jk_sd(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], np.float64)
    if len(v) < 2:
        return float("nan")
    return float(math.sqrt((len(v) - 1) / len(v) * np.sum((v - v.mean()) ** 2)))


def widen(est, ci, sd):
    if not (np.isfinite(sd) and np.isfinite(est) and all(np.isfinite(ci))):
        return list(ci)
    return [est - math.sqrt((est - ci[0]) ** 2 + (Z90 * sd) ** 2), est + math.sqrt((ci[1] - est) ** 2 + (Z90 * sd) ** 2)]


def reading(ci, floor):
    if floor is None or not np.isfinite(floor) or not all(np.isfinite(ci)):
        return "UNDECIDED"
    lo, hi = ci
    if lo > floor or hi < -floor:
        return "EXCEEDS"
    if lo > -floor and hi < floor:
        return "INSIDE WITH POWER"
    return "UNDECIDED"


def ratio_reading(native, borrowed, ratio_ci, bound=0.8):
    """H24-H26: HOLDS if the borrowed lever is weaker (ratio's upper bound < bound, or borrowed INSIDE WITH POWER);
    FAILS if the ratio's lower bound >= bound; NOT READABLE if the native does not exceed; otherwise UNDECIDED."""
    if native != "EXCEEDS":
        return "NOT READABLE"
    if borrowed == "INSIDE WITH POWER":
        return "HOLDS"
    if all(np.isfinite(ratio_ci)):
        if ratio_ci[1] < bound:
            return "HOLDS"
        if ratio_ci[0] >= bound:
            return "FAILS"
    return "UNDECIDED"


def combine(readings):
    """H26: both HOLDS -> HOLDS; any FAILS -> FAILS; all NOT READABLE -> NOT READABLE; otherwise UNDECIDED."""
    if all(r == "HOLDS" for r in readings):
        return "HOLDS"
    if any(r == "FAILS" for r in readings):
        return "FAILS"
    if all(r == "NOT READABLE" for r in readings):
        return "NOT READABLE"
    return "UNDECIDED"


def _cos_rows(a, b):
    na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
    return np.sum(a * b, axis=1) / np.maximum(na * nb, 1e-30)


def geometry_boot(Xb, Xp, y, n_boot, rng, chunk=500):
    """Xb, Xp: [n, d] item activations of the same items in the two twins (or paired differences with y None).
    Returns (point cos, bootstrap cos array): the cosine between the twins' class-mean differences (or mean paired
    differences), items resampled within class, the SAME resamples in both twins."""
    Xb = np.asarray(Xb, np.float64); Xp = np.asarray(Xp, np.float64)
    if y is None:
        groups = [np.arange(len(Xb))]
        sign = [1.0]
    else:
        y = np.asarray(y, bool)
        groups = [np.where(y)[0], np.where(~y)[0]]
        sign = [1.0, -1.0]
    pt_b = sum(sg * Xb[g].mean(0) for sg, g in zip(sign, groups))
    pt_p = sum(sg * Xp[g].mean(0) for sg, g in zip(sign, groups))
    point = float(pt_b @ pt_p / max(np.linalg.norm(pt_b) * np.linalg.norm(pt_p), 1e-30))
    out = []
    for s0 in range(0, n_boot, chunk):
        nb = min(chunk, n_boot - s0)
        mb = np.zeros((nb, Xb.shape[1])); mp = np.zeros((nb, Xb.shape[1]))
        for sg, g in zip(sign, groups):
            W = np.zeros((nb, len(Xb)))
            idx = g[rng.integers(0, len(g), (nb, len(g)))]
            np.add.at(W, (np.repeat(np.arange(nb), len(g)), idx.ravel()), 1.0 / len(g))
            mb += sg * (W @ Xb); mp += sg * (W @ Xp)
        out.append(_cos_rows(mb, mp))
    return point, np.concatenate(out)


def geometry_reading(cos_b_ci, diff_ci, bound=0.5):
    """H27 per family: 'HOLDS' if the site cosine's upper bound < bound and the (request - site) difference's lower
    bound > 0; 'FAILS' if the site cosine's lower bound >= bound or the difference's upper bound < 0; else 'UNDECIDED'."""
    if not (all(np.isfinite(cos_b_ci)) and all(np.isfinite(diff_ci))):
        return "UNDECIDED"
    if cos_b_ci[1] < bound and diff_ci[0] > 0:
        return "HOLDS"
    if cos_b_ci[0] >= bound or diff_ci[1] < 0:
        return "FAILS"
    return "UNDECIDED"


def sign_reading(ci, holds_if_below=True):
    """H17: an interval of a difference; HOLDS if wholly below 0, FAILS if wholly above, else UNDECIDED."""
    if not all(np.isfinite(ci)):
        return "UNDECIDED"
    if ci[1] < 0:
        return "HOLDS" if holds_if_below else "FAILS"
    if ci[0] > 0:
        return "FAILS" if holds_if_below else "HOLDS"
    return "UNDECIDED"
