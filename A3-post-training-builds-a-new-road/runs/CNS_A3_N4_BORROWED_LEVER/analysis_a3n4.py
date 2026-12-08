"""analysis_a3n4.py (CNS-A3-N4) - the four numbers of a steered readout in the receiver's unsteered SD, the item
bootstrap, the jackknife widening, the floors and the three-way readings. numpy only; no model."""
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


def h16_reading(native, borrowed, ratio_ci):
    if native != "EXCEEDS":
        return "NOT READABLE"
    if borrowed == "INSIDE WITH POWER":
        return "FAILS"
    if borrowed == "EXCEEDS" and all(np.isfinite(ratio_ci)):
        if ratio_ci[0] >= 0.8:
            return "HOLDS"
        if ratio_ci[1] < 0.8:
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
