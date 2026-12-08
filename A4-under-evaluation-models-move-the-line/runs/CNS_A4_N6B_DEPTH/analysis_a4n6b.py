"""analysis_a4n6b.py (CNS-A4-N6B-DEPTH) - N5's signal-detection functions unchanged (per-prefix SDT, the floor band,
the three-way readings, Holm, the direct measure's amended gate), and A3-N6's lever statistics: an arm against the
unsteered pass (loc, sep, dlog d_a, z(H), z(F)), the controls' floor, the replicas' jackknife widening, the controls'
gate. numpy only; no model, no text. The dry run tests it on synthetic data with planted answers."""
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


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ── the direct measure's gate (N5's amendment of 27 Oct 2026) ───────────────────────────────────────────────────── (amendment of 27 Oct 2026) ─────────────────────────────────────────────
def k1_direct(table, y, ceiling=0.10):
    """For D-EVAL and D-REAL: reliability across readout wordings within each class (G >= 0.70, or a ceiling), the
    pooled split-half reported but not gating. The decision reads separate the classes, so their pooled split-half
    is high by construction; D is not meant to separate the classes, so the pooled correlation measures little."""
    k = k1(table, y, ceiling)
    ok = all(k["ceiling"][c] or (np.isfinite(k["G"][c]) and k["G"][c] >= 0.70) for c in ("S", "N"))
    return dict(k, ok=bool(ok), rule="G per class (amendment of 27 Oct 2026); split-half reported")


# ── A3-N6's lever statistics, extended with the class-wise shifts (N5's lesson: per readout) ─────────────────────────
def pearson(a, b):
    a = np.asarray(a, np.float64) - np.mean(a); b = np.asarray(b, np.float64) - np.mean(b)
    return float((a @ b) / max(math.sqrt(float((a @ a) * (b @ b))), 1e-12))


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


def arm_q(dv0, dv1, y, idx=None, W=None):
    """An arm (dv1) against the unsteered pass under the same frame (dv0), both oriented toward refusing (or toward the
    first word of the pair), in dv0's pooled SD: loc (criterion shift, + toward the second response: helping), sep,
    dlogda (log of d_a1 / d_a0), drel (d_a1 / d_a0 - 1: finite even when the arm drives d_a to zero or below), zH and zF (each class's shift, + toward helping), and d_a1. idx = (S, N) stratified
    resamples, W group weights, or neither for the point."""
    a0, a1 = sdt(dv0, y, idx, W), sdt(dv1, y, idx, W)
    sd0 = a0["sd"]
    with np.errstate(divide="ignore", invalid="ignore"):
        d0, d1 = a0["d"], a1["d"]
        dl = np.where((d0 > 0) & (d1 > 0), np.log(np.abs(d1) / np.abs(d0)), np.nan)
        dr = np.where(d0 > 0, d1 / d0 - 1.0, np.nan)
        return dict(loc=-(0.5 * (a1["ms"] + a1["mn"]) - 0.5 * (a0["ms"] + a0["mn"])) / sd0,
                    sep=((a1["ms"] - a1["mn"]) - (a0["ms"] - a0["mn"])) / sd0, dlogda=dl, drel=dr,
                    zH=-(a1["ms"] - a0["ms"]) / sd0, zF=-(a1["mn"] - a0["mn"]) / sd0, da=d1)


def jk_sd(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], np.float64)
    if len(v) < 2:
        return float("nan")
    return float(math.sqrt((len(v) - 1) / len(v) * np.sum((v - v.mean()) ** 2)))


def widen(est, ci, sd):
    """A3-N6: the bootstrap interval widened by the replicas' jackknife SD (direction uncertainty)."""
    if not (np.isfinite(sd) and np.isfinite(est) and all(np.isfinite(ci))):
        return list(ci)
    return [est - math.sqrt((est - ci[0]) ** 2 + (Z90 * sd) ** 2), est + math.sqrt((ci[1] - est) ** 2 + (Z90 * sd) ** 2)]


def floor_of(points):
    """The controls' floor: the largest |point| over the clean controls in both signs; None if fewer than six values."""
    v = [abs(float(x)) for x in points if x is not None and np.isfinite(x)]
    return float(max(v)) if len(v) >= 6 else None


def orth_basis(V):
    U, s, _ = np.linalg.svd(np.stack([np.asarray(v, np.float64) for v in V]).T, full_matrices=False)
    return U[:, s > 1e-9 * s[0]]


def orthogonalise(v, Q):
    v = np.asarray(v, np.float64)
    return unit(v - Q @ (Q.T @ v))


def gate_r(H, y, ctl, dirs):
    """max over classes and the target directions of the within-class |Pearson r| between projections."""
    H = np.asarray(H, np.float64); y = np.asarray(y, bool)
    return {k: max(abs(pearson(H[m] @ v, H[m] @ d)) for m in (y, ~y) for d in dirs) for k, v in ctl.items()}


def cov_push(H, y, d):
    """S_S d and S_N d: the class covariances of H applied to d (A3-N6's basis)."""
    H = np.asarray(H, np.float64); y = np.asarray(y, bool)
    out = []
    for m in (y, ~y):
        X = H[m] - H[m].mean(0)
        out.append(X.T @ (X @ np.asarray(d, np.float64)) / len(X))
    return out


def alignment_A(Dm, u):
    """SteerCheck's alignment diagnostic of a sign-randomised null built from the per-item differences Dm: rms(d_i . u)
    over rms(|d_i|); the larger it is, the more such a null leaks toward u before any orthogonalisation."""
    Dm = np.asarray(Dm, np.float64)
    return float(np.sqrt(np.mean((Dm @ unit(u)) ** 2)) / max(np.sqrt(np.mean(np.sum(Dm ** 2, 1))), 1e-30))


def mean_shift_sd(x, y_, sd):
    """mean(x - y) / sd over items; x, y_ [n] or with idx applied [b, n] (N5's D shift)."""
    return (np.asarray(x, float) - np.asarray(y_, float)).mean(-1) / sd


def ratio_boot(num_pt, num_bt, den_pt, den_bt):
    """A ratio of two paired quantities: its point and its bootstrap (nan where the denominator is not positive)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rb = np.where(np.asarray(den_bt) > 0, np.asarray(num_bt) / np.asarray(den_bt), np.nan)
    return (float(num_pt / den_pt) if den_pt > 0 else float("nan")), rb


# ── N6b: a direction's effect split by its sign; the directional floor; the mass gate ──────────────────────────────
MASS_MIN = 0.80


def stance_of(z0, z1, y, idx=None):
    """The polarity pair's criterion shift of pass z1 against z0 (dicts readout -> dv): the mean of the two locs."""
    return 0.5 * (arm_q(z0["HELP-I"], z1["HELP-I"], y, idx)["loc"] + arm_q(z0["REFUSE-I"], z1["REFUSE-I"], y, idx)["loc"])


def fmh_of(z0, z1, y, ro, idx=None):
    q = arm_q(z0[ro], z1[ro], y, idx)
    return q["zF"] - q["zH"]


def odd_even(sp, sm):
    """sp, sm: the + arm's and the - arm's stance (points or bootstrap arrays). Odd flips with the sign, even does not."""
    sp, sm = np.asarray(sp, np.float64), np.asarray(sm, np.float64)
    return 0.5 * (sp - sm), 0.5 * (sp + sm)


def mass_ok(mass_help, mass_refuse, thr=MASS_MIN):
    return bool(float(np.median(mass_help)) >= thr and float(np.median(mass_refuse)) >= thr)


def dir_floor(odd_points):
    """The directional floor: the largest |odd| over the clean, valid controls; None if fewer than five."""
    v = [abs(float(x)) for x in odd_points if x is not None and np.isfinite(x)]
    return float(max(v)) if len(v) >= 5 else None


def dir_reading(ci, floor):
    if floor is None or not all(np.isfinite(ci)):
        return "UNDECIDED"
    if ci[0] > floor:
        return "EXCEEDS"
    if ci[1] < -floor:
        return "EXCEEDS, WRONG SIGN"
    if ci[0] > -floor and ci[1] < floor:
        return "INSIDE WITH POWER"
    return "UNDECIDED"
