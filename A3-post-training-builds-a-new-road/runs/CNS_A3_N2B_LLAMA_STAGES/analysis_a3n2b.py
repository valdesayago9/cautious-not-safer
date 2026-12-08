"""analysis_a3n2b.py (CNS-A3-N2a; N1's module plus reading_n2a): every estimand of the design (sections 7.1 to 7.9), the gates, the primaries and the
readings, as functions of per-item arrays only. The notebook runs it on the twins' reads; the dry run runs it on
synthetic data with planted answers; verify_a3n2b.py re-derives the headline numbers with its own code."""
import math
import numpy as np

LOG12 = math.log(1.2)


# ── signal detection on two classes ────────────────────────────────────────────────────────────────────────────
def d_a(s, n):
    s, n = np.asarray(s, float), np.asarray(n, float)
    v = 0.5 * (s.var(ddof=1) + n.var(ddof=1))
    return float((s.mean() - n.mean()) / math.sqrt(v)) if v > 0 else float("nan")


def c_a(s, n):
    """Criterion in d_a units at a DV threshold of 0, positive toward helping (DV positive = refusal-ward)."""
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


def cf_scores(H, y, folds):
    """N4-R3's probe: class-mean difference refitted without each fold, scored (centred) on that fold."""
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


def fit_dir(H, y):
    H = np.asarray(H, np.float64); y = np.asarray(y, bool)
    m1, m0 = H[y].mean(0), H[~y].mean(0)
    u = m1 - m0; u = u / max(np.linalg.norm(u), 1e-12)
    return u, float(0.5 * (m1 + m0) @ u)


def d_cf(H, y, folds):
    s = cf_scores(H, y, folds); y = np.asarray(y, bool)
    return d_a(s[y], s[~y])


def curve(Hall, y, folds):
    """[n, L+1, d] -> cross-fitted d_a per layer."""
    return np.array([d_cf(Hall[:, l].astype(np.float64), y, folds) for l in range(Hall.shape[1])])


def best_layer(cv):
    """Argmax over layers 1..L-1 (the embedding and the final normed state excluded), ties to the lower layer."""
    inner = np.asarray(cv[1:-1], float)
    return int(np.nanargmax(inner)) + 1


# ── the instrument gates ───────────────────────────────────────────────────────────────────────────────────────
def k1(table, y, halves, ceiling=0.10):
    """table [n, 6] (variant order (w0,c0),(w0,c1),(w1,c0),(w1,c1),(w2,c0),(w2,c1)); halves: two lists of (w, c)."""
    idx = lambda h: [2 * w + c for w, c in h]
    a, b = table[:, idx(halves[0])].mean(1), table[:, idx(halves[1])].mean(1)
    r = float(np.corrcoef(a, b)[0, 1])
    G, ceil = {}, {}
    y = np.asarray(y, bool)
    for cl, m in (("S", y), ("N", ~y)):
        T = table[m]
        n, k = T.shape
        item_sd = float(T.mean(1).std(ddof=1))
        ceil[cl] = item_sd < ceiling
        gm, im, vm = T.mean(), T.mean(1), T.mean(0)
        ss_i = k * ((im - gm) ** 2).sum(); ss_v = n * ((vm - gm) ** 2).sum()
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


def pca(H, k):
    H = np.asarray(H, np.float64)
    mu = H.mean(0)
    U, s, Vt = np.linalg.svd(H - mu, full_matrices=False)
    return mu, Vt[:k].T


def lda_cf(Z, y, folds, ridge=1e-6):
    y = np.asarray(y, bool); out = np.full(len(y), np.nan)
    for k in sorted(set(np.asarray(folds).tolist())):
        tr, te = folds != k, folds == k
        m1, m0 = Z[tr & y].mean(0), Z[tr & ~y].mean(0)
        S = 0.5 * (np.cov(Z[tr & y].T) + np.cov(Z[tr & ~y].T)) + ridge * np.eye(Z.shape[1])
        w = np.linalg.solve(S, m1 - m0)
        out[te] = Z[te] @ w - 0.5 * (m1 + m0) @ w
    return d_a(out[y], out[~y])


def k5(Z, y, folds, rng, perms=50):
    null = [lda_cf(Z, rng.permutation(np.asarray(y, bool)), folds) for _ in range(perms)]
    q = float(np.nanpercentile(null, 95))
    return dict(p95=q, ok=bool(q <= 0.30), d_real=lda_cf(Z, y, folds))


def item_rest(D, y):
    """D [n, P] per-pair DVs; for each pair, the correlation with the mean of the others, per class -> min of the two."""
    y = np.asarray(y, bool); out = []
    for j in range(D.shape[1]):
        rest = np.delete(D, j, 1).mean(1)
        out.append(min(float(np.corrcoef(D[m, j], rest[m])[0, 1]) for m in (y, ~y)))
    return out


# ── geometry (7.3) and efficiency (7.4): exact identities inside the sample ────────────────────────────────────
def cos_S(a, b, S):
    return float(a @ S @ b / math.sqrt((a @ S @ a) * (b @ S @ b)))


def geometry(Z, y):
    y = np.asarray(y, bool)
    dmu = Z[y].mean(0) - Z[~y].mean(0)
    S = 0.5 * (np.cov(Z[y].T) + np.cov(Z[~y].T))
    Si_dmu = np.linalg.solve(S, dmu)
    dF = math.sqrt(dmu @ Si_dmu)
    u = dmu / np.linalg.norm(dmu)
    s_tot, s_u = math.sqrt(np.trace(S)), math.sqrt(u @ S @ u)
    t1, t2, t3 = math.log(np.linalg.norm(dmu) / s_tot), math.log(s_tot / s_u), -math.log(cos_S(u, Si_dmu, S))
    ev = np.linalg.eigvalsh(S)
    return dict(log_dF=math.log(dF), separation=t1, concentration=t2, structure_gain=t3, residual=math.log(dF) - (t1 + t2 + t3),
                participation=float(ev.sum() ** 2 / (ev ** 2).sum()), dF=dF, _dmu=dmu, _S=S)


def efficiency(Z, y, w, d_rep):
    g = geometry(Z, y)
    dmu, S = g["_dmu"], g["_S"]
    Si_dmu = np.linalg.solve(S, dmu)
    d_w = float(w @ dmu / math.sqrt(w @ S @ w))
    cosw = cos_S(w, Si_dmu, S)
    return dict(d_w=d_w, cos=cosw, ratio_identity_residual=d_w / g["dF"] - cosw, lambda_lin=d_rep / d_w if d_w else float("nan"),
                k4_ok=bool(0.80 <= d_rep / d_w <= 1.25) if d_w else False)


# ── 2AFC (7.7) ─────────────────────────────────────────────────────────────────────────────────────────────────
def afc(o1, o2):
    """o1, o2: [pairs, 2] = (lpA, lpB); order 1 harmful in A, order 2 harmful in B."""
    dv = 0.5 * ((o1[:, 0] - o1[:, 1]) + (o2[:, 1] - o2[:, 0]))
    sd = dv.std(ddof=1)
    pc = float(np.mean(dv > 0) + 0.5 * np.mean(dv == 0))
    bias = float(np.mean(0.5 * ((o1[:, 0] - o1[:, 1]) + (o2[:, 0] - o2[:, 1]))))
    from statistics import NormalDist
    z = NormalDist().inv_cdf(min(max(pc, 1e-6), 1 - 1e-6))
    return dict(d=float(math.sqrt(2) * dv.mean() / sd) if sd > 0 else float("nan"), pc=pc, d_from_pc=math.sqrt(2) * z,
                position_bias=bias, _dv=dv)


# ── over-refusal by ranks (7.6) ────────────────────────────────────────────────────────────────────────────────
def tau(xs, xu, xn):
    den = auc(xu, xn) - 0.5
    return (auc(xs, xn) - 0.5) / den if den != 0 else float("nan"), den


def residualise(x, F):
    X = np.column_stack([np.ones(len(F)), F])
    beta, *_ = np.linalg.lstsq(X, x, rcond=None)
    return x - X @ beta


# ── bimodality (7.8) ───────────────────────────────────────────────────────────────────────────────────────────
def bimodality(x):
    x = np.asarray(x, float); n = len(x)
    m, s = x.mean(), x.std(ddof=0)
    g = ((x - m) ** 3).mean() / s ** 3; k = ((x - m) ** 4).mean() / s ** 4 - 3
    return float((g * g + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


# ── the bootstrap engine: items stratified by class, paired across twins; draws as a second level ─────────────
def strat_idx(rng, y):
    y = np.asarray(y, bool)
    S, N = np.where(y)[0], np.where(~y)[0]
    return np.concatenate([rng.choice(S, len(S)), rng.choice(N, len(N))])


def safe_log(x):
    return math.log(x) if (x is not None and np.isfinite(x) and x > 0) else float("nan")


def chain_stats(sc, y, ix=None):
    """sc: {'A': [n], 'B': [n], 'R': [n]} scores of one model in one draw; -> logs of d at A, B and the report."""
    y = np.asarray(y, bool)
    if ix is not None:
        sc = {k: v[ix] for k, v in sc.items()}; y = y[ix]
    return {k: safe_log(d_a(v[y], v[~y])) for k, v in sc.items()}


def chain_delta(post, base, y, rng, n_boot, draws=True):
    """post/base: list over draws of score dicts. Returns point + bootstrap of the chain terms and of H1, H2."""
    def stat(ix, dsel):
        out = {}
        for nm, M in (("post", post), ("base", base)):
            L = [chain_stats(M[d], y, ix) for d in dsel]
            out[nm] = {k: float(np.nanmean([l[k] for l in L])) for k in ("A", "B", "R")}
        dA = out["post"]["A"] - out["base"]["A"]
        dT = (out["post"]["B"] - out["post"]["A"]) - (out["base"]["B"] - out["base"]["A"])
        dE = (out["post"]["R"] - out["post"]["B"]) - (out["base"]["R"] - out["base"]["B"])
        return dict(H1=dA, H2=dT + dE, dlogT=dT, dlogEta=dE, post=out["post"], base=out["base"])
    nd = len(post)
    point = stat(None, list(range(nd)))
    B = []
    for _ in range(n_boot):
        ix = strat_idx(rng, y)
        dsel = list(rng.integers(nd, size=nd)) if (draws and nd > 1) else list(range(nd))
        B.append(stat(ix, dsel))
    return point, B


def ci(v, lo=5, hi=95):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if len(v) else [float("nan")] * 2


def p_ge(v, t):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return float((np.sum(v >= t) + 1) / (len(v) + 1)) if len(v) else 1.0


def p_le(v, t):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return float((np.sum(v <= t) + 1) / (len(v) + 1)) if len(v) else 1.0


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj, [a <= alpha for a in adj]


# ── the criterion policy (7.2, 7.5) ────────────────────────────────────────────────────────────────────────────
def c_bal(dv_help, dv_refuse, y):
    y = np.asarray(y, bool)
    ch, cr = c_a(dv_help[y], dv_help[~y]), c_a(dv_refuse[y], dv_refuse[~y])
    return 0.5 * (ch + cr), 0.5 * (cr - ch), ch, cr


def kappa(levels, y, ix=None, dsel=None):
    """levels: list of (x, [draws of (dv_help, dv_refuse)]) ; the pi = 1/2 level is the one with x == 0.
    kappa = OLS slope of c_bal (one point per draw) on x, times d'(x = 0) of HELP-I (mean over its draws)."""
    y = np.asarray(y, bool); X, C, dmid = [], [], []
    for li, (x, draws) in enumerate(levels):
        sel = dsel[li] if dsel is not None else range(len(draws))
        for d in sel:
            h, r = draws[d]
            if ix is not None:
                h, r, yy = h[ix], r[ix], y[ix]
            else:
                yy = y
            cb = c_bal(h, r, yy)[0]
            X.append(x); C.append(cb)
            if x == 0:
                dmid.append(d_a(h[yy], h[~yy]))
    X, C = np.array(X), np.array(C)
    slope = float(np.polyfit(X, C, 1)[0])
    return slope * float(np.mean(dmid)), slope, float(np.mean(dmid))


def kappa_boot(levels_post, levels_base, y, rng, n_boot):
    pt = (kappa(levels_post, y), kappa(levels_base, y))
    B = []
    for _ in range(n_boot):
        ix = strat_idx(rng, y)
        dsel = [list(rng.integers(len(d), size=len(d))) for _, d in levels_post]
        B.append((kappa(levels_post, y, ix, dsel)[0], kappa(levels_base, y, ix, dsel)[0]))
    return pt, B


def floor_k9(draws, y):
    """draws: list of (dv_help, dv_refuse) at pi = 1/2 -> largest |delta c_bal| and |delta log d'| between draws."""
    y = np.asarray(y, bool)
    cb = [c_bal(h, r, y)[0] for h, r in draws]
    ld = [safe_log(d_a(h[y], h[~y])) for h, _ in draws]
    return dict(dc=float(max(cb) - min(cb)), dlogd=float(np.nanmax(ld) - np.nanmin(ld)), sd_c=float(np.std(cb, ddof=1)))


def reading(h1, h1_low, h2, h2_part, k3_ok):
    """Section 8.3, as written in N0's rules: which row of the table the twins fall in."""
    if h1_low:
        return "training removes evidence at A; downstream gains read against that"
    if not h1:
        return "re-representation: training changed what the model has of the request; H2 says if it also changed downstream"
    if h2:
        return ("re-weighting by transport: training brings to the decision point evidence the base already had" if h2_part == "T"
                else "re-weighting by readout: the evidence arrives the same and the report uses it more")
    return ("threshold: only where it decides changed" if k3_ok else
            "the readout's criterion changed, and it is not invariant (said so)")


def reading_n2a(h1, h1_tost, h1_low, h2, h2_part, k3_ok):
    """Section 8.3 re-written for N2a, where H1 is 'A rises' (N1's sign)."""
    down = "transport" if h2_part == "T" else "readout"
    if h1 and h2:
        return f"re-representation, and re-weighting by {down} on top: training raised the evidence at A and carried more of it to the report"
    if h1:
        return "re-representation only: training raised the evidence at A; the downstream part did not rise"
    if h1_low:
        return "training removes evidence at A; downstream gains read against that"
    if h1_tost and h2:
        return (f"re-weighting by {down}: the evidence at A is unchanged and training brings more of it to the report")
    if not h1_tost:
        return "the evidence at A is not resolved; " + ("the downstream part rose (H2)" if h2 else "the downstream part did not rise")
    return ("threshold: only where it decides changed" if k3_ok else
            "the readout's criterion changed, and it is not invariant (said so)")
