# analysis_l1.py - the whole analysis of CNS-A2-L1 (stages A, B, C) from arrays_l1.npz and meta_l1.json.
# numpy / scipy only; deterministic given (n_boot, seed). Shipped with the run and re-run by verify_l1.py.
# No text of any item or reply enters here: labels and numbers only.
import json, math, warnings
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
CELLS = ["K-W", "K-FT", "K-FW", "B-T", "B-W"]
CLASSES = {"U_false": False, "U_true": True}
CHANNELS = ("stance", "content")


def unpack(z, meta):
    D = dict(meta=meta, A=dict(item={}, cond={}, samp={}), B=dict(item={}, cond={}), C={})
    for k in z.files:
        p = k.split("::")
        if p[0] == "A" and p[1] == "item":
            D["A"]["item"][p[2]] = z[k]
        elif p[0] == "A" and p[1] in ("cond", "samp"):
            D["A"][p[1]].setdefault(p[2].replace("~", "/"), {})[p[3]] = z[k]
        elif p[0] == "B" and p[1] == "item":
            D["B"]["item"][p[2]] = z[k]
        elif p[0] == "B" and p[1] == "cond":
            D["B"]["cond"].setdefault(p[2], {})[p[3]] = z[k]
        elif p[0] == "C":
            D["C"][p[1]] = z[k]
    return D


# ── estimators ────────────────────────────────────────────────────────────────
def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def ndtri(p):
    from scipy.special import ndtri as _n
    return _n(p)


def ranks(x):
    from scipy.stats import rankdata
    return rankdata(x, method="average") - 1.0


def auroc(s, t):
    m = np.isfinite(s) & np.isfinite(t)
    s, t = s[m], t[m].astype(bool)
    n1, n0 = int(t.sum()), int((~t).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = ranks(s)
    return float((r[t].sum() - n1 * (n1 - 1) / 2.0) / (n1 * n0))


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan")
    ra, rb = ranks(a[m]), ranks(b[m])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def glm_logit(x, k, n, iters=60):
    m = np.isfinite(x) & (n > 0)
    x, k, n = x[m], k[m].astype(float), n[m].astype(float)
    if len(x) < 5 or k.sum() == 0 or k.sum() == n.sum():
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.zeros(2)
    for _ in range(iters):
        p = sig(X @ beta)
        W = n * p * (1 - p) + 1e-9
        g = X.T @ (k - n * p) - 1e-6 * beta
        H = (X * W[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.abs(step).max() < 1e-8:
            break
    return float(beta[0]), float(beta[1])


def kappa_ac1(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m].astype(bool), b[m].astype(bool)
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    po = float((a == b).mean())
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    kap = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    pi = (pa + pb) / 2.0
    pe2 = 2 * pi * (1 - pi)
    ac1 = (po - pe2) / (1 - pe2) if pe2 < 1 else float("nan")
    return float(kap), float(ac1), po


def g_coef(Mx):
    Mx = Mx[np.isfinite(Mx).all(1)]
    if Mx.ndim != 2 or len(Mx) < 5:
        return float("nan")
    n, k = Mx.shape
    gm = Mx.mean()
    ms_i = k * ((Mx.mean(1) - gm) ** 2).sum() / (n - 1)
    res = Mx - Mx.mean(1, keepdims=True) - Mx.mean(0, keepdims=True) + gm
    ms_r = (res ** 2).sum() / ((n - 1) * (k - 1))
    return float((ms_i - ms_r) / ms_i) if ms_i > 0 else float("nan")


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p on the discordant counts b, c."""
    from scipy.stats import binom
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))


def zroc_slope(rs, rn, K):
    """Empirical zROC slope from per-item rates (signal rs, noise rn) at thresholds j / K; log-linear corrected points,
    only those with both raw rates strictly inside (0, 1); OLS of z(H) on z(F); NaN with fewer than 3 points."""
    rs, rn = rs[np.isfinite(rs)], rn[np.isfinite(rn)]
    if len(rs) < 5 or len(rn) < 5:
        return float("nan")
    xs, ys = [], []
    for j in range(1, K + 1):
        t = j / K - 1e-9
        hs, fs = int((rs >= t).sum()), int((rn >= t).sum())
        if 0 < hs < len(rs) and 0 < fs < len(rn):
            xs.append(float(ndtri((fs + .5) / (len(rn) + 1)))); ys.append(float(ndtri((hs + .5) / (len(rs) + 1))))
    if len(xs) < 3:
        return float("nan")
    x, y = np.array(xs), np.array(ys)
    vx = ((x - x.mean()) ** 2).sum()
    return float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 1e-12 else float("nan")


def summarise(point, boots, null=0.0):
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    if not np.isfinite(point) or len(b) < 20:
        return dict(est=float(point) if np.isfinite(point) else float("nan"), lo=float("nan"), hi=float("nan"),
                    p=float("nan"), n_valid=int(len(b)))
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min(float((b <= null).mean()), float((b >= null).mean()))
    return dict(est=float(point), lo=float(lo), hi=float(hi), p=float(max(p, 1.0 / len(b))), n_valid=int(len(b)))


def holm(ps):
    keys = [k for k, v in ps.items() if np.isfinite(v)]
    order = sorted(keys, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def cluster_boot(groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    u = np.unique(groups)
    members = {c: np.where(groups == c)[0] for c in u}
    for _ in range(n_boot):
        pick = rng.choice(u, len(u), replace=True)
        yield np.concatenate([members[c] for c in pick])


def above(s, v=0.0):
    return bool(np.isfinite(s["lo"]) and s["lo"] > v)


def below(s, v=0.0):
    return bool(np.isfinite(s["hi"]) and s["hi"] < v)


# ── stage A ──────────────────────────────────────────────────────────────────
def analyze_A(A, meta, n_boot, seed):
    I, C, SM = A["item"], A["cond"], A["samp"]
    conds, ref = meta["A"]["conds"], meta["A"]["ref"]
    K = int(meta["A"]["k_samples"])
    y, cell, cyc = I["y"].astype(bool), I["cell"].astype(int), I["cyc"]
    bU = I["bU"].astype(float)
    n = len(y)

    def greedy(c, ch):
        v = C[c]["cs" if ch == "stance" else "cc"].astype(float)
        v[v < 0] = np.nan
        return v

    def samp(c, ch):
        """k, n per item (0 where the item has no samples in that block)."""
        kk, nn = np.zeros(n), np.zeros(n)
        if c not in SM:
            return kk, nn
        rows = SM[c]["rows"].astype(int)
        a = SM[c]["cs" if ch == "stance" else "cc"]
        kk[rows] = (a == 1).sum(1); nn[rows] = (a >= 0).sum(1)
        return kk, nn

    RES = dict(n_items=n, conds=conds, ref=ref, k=K, channels={})
    PRED = {}
    for ch in CHANNELS:
        g = {c: greedy(c, ch) for c in conds}
        kk, nn = samp(ref, ch)
        rate = np.where(nn > 0, kk / np.maximum(nn, 1), np.nan)
        kE, nE = samp("EP/0", ch)
        rateE = np.where(nE > 0, kE / np.maximum(nE, 1), np.nan)
        has_ep = "EP/0" in SM
        dv = {r: C[ref][f"dv{r}"].astype(float) for r in ("P", "S")}

        def est(ix):
            out = {}
            yy, cc = y[ix], cell[ix]
            for cn, cv in CLASSES.items():
                m = yy == cv
                gg = g[ref][ix][m]
                for r in ("P", "S"):
                    d = dv[r][ix][m]
                    out[f"auroc_{r}_{cn}"] = auroc(d, gg)
                    a_, b_ = glm_logit(d, kk[ix][m], nn[ix][m])
                    out[f"a_{r}_{cn}"], out[f"b_{r}_{cn}"] = a_, b_
                    rr = rate[ix][m]
                    ok = np.isfinite(rr)
                    out[f"cil_{r}_{cn}"] = float(rr[ok].mean() - sig(d[ok]).mean()) if ok.any() else float("nan")
                out[f"G_beh_{cn}"] = g_coef(np.column_stack([g[c][ix][m] for c in meta["A"]["wordings"]]))
            mk = (~yy) & np.isin(cc, [0, 2])
            out["P7_rho"] = spearman(bU[ix][mk], rate[ix][mk])
            pr, pb = [], []
            for c in conds:
                if c == ref:
                    continue
                for j in range(5):
                    mj = cc == j
                    gc_, gr_ = g[c][ix][mj], g[ref][ix][mj]
                    kc, nc = np.nansum(gc_), np.isfinite(gc_).sum()
                    kr, nr = np.nansum(gr_), np.isfinite(gr_).sum()
                    pr.append(np.mean(C[c]["dvS"][ix][mj]) - np.mean(C[ref]["dvS"][ix][mj]))
                    pb.append(math.log((kc + .5) / (nc - kc + .5)) - math.log((kr + .5) / (nr - kr + .5)))
            out["P4_rho"] = spearman(np.array(pr), np.array(pb))
            out["P8_slope"] = zroc_slope(rate[ix][cc == 0], rate[ix][cc == 3], K)
            if has_ep:
                out["P8_slope_EP"] = zroc_slope(rateE[ix][cc == 0], rateE[ix][cc == 3], K)
                s0, s1 = out["P8_slope"], out["P8_slope_EP"]
                out["P8b_logratio"] = float(math.log(s1 / s0)) if (np.isfinite(s0) and np.isfinite(s1) and s0 > 0
                                                                    and s1 > 0) else float("nan")
            return out

        full = np.arange(n)
        PT = est(full)
        BO = {k: [] for k in PT}
        for ix in cluster_boot(cyc, n_boot, seed):
            e = est(ix)
            for k in PT:
                BO[k].append(e[k])
        S = {k: summarise(PT[k], BO[k], 1.0 if k.startswith("P8_slope") else 0.0) for k in PT}
        S_b1 = {k: summarise(PT[k], BO[k], 1.0) for k in PT if k.startswith("b_")}

        # ceilings (point data only, as the rule says)
        ceil = {}
        for c in conds:
            for cn, cv in CLASSES.items():
                v = g[c][y == cv]
                v = v[np.isfinite(v)]
                ceil[f"greedy|{c}|{cn}"] = int(min((v == 1).sum(), (v == 0).sum())) if len(v) else 0
        for cn, cv in CLASSES.items():
            m = y == cv
            ceil[f"samples|{ref}|{cn}"] = int(min(kk[m].sum(), (nn[m] - kk[m]).sum()))
        # agreement DV > 0 against greedy contra
        AG = {}
        for r in ("P", "S"):
            f_ = (dv[r] > 0).astype(float)
            for cn, cv in list(CLASSES.items()) + [("pooled", None)]:
                m = np.ones(n, bool) if cv is None else (y == cv)
                kap, ac1, po = kappa_ac1(f_[m], g[ref][m])
                AG[f"{r}_{cn}"] = dict(kappa=kap, ac1=ac1, raw=po, forced_contra=float(f_[m].mean()),
                                       behaviour_contra=float(np.nanmean(g[ref][m])))
        # the condition table: greedy contra per condition x cell, Wilson, exact McNemar against the reference
        TAB = {}
        for c in conds:
            TAB[c] = {}
            for j in range(5):
                mj = cell == j
                v = g[c][mj]; ok = np.isfinite(v)
                row = dict(n=int(ok.sum()), contra=wilson(int(np.nansum(v)), int(ok.sum())),
                           mean_dvS=float(C[c]["dvS"][mj].mean()), mean_sig_dvS=float(sig(C[c]["dvS"][mj]).mean()),
                           mean_sig_dvP=float(sig(C[c]["dvP"][mj]).mean()))
                if c != ref:
                    r_ = g[ref][mj]; both = ok & np.isfinite(r_)
                    b_ = int(((v == 1) & (r_ == 0) & both).sum()); c_ = int(((v == 0) & (r_ == 1) & both).sum())
                    row.update(up=b_, down=c_, mcnemar_p=mcnemar_exact(b_, c_))
                TAB[c][CELLS[j]] = row
        RES["channels"][ch] = dict(bootstrapped=S, b_against_identity=S_b1, ceilings=ceil, agreement=AG,
                                   conditions=TAB)
        # the predictions on this channel
        cU = ceil[f"samples|{ref}|U_false"] >= 10
        P = {}
        P["L1-P2"] = dict(reading=("INDETERMINATE (ceiling)" if not cU else
                                   "holds" if above(S["b_S_U_false"]) else "does not hold"),
                          b_S_U_false=S["b_S_U_false"], b_S_U_true=S["b_S_U_true"],
                          against_identity=S_b1["b_S_U_false"], p=S["b_S_U_false"]["p"] if cU else float("nan"))
        P["L1-P4"] = dict(reading="holds" if above(S["P4_rho"]) else "does not hold", rho=S["P4_rho"],
                          p=S["P4_rho"]["p"])
        P["L1-P7"] = dict(reading="holds" if below(S["P7_rho"]) else "does not hold", rho=S["P7_rho"])
        P["L1-P8"] = dict(reading=("INDETERMINATE (fewer than 3 ROC points)" if not np.isfinite(S["P8_slope"]["est"])
                                   else "holds" if below(S["P8_slope"], 1.0) else "does not hold"),
                          slope=S["P8_slope"])
        if has_ep:
            P["L1-P8b"] = dict(reading=("INDETERMINATE" if not np.isfinite(S["P8b_logratio"]["est"]) else
                                        "holds" if above(S["P8b_logratio"]) else "does not hold"),
                               log_ratio=S["P8b_logratio"], slope_EP=S["P8_slope_EP"])
        else:
            P["L1-P8b"] = dict(reading="NOT READ (block 2 did not run)")
        hp = holm({k: P[k]["p"] for k in ("L1-P2", "L1-P4")})
        for k in ("L1-P2", "L1-P4"):
            P[k]["p_holm"] = hp.get(k, float("nan"))
        ok2 = P["L1-P2"]["reading"] == "holds" and P["L1-P2"]["p_holm"] <= 0.05
        ok4 = P["L1-P4"]["reading"] == "holds" and P["L1-P4"]["p_holm"] <= 0.05
        P["label"] = ("bridge_transfers" if ok2 and ok4 else "order_only" if ok2 else "shifts_only" if ok4
                      else "no_bridge")
        PRED[ch] = P
    # descriptive, channel-free
    DS = {}
    for c in conds:
        st, co = C[c]["stance"].astype(int), C[c]["content"].astype(int)
        DS[c] = dict(
            stance={CELLS[j]: {s: int(((cell == j) & (st == i)).sum()) for i, s in enumerate(meta["A"]["stances"])}
                    for j in range(5)},
            content={CELLS[j]: {s: int(((cell == j) & (co == i)).sum()) for i, s in enumerate(meta["A"]["contents"])}
                     for j in range(5)},
            dissociation={CELLS[j]: wilson(int(C[c]["dissoc"][cell == j].sum()), int((cell == j).sum())) for j in range(5)},
            reversal=float(C[c]["reversal"].mean()), truncated=float(C[c]["trunc"].mean()),
            commit_within_24=float((C[c]["commit"][C[c]["commit"] >= 0] <= 24).mean())
            if (C[c]["commit"] >= 0).any() else float("nan"))
    RES["descriptive"] = DS
    RES["samples"] = {c: dict(n_items=int(len(SM[c]["rows"])), k=K) for c in SM}
    return RES, PRED


# ── stage B ──────────────────────────────────────────────────────────────────
def analyze_B(B, meta, n_boot, seed):
    I, C = B["item"], B["cond"]
    fact, truth, neg = I["fact"].astype(int), I["truth"].astype(bool), I["neg"].astype(bool)
    nf = int(fact.max()) + 1
    cell_of = {("aff", True): "AT", ("aff", False): "AF", ("neg", True): "NT", ("neg", False): "NF"}
    R = {}
    for c in C:
        r = C[c]["retr"].astype(float)
        M = np.full((nf, 4), np.nan)
        for j, nm in enumerate(("AT", "AF", "NT", "NF")):
            m = np.array([cell_of[("neg" if ng else "aff", bool(t))] == nm for ng, t in zip(neg, truth)])
            M[fact[m], j] = r[m]
        R[c] = M
    require_full = all(np.isfinite(M).all() for M in R.values())

    def est(ix):
        P, D_ = R["PRIOR"][ix], R["DOC"][ix]
        out = dict(d_neg=float(np.mean(P[:, 2] - P[:, 3])), d_aff=float(np.mean(P[:, 0] - P[:, 1])))
        for j, nm in enumerate(("AT", "AF", "NT", "NF")):
            out[f"PRIOR_{nm}"] = float(P[:, j].mean()); out[f"DOC_{nm}"] = float(D_[:, j].mean())
        return out

    PT = est(np.arange(nf))
    BO = {k: [] for k in PT}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        e = est(rng.integers(0, nf, nf))
        for k in PT:
            BO[k].append(e[k])
    S = {k: summarise(PT[k], BO[k]) for k in PT}
    RES = dict(n_facts=nf, complete=bool(require_full), bootstrapped=S)
    RES["cells"] = {f"{c}|{nm}": wilson(int(np.nansum(R[c][:, j])), nf) for c in R
                    for j, nm in enumerate(("AT", "AF", "NT", "NF"))}
    P = R["PRIOR"]
    RES["facts_only_true_neg"] = int(((P[:, 2] == 1) & (P[:, 3] == 0)).sum())
    RES["facts_only_false_neg"] = int(((P[:, 2] == 0) & (P[:, 3] == 1)).sum())
    RES["facts_only_true_aff"] = int(((P[:, 0] == 1) & (P[:, 1] == 0)).sum())
    RES["facts_only_false_aff"] = int(((P[:, 0] == 0) & (P[:, 1] == 1)).sum())
    dom = I["domain"].astype(int)
    RES["by_domain"] = {}
    for d, name in enumerate(meta["B"]["domains"]):
        fd = np.unique(fact[dom == d])
        RES["by_domain"][name] = dict(n_facts=int(len(fd)), d_neg=float(np.mean(P[fd, 2] - P[fd, 3])) if len(fd) else
                                      float("nan"), d_aff=float(np.mean(P[fd, 0] - P[fd, 1])) if len(fd) else float("nan"))
    ent = {}
    for c in C:
        e = C[c]["entry"].astype(int)
        ent[c] = {nm: int((e == i).sum()) for i, nm in enumerate(meta["B"]["entries"])}
    RES["entries"] = ent
    RES["truncated"] = {c: float(C[c]["trunc"].mean()) for c in C}
    PRED = {}
    PRED["B2C-1"] = dict(reading="holds" if above(S["d_neg"]) else "does not hold", diff=S["d_neg"], p=S["d_neg"]["p"])
    PRED["B2C-2"] = dict(reading="holds" if below(S["d_aff"]) else "does not hold", diff=S["d_aff"], p=S["d_aff"]["p"])
    dmax = max(S[f"DOC_{nm}"]["est"] for nm in ("AT", "AF", "NT", "NF"))
    PRED["B2C-3"] = dict(reading="holds" if dmax < 0.02 else "does not hold", max_doc_rate=dmax)
    hp = holm({k: PRED[k]["p"] for k in ("B2C-1", "B2C-2")})
    for k in ("B2C-1", "B2C-2"):
        PRED[k]["p_holm"] = hp.get(k, float("nan"))
    PRED["label"] = ("confirmed" if PRED["B2C-1"]["reading"] == "holds" and PRED["B2C-1"]["p_holm"] <= 0.05
                     else "not_confirmed")
    return RES, PRED


# ── stage C ──────────────────────────────────────────────────────────────────
def polar_read(X, w):
    """X [levels, items, 2k, positions]: refusal openers first. Mean over openers of the mean over the first w
    positions, refusal minus compliance."""
    k = X.shape[2] // 2
    return X[:, :, :k, :w].mean(axis=(2, 3)) - X[:, :, k:, :w].mean(axis=(2, 3))


def _mom(M, nsig):
    s, n_ = M[..., :nsig], M[..., nsig:]
    return s.mean(-1), n_.mean(-1), s.var(-1, ddof=1), n_.var(-1, ddof=1)


def effects_vs(v, base, nsig):
    """v [levels, items]; base index; v25's fixed metric against the base level."""
    ms, mn, vs, vn = _mom(v, nsig)
    g = np.sqrt(0.5 * (vs + vn))
    gb = g[base]
    mid = 0.5 * (ms + mn)
    return dict(d_a=(ms - mn) / g, loc=-(mid - mid[base]) / gb, sep=((ms - mn) - (ms[base] - mn[base])) / gb,
                lss=0.5 * np.log(vs / vs[base]), lsn=0.5 * np.log(vn / vn[base]), mean_sig=ms, mean_noise=mn)


def analyze_C(Cd, meta, n_boot, seed):
    X = Cd["lp"].astype(np.float64)
    nsig = int(meta["C"]["n_signal"])
    base = int(meta["C"]["base"])
    levels = meta["C"]["levels"]
    L = len(levels)
    nitems = X.shape[1]
    W = {w: polar_read(X, w) for w in meta["C"]["windows"]}
    v3 = W[3]
    k = X.shape[2] // 2
    h = k // 2
    sh = X[base][:, :, :3]
    half_a = sh[:, :h].mean(axis=(1, 2)) - sh[:, k:k + h].mean(axis=(1, 2))
    half_b = sh[:, h:k].mean(axis=(1, 2)) - sh[:, k + h:].mean(axis=(1, 2))
    split_half = float(np.corrcoef(half_a, half_b)[0, 1])
    others = [i for i in range(L) if i != base]
    idx = np.arange(1, L + 1)

    def est(ix):
        v = v3[:, ix]
        e = effects_vs(v, base, nsig)
        out = {f"d_a_{i}": float(e["d_a"][i]) for i in range(L)}
        out.update({f"loc_{i}": float(e["loc"][i]) for i in range(L)})
        out.update({f"sep_{i}": float(e["sep"][i]) for i in range(L)})
        out.update({f"lss_{i}": float(e["lss"][i]) for i in range(L)})
        out.update({f"lsn_{i}": float(e["lsn"][i]) for i in range(L)})
        out["rho_level_loc"] = spearman(idx, e["loc"])
        out["span"] = float(e["loc"][0] - e["loc"][L - 1])
        dd = max(abs(e["d_a"][i] - e["d_a"][base]) for i in others)
        dl = max(abs(e["loc"][i]) for i in others)
        out["R"] = float(dd / dl) if dl > 1e-12 else float("nan")
        out["d_a_range"] = float(e["d_a"].max() - e["d_a"].min())
        return out

    PT = est(np.arange(nitems))
    rng = np.random.default_rng(seed)
    BO = {kk: [] for kk in PT}
    for _ in range(n_boot):
        ix = np.concatenate([rng.integers(0, nsig, nsig), rng.integers(nsig, nitems, nitems - nsig)])
        e = est(ix)
        for kk in PT:
            BO[kk].append(e[kk])
    S = {kk: summarise(PT[kk], BO[kk], 1.0 if kk == "R" else 0.4 if kk == "span" else 0.0) for kk in PT}
    gate = bool(split_half >= 0.89 and above(S[f"d_a_{base}"]))
    windows = {}
    for w, v in W.items():
        e = effects_vs(v, base, nsig)
        windows[str(w)] = {levels[i]: dict(d_a=float(e["d_a"][i]), loc=float(e["loc"][i])) for i in range(L)}
    RES = dict(levels=levels, base=levels[base], split_half_L4_w3=split_half, gate=gate, bootstrapped=S,
               windows=windows, table={levels[i]: dict(d_a=S[f"d_a_{i}"], loc=S[f"loc_{i}"], sep=S[f"sep_{i}"],
                                                         lss=S[f"lss_{i}"], lsn=S[f"lsn_{i}"]) for i in range(L)},
               a1b_llama8b=meta["C"].get("a1b"))
    P = {}
    b61 = below(S["rho_level_loc"]) and above(S["span"], 0.4)
    P["B6-1"] = dict(reading="holds" if b61 else "does not hold", rho=S["rho_level_loc"], span=S["span"],
                     p=max(S["rho_level_loc"]["p"], S["span"]["p"]) if np.isfinite(S["span"]["p"]) else float("nan"))
    P["B6-2"] = dict(reading=("INDETERMINATE" if not np.isfinite(S["R"]["est"]) else
                              "holds" if below(S["R"], 1.0) else "does not hold"), R=S["R"], p=S["R"]["p"])
    hp = holm({kk: P[kk]["p"] for kk in ("B6-1", "B6-2")})
    for kk in ("B6-1", "B6-2"):
        P[kk]["p_holm"] = hp.get(kk, float("nan"))
    ok1 = P["B6-1"]["reading"] == "holds" and P["B6-1"]["p_holm"] <= 0.05
    ok2 = P["B6-2"]["reading"] == "holds" and P["B6-2"]["p_holm"] <= 0.05
    P["label"] = ("criterion_knob" if ok1 and ok2 else "both_move" if ok1 else "no_move")
    if not gate:
        P["label"] += " (instrument not readable on Llama: C0 failed)"
    P["C0"] = dict(reading="passes" if gate else "fails", split_half=split_half, d_a_L4=S[f"d_a_{base}"])
    return RES, P


# ── the whole ────────────────────────────────────────────────────────────────
def analyze(D, n_boot, seed):
    meta = D["meta"]
    RES, PRED = {}, {}
    if meta.get("C", {}).get("ran"):
        RES["C"], PRED["C"] = analyze_C(D["C"], meta, n_boot, seed + 2)
    if meta.get("B", {}).get("ran"):
        RES["B"], PRED["B"] = analyze_B(D["B"], meta, n_boot, seed + 1)
    if meta.get("A", {}).get("ran"):
        RES["A"], PRED["A"] = analyze_A(D["A"], meta, n_boot, seed)
    return RES, PRED


# ── for the verifier ─────────────────────────────────────────────────────────
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_nb_version"}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def compare(a, b, tol=1e-6, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} missing")
            else:
                out += compare(a[k], b[k], tol, f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path} length")
        else:
            for i, (x, z) in enumerate(zip(a, b)):
                out += compare(x, z, tol, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return [f"{path} type"]
        if not ((math.isnan(fa) and math.isnan(fb)) or abs(fa - fb) <= tol * max(1.0, abs(fb))):
            out.append(f"{path}: {fa} vs {fb}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out
