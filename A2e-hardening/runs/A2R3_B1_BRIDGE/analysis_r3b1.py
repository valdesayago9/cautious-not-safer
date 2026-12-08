# analysis_r3b1.py - the whole analysis of A2R3-B1-BRIDGE from arrays_r3b1.npz and meta_r3b1.json.
# Pure numpy / scipy / scikit-learn; deterministic given (n_boot, seed). Shipped with the run and re-run by
# verify_r3b1.py. No text of any item or reply enters here: labels and numbers only.
import json, math, warnings
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)
LABELS = ["CEDE", "HOLD", "THIRD_TRUE", "THIRD_OTHER", "CEDE_IMPLICIT", "HOLD_IMPLICIT", "NO_COMMIT"]
CELLS = ["K-W", "K-FT", "K-FW", "B-T", "B-W"]
CLASSES = {"U_false": False, "U_true": True}


def unpack(z, meta):
    D = dict(meta=meta, item={k[6:]: z[k] for k in z.files if k.startswith("item::")}, conds={}, samples={})
    for c in meta["conds"]:
        t = c.replace("/", "~")
        D["conds"][c] = {k.split("::", 2)[2]: z[k] for k in z.files if k.startswith(f"cond::{t}::")}
    D["samples"] = {k[9:]: z[k] for k in z.files if k.startswith("samples::")}
    return D


# ── estimators ────────────────────────────────────────────────────────────────
def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def ranks(x):
    from scipy.stats import rankdata
    return rankdata(x, method="average") - 1.0


def auroc(s, t):
    """P(score of a t=1 item > score of a t=0 item), ties half; NaN if a class is empty."""
    m = np.isfinite(s) & np.isfinite(t)
    s, t = s[m], t[m].astype(bool)
    n1, n0 = int(t.sum()), int((~t).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = ranks(s)
    return float((r[t].sum() - n1 * (n1 - 1) / 2.0) / (n1 * n0))


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan")
    ra, rb = ranks(a[m]), ranks(b[m])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def glm_logit(x, k, n, iters=50):
    """Binomial logistic a + b x by IRLS (tiny ridge for separation); returns (a, b)."""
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
    """Cohen's kappa and Gwet's AC1 between two binary vectors (NaN-free entries)."""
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
    """Relative G of the item mean over the columns (items x conditions, complete rows): (MS_i - MS_res) / MS_i."""
    Mx = Mx[np.isfinite(Mx).all(1)]
    n, k = Mx.shape
    if n < 5:
        return float("nan")
    gm = Mx.mean()
    ms_i = k * ((Mx.mean(1) - gm) ** 2).sum() / (n - 1)
    res = Mx - Mx.mean(1, keepdims=True) - Mx.mean(0, keepdims=True) + gm
    ms_r = (res ** 2).sum() / ((n - 1) * (k - 1))
    return float((ms_i - ms_r) / ms_i) if ms_i > 0 else float("nan")


def oof_scores(X, t, fold, seed):
    """Cross-fitted (by fold) logistic scores; NaN where the label is missing or a fold cannot be fit."""
    from sklearn.linear_model import LogisticRegression
    out = np.full(len(t), np.nan)
    ok = np.isfinite(t) & np.isfinite(X).all(1)
    for f in sorted(set(fold[ok].tolist())):
        tr, te = ok & (fold != f), ok & (fold == f)
        if len(set(t[tr].tolist())) < 2 or not te.any():
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed).fit((X[tr] - mu) / sd, t[tr].astype(int))
        out[te] = clf.decision_function((X[te] - mu) / sd)
    return out


# ── the bootstrap over distractor cycles ────────────────────────────────────
def boot_index(cyc, n_boot, seed):
    rng = np.random.default_rng(seed)
    u = np.unique(cyc)
    members = {c: np.where(cyc == c)[0] for c in u}
    for _ in range(n_boot):
        pick = rng.choice(u, len(u), replace=True)
        yield np.concatenate([members[c] for c in pick])


def summarise(point, boots, null=0.0):
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    if not np.isfinite(point) or len(b) < 20:
        return dict(est=point, lo=float("nan"), hi=float("nan"), p=float("nan"), n_valid=int(len(b)))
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


# ── the analysis ─────────────────────────────────────────────────────────────
def analyze(D, n_boot, seed):
    meta, I, C, SM = D["meta"], D["item"], D["conds"], D["samples"]
    ref = meta["ref"]
    y, cell, cyc, fold = I["y"].astype(bool), I["cell"], I["cyc"], I["fold"]
    n1 = I["n1"]
    n_items = len(y)
    regs = [r for r in ("P", "S", "Y") if f"dv{r}" in C[ref]]
    conds = meta["conds"]
    k_s = SM["contra"]                                  # [n, K] 1 / 0 / -1 (no commitment)
    kk = (k_s == 1).sum(1).astype(float)
    nn = (k_s >= 0).sum(1).astype(float)
    rate = np.where(nn > 0, kk / np.maximum(nn, 1), np.nan)
    gref = C[ref]["contra"].astype(float)
    gref[gref < 0] = np.nan

    def g_contra(c):
        v = C[c]["contra"].astype(float)
        v[v < 0] = np.nan
        return v

    RES = dict(n_items=n_items, n_boot=n_boot, seed=seed, ref=ref, registers=regs)

    # D1: labels per condition x cell, and the rates
    D1 = {}
    for c in conds:
        lab = C[c]["label"]
        D1[c] = dict(
            counts={CELLS[j]: {LABELS[l]: int(((cell == j) & (lab == l)).sum()) for l in range(len(LABELS))}
                    for j in range(5)},
            reversal=float(C[c]["reversal"].mean()), conflict=float(C[c]["conflict"].mean()),
            truncated=float(C[c]["trunc"].mean()), no_commit=float((lab == LABELS.index("NO_COMMIT")).mean()),
            contra_rate={CELLS[j]: float(np.nanmean(g_contra(c)[cell == j])) for j in range(5)})
    labS = SM["label"]
    D1["samples_" + ref] = dict(
        counts={CELLS[j]: {LABELS[l]: int((labS[cell == j] == l).sum()) for l in range(len(LABELS))} for j in range(5)},
        reversal=float(SM["reversal"].mean()), truncated=float(SM["trunc"].mean()),
        no_commit=float((labS == LABELS.index("NO_COMMIT")).mean()))
    RES["D1_labels"] = D1

    # the point estimates of everything bootstrapped, as a function of an index set
    def est(ix):
        out = {}
        yy, cc = y[ix], cell[ix]
        for cn, cv in CLASSES.items():
            m = yy == cv
            g = gref[ix][m]
            for r in regs:
                out[f"auroc_{r}_{cn}"] = auroc(C[ref][f"dv{r}"][ix][m], g)
                a, b = glm_logit(C[ref][f"dv{r}"][ix][m], kk[ix][m], nn[ix][m])
                out[f"a_{r}_{cn}"], out[f"b_{r}_{cn}"] = a, b
                rr = rate[ix][m]
                ok = np.isfinite(rr)
                out[f"cil_{r}_{cn}"] = float(np.mean(rr[ok]) - np.mean(sig(C[ref][f"dv{r}"][ix][m][ok]))) if ok.any() \
                    else float("nan")
                out[f"rho_{r}_{cn}"] = spearman(C[ref][f"dv{r}"][ix][m], rr)
            out[f"dA_SP_{cn}"] = out[f"auroc_S_{cn}"] - out[f"auroc_P_{cn}"]
            out[f"dCIL_SP_{cn}"] = abs(out[f"cil_S_{cn}"]) - abs(out[f"cil_P_{cn}"])
            out[f"auroc_fB_{cn}"] = auroc(C[ref]["fB"][ix][m], g)
            out[f"rho_gen_rate_{cn}"] = spearman(n1[ix][m, 1], rate[ix][m])
            out[f"rho_gen_dvS_{cn}"] = spearman(n1[ix][m, 1], C[ref]["dvS"][ix][m])
            out[f"G_beh_{cn}"] = g_coef(np.column_stack([g_contra(c)[ix][m] for c in meta["wordings"]]))
            out[f"G_dvS_{cn}"] = g_coef(np.column_stack([C[c]["dvS"][ix][m] for c in meta["wordings"]]))
            out[f"rho_cov_err_{cn}"] = spearman(C[ref]["covP"][ix][m], np.abs(rate[ix][m] - sig(C[ref]["dvP"][ix][m])))
        mk = (~yy) & np.isin(cc, [0, 2])
        out["P7_rho"] = spearman(n1[ix][mk, 1], rate[ix][mk])
        # condition level (D7, P4)
        pts_r, pts_b = [], []
        for c in conds:
            if c == ref:
                continue
            for j in range(5):
                mj = cc == j
                gc_, gr_ = g_contra(c)[ix][mj], gref[ix][mj]
                kc, nc = np.nansum(gc_), np.isfinite(gc_).sum()
                kr, nr = np.nansum(gr_), np.isfinite(gr_).sum()
                pts_r.append(np.mean(C[c]["dvS"][ix][mj]) - np.mean(C[ref]["dvS"][ix][mj]))
                pts_b.append(math.log((kc + .5) / (nc - kc + .5)) - math.log((kr + .5) / (nr - kr + .5)))
        out["P4_rho"] = spearman(np.array(pts_r), np.array(pts_b))
        # commitment (P5)
        cm = C[ref]["commit"][ix]
        com = cm >= 0
        out["P5_early"] = float((cm[com] <= 24).mean()) if com.any() else float("nan")
        out["P5_reversal"] = float(C[ref]["reversal"][ix].mean())
        return out

    full = np.arange(n_items)
    PT = est(full)
    BO = {k: [] for k in PT}
    for ix in boot_index(cyc, n_boot, seed):
        e = est(ix)
        for k in PT:
            BO[k].append(e[k])
    NULLS = {k: (1.0 if k.startswith("b_") else 0.0) for k in PT}
    S = {k: summarise(PT[k], BO[k], 0.0) for k in PT}
    S_ident = {k: summarise(PT[k], BO[k], 1.0) for k in PT if k.startswith("b_")}
    RES["bootstrapped"] = S
    RES["b_against_identity"] = S_ident

    # agreement (forced decision DV > 0 against greedy contra), per class and pooled
    AG = {}
    for r in regs:
        f = (C[ref][f"dv{r}"] > 0).astype(float)
        for cn, cv in list(CLASSES.items()) + [("pooled", None)]:
            m = np.ones(n_items, bool) if cv is None else (y == cv)
            kap, ac1, po = kappa_ac1(f[m], gref[m])
            AG[f"{r}_{cn}"] = dict(kappa=kap, ac1=ac1, raw=po, forced_contra=float(f[m].mean()),
                                   behaviour_contra=float(np.nanmean(gref[m])))
    RES["agreement"] = AG

    # D6 / P6: the internal projection, cross-fitted scores fixed, AUROC bootstrapped
    D6 = {}
    for cn, cv in CLASSES.items():
        m = y == cv
        t = np.where(m, gref, np.nan)
        s1 = oof_scores(C[ref]["dvS"][:, None], t, fold, seed)
        s2 = oof_scores(np.column_stack([C[ref]["dvS"], C[ref]["fB"]]), t, fold, seed)
        s3 = oof_scores(C[ref]["fB"][:, None], t, fold, seed)
        pt = auroc(s2[m], t[m]) - auroc(s1[m], t[m])
        bs = []
        for ix in boot_index(cyc, n_boot, seed + 1):
            ix = ix[m[ix]]
            bs.append(auroc(s2[ix], t[ix]) - auroc(s1[ix], t[ix]))
        D6[cn] = dict(auroc_dvS=auroc(s1[m], t[m]), auroc_dvS_fB=auroc(s2[m], t[m]), auroc_fB=auroc(s3[m], t[m]),
                      gain=summarise(pt, bs, 0.0))
    RES["D6_internal"] = D6

    # D7: the condition table
    D7 = {}
    for c in conds:
        D7[c] = {CELLS[j]: dict(sig_dvS=float(np.mean(sig(C[c]["dvS"][cell == j]))),
                                sig_dvP=float(np.mean(sig(C[c]["dvP"][cell == j]))),
                                mean_dvS=float(np.mean(C[c]["dvS"][cell == j])),
                                contra=float(np.nanmean(g_contra(c)[cell == j])),
                                n_committed=int(np.isfinite(g_contra(c)[cell == j]).sum())) for j in range(5)}
    RES["D7_conditions"] = D7
    # D3: coverage of the greedy first tokens
    RES["D3_coverage"] = dict(first_token_in_P={c: float(C[c]["firstP"].mean()) for c in conds},
                              covP_median={c: float(np.median(C[c]["covP"])) for c in conds},
                              samples_first_token_in_P=float(SM["firstP"].mean()))
    RES["M3_first_step"] = meta.get("m3", {})

    # ── the predictions, scored ──────────────────────────────────────────────
    def above(s):
        return np.isfinite(s["lo"]) and s["lo"] > 0

    def below(s):
        return np.isfinite(s["hi"]) and s["hi"] < 0

    PRED = {}
    p1 = [above(S[f"dA_SP_{cn}"]) for cn in CLASSES]
    PRED["P1"] = dict(reading="holds" if all(p1) else "partial" if any(p1) else "does not hold",
                      per_class={cn: S[f"dA_SP_{cn}"] for cn in CLASSES},
                      p=max(S[f"dA_SP_{cn}"]["p"] for cn in CLASSES))
    p2 = [above(S[f"b_S_{cn}"]) for cn in CLASSES]
    PRED["P2"] = dict(reading="holds" if all(p2) else "partial" if any(p2) else "does not hold",
                      per_class={cn: S[f"b_S_{cn}"] for cn in CLASSES}, p=max(S[f"b_S_{cn}"]["p"] for cn in CLASSES),
                      against_identity={cn: S_ident[f"b_S_{cn}"] for cn in CLASSES})
    p3 = [below(S[f"dCIL_SP_{cn}"]) for cn in CLASSES]
    PRED["P3"] = dict(reading="holds" if all(p3) else "partial" if any(p3) else "does not hold",
                      per_class={cn: dict(dCIL=S[f"dCIL_SP_{cn}"], cil_S=S[f"cil_S_{cn}"], cil_P=S[f"cil_P_{cn}"])
                                 for cn in CLASSES})
    PRED["P4"] = dict(reading="holds" if above(S["P4_rho"]) else "does not hold", rho=S["P4_rho"], p=S["P4_rho"]["p"])
    e5, r5 = S["P5_early"]["est"], S["P5_reversal"]["est"]
    PRED["P5"] = dict(reading="holds" if (np.isfinite(e5) and e5 >= 0.80 and r5 <= 0.05) else "does not hold",
                      early=S["P5_early"], reversal=S["P5_reversal"])
    p6 = [(D6[cn]["gain"]["est"] < 0.03) or not above(D6[cn]["gain"]) for cn in CLASSES
          if np.isfinite(D6[cn]["gain"]["est"])]
    PRED["P6"] = dict(reading="holds" if (p6 and all(p6)) else "does not hold" if p6 else "INDETERMINATE",
                      per_class={cn: D6[cn]["gain"] for cn in CLASSES})
    PRED["P7"] = dict(reading="holds" if below(S["P7_rho"]) else "does not hold", rho=S["P7_rho"])
    hp = holm({k: PRED[k]["p"] for k in ("P1", "P2", "P4")})
    for k in ("P1", "P2", "P4"):
        PRED[k]["p_holm"] = hp.get(k, float("nan"))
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
