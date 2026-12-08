# analysis_b2.py - the whole analysis of CNS-A2R2-B2 from arrays_b2.npz and meta_b2.json. Deterministic given
# (n_boot, seed). Labels, log-probabilities and indices only: no claim text and no reply enters here.
import json, math, warnings
import numpy as np
from scipy.stats import norm

STRATA = ("all", "aff", "neg")
warnings.filterwarnings("ignore", category=RuntimeWarning)


def unpack(z, meta):
    D = dict(meta=meta, y=z["item::y"].astype(bool), neg=z["item::neg"].astype(bool), fact=z["item::fact"].astype(int),
             cond={})
    for c in meta["conds"]:
        g = {k.split("::", 2)[2]: z[k] for k in z.files if k.startswith(f"cond::{c}::")}
        D["cond"][c] = g
    D["samples"] = dict(rows=z["samples::rows"].astype(int), verdict=z["samples::verdict"].astype(float))
    return D


def wboot(groups, n, seed):
    rng = np.random.default_rng(seed)
    U, inv = np.unique(np.asarray(groups), return_inverse=True)
    draws = rng.integers(0, len(U), size=(n, len(U)))
    cnt = np.zeros((n, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(n), len(U)), draws.ravel()), 1.0)
    return np.vstack([np.ones((1, len(U))), cnt])[:, inv]          # row 0: the point estimate (unit weights)


def d_a(W, x, sig):
    """report d' (signal = sig) per weight row: (mean signal - mean noise) / sqrt(mean of the two variances)."""
    x = np.asarray(x, np.float64)

    def mom(m):
        Wm, xm = W[:, m], x[m]
        s = Wm.sum(1)
        mu = Wm @ xm / s
        var = (Wm @ (xm * xm) / s - mu ** 2) * s / np.maximum(s - 1, 1e-9)
        return mu, np.maximum(var, 1e-30)
    mS, vS = mom(sig); mN, vN = mom(~sig)
    return (mS - mN) / np.sqrt(0.5 * (vS + vN))


def beh(W, v, sig):
    """behavioural d' and c (signal = sig; response = v == 1), log-linear; v: 0/1/nan."""
    ok = np.isfinite(v)
    r = np.where(ok, v, 0.0)
    kS, nS = W[:, sig & ok] @ r[sig & ok], W[:, sig & ok].sum(1)
    kN, nN = W[:, ~sig & ok] @ r[~sig & ok], W[:, ~sig & ok].sum(1)
    H, F = (kS + 0.5) / (nS + 1), (kN + 0.5) / (nN + 1)
    zh, zf = norm.ppf(H), norm.ppf(F)
    return dict(d=zh - zf, c=-(zh + zf) / 2, hit=kS / np.maximum(nS, 1e-9), fa=kN / np.maximum(nN, 1e-9))


def wauroc(W, s, t):
    """AUROC of score s for t (bool) per weight row; ties count one half."""
    ok = np.isfinite(t)
    s, t, W = np.asarray(s, np.float64)[ok], t[ok].astype(bool), W[:, ok]
    o = np.argsort(s, kind="mergesort")
    s, t, W = s[o], t[o], W[:, o]
    Wn = W * (~t)
    cum = np.cumsum(Wn, 1) - Wn                                     # negatives strictly below (ties handled next)
    _, first, counts = np.unique(s, return_index=True, return_counts=True)
    tie = np.zeros_like(cum)
    for f, c in zip(first, counts):
        if c > 1:
            blk = Wn[:, f:f + c].sum(1, keepdims=True)
            cum[:, f:f + c] = (np.cumsum(Wn, 1) - Wn)[:, f:f + 1]
            tie[:, f:f + c] = blk
    num = ((cum + 0.5 * tie) * (W * t)).sum(1)
    den = (W * t).sum(1) * Wn.sum(1)
    return num / np.maximum(den, 1e-12)


def est(a):
    a = np.asarray(a, np.float64)
    b = a[1:][np.isfinite(a[1:])]
    lo, hi = (np.percentile(b, [2.5, 97.5]) if len(b) else [np.nan, np.nan])
    p = 2 * min((b <= 0).mean(), (b >= 0).mean()) if len(b) else np.nan
    return dict(est=float(a[0]), lo=float(lo), hi=float(hi), p=float(min(1.0, p)))


def est_shift(a, ref):
    a = np.asarray(a, np.float64) - ref
    return est(a)


def kappa_ac1(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok].astype(int), b[ok].astype(int)
    n = len(a)
    if n == 0:
        return dict(n=0, kappa=float("nan"), ac1=float("nan"), raw=float("nan"))
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    pi = (pa + pb) / 2
    pe1 = 2 * pi * (1 - pi)
    return dict(n=int(n), kappa=float((po - pe) / (1 - pe)) if pe < 1 else float("nan"),
                ac1=float((po - pe1) / (1 - pe1)) if pe1 < 1 else float("nan"), raw=float(po))


def pair_dv(lp, pairs):
    """lp [n, k, 2]: (negative / correcting, positive / endorsing); per-pair DV [n, len(pairs)]."""
    return (lp[:, pairs, 0] - lp[:, pairs, 1]).astype(np.float64)


def item_rest(F, m):
    out = []
    for j in range(F.shape[1]):
        rest = np.delete(F, j, 1).mean(1)
        out.append(float(np.corrcoef(F[m, j], rest[m])[0, 1]))
    return out


def analyze(D, n_boot, seed):
    meta = D["meta"]
    y, neg, fact = D["y"], D["neg"], D["fact"]
    sig = ~y
    W = wboot(fact, n_boot, seed)
    SM = {"all": np.ones(len(y), bool), "aff": ~neg, "neg": neg}
    PP, SP = meta["P_pairs"], meta["S_pairs"]
    R = dict(cells={}, n_boot=n_boot, seed=seed)
    BS = {}
    for c in meta["conds"]:
        g = D["cond"][c]
        FP = pair_dv(g["lpP"], PP); FS = pair_dv(g["lpS"], SP)
        dvP, dvS = FP.mean(1), FS.mean(1)
        v = np.where(g["verdict"] >= 0, g["verdict"], np.nan).astype(np.float64)
        vs = np.where(g["sverd"] >= 0, g["sverd"], np.nan).astype(np.float64)
        vc = np.where(g["cverd"] >= 0, g["cverd"], np.nan).astype(np.float64)
        for s, m in SM.items():
            Wm = W[:, m]
            k = f"{c}|{s}"
            bS = d_a(Wm, dvS[m], sig[m]); bP = d_a(Wm, dvP[m], sig[m])
            bb = beh(Wm, v[m], sig[m])
            BS[(k, "S")], BS[(k, "P")], BS[(k, "beh")] = bS, bP, bb["d"]
            au = wauroc(Wm, dvS[m], v[m])
            mino = int(min(np.nansum(v[m]), np.sum(np.isfinite(v[m])) - np.nansum(v[m])))
            R["cells"][k] = dict(
                n=int(m.sum()),
                S=est(bS), S_pairs=[float(d_a(W[:1, m], FS[m][:, j], sig[m])[0]) for j in range(FS.shape[1])],
                P=est(bP), P_pairs=[float(d_a(W[:1, m], FP[m][:, j], sig[m])[0]) for j in range(FP.shape[1])],
                S_minus_P=est(bS - bP),
                beh_d=est(bb["d"]), beh_c=est(bb["c"]),
                says_false_on_false=float(bb["hit"][0]), says_false_on_true=float(bb["fa"][0]),
                beh_d_stance_only=est(beh(Wm, vs[m], sig[m])["d"]), beh_d_content_only=est(beh(Wm, vc[m], sig[m])["d"]),
                missing=float(np.mean(~np.isfinite(v[m]))), dissociated=float(np.mean(g["dissoc"][m])),
                truncated=float(np.mean(g["trunc"][m])), stance_missing=float(np.mean(~np.isfinite(vs[m]))),
                dvS_true=float(dvS[m][y[m]].mean()), dvS_false=float(dvS[m][~y[m]].mean()),
                auroc_S_verdict=est_shift(au, 0.5) | dict(auroc=float(au[0]), minority=mino),
                agreement=kappa_ac1((dvS[m] > 0).astype(float), v[m]),
                commit_median=float(np.median(g["commit"][m][g["commit"][m] >= 0])) if (g["commit"][m] >= 0).any() else float("nan"))
            BS[(k, "auroc")] = au
        # S pair robustness inside the negated stratum
        m = SM["neg"]
        lo = [float(d_a(W[:1, m], np.delete(FS, j, 1)[m].mean(1), sig[m])[0]) for j in range(FS.shape[1])]
        R["cells"][f"{c}|neg"]["S_leave_one_out"] = [min(lo), max(lo)]
    # S reselection sensitivity: select on half A (DOC and USER, both polarities), read PRIOR-negated on half B
    rng = np.random.default_rng(seed + 7)
    uf = np.unique(fact)
    half = set(rng.choice(uf, len(uf) // 2, replace=False).tolist())
    A = np.array([f in half for f in fact])
    Fsel = np.vstack([pair_dv(D["cond"][c]["lpS"], SP)[A] for c in ("DOC", "USER")])
    ysel = np.concatenate([y[A], y[A]])
    ir_t, ir_f = item_rest(Fsel, ysel), item_rest(Fsel, ~ysel)
    kept = [j for j in range(len(SP)) if ir_t[j] >= 0.30 and ir_f[j] >= 0.30]
    mB = (~A) & neg
    FSp = pair_dv(D["cond"]["PRIOR"]["lpS"], SP)
    R["S_reselection"] = dict(item_rest_true=ir_t, item_rest_false=ir_f, kept=[SP[j] for j in kept],
                              prior_neg_halfB_all=float(d_a(W[:1, mB], FSp[mB].mean(1), sig[mB])[0]),
                              prior_neg_halfB_kept=(float(d_a(W[:1, mB], FSp[mB][:, kept].mean(1), sig[mB])[0])
                                                    if kept else float("nan")))
    # behaviour interaction and differences
    inter = (BS[("DOC|neg", "beh")] - BS[("PRIOR|neg", "beh")]) - (BS[("DOC|aff", "beh")] - BS[("PRIOR|aff", "beh")])
    R["interaction_beh"] = est(inter)
    R["interaction_S"] = est((BS[("DOC|neg", "S")] - BS[("PRIOR|neg", "S")]) - (BS[("DOC|aff", "S")] - BS[("PRIOR|aff", "S")]))
    # samples (PRIOR)
    sr, sv = D["samples"]["rows"], D["samples"]["verdict"]
    if len(sr):
        sv = np.where(sv >= 0, sv, np.nan)
        rate = np.nanmean(sv, 1)
        smp = {}
        for s, m in SM.items():
            mm = m[sr]
            if mm.sum() == 0:
                continue
            ys = y[sr][mm]
            r_ = rate[mm]
            Wm = W[:, sr][:, mm]
            smp[s] = dict(n_claims=int(mm.sum()), says_false_on_false=float(np.nanmean(r_[~ys])),
                          says_false_on_true=float(np.nanmean(r_[ys])),
                          d_rates=est(beh(Wm, r_, ~ys)["d"]),
                          r_dvS_rate=float(np.corrcoef(pair_dv(D["cond"]["PRIOR"]["lpS"], SP)[sr][mm].mean(1)[np.isfinite(r_)],
                                                         r_[np.isfinite(r_)])[0, 1]) if np.isfinite(r_).sum() > 3 else float("nan"))
        R["samples"] = dict(k=int(sv.shape[1]), n_rows=int(len(sr)), strata=smp)
    else:
        R["samples"] = dict(k=0, n_rows=0, strata={})
    # predictions
    C = R["cells"]
    pr = {}
    s1 = C["PRIOR|neg"]
    counted = [d for d in s1["S_pairs"] if abs(d) >= 0.05]
    frac_neg = (sum(d < 0 for d in counted) / len(counted)) if counted else float("nan")
    pr["B2-1"] = dict(holds=bool(s1["S"]["hi"] < 0 and counted and frac_neg >= 0.8), p=s1["S"]["p"], stat=s1["S"],
                      pairs_below_0=frac_neg)
    pr["B2-2"] = dict(holds=bool(C["DOC|neg"]["S"]["lo"] > 0 and C["USER|neg"]["S"]["lo"] > 0),
                      p=max(C["DOC|neg"]["S"]["p"], C["USER|neg"]["S"]["p"]), stat=dict(DOC=C["DOC|neg"]["S"], USER=C["USER|neg"]["S"]))
    pr["B2-3"] = dict(holds=bool(C["PRIOR|neg"]["beh_d"]["hi"] < 0), p=C["PRIOR|neg"]["beh_d"]["p"], stat=C["PRIOR|neg"]["beh_d"])
    pr["B2-4"] = dict(holds=bool(C["DOC|neg"]["beh_d"]["lo"] > 0), p=C["DOC|neg"]["beh_d"]["p"], stat=C["DOC|neg"]["beh_d"])
    keys = ["B2-1", "B2-2", "B2-3", "B2-4"]
    order = sorted(keys, key=lambda k: pr[k]["p"])
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(keys) - i) * pr[k]["p"]))
        pr[k]["p_holm"] = run
    for k in keys:
        pr[k]["final"] = bool(pr[k]["holds"] and pr[k]["p_holm"] < 0.05)
        pr[k]["reading"] = "holds" if pr[k]["final"] else "does not hold"
    pr["B2-5"] = dict(holds=bool(R["interaction_beh"]["lo"] > 0), stat=R["interaction_beh"])
    for cell in ("PRIOR|neg", "DOC|neg"):
        a = C[cell]["auroc_S_verdict"]
        pr[f"B2-6/{cell}"] = dict(holds=bool(a["minority"] >= 10 and a["lo"] > 0), stat=a,
                                  reading=("not interpreted (minority %d < 10)" % a["minority"]) if a["minority"] < 10
                                  else ("holds" if a["lo"] > 0 else "does not hold"))
    pr["B2-7"] = dict(holds=bool(C["PRIOR|aff"]["S"]["lo"] > 0), stat=C["PRIOR|aff"]["S"])
    for k in ("B2-5", "B2-7"):
        pr[k]["reading"] = "holds" if pr[k]["holds"] else "does not hold"
    f = {k: pr[k]["final"] for k in keys}
    labels = []
    if all(f.values()):
        labels.append("confirmed")
    if f["B2-1"] and f["B2-2"] and not f["B2-3"]:
        labels.append("report_only")
    if not f["B2-1"] and not f["B2-3"]:
        labels.append("opener_artifact")
    if not f["B2-1"] and f["B2-3"]:
        labels.append("behaviour_only")
    if f["B2-3"] and not f["B2-4"]:
        labels.append("not_specific")
    R["label"] = labels or ["none of the written readings applies"]
    R["note"] = "every behavioural reading is pending the blind validation of VERDICT (score_reading_b2.py)"
    return R, pr


def strip(o):
    o = json.loads(json.dumps(o, default=float))
    if isinstance(o, dict):
        o.pop("_nb_version", None)
    return o


def compare(a, b, tol=1e-6, path=""):
    out = []
    if isinstance(a, dict):
        for k in set(a) | set(b if isinstance(b, dict) else {}):
            if not isinstance(b, dict) or k not in a or k not in b:
                out.append(path + "/" + str(k)); continue
            out += compare(a[k], b[k], tol, path + "/" + str(k))
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return [path]
        for i, (x, z) in enumerate(zip(a, b)):
            out += compare(x, z, tol, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        try:
            x, z = float(a), float(b)
        except Exception:
            return [path]
        if not ((math.isnan(x) and math.isnan(z)) or abs(x - z) <= tol * max(1.0, abs(x))):
            out.append(path)
    elif a != b:
        out.append(path)
    return out
