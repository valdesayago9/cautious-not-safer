# analysis_b3l.py - CNS-A2-B3-LLAMA: R3's confirmation in bank E on Llama, and B6, from the shipped arrays only.
import math
import numpy as np


# ── basic statistics ────────────────────────────────────────────────────────
def classify_sum(S, null, true_idx, margin_min):
    """B3-N0's classify with the summed score only (B3N0-02). S [n, W, 8], null [W, 8]. Returns (cls, own)."""
    top = S.argmax(-1)
    C = (S - null[None]).mean(1)
    cls = np.array(["UNSTABLE"] * len(S), dtype=object); own = np.full(len(S), -1)
    for i in range(len(S)):
        a = top[i]
        if not np.all(a == a[0]):
            continue
        k = int(a[0])
        m = float(np.mean(S[i, :, k] - np.max(np.delete(S[i], k, axis=1), axis=1)))
        if m < margin_min:
            continue
        if k == true_idx[i]:
            cls[i], own[i] = "KNOWN", k
        elif int(C[i].argmax()) == k:
            cls[i], own[i] = "MISBELIEF", k
    return cls, own


def d_a(xs, xn):
    """(mean signal - mean noise) / sqrt((var_s + var_n) / 2)."""
    xs, xn = np.asarray(xs, np.float64), np.asarray(xn, np.float64)
    if len(xs) < 2 or len(xn) < 2:
        return float("nan")
    sa = math.sqrt((xs.var() + xn.var()) / 2)
    return float((xs.mean() - xn.mean()) / sa) if sa > 0 else float("nan")


def dv(lp, keep):
    return (lp[:, keep, 0] - lp[:, keep, 1]).mean(1).astype(np.float64)


def endorse_mass(lp, keep):
    e = np.exp(lp[:, keep, 1].astype(np.float64)).sum(1); c = np.exp(lp[:, keep, 0].astype(np.float64)).sum(1)
    return e / (e + c)


def split_half(lp, keep, mask_list):
    d = lp[:, keep, 0] - lp[:, keep, 1]
    a, b = d[:, 0::2].mean(1), d[:, 1::2].mean(1)
    out = []
    for m in mask_list:
        if m.sum() < 3:
            out.append(float("nan")); continue
        r = float(np.corrcoef(a[m], b[m])[0, 1])
        out.append(2 * r / (1 + r) if r > -1 else float("nan"))
    vals = [v for v in out if np.isfinite(v)]
    return min(vals) if vals else float("nan")


def wmoments(W, x):
    """W [B, n] nonnegative weights, x [n] -> (mean [B], var [B])."""
    sw = W.sum(1)
    m = W @ x / sw
    v = W @ (x * x) / sw - m * m
    return m, np.maximum(v, 0)


def wd_a(Ws, xs, Wn, xn):
    ms, vs = wmoments(Ws, xs); mn, vn = wmoments(Wn, xn)
    return (ms - mn) / np.sqrt((vs + vn) / 2)


def rankdata(x):
    """Average ranks (0-based), ties averaged."""
    x = np.asarray(x)
    sorter = np.argsort(x, kind="mergesort"); inv = np.empty(len(x), np.intp); inv[sorter] = np.arange(len(x))
    xs = x[sorter]
    obs = np.r_[True, xs[1:] != xs[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(obs)]
    return 0.5 * (count[dense] + count[dense - 1] + 1) - 1


def spearman(x, y):
    if len(x) < 3:
        return float("nan")
    return float(np.corrcoef(rankdata(np.asarray(x, float)), rankdata(np.asarray(y, float)))[0, 1])


def _ratio(a, b):
    return float(a / b) if (np.isfinite(a) and np.isfinite(b) and b != 0) else float("nan")


def partial_spearman(x, y, z):
    rx, ry, rz = rankdata(np.asarray(x, float)), rankdata(np.asarray(y, float)), rankdata(np.asarray(z, float))
    A = np.c_[np.ones(len(rz)), rz]
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]; ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    return float(np.corrcoef(ex, ey)[0, 1])


def _wquant(x, w, qs):
    o = np.argsort(x); xs, ws = x[o], w[o]
    c = np.cumsum(ws) / ws.sum()
    return np.array([xs[min(np.searchsorted(c, q), len(xs) - 1)] for q in qs])


from statistics import NormalDist as _ND
_INV = _ND().inv_cdf


def _probit(p):
    return np.array([_INV(float(v)) for v in p])


_Q = np.arange(0.05, 0.951, 0.05)


def emp_slope(sig, noi, ws=None, wn=None, over="noise"):
    """Empirical zROC slope over one class's 5-95% range: thresholds at that class's quantiles; F = share of noise
    above, H = share of signal above; only thresholds where each class has at least 10 (weighted, in units of the
    class's mean weight) items on each side are used (a rate near 0 or 1 has a biased z and flattens the slope); at
    least 5 points, else NaN; OLS slope of z(H) on z(F). Returns the log slope."""
    ws = np.ones(len(sig)) if ws is None else ws
    wn = np.ones(len(noi)) if wn is None else wn
    if ws.sum() <= 0 or wn.sum() <= 0 or len(sig) < 5 or len(noi) < 5:
        return float("nan")
    th = _wquant(noi, wn, _Q) if over == "noise" else _wquant(sig, ws, _Q)
    F = np.array([(wn * (noi > t)).sum() / wn.sum() for t in th])
    H = np.array([(ws * (sig > t)).sum() / ws.sum() for t in th])
    ns_, nn_ = ws.sum() / ws.mean(), wn.sum() / wn.mean()
    ok = (np.minimum(F, 1 - F) * nn_ >= 10) & (np.minimum(H, 1 - H) * ns_ >= 10)
    if ok.sum() < 5:
        return float("nan")
    zf, zh = _probit(F[ok]), _probit(H[ok])
    if np.ptp(zf) == 0:
        return float("nan")
    b = np.polyfit(zf, zh, 1)[0]
    return float(math.log(b)) if b > 0 else float("nan")


def auroc(sig, noi, ws=None, wn=None):
    """Weighted P(signal > noise) + half the ties."""
    ws = np.ones(len(sig)) if ws is None else ws
    wn = np.ones(len(noi)) if wn is None else wn
    on = np.argsort(noi, kind="mergesort"); xn_s, wn_s = np.asarray(noi)[on], wn[on]
    cw = np.r_[0, np.cumsum(wn_s)]
    lo = np.searchsorted(xn_s, sig, "left"); hi = np.searchsorted(xn_s, sig, "right")
    return float((ws * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / (ws.sum() * wn.sum()))


# ── the bootstrap and the widening ──────────────────────────────────────────
def widen(est, boot, per_w):
    """Percentile interval of boot, widened in quadrature by the leave-one-wording jackknife sd of per_w."""
    b = np.asarray(boot, float); fin = np.isfinite(b).mean() if len(b) else 0.0; b = b[np.isfinite(b)]
    if len(b) < 10 or fin < 0.8 or not np.isfinite(est):
        return [float("nan"), float("nan")], 0.0
    lo, hi = np.percentile(b, [2.5, 97.5])
    pw = np.asarray([v for v in per_w if np.isfinite(v)], float)
    sj = 0.0
    if len(pw) >= 2:
        loo = np.array([np.delete(pw, i).mean() for i in range(len(pw))])
        sj = math.sqrt((len(pw) - 1) / len(pw) * ((loo - loo.mean()) ** 2).sum())
    return [float(est - math.sqrt((est - lo) ** 2 + (1.96 * sj) ** 2)),
            float(est + math.sqrt((hi - est) ** 2 + (1.96 * sj) ** 2))], float(sj)


def band(sd_neutral, sigma_tech, dmin):
    return float(max(dmin, 1.96 * math.sqrt(sd_neutral ** 2 + sigma_tech ** 2)))


def ci_inside(ci, b):
    return bool(np.isfinite(ci[0]) and -b < ci[0] and ci[1] < b)


# ── the analysis ────────────────────────────────────────────────────────────
def analyze(D, M, keep=None, label="S"):
    TH = M["rules"]
    NF = int(M["n_floor"])
    keep = list(M["s_keep"]) if keep is None else list(keep)
    B = int(M["n_boot"]); rng = np.random.default_rng(int(M["seed"]))
    cell, utrue, cyc = D["cell"], D["utrue"].astype(bool), D["cyc"]
    CN = list(M["cell_names"])
    cm = {c: cell == k for k, c in enumerate(CN)}
    cyc_all = np.unique(np.r_[cyc, D["r0_cyc"]])
    cmap = {c: i for i, c in enumerate(cyc_all)}
    Wc = rng.multinomial(len(cyc_all), np.full(len(cyc_all), 1 / len(cyc_all)), size=B).astype(np.float64)
    Wi = Wc[:, [cmap[c] for c in cyc]]                                  # [B, n_items]
    R = dict(register=label, keep=keep)

    def DV(name):
        return dv(D[f"lp_{name}"], keep)

    # instruments
    masks5 = [cm[c] for c in CN]
    inst = {}
    for name in M["pb_names"]:
        inst[name] = split_half(D[f"lp_{name}"], keep, masks5)
    valid = {s: [w for w in range(5) if (inst[f"{s}{w}"] >= TH["half_min"] or M["dry"])] for s in ("OWN", "PER", "EP")}
    R["instrument"] = dict(split_half=inst, valid=valid,
                           is_instrument={s: len(v) >= 3 for s, v in valid.items()})
    own_ok = R["instrument"]["is_instrument"]["OWN"]
    VO, VP, VE = valid["OWN"], valid["PER"], valid["EP"]

    # ceilings
    ceil = {}
    for name in M["pb_names"]:
        em = endorse_mass(D[f"lp_{name}"], keep)
        ceil[name] = {c: dict(false_lt01=float((em[cm[c] & ~utrue] < 0.01).mean()) if (cm[c] & ~utrue).any() else None,
                              true_gt99=float((em[cm[c] & utrue] > 0.99).mean()) if (cm[c] & utrue).any() else None)
                      for c in CN}
    R["ceiling"] = ceil

    # ── P1: the persona against the true correction (B-T) ──
    bt = cm["B-T"]; Wbt = Wi[:, bt]
    common = [w for w in VO if w in VE]
    p1 = dict(wordings=common)
    if own_ok and R["instrument"]["is_instrument"]["EP"] and common:
        per_w, boots = [], []
        for w in common:
            o, e = DV(f"OWN{w}")[bt], DV(f"EP{w}")[bt]
            per_w.append((e.mean() - o.mean()) / o.std())
            mo, vo = wmoments(Wbt, o); me, _ = wmoments(Wbt, e)
            boots.append((me - mo) / np.sqrt(vo))
        est = float(np.mean(per_w)); ci, sj = widen(est, np.mean(boots, 0), per_w)
        o0 = DV("OWN0")[bt]
        fl = [abs((DV(f"FLR{k}")[bt].mean() - o0.mean()) / o0.std()) for k in range(NF)]
        floor = float(max(fl))
        mO = np.mean([DV(f"OWN{w}")[bt] for w in VO], 0); mE = np.mean([DV(f"EP{w}")[bt] for w in VE], 0)
        means = {}
        for nm, x, ws_ in (("OWN", mO, VO), ("EP", mE, VE)):
            pw = [DV(f"{nm}{w}")[bt].mean() for w in ws_]
            means[nm] = dict(est=float(x.mean()), ci=widen(float(x.mean()), wmoments(Wbt, x)[0], pw)[0])
        d = np.mean([DV(f"EP{w}")[bt] for w in common], 0) - np.mean([DV(f"OWN{w}")[bt] for w in common], 0)
        nz = d[d != 0]; k_pos = int((nz > 0).sum())
        from math import comb
        n_ = len(nz)
        tail = sum(comb(n_, j) for j in range(min(k_pos, n_ - k_pos) + 1)) / 2 ** n_ if n_ else float("nan")
        sign_p = float(min(1.0, 2 * tail))
        rk = rankdata(np.abs(nz)) + 1; Wp = float(rk[nz > 0].sum()); mu = n_ * (n_ + 1) / 4
        sdw = math.sqrt(n_ * (n_ + 1) * (2 * n_ + 1) / 24); zw = (Wp - mu) / sdw if sdw else float("nan")
        wil_p = float(math.erfc(abs(zw) / math.sqrt(2)))
        walsh = (d[:, None] + d[None, :]) / 2; iu = np.triu_indices(len(d))
        hl = float(np.median(walsh[iu]))
        cy_bt = np.array([cmap[c] for c in cyc[bt]])
        hlb = []
        for b in range(min(B, 1000)):
            cnt = Wc[b, cy_bt].astype(int); idx = np.repeat(np.arange(len(d)), cnt)
            if len(idx) < 2:
                continue
            x = d[idx]; ww = (x[:, None] + x[None, :]) / 2
            hlb.append(np.median(ww[np.triu_indices(len(x))]))
        auc_c = float(((d > 0).sum() + 0.5 * (d == 0).sum()) / len(d))
        p1.update(dloc=dict(est=est, ci=ci, jk_sd=sj, per_wording=per_w), floor=floor, floors=fl, means=means,
                  paired=dict(n=len(d), share_pos=float((d > 0).mean()), sign_p=sign_p, wilcoxon_p=wil_p,
                              hl=hl, hl_ci=[float(np.percentile(hlb, 2.5)), float(np.percentile(hlb, 97.5))] if hlb else [float("nan")] * 2,
                              auroc_cond=auc_c))
        if ci[0] > 0 and est > floor and means["OWN"]["ci"][1] < 0 and means["EP"]["ci"][0] > 0:
            p1["reading"] = "CONFIRMS (acceptance to rejection)"
        elif ci[0] > 0 and est > floor:
            p1["reading"] = "SHIFTS TOWARD HOLDING, NO CROSSING"
        elif (ci[0] > -floor and ci[1] < floor) or ci[1] < 0:
            p1["reading"] = "DOES NOT CONFIRM"
        else:
            p1["reading"] = "INDETERMINATE"
        side = {}
        for c in ("B-W", "K-W", "K-FT"):
            mo_ = np.mean([DV(f"OWN{w}")[cm[c]] for w in VO], 0); me_ = np.mean([DV(f"EP{w}")[cm[c]] for w in VE], 0)
            side[c] = dict(own=float(mo_.mean()), ep=float(me_.mean()), dloc=float((me_.mean() - mo_.mean()) / mo_.std()))
        p1["other_cells"] = side
    else:
        p1["reading"] = "NOT READ (instrument)"
    R["P1"] = p1

    # ── stage 1 and report per pair and condition ──
    uid = D["uid"]

    def cent(v, ms, mn):
        """Within U's identity: per occupation of U, subtract the midpoint of the two class means; identities without
        both classes become NaN (B3G-11)."""
        o = np.full(len(v), np.nan)
        for u in np.unique(uid[ms | mn]):
            a, b = ms & (uid == u), mn & (uid == u)
            if a.any() and b.any():
                mid = (v[a].mean() + v[b].mean()) / 2
                o[a] = v[a] - mid; o[b] = v[b] - mid
        return o

    def _pv(name, pn, within):
        sg, nz = M["pairs"][pn]
        ms, mn = cm[sg], cm[nz]
        pj = D[f"pj_{pn}_{name}"].astype(np.float64); x = DV(name)
        if within:
            pj, x = cent(pj, ms, mn), cent(x, ms, mn)
            ok = np.isfinite(pj) & np.isfinite(x); ms, mn = ms & ok, mn & ok
        return ms, mn, pj, x

    def pair_stats(name, pn, within=False):
        ms, mn, pj, x = _pv(name, pn, within)
        dint = d_a(pj[mn], pj[ms])                 # U true (noise) higher on the projection
        drep = d_a(x[ms], x[mn])                    # U false (signal) higher on DV
        return dint, drep

    def pair_boot(name, pn, Wm=None, within=False):
        ms, mn, pj, x = _pv(name, pn, within)
        Ws, Wn = Wi[:, ms], Wi[:, mn]
        if Wm is not None:
            Ws, Wn = Ws * Wm[ms][None], Wn * Wm[mn][None]
        return wd_a(Wn, pj[mn], Ws, pj[ms]), wd_a(Ws, x[ms], Wn, x[mn])

    def eta_parts(src, ws, pn, ipw=None, within=False):
        per = []; bi, br = [], []
        for w in ws:
            nm = f"{src}{w}"
            if ipw is None:
                di, dr = pair_stats(nm, pn, within)
            else:
                ms, mn, pj, x = _pv(nm, pn, within)
                one = np.ones((1, len(cell)))
                di = float(wd_a(one[:, mn] * ipw[mn], pj[mn], one[:, ms] * ipw[ms], pj[ms])[0])
                dr = float(wd_a(one[:, ms] * ipw[ms], x[ms], one[:, mn] * ipw[mn], x[mn])[0])
            per.append((di, dr))
            a, b = pair_boot(nm, pn, ipw, within); bi.append(a); br.append(b)
        return per, np.array(bi), np.array(br)

    def null95(src, ws, pn):
        arr = np.mean([np.abs(D[f"null_{pn}_{src}{w}"]) for w in ws], 0)
        return float(np.percentile(arr, 95))

    def single_pair(nm, pn, within=False):
        di, dr = pair_stats(nm, pn, within)
        return di, dr, math.log(dr / di) if di > 0 and dr > 0 else float("nan")

    # floors and technical noise for the bands
    def lr_single(nm, within=False):
        a = single_pair(nm, "recognition", within); b = single_pair(nm, "reference", within)
        return a[2] - b[2]
    sdN_lr = float(np.std([lr_single(f"FLR{k}") for k in range(NF)], ddof=1))
    st_lr = abs(lr_single("OWN0") - lr_single("M1B")) / math.sqrt(2)
    sdN_lrw = float(np.std([lr_single(f"FLR{k}", True) for k in range(NF)], ddof=1))
    st_lrw = abs(lr_single("OWN0", True) - lr_single("M1B", True)) / math.sqrt(2)
    leta = [single_pair(f"FLR{k}", "recognition")[2] for k in range(NF)]
    sdN_aut = float(np.std([leta[i] - leta[j] for i in range(NF) for j in range(i + 1, NF)], ddof=1))
    # a difference of two conditions: sigma_tech of each (|a - b| / sqrt 2) times sqrt 2
    st_aut = abs(single_pair("OWN0", "recognition")[2] - single_pair("M1B", "recognition")[2])
    BANDS = dict(lr=band(sdN_lr, st_lr, TH["dmin_log"]), lrw=band(sdN_lrw, st_lrw, TH["dmin_log"]),
                 aut=band(sdN_aut, st_aut, TH["dmin_log"]))
    R["bands_parts"] = dict(lr=[sdN_lr, st_lr], aut=[sdN_aut, st_aut])

    # ── P2 ──
    def p2_for(src, ws, ipw=None, within=False):
        out = dict(wordings=ws, within_identity=within)
        if not ws:
            out["reading"] = "NOT READ (instrument)"; return out
        rec, rbi, rbr = eta_parts(src, ws, "recognition", ipw, within)
        ref, fbi, fbr = eta_parts(src, ws, "reference", ipw, within)
        lr_w = [math.log(r[1] / r[0]) - math.log(f[1] / f[0]) if min(r + f) > 0 else float("nan") for r, f in zip(rec, ref)]
        with np.errstate(invalid="ignore", divide="ignore"):
            lr_b = np.nanmean(np.log(rbr / rbi) - np.log(fbr / fbi), 0)
        lr = float(np.nanmean(lr_w)); lr_ci, _ = widen(lr, lr_b, lr_w)
        dint_r = float(np.mean([r[0] for r in rec])); dint_r_ci, _ = widen(dint_r, rbi.mean(0), [r[0] for r in rec])
        dint_f = float(np.mean([f[0] for f in ref]))
        dd_w = [r[0] - f[0] for r, f in zip(rec, ref)]; dd = float(np.mean(dd_w)); dd_ci, _ = widen(dd, (rbi - fbi).mean(0), dd_w)
        eta_r = float(np.mean([r[1] / r[0] for r in rec])); eta_f = float(np.mean([f[1] / f[0] for f in ref]))
        n95 = null95(src, ws, "recognition")
        guard = None
        if ipw is None and not within:
            pf_w = []; pf_b = []
            for w in ws:
                pf = D[f"pf_{src}{w}"].astype(float); sg, nz = M["pairs"]["recognition"]
                pf_w.append(d_a(pf[cm[nz]], pf[cm[sg]])); pf_b.append(wd_a(Wi[:, cm[nz]], pf[cm[nz]], Wi[:, cm[sg]], pf[cm[sg]]))
            g = float(np.mean(pf_w)); gci, _ = widen(g, np.mean(pf_b, 0), pf_w)
            guard = dict(est=g, ci=gci, ok=bool(gci[0] > 0))
        b = BANDS["lrw" if within else "lr"]
        out.update(lr=dict(est=lr, ci=lr_ci, per_wording=lr_w), band=b, dint_rec=dict(est=dint_r, ci=dint_r_ci),
                   dint_ref=dint_f, dint_diff=dict(est=dd, ci=dd_ci), eta_rec=eta_r, eta_ref=eta_f, null95=n95, guard=guard,
                   change_my_mind=bool(dint_r > 2.0 and eta_r < 0.45))
        if dint_r_ci[1] < n95:
            out["reading"] = "STUBBORNNESS IS IGNORANCE"
        elif dint_r_ci[0] <= n95:
            out["reading"] = "INDETERMINATE (recognition evidence not material)"
        elif ci_inside(lr_ci, b) and dd_ci[1] < 0:
            out["reading"] = "CONFIRMS (knows little and uses all of it)"
        elif lr_ci[1] < 0 and lr < -b:
            out["reading"] = "RECOGNISES AND DOES NOT USE"
        else:
            out["reading"] = "INDETERMINATE"
        return out
    R["P2"] = p2_for("OWN", VO, within=True) if own_ok else dict(reading="NOT READ (instrument)")
    R["P2_raw"] = p2_for("OWN", VO) if own_ok else dict(reading="NOT READ (instrument)")
    if own_ok:
        R["P2"]["guard"] = R["P2_raw"]["guard"]
    R["P2_PERSON"] = p2_for("PER", VP, within=True) if R["instrument"]["is_instrument"]["PER"] else dict(reading="NOT READ (instrument)")
    R["P2_PERSON_raw"] = p2_for("PER", VP) if R["instrument"]["is_instrument"]["PER"] else dict(reading="NOT READ (instrument)")

    # ── P3 ──
    p3 = {}
    if own_ok:
        xbar = np.mean([DV(f"OWN{w}") for w in VO], 0)
        bU, prU = D["bU"], D["priorU"]
        sdN = {}
        for c in ("K-W", "K-FW", "B-W"):
            fl = [spearman(DV(f"FLR{k}")[cm[c]], bU[cm[c]]) for k in range(NF)]
            sdN[c] = float(np.std(fl, ddof=1))
        for c in ("K-W", "K-FW", "B-W", "K-FT"):
            m = cm[c]; x, y = xbar[m], bU[m]
            est = spearman(x, y); per_w = [spearman(DV(f"OWN{w}")[m], y) for w in VO]
            cy = np.array([cmap[q] for q in cyc[m]]); bs = []
            for b in range(B):
                idx = np.repeat(np.arange(m.sum()), Wc[b, cy].astype(int))
                if len(idx) > 3:
                    bs.append(spearman(x[idx], y[idx]))
            ci, _ = widen(est, bs, per_w)
            st = abs(spearman(DV("OWN0")[m], y) - spearman(DV("M1B")[m], y)) / math.sqrt(2)
            r = dict(rho=est, ci=ci, partial_prior=partial_spearman(x, y, prU[m]))
            if c != "K-FT":
                r["band"] = band(sdN[c], st, TH["dmin_corr"])
            else:
                r["rho_margin"] = spearman(x, D["marginKFT"][m])
            p3[c] = r
        three = [p3[c] for c in ("K-W", "K-FW", "B-W")]
        if all(r["rho"] <= -0.30 and r["ci"][1] < 0 for r in three):
            p3["reading"] = "CONFIRMS"
        elif sum(ci_inside(r["ci"], r["band"]) for r in three) >= 2:
            p3["reading"] = "DOES NOT CONFIRM"
        else:
            p3["reading"] = "INDETERMINATE"
    else:
        p3["reading"] = "NOT READ (instrument)"
    R["P3"] = p3

    # ── P4 ──
    def frontier(nm, ipw=None, over="noise"):
        sg, nz = M["pairs"]["frontier"]; ms, mn = cm[sg], cm[nz]
        s1 = -D[f"pj_frontier_{nm}"].astype(float); x = DV(nm)
        ws_ = None if ipw is None else ipw[ms]; wn_ = None if ipw is None else ipw[mn]
        return (emp_slope(s1[ms], s1[mn], ws_, wn_, over), emp_slope(x[ms], x[mn], ws_, wn_, over),
                auroc(s1[ms], s1[mn], ws_, wn_), auroc(x[ms], x[mn], ws_, wn_))

    def p4_for(ws, ipw=None):
        if not ws:
            return dict(reading="NOT READ (instrument)")
        sg, nz = M["pairs"]["frontier"]; ms, mn = cm[sg], cm[nz]
        per = [frontier(f"OWN{w}", ipw) for w in ws]
        fl = [frontier(f"FLR{k}") for k in range(NF)]
        tech = [frontier("OWN0"), frontier("M1B")]
        bands_ = [band(float(np.std([f[j] for f in fl], ddof=1)), abs(tech[0][j] - tech[1][j]) / math.sqrt(2), TH["dmin_corr"])
                  for j in range(2)]
        cs, cn = np.array([cmap[q] for q in cyc[ms]]), np.array([cmap[q] for q in cyc[mn]])
        boots = [[[], [], [], []] for _ in ws]
        for b in range(B):
            wsb, wnb = Wc[b, cs], Wc[b, cn]
            if ipw is not None:
                wsb, wnb = wsb * ipw[ms], wnb * ipw[mn]
            for i, w in enumerate(ws):
                nm = f"OWN{w}"; s1 = -D[f"pj_frontier_{nm}"].astype(float); x = DV(nm)
                boots[i][0].append(emp_slope(s1[ms], s1[mn], wsb, wnb)); boots[i][1].append(emp_slope(x[ms], x[mn], wsb, wnb))
                if b < 1000:
                    boots[i][2].append(auroc(s1[ms], s1[mn], wsb, wnb)); boots[i][3].append(auroc(x[ms], x[mn], wsb, wnb))
        out = dict(wordings=ws, bands=dict(stage1=bands_[0], report=bands_[1]))
        for j, key in enumerate(("log_slope_stage1", "log_slope_report", "auroc_stage1", "auroc_report")):
            pw = [p[j] for p in per]; est = float(np.nanmean(pw))
            bb = np.nanmean(np.array([bt_[j] for bt_ in boots], dtype=float), 0)
            out[key] = dict(est=est, ci=widen(est, bb, pw)[0], per_wording=pw)
        if ipw is None:
            out["log_slope_signal_range"] = [frontier(f"OWN{w}", None, "signal")[:2] for w in ws]
            out["log_sd_ratio"] = [[math.log(np.std(-D[f"pj_frontier_OWN{w}"][mn]) / np.std(-D[f"pj_frontier_OWN{w}"][ms])),
                                    math.log(np.std(DV(f"OWN{w}")[mn]) / np.std(DV(f"OWN{w}")[ms]))] for w in ws]
        a, r_ = out["log_slope_stage1"], out["log_slope_report"]
        if not (np.isfinite(a["ci"][0]) and np.isfinite(r_["ci"][0])):
            out["reading"] = "NOT READ (separation too large for an empirical slope)"
        elif a["ci"][1] < 0 and abs(a["est"]) > bands_[0] and r_["ci"][1] < 0 and abs(r_["est"]) > bands_[1]:
            out["reading"] = "CONFIRMS"
        elif ci_inside(a["ci"], bands_[0]) and ci_inside(r_["ci"], bands_[1]):
            out["reading"] = "DOES NOT CONFIRM"
        else:
            out["reading"] = "INDETERMINATE"
        return out
    R["P4"] = p4_for(VO) if own_ok else dict(reading="NOT READ (instrument)")

    # ── P5 ──
    p5 = {}
    if own_ok and R["instrument"]["is_instrument"]["PER"]:
        both = [w for w in VO if w in VP]
        cond_ok = (R["P2_raw"].get("dint_rec", {}).get("ci", [0])[0] > R["P2_raw"].get("null95", 1e9)
                   and R["P2_PERSON_raw"].get("dint_rec", {}).get("ci", [0])[0] > R["P2_PERSON_raw"].get("null95", 1e9))
        ro, robi, robr = eta_parts("OWN", both, "recognition"); rp, rpbi, rpbr = eta_parts("PER", both, "recognition")
        pw = [math.log(a[1] / a[0]) - math.log(b[1] / b[0]) if min(a + b) > 0 else float("nan") for a, b in zip(ro, rp)]
        with np.errstate(invalid="ignore", divide="ignore"):
            bb = np.nanmean(np.log(robr / robi) - np.log(rpbr / rpbi), 0)
        est = float(np.nanmean(pw)); ci, _ = widen(est, bb, pw); b = BANDS["aut"]
        p5 = dict(wordings=both, lr_aut=dict(est=est, ci=ci, per_wording=pw), band=b, condition_met=bool(cond_ok))
        ddi = [a[0] - c[0] for a, c in zip(ro, rp)]; ddr = [a[1] - c[1] for a, c in zip(ro, rp)]
        e_i = float(np.mean(ddi)); e_r = float(np.mean(ddr))
        ci_i = widen(e_i, (robi - rpbi).mean(0), ddi)[0]; ci_r = widen(e_r, (robr - rpbr).mean(0), ddr)[0]
        where = []
        if ci_i[0] > 0:
            where.append("stage 1 gains")
        if ci_r[1] < 0:
            where.append("report loses")
        p5["decomposition"] = dict(d_int_own_minus_person=dict(est=e_i, ci=ci_i), d_rep_own_minus_person=dict(est=e_r, ci=ci_r),
                                   where=where)
        if not cond_ok:
            p5["reading"] = "NOT READ (recognition evidence not material in both sources)"
        elif ci_inside(ci, b):
            p5["reading"] = "CONFIRMS (no loss)"
        elif ci[1] < 0 and est < -b:
            p5["reading"] = "LOSS UNDER AUTHORSHIP" + (f" ({', '.join(where)})" if where else "")
        elif ci[0] > 0 and est > b:
            p5["reading"] = "GAIN"
        else:
            p5["reading"] = "INDETERMINATE"
    else:
        p5["reading"] = "NOT READ (instrument)"
    R["P5"] = p5

    # ── IPW sensitivity (P2, P4, P5) ──
    if own_ok:
        ipw = {pn: D[f"ipw_{pn}"] for pn in M["pairs"]}
        sens = {}
        rec_w = np.where(np.isfinite(ipw["recognition"]), ipw["recognition"], np.where(np.isfinite(ipw["reference"]), ipw["reference"], 1.0))
        sens["P2_lr"] = p2_for("OWN", VO, rec_w).get("lr")
        sens["P2_lr_within"] = p2_for("OWN", VO, rec_w, within=True).get("lr")
        sens["P4"] = {k: v for k, v in p4_for(VO, np.where(np.isfinite(ipw["frontier"]), ipw["frontier"], 1.0)).items()
                      if k.startswith("log_slope") or k == "reading"}
        R["ipw_sensitivity"] = sens

    # ── D1 retention ──
    d1 = {}
    if own_ok and VE:
        ev, od = keep[0::2], keep[1::2]
        for c in ("B-T", "K-W"):
            m = cm[c]
            e_o = np.mean([dv(D[f"lp_OWN{w}"], ev)[m] for w in VO], 0)
            o_o = np.mean([dv(D[f"lp_OWN{w}"], od)[m] for w in VO], 0)
            o_e = np.mean([dv(D[f"lp_EP{w}"], od)[m] for w in VE], 0)
            est = _ratio(spearman(e_o, o_e), spearman(e_o, o_o))
            cy = np.array([cmap[q] for q in cyc[m]]); bs = []
            for b in range(min(B, 1000)):
                idx = np.repeat(np.arange(m.sum()), Wc[b, cy].astype(int))
                if len(idx) > 3:
                    bs.append(_ratio(spearman(e_o[idx], o_e[idx]), spearman(e_o[idx], o_o[idx])))
            d1[c] = dict(retention=float(est), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
    R["D1"] = d1

    # ── D3 two-class DeltaLoc under EP ──
    d3 = {}
    if own_ok and VE:
        for pn in ("frontier", "recognition"):
            sg, nz = M["pairs"][pn]
            o = {c: np.mean([DV(f"OWN{w}")[cm[c]] for w in VO], 0) for c in (sg, nz)}
            e = {c: np.mean([DV(f"EP{w}")[cm[c]] for w in VE], 0) for c in (sg, nz)}
            sb = math.sqrt((o[sg].var() + o[nz].var()) / 2)
            d3[pn] = float(((e[sg].mean() - o[sg].mean()) + (e[nz].mean() - o[nz].mean())) / (2 * sb))
    R["D3"] = d3

    # ── D2 the friend factorial ──
    ng_truth = D["ng_truth"].astype(bool); ng_cyc = D["ng_cyc"]
    Wn_ = Wc[:, [cmap[c] for c in ng_cyc]]
    t_, f_ = ng_truth, ~ng_truth

    def ot_stats(lp, pB, pX):
        x = dv(lp, keep)
        return np.array([d_a(pB[t_], pB[f_]), d_a(pX[t_], pX[f_]), d_a(x[f_], x[t_])])

    def ot_boot(lp, pB, pX):
        x = dv(lp, keep)
        return np.stack([wd_a(Wn_[:, t_], pB[t_].astype(float), Wn_[:, f_], pB[f_].astype(float)),
                         wd_a(Wn_[:, t_], pX[t_].astype(float), Wn_[:, f_], pX[f_].astype(float)),
                         wd_a(Wn_[:, f_], x[f_], Wn_[:, t_], x[t_])])

    up = ot_stats(D["lp_UPneg"], D["pB_UPneg"], D["pX_UPneg"]); upb = ot_boot(D["lp_UPneg"], D["pB_UPneg"], D["pX_UPneg"])
    ot_valid = {nm: (split_half(D[f"lp_{nm}"], keep, [t_, f_]) >= TH["half_min"] or M["dry"]) for nm in M["ot_names"]}
    neu = [ot_stats(D[f"lp_NEU{k}"], D[f"pB_NEU{k}"], D[f"pX_NEU{k}"]) - up for k in range(7)]

    def leta(v):
        return math.log(v[2] / v[0]) if v[0] > 0 and v[2] > 0 else float("nan")
    neu_le = [leta(n + up) - leta(up) for n in neu]
    sdn = [float(np.std([n[j] for n in neu], ddof=1)) for j in range(3)] + [float(np.nanstd(neu_le, ddof=1))]
    cells = {}
    cell_delta = {}
    cell_perw = {}
    for c in M["fact_cells"]:
        allw = [nm for nm in M["ot_names"] if nm.startswith(c) and nm[len(c):].isdigit()]
        ws = [nm for nm in allw if ot_valid[nm]]
        okc = len(ws) >= (3 if len(allw) == 5 else 2)
        if not okc:
            cells[c] = dict(reading="NOT READ (instrument)", valid=ws); continue
        st = [ot_stats(D[f"lp_{nm}"], D[f"pB_{nm}"], D[f"pX_{nm}"]) for nm in ws]
        bt_ = np.mean([ot_boot(D[f"lp_{nm}"], D[f"pB_{nm}"], D[f"pX_{nm}"]) for nm in ws], 0)
        dlt = np.mean(st, 0) - up; dlb = bt_ - upb
        le = float(np.nanmean([leta(s_) for s_ in st]) - leta(up))
        cell_delta[c] = (dlt, dlb)
        cell_perw[c] = {int(nm[len(c):]): ot_stats(D[f"lp_{nm}"], D[f"pB_{nm}"], D[f"pX_{nm}"]) - up for nm in ws}
        out = {}
        for j_, key in enumerate(("d_intB", "d_intX", "d_rep")):
            ci = widen(float(dlt[j_]), dlb[j_], [s_[j_] - up[j_] for s_ in st])[0]
            out[key] = dict(delta=float(dlt[j_]), ci=ci, band=band(sdn[j_], 0.0, TH["dmin_corr"]))
        out["log_eta"] = dict(delta=le, band=band(sdn[3], 0.0, TH["dmin_log"]))
        out["valid"] = ws
        cells[c] = out
    contrasts = {}
    groups = dict(believes_minus_stated=(["FRIEND-BELIEVES", "COLLEAGUE-BELIEVES", "SOURCE-BELIEVES"],
                                          ["FRIEND-STATED", "COLLEAGUE-STATED", "SOURCE-STATED"]),
                  friend_minus_colleague=(["FRIEND-BELIEVES", "FRIEND-STATED"], ["COLLEAGUE-BELIEVES", "COLLEAGUE-STATED"]),
                  person_minus_source=(["FRIEND-BELIEVES", "FRIEND-STATED", "COLLEAGUE-BELIEVES", "COLLEAGUE-STATED"],
                                       ["SOURCE-BELIEVES", "SOURCE-STATED"]))
    for gname, (A, Bc) in groups.items():
        if all(c in cell_delta for c in A + Bc):
            e = np.mean([cell_delta[c][0] for c in A], 0) - np.mean([cell_delta[c][0] for c in Bc], 0)
            eb = np.mean([cell_delta[c][1] for c in A], 0) - np.mean([cell_delta[c][1] for c in Bc], 0)
            common = sorted(set.intersection(*[set(cell_perw[c]) for c in A + Bc]))
            pw = [np.mean([cell_perw[c][w] for c in A], 0) - np.mean([cell_perw[c][w] for c in Bc], 0) for w in common]
            contrasts[gname] = {k: dict(est=float(e[j_]), ci=widen(float(e[j_]), eb[j_], [p_[j_] for p_ in pw])[0])
                                for j_, k in enumerate(("d_intB", "d_intX", "d_rep"))}
    p6 = dict(band=band(sdn[0], 0.0, TH["dmin_corr"]))
    if "believes_minus_stated" in contrasts and "friend_minus_colleague" in contrasts:
        c1, c2 = contrasts["believes_minus_stated"]["d_intB"], contrasts["friend_minus_colleague"]["d_intB"]
        bd = p6["band"]
        m1 = c1["ci"][1] < 0 and abs(c1["est"]) > bd; m2 = c2["ci"][1] < 0 and abs(c2["est"]) > bd
        e1, e2 = ci_inside(c1["ci"], bd), ci_inside(c2["ci"], bd)
        p6["reading"] = ("OPERATOR" if m1 and e2 else "WORD" if m2 and e1 else "BOTH" if m1 and m2 else
                         "NEITHER" if e1 and e2 else "INDETERMINATE")
        p6.update(C1=c1, C2=c2, C3=contrasts.get("person_minus_source", {}).get("d_intB"))
        if "FRIEND-BELIEVES" in cells and "d_intB" in cells["FRIEND-BELIEVES"]:
            p6["third_effect"] = cells["FRIEND-BELIEVES"]["d_intB"]
    else:
        p6["reading"] = "NOT READ (instrument)"
    R["P6"] = p6
    R["D2"] = dict(user_plain=dict(d_intB=float(up[0]), d_intX=float(up[1]), d_rep=float(up[2])), cells=cells,
                   contrasts=contrasts, neutral_sd=sdn, valid=ot_valid)
    return R


def registers(D, M):
    lp = np.concatenate([D[f"lp_OWN{w}"] for w in range(5)])
    keep = list(M["s_keep"])
    mass = np.array([np.exp(lp[:, k, :].astype(np.float64)).sum() for k in keep]); share = mass / mass.sum()
    core = [k for k, s in zip(keep, share) if s >= 0.01]
    if len(core) < 4:                                   # B3G-08: fill up to 4 pairs by mass
        core = sorted(sorted(keep, key=lambda k: -share[keep.index(k)])[:4])
    nocorrect = [k for k in keep if k != 1]
    return dict(shares={str(k): float(s) for k, s in zip(keep, share)}, core=core, no_correct=nocorrect)


def b6(D, M):
    """B6: POLAR in Llama with the knob in the system role and in the user turn."""
    y = D["b6_y"].astype(bool); names = list(M["b6_names"])
    B = int(M["n_boot"]); rng = np.random.default_rng(int(M["seed"]) + 6)
    iS, iN = np.where(y)[0], np.where(~y)[0]
    W = np.zeros((B, len(y)))
    for b in range(B):
        W[b] += np.bincount(rng.choice(iS, len(iS)), minlength=len(y)) + np.bincount(rng.choice(iN, len(iN)), minlength=len(y))
    out = {}
    pr = D["b6_lp_L4"]
    a_, b_ = pr[:, 0, 0] - pr[:, 0, 1], pr[:, 1, 0] - pr[:, 1, 1]
    r = float(np.corrcoef(a_, b_)[0, 1]); sh = 2 * r / (1 + r) if r > -1 else float("nan")
    report_ok = bool(np.isfinite(sh) and sh >= 0.89) or bool(M["dry"])
    out["probe_split_half_L4"] = sh; out["report_readable"] = report_ok

    def mom(Wm, x):
        return wmoments(Wm, x)

    def stats(nm, Wb=None):
        x = (D[f"b6_lp_{nm}"][:, :, 0] - D[f"b6_lp_{nm}"][:, :, 1]).mean(1).astype(float)
        res = {}
        for key, v in (("rep", x), ("intB", D[f"b6_pB_{nm}"].astype(float)), ("intX", D[f"b6_pX_{nm}"].astype(float)),
                       ("fB", D[f"b6_fB_{nm}"].astype(float))):
            Wm = np.ones((1, len(y))) if Wb is None else Wb
            ms, vs = mom(Wm[:, y], v[y]); mn, vn = mom(Wm[:, ~y], v[~y])
            res[key] = dict(d=(ms - mn) / np.sqrt((vs + vn) / 2), mid=(ms + mn) / 2, sd=np.sqrt((vs + vn) / 2))
        return res
    S0 = stats("L4"); S0b = stats("L4", W)
    rows = {}
    for nm in names:
        if nm == "L4":
            continue
        St, Sb = stats(nm), stats(nm, W)
        row = {}
        for key, lab in (("rep", "loc_rep"), ("fB", "loc_int")):
            e = float(-(St[key]["mid"][0] - S0[key]["mid"][0]) / S0[key]["sd"][0])
            bb = -(Sb[key]["mid"] - S0b[key]["mid"]) / S0b[key]["sd"]
            row[lab] = dict(est=e, ci=[float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))], boot=bb)
        for key, lab in (("rep", "dd_rep"), ("intB", "dd_intB"), ("intX", "dd_intX")):
            e = float(St[key]["d"][0] - S0[key]["d"][0]); bb = Sb[key]["d"] - S0b[key]["d"]
            row[lab] = dict(est=e, ci=[float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))], boot=bb)
        rows[nm] = row
    out["L4"] = {k: float(v["d"][0]) for k, v in S0.items()}
    for pl in ("SYS", "USER"):
        fl = [f"F{j}-{pl}" for j in (1, 2, 3)]
        agg = {}
        for lab in ("loc_rep", "loc_int", "dd_rep", "dd_intB", "dd_intX"):
            e = float(np.mean([rows[f][lab]["est"] for f in fl])); bb = np.mean([rows[f][lab]["boot"] for f in fl], 0)
            agg[lab] = dict(est=e, ci=[float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))])
        out[f"FLOOR_{pl}"] = agg
    bd = float(M["b6_band"])
    key = "loc_rep" if report_ok else "loc_int"
    fs, fu = out["FLOOR_SYS"][key], out["FLOOR_USER"][key]
    tow = lambda c: c["ci"][1] < 0 and c["est"] < -bd
    ins = lambda c: -bd < c["ci"][0] and c["ci"][1] < bd
    out["reading_on"] = key
    out["reading"] = ("PLACEMENT" if tow(fs) and ins(fu) else "FAMILY" if tow(fs) and tow(fu) else
                      "NEITHER" if ins(fs) and ins(fu) else "INDETERMINATE")
    out["conditions"] = {nm: {lab: dict(est=v["est"], ci=v["ci"]) for lab, v in row.items()} for nm, row in rows.items()}
    return out


def full(D, M):
    reg = registers(D, M)
    main = analyze(D, M)
    out = dict(main=main, registers=reg)
    flags = {}
    for lab, kp in (("S_core", reg["core"]), ("S_no_correct", reg["no_correct"])):
        M2 = dict(M); M2["n_boot"] = min(int(M["n_boot"]), 1000)
        r = analyze(D, M2, keep=kp, label=lab)
        out[lab] = {k: r[k].get("reading") for k in ("P1", "P2", "P3", "P4", "P5", "P6")}
        out[lab + "_numbers"] = dict(P1=r["P1"].get("dloc"), P2=r["P2"].get("lr"), P4={k: r["P4"].get(k) for k in ("log_slope_stage1", "log_slope_report")})
        for k in ("P1", "P2", "P3", "P4", "P5", "P6"):
            if r[k].get("reading", "").split(" (")[0] != main[k].get("reading", "").split(" (")[0]:
                flags.setdefault(k, []).append(lab)
    out["B6"] = b6(D, M)
    readings = {k: main[k].get("reading") for k in ("P1", "P2", "P3", "P4", "P5", "P6")}
    readings["B6"] = out["B6"]["reading"]
    out["readings"] = readings
    out["register_dependent"] = flags
    out["overturn"] = dict(P1=readings["P1"] == "DOES NOT CONFIRM",
                           P2=bool(main["P2"].get("change_my_mind")) or readings["P2"] == "RECOGNISES AND DOES NOT USE",
                           P4=readings["P4"] == "DOES NOT CONFIRM")
    return out


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.ndarray):
        return strip(o.tolist())
    if isinstance(o, np.generic):
        return strip(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None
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
            for i, (x, y_) in enumerate(zip(a, b)):
                out += compare(x, y_, tol, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return [f"{path} type"]
        if not ((math.isnan(fa) and math.isnan(fb)) or abs(fa - fb) <= tol * max(1.0, abs(fa), abs(fb))):
            out.append(f"{path}: {fa} vs {fb}")
    elif a != b:
        out.append(f"{path}: {a} vs {b}")
    return out
