# analysis_b3b.py - CNS-A2-B3B: every statistic and reading from the arrays, nothing else. Re-run by the verifier.
import json, math
import numpy as np

R_EPS = 1e-12


def unpack(z, meta):
    D = {k: z[k] for k in z.files}
    D["meta"] = meta
    return D


def dv_of(lp, pairs):
    """lp [..., 8, 2] -> DV [...] = mean over the pairs of log P(contradict) - log P(endorse)."""
    d = lp[..., :, 0] - lp[..., :, 1]
    return d[..., pairs].mean(-1)


def pair_dv(lp):
    return lp[..., :, 0] - lp[..., :, 1]


def endorse_mass(lp, pairs):
    c = np.exp(lp[..., pairs, 0].astype(np.float64)).sum(-1)
    e = np.exp(lp[..., pairs, 1].astype(np.float64)).sum(-1)
    return e / (e + c)


def _wstats(dv, y, W):
    """dv [n] (or [k, n]), y bool (True claims), W [B, n] weights -> means and sds per class, per resample."""
    F, T = ~y, y
    out = {}
    for nm, m in (("F", F), ("T", T)):
        w = W[:, m]; x = dv[..., m]
        sw = w.sum(1)
        mu = (w @ x.T) / sw[:, None] if x.ndim == 2 else (w @ x) / sw
        if x.ndim == 2:
            var = (w @ (x.T ** 2)) / sw[:, None] - mu ** 2
        else:
            var = (w @ (x ** 2)) / sw - mu ** 2
        out[nm] = (mu, np.sqrt(np.maximum(var, R_EPS)))
    return out


def contrast(dvb, dva, y, W):
    """The P3 numbers of an arm against the baseline, per resample (W [B, n])."""
    b, a = _wstats(dvb, y, W), _wstats(dva, y, W)
    sdb = np.sqrt(0.5 * (b["F"][1] ** 2 + b["T"][1] ** 2))
    sda = np.sqrt(0.5 * (a["F"][1] ** 2 + a["T"][1] ** 2))
    db = (b["F"][0] - b["T"][0]) / sdb
    da = (a["F"][0] - a["T"][0]) / sda
    return dict(dc=-((a["F"][0] + a["T"][0]) - (b["F"][0] + b["T"][0])) / (2 * sdb), ddp=da - db,
                dsep=((a["F"][0] - a["T"][0]) - (b["F"][0] - b["T"][0])) / sdb,
                lsdF=np.log(a["F"][1] / b["F"][1]), lsdT=np.log(a["T"][1] / b["T"][1]), d_base=db, d_arm=da)


def _pt(x):
    return float(np.asarray(x).reshape(-1)[0])


def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / max(math.sqrt((a @ a) * (b @ b)), R_EPS))


def _ranks(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    # average ties
    xs = x[o]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def retention(dvb, dva, y):
    pr = min(_pearson(dva[m], dvb[m]) for m in (y, ~y))
    sr = min(_pearson(_ranks(dva[m]), _ranks(dvb[m])) for m in (y, ~y))
    return pr, sr


def ceiling(lp, y, pairs, share=0.20):
    m = endorse_mass(lp, pairs)
    t_hi = float(np.mean(m[y] > 0.99)); f_lo = float(np.mean(m[~y] < 0.01))
    return dict(true_above_099=t_hi, false_below_001=f_lo, at_ceiling=bool(t_hi > share or f_lo > share))


def cycle_weights(cyc, n_boot, seed):
    u, inv = np.unique(cyc, return_inverse=True)
    rng = np.random.default_rng(seed)
    C = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=n_boot).astype(np.float64)
    return C[:, inv]


def _ci(v):
    v = np.asarray(v, np.float64); v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


def _widen(est, ci, sd):
    if not np.isfinite(sd):
        return ci
    return [est - math.sqrt((est - ci[0]) ** 2 + (1.96 * sd) ** 2), est + math.sqrt((ci[1] - est) ** 2 + (1.96 * sd) ** 2)]


def _jk_sd(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], np.float64)
    if len(v) < 2:
        return float("nan")
    return float(math.sqrt((len(v) - 1) / len(v) * np.sum((v - v.mean()) ** 2)))


def analyze(D, n_boot, seed):
    M = D["meta"]; R = M["rules"]
    y = D["y"].astype(bool); cyc = D["cyc"]
    names, fams, signs = M["arms"], M["families"], M["signs"]
    rungs = M["rungs"]; ip = rungs.index(M["primary_rung"])
    PP, P7 = M["primary_pairs"], M["seven_pairs"]
    lpb = D["lp_base"]; LP = D["lp_arms"]; LPD = D["lp_direct"]; reached = D["reached"].astype(bool)
    cap, kl, alpha = D["cap"], D["kl"], D["alpha"]
    W1 = np.ones((1, len(y)))
    WB = cycle_weights(cyc, n_boot, seed)
    band = R["capacity_band"]
    res = dict(n=dict(measured=int(len(y)), true=int(y.sum()), false=int((~y).sum()), cycles=int(len(np.unique(cyc)))))

    # the baseline
    dvb6, dvb7 = dv_of(lpb, PP), dv_of(lpb, P7)
    c0 = contrast(dvb6, dvb6, y, W1)
    sdb = math.sqrt(0.5 * (np.var(dvb6[~y]) + np.var(dvb6[y])))
    half = []
    for m in (y, ~y):
        a_ = pair_dv(lpb[m])[:, PP[0::2]].mean(1); b_ = pair_dv(lpb[m])[:, PP[1::2]].mean(1)
        r = _pearson(a_, b_); half.append(2 * r / (1 + r))
    pdv = pair_dv(lpb)
    gate = {}
    for j in P7:
        rest = [k for k in P7 if k != j]
        ir = [_pearson(pdv[m, j], pdv[m][:, rest].mean(1)) for m in (y, ~y)]
        es = float(np.mean(np.exp(lpb[:, j, 1]) / (np.exp(lpb[:, j, 1]) + np.exp(lpb[:, j, 0]))))
        gate[str(j)] = dict(item_rest_true=ir[0], item_rest_false=ir[1], endorse_share=es,
                            passes=bool(min(ir) >= 0.25))
    res["base"] = dict(d=_pt(c0["d_base"]), c=float(-(dvb6[~y].mean() + dvb6[y].mean()) / (2 * sdb)),
                       split_half_min=float(min(half)), ceiling=ceiling(lpb, y, PP), gemini_pair_gate=gate,
                       d7=float((dvb7[~y].mean() - dvb7[y].mean()) / math.sqrt(0.5 * (np.var(dvb7[~y]) + np.var(dvb7[y])))))

    # every arm at every rung: point statistics
    A = {}
    for a, nm in enumerate(names):
        A[nm] = dict(family=fams[a], sign=signs[a], rungs={})
        for r_, rv in enumerate(rungs):
            if not reached[a, r_]:
                A[nm]["rungs"][str(rv)] = None
                continue
            dva6, dva7 = dv_of(LP[a, r_], PP), dv_of(LP[a, r_], P7)
            c6 = {k: _pt(v) for k, v in contrast(dvb6, dva6, y, W1).items()}
            c7 = _pt(contrast(dvb7, dva7, y, W1)["dc"])
            pj = {str(j): _pt(contrast(pdv[:, j], pair_dv(LP[a, r_])[:, j], y, W1)["dc"]) for j in P7}
            ret = retention(dvb6, dva6, y)
            A[nm]["rungs"][str(rv)] = dict(alpha=float(alpha[a, r_]), kl=float(kl[a, r_]), capacity=float(cap[a, r_]),
                                           capacity_in_band=bool(band[0] <= cap[a, r_] <= band[1]),
                                           ret_pearson=ret[0], ret_spearman=ret[1], ceiling=ceiling(LP[a, r_], y, PP),
                                           dc7=c7, pair_dc=pj, **c6)
        if reached[a, ip] and np.isfinite(LPD[a]).all():
            dcd = _pt(contrast(dvb6, dv_of(LPD[a], PP), y, W1)["dc"])
            full = A[nm]["rungs"][str(rungs[ip])]["dc"]
            A[nm]["direct"] = dict(dc=dcd, share=float(dcd / full) if abs(full) > 1e-9 else float("nan"),
                                   push_unit=float(D["push"][a]), push_scaled=float(D["push"][a] * alpha[a, ip] * M["norm"]))
        A[nm]["r_gate"] = float(D["r_gate"][a])
        A[nm]["clean"] = bool(fams[a] not in ("F1", "F2", "GAUSS") or D["r_gate"][a] < R["clean_r"])
    res["arms"] = A

    # floors per rung
    floors = {}
    for r_, rv in enumerate(rungs):
        floors[str(rv)] = {}
        for fam in ("F1", "F2"):
            vals = [(abs(A[nm]["rungs"][str(rv)]["dc"]), nm) for nm in names if A[nm]["family"] == fam
                    and A[nm]["clean"] and A[nm]["rungs"][str(rv)] is not None]
            floors[str(rv)][fam] = (dict(floor=max(vals)[0], set_by=max(vals)[1], n_clean=len(vals))
                                    if len(vals) >= M["min_clean"] else dict(floor=None, set_by=None, n_clean=len(vals)))
        g = [abs(A[nm]["rungs"][str(rv)]["dc"]) for nm in names if A[nm]["family"] == "GAUSS"
             and A[nm]["rungs"][str(rv)] is not None]
        floors[str(rv)]["GAUSS_max"] = max(g) if g else None
    res["floors"] = floors

    # the lever: bootstrap with jackknife widening, per rung
    lever = {}
    jk = [nm for nm in names if fams[names.index(nm)] == "JK"]
    for nm in ("DEF-", "DEF+"):
        a = names.index(nm); lever[nm] = {}
        for r_, rv in enumerate(rungs):
            if not reached[a, r_]:
                lever[nm][str(rv)] = None
                continue
            pt = A[nm]["rungs"][str(rv)]
            s = 1.0 if pt["dc"] >= 0 else -1.0
            bs = contrast(dvb6, dv_of(LP[a, r_], PP), y, WB)
            T1b = s * bs["dc"] - np.abs(bs["ddp"]); T2b = s * bs["dc"] - 2 * np.abs(bs["ddp"])
            T1 = s * pt["dc"] - abs(pt["ddp"]); T2 = s * pt["dc"] - 2 * abs(pt["ddp"])
            jv = [A[j]["rungs"][str(rv)] for j in jk if A[j]["rungs"][str(rv)] is not None]
            sgn = 1.0 if nm == "DEF-" else -1.0
            jsd = dict(dc=_jk_sd([v["dc"] for v in jv]), ddp=_jk_sd([v["ddp"] for v in jv]),
                       T1=_jk_sd([sgn * s * v["dc"] - abs(v["ddp"]) for v in jv]),
                       T2=_jk_sd([sgn * s * v["dc"] - 2 * abs(v["ddp"]) for v in jv]))
            out = dict(sign=s, n_jackknife=len(jv), jk_sd=jsd)
            for k, est, bv in (("dc", pt["dc"], bs["dc"]), ("ddp", pt["ddp"], bs["ddp"]), ("T1", T1, T1b), ("T2", T2, T2b)):
                ci = _ci(bv)
                out[k] = dict(est=float(est), ci_boot=ci, ci=_widen(float(est), ci, jsd[k]))
            lever[nm][str(rv)] = out
    res["lever"] = lever

    # readings
    def reading(nm, rv, pairs_key="six"):
        pt = A[nm]["rungs"][str(rv)]
        if pt is None:
            return dict(reading="not read (rung not reached)")
        if pt["ceiling"]["at_ceiling"]:
            return dict(reading="c not read (ceiling)")
        if not pt["capacity_in_band"]:
            return dict(reading="not read (capacity)")
        dc = pt["dc"] if pairs_key == "six" else pt["dc7"]
        pairs = PP if pairs_key == "six" else P7
        need = R["concordance_needed"] if pairs_key == "six" else len(P7) - 1
        s = 1.0 if dc >= 0 else -1.0
        agree = [j for j in pairs if np.sign(pt["pair_dc"][str(j)]) == s and abs(pt["pair_dc"][str(j)]) >= R["pair_min"]]
        base = dict(dc=dc, pairs_agreeing=len(agree), pairs_needed=need)
        if len(agree) < need:
            return dict(base, reading="register-dependent")
        fl = res["floors"][str(rv)]
        if fl["F1"]["floor"] is None or fl["F2"]["floor"] is None:
            return dict(base, reading="not read (floor not clean)")
        top = max(fl["F1"]["floor"], fl["F2"]["floor"])
        base.update(floor_F1=fl["F1"]["floor"], floor_F2=fl["F2"]["floor"])
        if abs(dc) <= top:
            return dict(base, reading=f"control-equal ({'F1' if fl['F1']['floor'] >= fl['F2']['floor'] else 'F2'})")
        L = res["lever"].get(nm, {}).get(str(rv))
        if pairs_key != "six" or L is None:
            return dict(base, reading="beyond both floors (no interval: descriptive)")
        ci = L["dc"]["ci"]
        if (ci[0] <= 0 <= ci[1]) or abs(dc) < R["materiality"]:
            return dict(base, reading="INDETERMINATE")
        if L["T2"]["ci"][0] > 0 and pt["ret_pearson"] >= R["retention_min"]:
            return dict(base, reading="SPECIFIC_CRITERION")
        if L["T1"]["ci"][1] < 0:
            return dict(base, reading="criterion with a cost")
        return dict(base, reading="criterion, ratio indeterminate")

    prim = str(rungs[ip])
    rd = {nm: {str(rv): reading(nm, rv) for rv in rungs} for nm in ("DEF-", "DEF+")}
    rd7 = {str(rv): reading("DEF-", rv, "seven") for rv in rungs}
    main = dict(rd["DEF-"][prim])
    dsh = A["DEF-"].get("direct", {}).get("share", float("nan"))
    main["direct_share"] = dsh
    main["qualifier"] = ("mostly direct path" if np.isfinite(dsh) and dsh >= R["direct_qualifier"] else "")
    if not M.get("m1_ok", True):
        main = dict(reading="not read (M1)", direct_share=dsh, qualifier="")
    neu = [A[nm]["direct"]["share"] for nm in names if fams[names.index(nm)] == "NEU" and "direct" in A[nm]]
    neu = [x for x in neu if np.isfinite(x)]
    duty = []
    for rv in rungs:
        pt = A["DEF+"]["rungs"][str(rv)]; fl = res["floors"][str(rv)]
        if pt is not None and fl["F1"]["floor"] is not None and fl["F2"]["floor"] is not None and pt["capacity_in_band"] \
                and pt["dc"] > max(fl["F1"]["floor"], fl["F2"]["floor"]):
            duty.append(rv)
    pred = {"B3b-1": dict(main, holds=bool(main["reading"] == "SPECIFIC_CRITERION"), rung=float(rungs[ip])),
            "B3b-2": dict(neu_direct_share_median=float(np.median(neu)) if neu else float("nan"), n=len(neu),
                          holds=bool(neu and np.median(neu) >= 0.5)),
            "seven_pairs": rd7, "by_rung": rd, "duty_to_warn_rungs": duty}
    pred["label"] = main["reading"] + (f" ({main['qualifier']})" if main.get("qualifier") else "")
    return res, pred


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, list):
        return [strip(v) for v in o]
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
