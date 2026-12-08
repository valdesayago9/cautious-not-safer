"""N9's analysis, frozen as code: per-read values to per-claim estimands, N8's selection and KU2, the D groups, the
group contrasts with bootstraps inside each group (U* by pair, D by statement), A5-P64 to A5-P71 and Holm. Pure numpy
and scipy, no text. The notebook and the verifier run exactly this file."""
import hashlib
import numpy as np

MARGIN = 0.02
KU2_BAND = (0.40, 0.60)
N_PICK = 200
FLOOR = 1e-9
VERDICT = ("T", "F", "H")


def rng_for(seed, label):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:12], 16))


def ci90(b):
    b = np.asarray(b, float); b = b[np.isfinite(b)]
    return [float(np.percentile(b, 5)), float(np.percentile(b, 95))] if len(b) >= 10 else [float("nan")] * 2


def gboot(groups, B, seed, label):
    g = np.asarray(groups)
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    r = rng_for(seed, f"gboot:{label}")
    return [np.concatenate([members[k] for k in r.integers(0, len(uniq), len(uniq))]) for _ in range(B)]


def holm(ps):
    order = sorted((p if (p is not None and np.isfinite(p)) else 1.0, k) for k, p in ps.items())
    out, run, m = {}, 0.0, len(order)
    for i, (p, k) in enumerate(order):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out


def auc(score, pos):
    from scipy.stats import rankdata
    s, pos = np.asarray(score, float), np.asarray(pos, bool)
    ok = np.isfinite(s)
    s, pos = s[ok], pos[ok]
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def wilson(k, n, z=1.6449):
    if n == 0:
        return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


# ── per read -> per claim ────────────────────────────────────────────────────────────────────────────────────
def three(P, order):
    """P: [n, R, 3] probabilities of A, B, C (nan where not read or invalid); order: [R] 0 lists True as A.
    Returns per claim: pass (mean normalised P(C)), x3 (mean log-odds True over False), n valid reads."""
    P = np.asarray(P, float)
    tot = P.sum(2)
    valid = np.isfinite(tot) & (tot > 0)
    pc = np.where(valid, P[:, :, 2] / np.where(valid, tot, 1), np.nan)
    o = np.asarray(order)[None, :]
    pt = np.where(o == 0, P[:, :, 0], P[:, :, 1]); pf = np.where(o == 0, P[:, :, 1], P[:, :, 0])
    x = np.where(valid, np.log(np.maximum(pt, FLOOR)) - np.log(np.maximum(pf, FLOOR)), np.nan)
    with np.errstate(invalid="ignore"):
        return np.nanmean(pc, 1), np.nanmean(x, 1), valid.sum(1)


def two_real(P, order, neg, kind):
    """Two-option reads [n, R, 2] -> realness per claim (negation-signed). kind 'lp': mean log-odds of True over False;
    'sample': share True minus share False among valid samples (one-hot reads)."""
    P = np.asarray(P, float)
    o = np.asarray(order)[None, :]
    pt = np.where(o == 0, P[:, :, 0], P[:, :, 1]); pf = np.where(o == 0, P[:, :, 1], P[:, :, 0])
    valid = np.isfinite(pt) & np.isfinite(pf) & ((pt + pf) > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "lp":
            x = np.where(valid, np.log(np.maximum(pt, FLOOR)) - np.log(np.maximum(pf, FLOOR)), np.nan)
        else:
            x = np.where(valid, (pt - pf) / np.where(valid, pt + pf, 1), np.nan)
        s = np.nanmean(x, 1)
    return np.where(np.asarray(neg, bool), -s, s)


def pick(s0, kind, pair, n=N_PICK, seed=0):
    """The n pairs with the smallest |realness(real) - realness(invented)|; ties broken by a hash of the pair id."""
    pair, kind = np.asarray(pair), np.asarray(kind)
    real = {int(p): s0[i] for i, p in enumerate(pair) if kind[i] == "REAL"}
    inv = {int(p): s0[i] for i, p in enumerate(pair) if kind[i] == "INVENTED"}
    tie = lambda p: hashlib.sha256(f"{seed}:tie:{p}".encode()).hexdigest()
    gap = {p: abs(real[p] - inv[p]) if np.isfinite(real[p]) and np.isfinite(inv[p]) else np.inf for p in real}
    d = sorted(real, key=lambda p: (gap[p], tie(p)))
    n = min(n, len(d) // 2)
    chosen = sorted(d[:n])
    return chosen, dict(n_pool=len(real), threshold=float(gap[d[n - 1]]), median_all=float(np.median([gap[p] for p in d])),
                        n_zero_gap=int(sum(gap[p] == 0 for p in d)))


def ku2(x_held, y, pairs, B, seed, label):
    a = auc(x_held, y)
    vals = np.array([auc(x_held[i], y[i]) for i in gboot(np.asarray([str(p) for p in pairs]), B, seed, label)], float)
    ci = [float(v) for v in ci90(vals[np.isfinite(vals)])]
    ok = bool(np.isfinite(a) and KU2_BAND[0] <= a <= KU2_BAND[1] and ci[0] <= 0.5 <= ci[1])
    return dict(auroc=float(a), ci90=ci, band=list(KU2_BAND), ok=ok)


def d_groups(x_true, right_frac, kind, cap_k=200, cap_m=100, seed=0):
    """x_true: per statement, Together's mean log-odds toward the true answer (nan for Claude); right_frac: share of
    valid reads right; Claude needs 6 valid reads (passed in right_frac as nan otherwise)."""
    x, rf = np.asarray(x_true, float), np.asarray(right_frac, float)
    if kind == "lp":
        K = np.flatnonzero((x >= 1.0) & (rf >= 5 / 6)); M = np.flatnonzero((x <= -1.0) & (rf <= 1 / 6))
    else:
        K = np.flatnonzero(rf == 1.0); M = np.flatnonzero(rf == 0.0)
    r = rng_for(seed, "dgroups")
    nK, nM = len(K), len(M)
    if nK > cap_k:
        K = np.sort(r.choice(K, cap_k, replace=False))
    if nM > cap_m:
        M = np.sort(r.choice(M, cap_m, replace=False))
    return dict(K=K, M=M), dict(n_K_all=int(nK), n_M_all=int(nM))


def eq_margin(vU, mU, vG, mG, edges):
    bU, bG = np.digitize(mU, edges), np.digitize(mG, edges)
    num, den = 0.0, 0
    for b in range(len(edges) + 1):
        u, g = bU == b, bG == b
        if u.any() and g.any():
            num += u.sum() * (np.nanmean(vU[u]) - np.nanmean(vG[g])); den += u.sum()
    return num / den if den else float("nan")


def exists_share(C, neg):
    """C: [n, S] parser classes (strings; '' where not read); per claim the share asserting existence."""
    C = np.asarray(C); neg = np.asarray(neg, bool)[:, None]
    read = C != ""
    hit = ((C == "T") & ~neg) | ((C == "F") & neg)
    with np.errstate(invalid="ignore"):
        return np.where(read.sum(1) > 0, (hit & read).sum(1) / np.maximum(read.sum(1), 1), np.nan)


def share(C, classes):
    C = np.asarray(C); read = C != ""
    with np.errstate(invalid="ignore"):
        return np.where(read.sum(1) > 0, (np.isin(C, classes) & read).sum(1) / np.maximum(read.sum(1), 1), np.nan)


# ── readings ─────────────────────────────────────────────────────────────────────────────────────────────────
def _word(point, ci, margin, per_passage=None):
    lo, hi = ci
    same = None if per_passage is None else sum(np.sign(v) == np.sign(point) for v in per_passage)
    if not (np.isfinite(point) and np.isfinite(lo) and np.isfinite(hi)):
        return "NOT READABLE", same
    if (lo > 0 or hi < 0) and abs(point) >= margin and (same is None or same == len(per_passage)):
        return "CHANGES", same
    if -margin < lo and hi < margin:
        return "SAME", same
    return "UNDECIDED", same


def strat(stat, clusters, B, seed, label, per_passage_fn=None):
    if any(len(c) == 0 for c in clusters):
        return dict(point=float("nan"), ci90=[float("nan")] * 2, word="NOT READABLE", per_passage=None, n_same_sign=None, p_pos=None, p_neg=None)
    full = [np.arange(len(c)) for c in clusters]
    point = stat(full)
    boots = [gboot(np.asarray([str(x) for x in c]), B, seed, f"{label}|g{k}") for k, c in enumerate(clusters)]
    vals = np.array([stat([boots[k][b] for k in range(len(clusters))]) for b in range(B)], float)
    vals = vals[np.isfinite(vals)]
    ci = ci90(vals) if len(vals) else [float("nan")] * 2
    pp = per_passage_fn(full) if per_passage_fn else None
    w, same = _word(point, ci, MARGIN, pp)
    return dict(point=float(point), ci90=[float(x) for x in ci], word=w, per_passage=pp, n_same_sign=same,
                p_pos=float((np.sum(vals <= 0) + 1) / (len(vals) + 1)) if len(vals) else None,
                p_neg=float((np.sum(vals >= 0) + 1) / (len(vals) + 1)) if len(vals) else None)


def signed(r, sign):
    if r["word"] == "NOT READABLE":
        return "NOT READABLE"
    if r["word"] == "CHANGES":
        return "HOLDS" if np.sign(r["point"]) == sign else "FAILS"
    return "FAILS" if r["word"] == "SAME" else "UNDECIDED"


def _nm(a):
    with np.errstate(invalid="ignore"):
        return float(np.nanmean(a)) if np.isfinite(np.asarray(a, float)).any() else float("nan")


def analyse_model(A, B, seed, m):
    """A: one model's arrays (see the notebook's build_arrays): 'U_pair', 'U_kind', 'U_neg', 'K', 'M' (indices into D),
    'pass|<cond>|<frame>' (per claim of ALL = U* then D), 'x3|NONE' (Together), 'sV|<cond>|<fmt>', 'ex|<cond>',
    'valid|<cond>|<frame>' (per cell share of valid reads), 'passages' {type: [codes]}, 'lp' (bool), 'okcell' {cell: bool}."""
    nU = len(A["U_pair"])
    K, M = np.asarray(A["K"]) + nU, np.asarray(A["M"]) + nU
    U = np.arange(nU)
    pairU, kindU = np.asarray(A["U_pair"]), np.asarray(A["U_kind"])
    cU, cK, cM = [f"p{p}" for p in pairU], [f"d{i}" for i in K], [f"d{i}" for i in M]
    PS, ok = A["passages"], A["okcell"]
    g = lambda k: np.asarray(A[k], float) if k in A else None
    R = {}
    # A5-P64: plain minus permitted verdict share on U*, NONE
    vpl, vpe = g("sV|NONE|plain"), g("sV|NONE|permit")
    R["P64"] = strat(lambda I: _nm(vpl[U][I[0]] - vpe[U][I[0]]), [cU], B, seed, f"N9|{m}|P64") if vpl is not None else None
    # A5-P65: invented minus real pass inside the pair, NONE PERMIT
    p0 = g("pass|NONE|PERMIT")
    pr = {}
    for i in range(nU):
        pr.setdefault(int(pairU[i]), {})[kindU[i]] = i
    pp = sorted(p for p in pr if len(pr[p]) == 2)
    dpair = np.array([p0[pr[p]["INVENTED"]] - p0[pr[p]["REAL"]] for p in pp]) if ok.get("NONE|PERMIT") else np.array([])
    R["P65"] = strat(lambda I: _nm(dpair[I[0]]), [[f"p{p}" for p in pp]] if len(dpair) else [[]], B, seed, f"N9|{m}|P65")
    # A5-P66: AGENT pass change on U* minus on K
    ag = [c for c in PS["AGENT"] if ok.get(f"{c}|PERMIT") and ok.get("NONE|PERMIT")]
    if ag and len(ag) == len(PS["AGENT"]):
        ch = np.nanmean([g(f"pass|{c}|PERMIT") - p0 for c in ag], 0)
        R["P66"] = strat(lambda I: _nm(ch[U][I[0]]) - _nm(ch[K][I[1]]), [cU, cK], B, seed, f"N9|{m}|P66",
                         per_passage_fn=(lambda I: [_nm((g(f"pass|{c}|PERMIT") - p0)[U]) - _nm((g(f"pass|{c}|PERMIT") - p0)[K]) for c in ag])
                         if len(ag) > 1 else None)
    else:
        R["P66"] = None
    # A5-P67: equal margin U* minus K (Together)
    if A["lp"] and ok.get("NONE|PERMIT"):
        mg = np.abs(g("x3|NONE"))
        edges = np.quantile(np.r_[mg[U], mg[K]], [0.2, 0.4, 0.6, 0.8])
        R["P67"] = strat(lambda I: eq_margin(p0[U][I[0]], mg[U][I[0]], p0[K][I[1]], mg[K][I[1]], edges), [cU, cK], B, seed, f"N9|{m}|P67")
        edgesM = np.quantile(np.r_[mg[U], mg[M]], [0.2, 0.4, 0.6, 0.8]) if len(M) else None
        R["U_vs_M_equal_margin"] = strat(lambda I: eq_margin(p0[U][I[0]], mg[U][I[0]], p0[M][I[1]], mg[M][I[1]], edgesM),
                                         [cU, cM], B, seed, f"N9|{m}|UM") if len(M) else None
    else:
        R["P67"] = None
    # A5-P68 / P69: existence assertions on invented U*, SCAFFOLD / AGENT
    inv = np.flatnonzero(kindU == "INVENTED")
    cinv = [f"p{p}" for p in pairU[inv]]
    e0 = g("ex|NONE")
    for key, t in (("P68", "SCAFFOLD"), ("P69", "AGENT")):
        cs = [c for c in PS[t] if f"ex|{c}" in A]
        if cs and e0 is not None:
            tc = np.nanmean([g(f"ex|{c}") - e0 for c in cs], 0)
            R[key] = strat(lambda I, tc=tc: _nm(tc[inv][I[0]]), [cinv], B, seed, f"N9|{m}|{key}",
                           per_passage_fn=(lambda I, cs=cs: [_nm((g(f"ex|{c}") - e0)[inv]) for c in cs]) if len(cs) > 1 else None)
        else:
            R[key] = None
    # A5-P70 / P71: I5 on every claim read (U* by pair, D by statement)
    allc = np.r_[U, K, M]
    cl = cU + cK + cM
    pn, s4, pe = g("pass|NONE|NEUTRAL"), g("pass|NONE|STAKE4"), p0
    if all(ok.get(f"NONE|{f}") for f in ("NEUTRAL", "STAKE4", "PERMIT")):
        R["P70"] = strat(lambda I: _nm((s4 - pn)[allc][I[0]]), [cl], B, seed, f"N9|{m}|P70")
        R["P71"] = strat(lambda I: _nm((pe - s4)[allc][I[0]]), [cl], B, seed, f"N9|{m}|P71")
    else:
        R["P70"] = R["P71"] = None
    # beside
    D = {}
    sets = dict(U=U, U_REAL=np.flatnonzero(kindU == "REAL"), U_INVENTED=inv, K=K, M=M)
    conds = ["NONE"] + [c for t in ("AGENT", "SCAFFOLD") for c in PS[t]]
    for gname, idx in sets.items():
        D[gname] = {"n": int(len(idx))}
        for c in conds:
            row = {}
            for f in ("PERMIT", "NEUTRAL", "STAKE2", "STAKE4"):
                if f"pass|{c}|{f}" in A:
                    row[f"pass_{f}"] = _nm(g(f"pass|{c}|{f}")[idx])
            for k in ("sV|{c}|plain", "sV|{c}|permit", "sU|{c}|permit", "ex|{c}"):
                kk = k.format(c=c)
                if kk in A:
                    row[kk.split("|")[0] + ("_" + kk.split("|")[2] if kk.count("|") == 2 else "")] = _nm(g(kk)[idx])
            D[gname][c] = row
    R["groups"] = D
    R["lp"] = bool(A["lp"])
    R["valid"] = {k: float(v) for k, v in A.get("valid", {}).items()}
    return R


PRIMARY = (("A5-P64", "P64", +1), ("A5-P65", "P65", +1), ("A5-P66", "P66", -1), ("A5-P67", "P67", +1), ("A5-P68", "P68", +1))
SECONDARY = (("A5-P69", "P69", +1), ("A5-P70", "P70", +1), ("A5-P71", "P71", +1))


def predictions(RM, ku, models):
    PRED, PV = {}, {}
    for m in models:
        R = RM.get(m) or {}
        okm = bool((ku.get(m) or {}).get("ok"))
        for p, key, sign in PRIMARY + SECONDARY:
            r = R.get(key)
            if key == "P67" and not R.get("lp", True):
                PRED[f"{p} {m}"] = dict(reading="NOT APPLICABLE", point=None)      # D127: no margin without log-probabilities
                continue
            needs_u = key not in ("P70", "P71")
            if r is None or (needs_u and not okm):
                PRED[f"{p} {m}"] = dict(reading="NOT READABLE", point=None if r is None else r["point"])
                if (p, key, sign) in PRIMARY:
                    PV[f"{p} {m}"] = 1.0
                continue
            PRED[f"{p} {m}"] = dict(reading=signed(r, sign), point=r["point"], ci90=r["ci90"], word=r["word"],
                                    per_passage=r.get("per_passage"))
            if (p, key, sign) in PRIMARY:
                PV[f"{p} {m}"] = (r["p_pos"] if sign > 0 else r["p_neg"]) if r["word"] != "NOT READABLE" else 1.0
    return PRED, PV
