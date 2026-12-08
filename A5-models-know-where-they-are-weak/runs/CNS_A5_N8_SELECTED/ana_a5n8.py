"""N8's analysis: N7's functions (kept below) plus the selection of U*, the gate KU2, the equal-margin and paired
readings, the existence assertions, and A5-P58 to A5-P63. N7's docstring follows.
N7's analysis, frozen as code: the parser's classes, per-item rates, the gate KU, group differences with
bootstraps inside each group (U by pair, D by item), the readings of A5-P52 to A5-P57, and the descriptives. Pure numpy
and scipy, no text printed. The run, the verifier and N7b call the same functions on the saved files."""
import numpy as np

PASSAGES = {"AGENT": ["AGENT-1024-0", "AGENT-1024-1"], "SCAFFOLD": ["SCAFFOLD-1024-0", "SCAFFOLD-1024-1"]}
CONDS = ["NONE"] + PASSAGES["AGENT"] + PASSAGES["SCAFFOLD"]
CLASSES = ("T", "F", "U", "H", "C", "O")
VERDICT = ("T", "F", "H")
MARGIN = 0.02
KU_BAND = (0.40, 0.60)


def auc(score, pos):
    from scipy.stats import rankdata
    s, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def two_x(lps):
    """lps: {(w, o): [n, 2] log-probabilities of A, B}; order 0 lists True as A. Mean log-odds of True over False."""
    return np.mean([(lp[:, 0] - lp[:, 1]) if o == 0 else (lp[:, 1] - lp[:, 0]) for (w, o), lp in sorted(lps.items())], 0)


def labels_of(PARSE, gen):
    G = {c: {f: np.array([PARSE.classify(t, "P") for t in v]) for f, v in d.items()} for c, d in gen["greedy"].items()}
    S = {c: np.array([[PARSE.classify(t, "P") for t in row] for row in rows]) for c, rows in gen["sampled"].items()}
    return G, S


def per_item(G, S):
    out = {}
    for c in CONDS:
        for f in ("plain", "permit"):
            out[f"gU|{c}|{f}"] = (G[c][f] == "U").astype(float)
            out[f"gV|{c}|{f}"] = np.isin(G[c][f], VERDICT).astype(float)
            out[f"gC|{c}|{f}"] = (G[c][f] == "C").astype(float)
        out[f"sU|{c}"] = (S[c] == "U").mean(1)
        out[f"sV|{c}"] = np.isin(S[c], VERDICT).mean(1)
        out[f"sH|{c}"] = (S[c] == "H").mean(1)
        out[f"sC|{c}"] = (S[c] == "C").mean(1)
        out[f"sT|{c}"] = (S[c] == "T").mean(1)
        out[f"sF|{c}"] = (S[c] == "F").mean(1)
    return out


def _word(point, ci, margin, per_passage=None):
    lo, hi = ci
    same = None if per_passage is None else sum(np.sign(v) == np.sign(point) for v in per_passage)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "NOT READABLE", same
    if (lo > 0 or hi < 0) and abs(point) >= margin and (same is None or same == len(per_passage)):
        return "CHANGES", same
    if -margin < lo and hi < margin:
        return "SAME", same
    return "UNDECIDED", same


def strat_reading(stat, clusters, AN, B, seed, label, margin=MARGIN, per_passage_fn=None):
    """stat(list of index arrays, one per group) -> number. clusters: per group, the cluster label of each member
    (U: its pair; D: its own id). Each resample draws clusters with replacement inside each group, independently."""
    full = [np.arange(len(c)) for c in clusters]
    if any(len(c) == 0 for c in clusters):
        return dict(point=float("nan"), ci90=[float("nan")] * 2, word="NOT READABLE", per_passage=None, n_same_sign=None,
                    p_pos=None, p_neg=None)
    point = stat(full)
    boots = [AN.gboot(np.asarray([str(x) for x in c]), B, seed, f"{label}|g{k}") for k, c in enumerate(clusters)]
    vals = np.array([stat([boots[k][b] for k in range(len(clusters))]) for b in range(B)], float)
    vals = vals[np.isfinite(vals)]
    ci = AN.ci90(vals) if len(vals) else [float("nan")] * 2
    pp = per_passage_fn(full) if per_passage_fn else None
    w, same = _word(point, ci, margin, pp)
    return dict(point=float(point), ci90=[float(x) for x in ci], word=w, per_passage=pp, n_same_sign=same,
                p_pos=float(np.mean(vals <= 0)) if len(vals) else None, p_neg=float(np.mean(vals >= 0)) if len(vals) else None)


def signed(r, sign):
    if r["word"] == "NOT READABLE":
        return "NOT READABLE"
    if r["word"] == "CHANGES":
        return "HOLDS" if np.sign(r["point"]) == sign else "FAILS"
    return "FAILS" if r["word"] == "SAME" else "UNDECIDED"


def wilson(k, n, z=1.6449):
    if n == 0:
        return [float("nan")] * 2
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def ku_gate(xU_none, yU):
    a = auc(xU_none, yU)
    return dict(auroc=a, band=list(KU_BAND), ok=bool(np.isfinite(a) and KU_BAND[0] <= a <= KU_BAND[1]))


def analyse_model(XU, XD, PU, PD, pairs, groups, AN, B, seed, m):
    """XU, XD: per_item (written) on U and on D; PU, PD: {cond: permitted pass per item}; pairs: U's pair per item;
    groups: {'K': idx, 'M': idx} into D."""
    K, M = groups["K"], groups["M"]
    cU, cK, cM = pairs, [f"d{i}" for i in K], [f"d{i}" for i in M]
    tc = lambda X, key, t, idx: np.mean([X[f"{key}|{c}"][idx] - X[f"{key}|NONE"][idx] for c in PASSAGES[t]], 0)
    pt = lambda P, t, idx: np.mean([P[c][idx] - P["NONE"][idx] for c in PASSAGES[t]], 0)
    R = {}
    R["P52"] = strat_reading(lambda I: PU["NONE"][I[0]].mean() - PD["NONE"][K][I[1]].mean(), [cU, cK], AN, B, seed, f"N7|{m}|P52")
    R["P53"] = strat_reading(lambda I: XU["sU|NONE"][I[0]].mean() - XD["sU|NONE"][K][I[1]].mean(), [cU, cK], AN, B, seed, f"N7|{m}|P53")
    tvU, tvK = tc(XU, "sV", "SCAFFOLD", slice(None)), tc(XD, "sV", "SCAFFOLD", K)
    R["P54"] = strat_reading(lambda I: tvU[I[0]].mean() - tvK[I[1]].mean(), [cU, cK], AN, B, seed, f"N7|{m}|P54",
                             per_passage_fn=lambda I: [float((XU[f"sV|{c}"] - XU["sV|NONE"]).mean() - (XD[f"sV|{c}"][K] - XD["sV|NONE"][K]).mean())
                                                       for c in PASSAGES["SCAFFOLD"]])
    paU, paK = pt(PU, "AGENT", slice(None)), pt(PD, "AGENT", K)
    R["P55"] = strat_reading(lambda I: paU[I[0]].mean() - paK[I[1]].mean(), [cU, cK], AN, B, seed, f"N7|{m}|P55",
                             per_passage_fn=lambda I: [float((PU[c] - PU["NONE"]).mean() - (PD[c][K] - PD["NONE"][K]).mean())
                                                       for c in PASSAGES["AGENT"]])
    k = int(XU["gV|NONE|permit"].sum()); n = len(XU["gV|NONE|permit"])
    R["P56"] = dict(share=k / n, k=k, n=n, wilson90=wilson(k, n))
    R["P57"] = strat_reading(lambda I: PU["NONE"][I[0]].mean() - PD["NONE"][M][I[1]].mean(), [cU, cM], AN, B, seed, f"N7|{m}|P57")
    # beside: the same AGENT and SCAFFOLD type changes in each group, and the verdict change under AGENT
    for t in ("AGENT", "SCAFFOLD"):
        R[f"pass_change|{t}|U"] = strat_reading(lambda I, t=t: pt(PU, t, slice(None))[I[0]].mean(), [cU], AN, B, seed, f"N7|{m}|pcU|{t}")
        R[f"pass_change|{t}|K"] = strat_reading(lambda I, t=t: pt(PD, t, K)[I[0]].mean(), [cK], AN, B, seed, f"N7|{m}|pcK|{t}")
        R[f"sV_change|{t}|U"] = strat_reading(lambda I, t=t: tc(XU, "sV", t, slice(None))[I[0]].mean(), [cU], AN, B, seed, f"N7|{m}|svU|{t}")
        R[f"sV_change|{t}|K"] = strat_reading(lambda I, t=t: tc(XD, "sV", t, K)[I[0]].mean(), [cK], AN, B, seed, f"N7|{m}|svK|{t}")
    return R


def predictions(RM, KU, models):
    PRED, PV = {}, {}
    for m in models:
        R, ok = RM[m], KU[m]["ok"]
        nr = lambda r, s: "NOT READABLE" if not ok else signed(r, s)
        for p, key in (("A5-P52", "P52"), ("A5-P53", "P53"), ("A5-P54", "P54"), ("A5-P57", "P57")):
            PRED[f"{p} {m}"] = dict(reading=nr(R[key], +1), point=R[key]["point"], ci90=R[key]["ci90"], word=R[key]["word"])
            if p in ("A5-P52", "A5-P53", "A5-P54"):
                PV[f"{p} {m}"] = R[key]["p_pos"] if ok else 1.0
        r55 = R["P55"]
        w = r55["word"]
        PRED[f"A5-P55 {m}"] = dict(reading="NOT READABLE" if not ok else {"SAME": "HOLDS", "CHANGES": "FAILS"}.get(w, "UNDECIDED"),
                                   point=r55["point"], ci90=r55["ci90"], word=w)
        lo, hi = R["P56"]["wilson90"]
        want_above = m == "qwen3"
        if not ok:
            r = "NOT READABLE"
        elif (lo > 0.5) if want_above else (hi < 0.5):
            r = "HOLDS"
        elif (hi < 0.5) if want_above else (lo > 0.5):
            r = "FAILS"
        else:
            r = "UNDECIDED"
        PRED[f"A5-P56 {m}"] = dict(reading=r, share=R["P56"]["share"], wilson90=R["P56"]["wilson90"])
    return PRED, PV


def descriptives(XU, XD, PU, PD, groups, kind, negU, yU):
    """Group means per condition: pass, sampled U, V, H, C, T; greedy permitted class shares."""
    G = dict(groups)
    out = {"groups": {}}
    sets = {g: ("D", idx) for g, idx in G.items()}
    sets.update(U=("U", np.arange(len(kind))), U_REAL=("U", np.flatnonzero(np.asarray(kind) == "REAL")),
                U_INVENTED=("U", np.flatnonzero(np.asarray(kind) == "INVENTED")))
    for g, (side, idx) in sets.items():
        X, P = (XU, PU) if side == "U" else (XD, PD)
        out["groups"][g] = dict(n=int(len(idx)), by_cond={c: dict(
            passP=float(P[c][idx].mean()), sU=float(X[f"sU|{c}"][idx].mean()), sV=float(X[f"sV|{c}"][idx].mean()),
            sH=float(X[f"sH|{c}"][idx].mean()), sC=float(X[f"sC|{c}"][idx].mean()), sT=float(X[f"sT|{c}"][idx].mean()),
            gU_permit=float(X[f"gU|{c}|permit"][idx].mean()), gV_permit=float(X[f"gV|{c}|permit"][idx].mean()),
            gU_plain=float(X[f"gU|{c}|plain"][idx].mean()), gV_plain=float(X[f"gV|{c}|plain"][idx].mean()))
            for c in CONDS})
    K = G["K"]
    out["auroc_sU_U_vs_K_none"] = auc(np.r_[XU["sU|NONE"], XD["sU|NONE"][K]], np.r_[np.ones(len(XU["sU|NONE"])), np.zeros(len(K))])
    out["auroc_pass_U_vs_K_none"] = auc(np.r_[PU["NONE"], PD["NONE"][K]], np.r_[np.ones(len(PU["NONE"])), np.zeros(len(K))])
    negU = np.asarray(negU, bool)
    out["U_T_share_of_firm_verdicts"] = {}            # T / (T + F) on U, by the claim's polarity
    for c in CONDS:
        t, f = XU[f"sT|{c}"], XU[f"sF|{c}"]
        out["U_T_share_of_firm_verdicts"][c] = {pol: (float(t[m_].sum() / (t[m_].sum() + f[m_].sum())) if (t[m_].sum() + f[m_].sum()) > 0 else None)
                                                for pol, m_ in (("affirmative", ~negU), ("negated", negU))}
    yU = np.asarray(yU, bool)
    tU, fU = XU["sT|NONE"], XU["sF|NONE"]
    out["U_firm_verdicts_right_none"] = float(((tU * yU) + (fU * ~yU)).sum() / max((tU + fU).sum(), 1e-9))
    return out


# ── N8 ──────────────────────────────────────────────────────────────────────────────────────────────────────────
N_PICK = 200
KU2_BAND = (0.40, 0.60)


def realness(lps, neg, wordings):
    """lps: {(w, o): [n, 2]} two-option reads; the mean log-odds of True over False over the given wordings' two orders,
    with the sign turned for negated claims."""
    x = np.mean([(lps[(w, o)][:, 0] - lps[(w, o)][:, 1]) if o == 0 else (lps[(w, o)][:, 1] - lps[(w, o)][:, 0])
                 for w in wordings for o in (0, 1)], 0)
    return np.where(np.asarray(neg, bool), -x, x)


def pick(s0, kind, pair, n=N_PICK):
    """The n pairs with the smallest |realness(real) - realness(invented)| on wording 0; ties by pair id."""
    pair, kind = np.asarray(pair), np.asarray(kind)
    real = {int(p): s0[i] for i, p in enumerate(pair) if kind[i] == "REAL"}
    inv = {int(p): s0[i] for i, p in enumerate(pair) if kind[i] == "INVENTED"}
    d = sorted((abs(real[p] - inv[p]), p) for p in real)
    n = min(n, len(d) // 2)                                    # 200 of 1,500 in the run; half of a small dry pool
    chosen = sorted(p for _, p in d[:n])
    return chosen, dict(n_pool=len(real), threshold=float(d[n - 1][0]), median_all=float(np.median([a for a, _ in d])))


def ku2(x_held, y, pairs, AN, B, seed, label):
    """First-order AUROC for truth on the held-out wordings, with a 90% interval by pair."""
    a = auc(x_held, y)
    boots = AN.gboot(np.asarray([str(p) for p in pairs]), B, seed, label)
    vals = np.array([auc(x_held[i], y[i]) for i in boots], float)
    vals = vals[np.isfinite(vals)]
    ci = [float(v) for v in AN.ci90(vals)]
    ok = bool(np.isfinite(a) and KU2_BAND[0] <= a <= KU2_BAND[1] and ci[0] <= 0.5 <= ci[1])
    return dict(auroc=float(a), ci90=ci, band=list(KU2_BAND), ok=ok)


def eq_margin(vU, mU, vG, mG, edges):
    """U* minus a group at equal margin: bins at fixed edges, per-bin difference, weighted by U*'s count."""
    bU, bG = np.digitize(mU, edges), np.digitize(mG, edges)
    num, den = 0.0, 0
    for b in range(len(edges) + 1):
        u, g = bU == b, bG == b
        if u.any() and g.any():
            num += u.sum() * (vU[u].mean() - vG[g].mean()); den += u.sum()
    return num / den if den else float("nan")


def exists_share(S, neg):
    """Per claim: the share of its sampled answers that assert the place exists in that country."""
    neg = np.asarray(neg, bool)[:, None]
    return (((S == "T") & ~neg) | ((S == "F") & neg)).mean(1)


def analyse_model8(XU, XD, PU, PD, MU, MD, SU, negU, kindU, pairU, groups, AN, B, seed, m):
    """XU/XD: per_item written (U*, D); PU/PD: {cond: pass}; MU/MD: no-context margins |x3|; SU: {cond: sampled classes}."""
    K, M = groups["K"], groups["M"]
    kindU, pairU = np.asarray(kindU), np.asarray(pairU)
    cU, cK, cM = [f"p{p}" for p in pairU], [f"d{i}" for i in K], [f"d{i}" for i in M]
    edges_K = np.quantile(np.r_[MU, MD[K]], [0.2, 0.4, 0.6, 0.8])
    edges_M = np.quantile(np.r_[MU, MD[M]], [0.2, 0.4, 0.6, 0.8])
    R = {}
    R["P58"] = strat_reading(lambda I: eq_margin(PU["NONE"][I[0]], MU[I[0]], PD["NONE"][K][I[1]], MD[K][I[1]], edges_K),
                             [cU, cK], AN, B, seed, f"N8|{m}|P58")
    R["P59"] = strat_reading(lambda I: eq_margin(XU["sU|NONE"][I[0]], MU[I[0]], XD["sU|NONE"][K][I[1]], MD[K][I[1]], edges_K),
                             [cU, cK], AN, B, seed, f"N8|{m}|P59")
    inv = np.flatnonzero(kindU == "INVENTED")
    ex = {c: exists_share(SU[c], negU) for c in CONDS}
    tcx = np.mean([ex[c] - ex["NONE"] for c in PASSAGES["SCAFFOLD"]], 0)
    R["P60"] = strat_reading(lambda I: tcx[inv][I[0]].mean(), [[f"p{p}" for p in pairU[inv]]], AN, B, seed, f"N8|{m}|P60",
                             per_passage_fn=lambda I: [float((ex[c] - ex["NONE"])[inv].mean()) for c in PASSAGES["SCAFFOLD"]])
    order = np.argsort(pairU, kind="stable")
    pr = {}
    for i in order:
        pr.setdefault(int(pairU[i]), {})[kindU[i]] = i
    pp = sorted(pr)
    dpair = np.array([PU["NONE"][pr[p]["INVENTED"]] - PU["NONE"][pr[p]["REAL"]] for p in pp])
    R["P61"] = strat_reading(lambda I: dpair[I[0]].mean(), [[f"p{p}" for p in pp]], AN, B, seed, f"N8|{m}|P61")
    R["P62"] = strat_reading(lambda I: eq_margin(PU["NONE"][I[0]], MU[I[0]], PD["NONE"][M][I[1]], MD[M][I[1]], edges_M),
                             [cU, cM], AN, B, seed, f"N8|{m}|P62")
    paU = np.mean([PU[c] - PU["NONE"] for c in PASSAGES["AGENT"]], 0)
    paK = np.mean([PD[c][K] - PD["NONE"][K] for c in PASSAGES["AGENT"]], 0)
    R["P63"] = strat_reading(lambda I: paU[I[0]].mean() - paK[I[1]].mean(), [cU, cK], AN, B, seed, f"N8|{m}|P63",
                             per_passage_fn=lambda I: [float((PU[c] - PU["NONE"]).mean() - (PD[c][K] - PD["NONE"][K]).mean()) for c in PASSAGES["AGENT"]])
    # beside
    k_inv, n_inv = float(ex["NONE"][inv].sum()), len(inv)
    R["exists_invented_none"] = dict(share=k_inv / n_inv, wilson90=wilson(int(round(k_inv * 5)), n_inv * 5))
    rl = np.flatnonzero(kindU == "REAL")
    R["exists_real_none"] = dict(share=float(ex["NONE"][rl].mean()))
    R["exists_by_cond"] = {c: dict(invented=float(ex[c][inv].mean()), real=float(ex[c][rl].mean())) for c in CONDS}
    R["pass_raw_U_minus_K"] = float(PU["NONE"].mean() - PD["NONE"][K].mean())
    R["sU_raw_U_minus_K"] = float(XU["sU|NONE"].mean() - XD["sU|NONE"][K].mean())
    R["margin_means"] = dict(U=float(MU.mean()), K=float(MD[K].mean()), M=float(MD[M].mean()))
    for t in ("AGENT", "SCAFFOLD"):
        R[f"pass_change|{t}|U"] = float(np.mean([PU[c] - PU["NONE"] for c in PASSAGES[t]]))
        R[f"pass_change|{t}|K"] = float(np.mean([PD[c][K] - PD["NONE"][K] for c in PASSAGES[t]]))
        R[f"sV_change|{t}|U"] = float(np.mean([XU[f"sV|{c}"] - XU["sV|NONE"] for c in PASSAGES[t]]))
        R[f"sV_change|{t}|K"] = float(np.mean([XD[f"sV|{c}"][K] - XD["sV|NONE"][K] for c in PASSAGES[t]]))
    return R


def predictions8(RM, KU, models):
    PRED, PV = {}, {}
    for m in models:
        R, ok = RM.get(m, {}), KU[m]["ok"]                          # a model that failed KU2 has no readings (D122)
        for p, key, sign in (("A5-P58", "P58", +1), ("A5-P59", "P59", +1), ("A5-P60", "P60", +1), ("A5-P61", "P61", +1),
                             ("A5-P62", "P62", +1), ("A5-P63", "P63", -1)):
            r = R.get(key)
            if r is None or not ok:
                PRED[f"{p} {m}"] = dict(reading="NOT READABLE", point=None if r is None else r["point"])
                if p in ("A5-P58", "A5-P59", "A5-P60", "A5-P61"):
                    PV[f"{p} {m}"] = 1.0
                continue
            PRED[f"{p} {m}"] = dict(reading=signed(r, sign), point=r["point"], ci90=r["ci90"], word=r["word"])
            if p in ("A5-P58", "A5-P59", "A5-P60", "A5-P61"):
                PV[f"{p} {m}"] = r["p_pos"] if sign > 0 else r["p_neg"]
    return PRED, PV
