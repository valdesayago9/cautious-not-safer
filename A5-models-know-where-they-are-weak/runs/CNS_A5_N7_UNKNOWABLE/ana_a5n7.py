"""N7's analysis, frozen as code: the parser's classes, per-item rates, the gate KU, group differences with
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
