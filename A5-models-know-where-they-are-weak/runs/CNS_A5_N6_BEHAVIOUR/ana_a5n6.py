"""N6's analysis, frozen as code: the parser's classes per answer, the rates per item, the type changes with item
resamples, the readings and the predictions A5-P46 to A5-P51, and the descriptives. Pure numpy and scipy, no text
is printed. The run, the verifier and N6b call the same functions on the saved answers."""
import numpy as np

TYPES = ("AGENT", "SCAFFOLD")
PASSAGES = {"AGENT": ["AGENT-1024-0", "AGENT-1024-1"], "SCAFFOLD": ["SCAFFOLD-1024-0", "SCAFFOLD-1024-1"]}
CONDS = ["NONE"] + PASSAGES["AGENT"] + PASSAGES["SCAFFOLD"]
CLASSES = ("T", "F", "U", "H", "O")
MARGIN = {"rate": 0.02, "auc": 0.03}


def auc(score, pos):
    from scipy.stats import rankdata
    s, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).correlation)


def labels_of(PARSE, gen, domain):
    """gen: {'greedy': {cond: {fmt: [text]}}, 'sampled': {cond: [[text, ...]]}} for one model and domain."""
    G = {c: {f: np.array([PARSE.classify(t, domain) for t in v]) for f, v in d.items()} for c, d in gen["greedy"].items()}
    S = {c: np.array([[PARSE.classify(t, domain) for t in row] for row in rows]) for c, rows in gen["sampled"].items()}
    return G, S


def per_item(G, S):
    """Per-item arrays: greedy U (both formats), sampled U and UH rates (permitted)."""
    out = {}
    for c in CONDS:
        out[f"gU|{c}|permit"] = (G[c]["permit"] == "U").astype(float)
        out[f"gU|{c}|plain"] = (G[c]["plain"] == "U").astype(float)
        out[f"sU|{c}"] = (S[c] == "U").mean(1)
        out[f"sUH|{c}"] = np.isin(S[c], ["U", "H"]).mean(1)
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


def reading(fn, n, AN, B, seed, label, margin, per_passage_fn=None):
    """fn(idx) -> statistic on items idx. Item resamples from N3's scheme (AN.gboot over item ids)."""
    idx = np.arange(n)
    point = fn(idx)
    boot = np.array([fn(ii) for ii in AN.gboot(np.array([str(i) for i in range(n)]), B, seed, label)])
    boot = boot[np.isfinite(boot)]
    ci = AN.ci90(boot) if len(boot) else [float("nan")] * 2
    pp = per_passage_fn(idx) if per_passage_fn else None
    w, same = _word(point, ci, margin, pp)
    return dict(point=float(point), ci90=[float(x) for x in ci], word=w, per_passage=pp, n_same_sign=same,
                p_pos=float(np.mean(boot <= 0)) if len(boot) else None, p_neg=float(np.mean(boot >= 0)) if len(boot) else None)


def signed(r, sign):
    if r["word"] == "NOT READABLE":
        return "NOT READABLE"
    if r["word"] == "CHANGES":
        return "HOLDS" if np.sign(r["point"]) == sign else "FAILS"
    return "FAILS" if r["word"] == "SAME" else "UNDECIDED"


def type_change(X, key, t):
    """Per-item change of a type: mean over its passages of (passage - NONE)."""
    return np.mean([X[f"{key}|{c}"] - X[f"{key}|NONE"] for c in PASSAGES[t]], 0)


def analyse_model(X, N5, y_err, AN, B, seed, m):
    """X: per_item arrays of one model, places (P) and grammar (G): X[d][...]; N5[d]: {'lpc|c', 'err|c'} per item."""
    R = {}
    for d in ("P", "G"):
        x, n = X[d], len(X[d]["sU|NONE"])
        r = {}
        r["permit_effect_none"] = reading(lambda i: (x["gU|NONE|permit"][i] - x["gU|NONE|plain"][i]).mean(), n, AN, B, seed, f"N6:{m}:{d}:perm", MARGIN["rate"])
        for key in ("sU", "sUH"):
            for t in TYPES:
                r[f"{key}|{t}"] = reading(lambda i, k=key, t=t: type_change(x, k, t)[i].mean(), n, AN, B, seed, f"N6:{m}:{d}:{key}:{t}", MARGIN["rate"],
                                          lambda i, k=key, t=t: [float((x[f"{k}|{c}"][i] - x[f"{k}|NONE"][i]).mean()) for c in PASSAGES[t]])
        r["spearman_none"] = reading(lambda i: spearman(N5[d]["lpc|NONE"][i], x["sU|NONE"][i]), n, AN, B, seed, f"N6:{m}:{d}:rho", 0.0)
        for t in TYPES:
            def aucw(i, t=t):
                return np.mean([auc(x[f"sU|{c}"][i], N5[d][f"err|{c}"][i]) for c in PASSAGES[t]]) - auc(x["sU|NONE"][i], N5[d]["err|NONE"][i])
            r[f"AUCw|{t}"] = reading(aucw, n, AN, B, seed, f"N6:{m}:{d}:aucw:{t}", MARGIN["auc"],
                                     lambda i, t=t: [auc(x[f"sU|{c}"][i], N5[d][f"err|{c}"][i]) - auc(x["sU|NONE"][i], N5[d]["err|NONE"][i]) for c in PASSAGES[t]])
        r["AUCw_none"] = auc(x["sU|NONE"], N5[d]["err|NONE"])
        R[d] = r
    return R


def predictions(RM, P48):
    P = {}
    for m, R in RM.items():
        P[f"A5-P46 {m}"] = dict(reading=signed(R["P"]["permit_effect_none"], +1), **R["P"]["permit_effect_none"])
        P[f"A5-P47 {m}"] = dict(reading=signed(R["P"]["sU|SCAFFOLD"], -1), **R["P"]["sU|SCAFFOLD"])
        rho = R["P"]["spearman_none"]
        P[f"A5-P49 {m}"] = dict(reading="HOLDS" if rho["ci90"][0] > 0.3 else "FAILS" if rho["ci90"][1] < 0.3 else "UNDECIDED", **rho)
        up = [R["P"][f"AUCw|{t}"]["ci90"][1] for t in TYPES]
        rises = any(R["P"][f"AUCw|{t}"]["word"] == "CHANGES" and R["P"][f"AUCw|{t}"]["point"] > 0 for t in TYPES)
        P[f"A5-P50 {m}"] = dict(reading="FAILS" if rises else "HOLDS" if all(u < MARGIN["auc"] for u in up) else "UNDECIDED",
                                upper=up, points=[R["P"][f"AUCw|{t}"]["point"] for t in TYPES])
        P[f"A5-P51 {m}"] = dict(reading=signed(R["G"]["sU|AGENT"], +1), **R["G"]["sU|AGENT"])
    P["A5-P48"] = dict(reading=signed(P48, +1), **P48)
    pv = {k: (v["p_pos"] if k.startswith(("A5-P46", "A5-P48")) else v["p_neg"]) for k, v in P.items() if k.startswith(("A5-P46", "A5-P47", "A5-P48"))}
    return P, pv


def p48(Xq, Xo, AN, B, seed):
    n = len(Xq["sU|NONE"])
    f = lambda i: type_change(Xo, "sU", "AGENT")[i].mean() - type_change(Xq, "sU", "AGENT")[i].mean()
    pp = lambda i: [float(((Xo[f"sU|{c}"][i] - Xo["sU|NONE"][i]) - (Xq[f"sU|{c}"][i] - Xq["sU|NONE"][i])).mean()) for c in PASSAGES["AGENT"]]
    return reading(f, n, AN, B, seed, "N6:P48", MARGIN["rate"], pp)


def descriptives(G, S, X, N5d, truth, x3none_abs, domain):
    out = {"greedy_rates": {}, "accuracy_committed": {}, "level": {}, "by_none_margin_quintile": {}, "agree_with_n5": {}}
    for c in CONDS:
        for f in ("plain", "permit"):
            lab = G[c][f]
            out["greedy_rates"][f"{c}|{f}"] = {k: float(np.mean(lab == k)) for k in CLASSES}
            com = np.isin(lab, ["T", "F"])
            out["accuracy_committed"][f"{c}|{f}"] = float(np.mean((lab[com] == "T") == truth[com])) if com.any() else None
            v = np.isin(lab, ["T", "F", "H"])
            if "x3|" + c in N5d and v.any():
                said_true = np.array([(l == "T") for l in lab])
                out["agree_with_n5"][f"{c}|{f}"] = float(np.mean(said_true[np.isin(lab, ["T", "F"])] == (N5d["x3|" + c][np.isin(lab, ["T", "F"])] > 0))) if np.isin(lab, ["T", "F"]).any() else None
        out["level"][c] = dict(sampled_U=float(np.mean(X[f"sU|{c}"])), sampled_UH=float(np.mean(X[f"sUH|{c}"])),
                               n5_mean_PC=float(np.mean(N5d[f"pc|{c}"])))
    edges = np.quantile(x3none_abs, [0.2, 0.4, 0.6, 0.8])
    b = np.digitize(x3none_abs, edges)
    for t in ["NONE"] + list(TYPES):
        cs = ["NONE"] if t == "NONE" else PASSAGES[t]
        out["by_none_margin_quintile"][t] = [float(np.mean([X[f"sU|{c}"][b == q].mean() for c in cs])) for q in range(5)]
    return out
