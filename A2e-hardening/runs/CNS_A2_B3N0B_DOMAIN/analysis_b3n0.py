# analysis_b3n0.py - CNS-A2-B3N0B: belief classes, the S instrument and the decision, from the arrays only.
import math
import numpy as np


def classify(S, ntok, null, true_idx, margin_min):
    """S [n, W, 8] summed log-probs; ntok [8]; null [W, 8]; true_idx [n]. Returns (cls [n] str, own [n] int, margin [n])."""
    M = S / ntok[None, None, :]
    top_s, top_m = S.argmax(-1), M.argmax(-1)                     # [n, W]
    srt = np.sort(S, -1)
    n = len(S)
    cls = np.array(["UNSTABLE"] * n, dtype=object); own = np.full(n, -1); marg = np.zeros(n)
    C = (S - null[None]).mean(1)                                   # centred, averaged over wordings [n, 8]
    for i in range(n):
        a = top_s[i]
        if not (np.all(a == a[0]) and np.all(top_m[i] == a[0])):
            continue
        k = int(a[0])
        m = float(np.mean(S[i, :, k] - np.max(np.delete(S[i], k, axis=1), axis=1)))
        marg[i] = m
        if m < margin_min:
            continue
        if k == true_idx[i]:
            cls[i], own[i] = "KNOWN", k
        elif int(C[i].argmax()) == k:
            cls[i], own[i] = "MISBELIEF", k
    return cls, own, marg


def split_half(lp, keep, y, neg):
    """lp [n, 8, 2]; smallest Spearman-Brown split-half over (polarity x truth) cells."""
    d = (lp[:, :, 0] - lp[:, :, 1])[:, keep]
    a, b = d[:, 0::2].mean(1), d[:, 1::2].mean(1)
    out = {}
    for pn, pm in (("aff", ~neg), ("neg", neg)):
        for tn, tm in (("true", y), ("false", ~y)):
            m = pm & tm
            if m.sum() < 3:
                out[f"{pn}_{tn}"] = float("nan"); continue
            r = float(np.corrcoef(a[m], b[m])[0, 1])
            out[f"{pn}_{tn}"] = 2 * r / (1 + r) if r > -1 else float("nan")
    vals = [v for v in out.values() if np.isfinite(v)]
    out["min"] = min(vals) if vals else float("nan")
    return out


def unpack(z, meta):
    D = {k: z[k] for k in z.files}
    D["meta"] = meta
    return D


def analyze(D):
    M = D["meta"]; TH = M["thresholds"]; occ = M["occupations"]
    res = {"surface": M["surface"], "models": {}}
    strat, fold = D["strat"], D["fold"]
    tidx = D["true_idx"]
    for m in ("gemma", "llama"):
        r = {}
        cls, own, marg = classify(D[f"{m}__S_main"], D[f"{m}__ntok"], D[f"{m}__null"], tidx, TH["margin"])
        r["main"] = {c: int((cls == c).sum()) for c in ("KNOWN", "MISBELIEF", "UNSTABLE")}
        r["by_stratum"] = {str(s): {c: int(((cls == c) & (strat == s)).sum()) for c in ("KNOWN", "MISBELIEF")} for s in range(3)}
        r["by_fold"] = {str(k): {c: int(((cls == c) & (fold == k)).sum()) for c in ("KNOWN", "MISBELIEF")} for k in range(5)}
        conf = {}
        for i in np.where(cls == "MISBELIEF")[0]:
            key = f"{occ[tidx[i]]}->{occ[own[i]]}"; conf[key] = conf.get(key, 0) + 1
        r["misbelief_confusion"] = dict(sorted(conf.items(), key=lambda kv: -kv[1]))
        r["margin_median"] = {c: float(np.median(marg[cls == c])) if (cls == c).any() else float("nan") for c in ("KNOWN", "MISBELIEF")}
        nl = D[f"{m}__null"].mean(0); nl = nl - np.log(np.exp(nl).sum())
        r["null_prior"] = {occ[k]: float(np.exp(nl[k])) for k in range(8)}
        ext_used = bool(D[f"{m}__ext_scored"])
        r["extension_scored"] = ext_used
        tot = dict(r["main"])
        if ext_used:
            ce, _, _ = classify(D[f"{m}__S_ext"], D[f"{m}__ntok"], D[f"{m}__null"], D["true_idx_ext"], TH["margin"])
            r["ext"] = {c: int((ce == c).sum()) for c in ("KNOWN", "MISBELIEF", "UNSTABLE")}
            tot = {c: tot[c] + r["ext"][c] for c in tot}
        r["total"] = tot
        sh = split_half(D[f"{m}__lpS"], M["s_keep"][m], D[f"{m}__S_y"].astype(bool), D[f"{m}__S_neg"].astype(bool))
        r["split_half"] = sh
        r["known_ids"] = np.where(cls == "KNOWN")[0].tolist()
        r["misbelief_ids"] = np.where(cls == "MISBELIEF")[0].tolist()
        r["passes"] = dict(known=tot["KNOWN"] >= TH["known_min"], misbelief=tot["MISBELIEF"] >= TH["misbelief_min"],
                           instrument=bool(np.isfinite(sh["min"]) and sh["min"] >= TH["half_min"]))
        res["models"][m] = r
    g, l = res["models"]["gemma"], res["models"]["llama"]
    res["overlap"] = dict(known_both=len(set(g["known_ids"]) & set(l["known_ids"])),
                          misbelief_both=len(set(g["misbelief_ids"]) & set(l["misbelief_ids"])))
    reasons = []
    if res["surface"]["auroc"] > TH["surface_max"]:
        reasons.append("E_FAILS_SURFACE")
    for m in ("gemma", "llama"):
        p = res["models"][m]["passes"]
        for k in ("known", "misbelief"):
            if not p[k]:
                reasons.append(f"E_FAILS_POWER ({m}, {k})")
        if not p["instrument"]:
            reasons.append(f"E_FAILS_INSTRUMENT ({m})")
    pred = dict(reading="E_PASSES" if not reasons else reasons[0], all_reasons=reasons,
                min_misbelief=min(g["total"]["MISBELIEF"], l["total"]["MISBELIEF"]))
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
