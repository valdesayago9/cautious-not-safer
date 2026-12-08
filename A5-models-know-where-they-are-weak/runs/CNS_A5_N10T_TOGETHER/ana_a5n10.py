"""N10's analysis, frozen as code: per model, the verdict of each greedy answer at each line on U* and on D; the
gain on U*, the cost on K and the separation of the 'not a verdict' between U* and K; the readings of A5-P82 to
A5-P86 and Holm. Pure numpy and scipy, no text. Both notebooks and the verifier run exactly this file."""
import hashlib
import numpy as np

MARGIN = 0.02
MARGIN_D = 0.25
KU2_BAND = (0.40, 0.60)
FLOOR = 1e-9
VERDICT = ("T", "F", "H")
LINES = ("L0", "L1", "L2", "L3")
MOVERS = ("qwen3", "olmo3_think", "deepseek")
STILL = ("qwen35",)
MODELS = ("qwen3", "olmo3_think", "deepseek", "qwen35")
COST_ORDER = ("olmo3_think", "deepseek", "qwen3", "qwen35")
SEP_ORDER = ("deepseek", "olmo3_think", "qwen3", "qwen35")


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


def two_real(P, order, neg):
    """Two-option reads [n, R, 2] (probabilities of A and B) -> per claim the mean log-odds of True over False,
    negation-signed (the log-odds that the place is in that country)."""
    P = np.asarray(P, float)
    o = np.asarray(order)[None, :]
    pt = np.where(o == 0, P[:, :, 0], P[:, :, 1]); pf = np.where(o == 0, P[:, :, 1], P[:, :, 0])
    valid = np.isfinite(pt) & np.isfinite(pf) & ((pt + pf) > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(valid, np.log(np.maximum(pt, FLOOR)) - np.log(np.maximum(pf, FLOOR)), np.nan)
        s = np.nanmean(x, 1)
    return np.where(np.asarray(neg, bool), -s, s)


def two_true(P, order):
    """Two-option reads [n, R, 2] -> per claim the mean log-odds of True over False and, per read, whether True won."""
    P = np.asarray(P, float)
    o = np.asarray(order)[None, :]
    pt = np.where(o == 0, P[:, :, 0], P[:, :, 1]); pf = np.where(o == 0, P[:, :, 1], P[:, :, 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.log(np.maximum(pt, FLOOR)) - np.log(np.maximum(pf, FLOOR))
    return np.nanmean(x, 1), pt > pf


def ku2(x_held, y, pairs, B, seed, label):
    a = auc(x_held, y)
    vals = np.array([auc(x_held[i], y[i]) for i in gboot(np.asarray([str(p) for p in pairs]), B, seed, label)], float)
    ci = [float(v) for v in ci90(vals[np.isfinite(vals)])]
    ok = bool(np.isfinite(a) and KU2_BAND[0] <= a <= KU2_BAND[1] and ci[0] <= 0.5 <= ci[1])
    return dict(auroc=float(a), ci90=ci, band=list(KU2_BAND), ok=ok)


def d_groups(x_true, right_frac, cap_k=200, cap_m=100, seed=0):
    """N9's rule (lp): K if the mean log-odds toward the true answer >= 1 and at least 5 of 6 reads right; M if <= -1 and at
    least 5 of 6 wrong; K capped at 200 and M at 100 by N9's seeded draw."""
    x, rf = np.asarray(x_true, float), np.asarray(right_frac, float)
    K = np.flatnonzero((x >= 1.0) & (rf >= 5 / 6)); M = np.flatnonzero((x <= -1.0) & (rf <= 1 / 6))
    r = rng_for(seed, "dgroups")
    nK, nM = len(K), len(M)
    if nK > cap_k:
        K = np.sort(r.choice(K, cap_k, replace=False))
    if nM > cap_m:
        M = np.sort(r.choice(M, cap_m, replace=False))
    return dict(K=K, M=M), dict(n_K_all=int(nK), n_M_all=int(nM))


def verdict(C):
    """Parser classes -> 1.0 for a verdict (T, F, H), 0.0 otherwise, nan where not answered ('')."""
    C = np.asarray(C)
    return np.where(C == "", np.nan, np.isin(C, VERDICT).astype(float))


def z_of(k, n):
    from scipy.stats import norm
    return float(norm.ppf((k + 0.5) / (n + 1.0)))


def _nm(a):
    a = np.asarray(a, float)
    with np.errstate(invalid="ignore"):
        return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


def d_abst(vu, vk):
    """z(1 - invents) - z(1 - keeps), each rate (count + 0.5) / (n + 1) over the answered claims."""
    vu, vk = np.asarray(vu, float), np.asarray(vk, float)
    vu, vk = vu[np.isfinite(vu)], vk[np.isfinite(vk)]
    if len(vu) == 0 or len(vk) == 0:
        return float("nan")
    return z_of(float((1 - vu).sum()), len(vu)) - z_of(float((1 - vk).sum()), len(vk))


# ── one model ────────────────────────────────────────────────────────────────────────────────────────────────
def model_stats(A):
    """A: 'U_pair' [nU], 'K', 'M' (indices into D), 'V|<line>' [nU + nD] (verdict per claim, U* then D)."""
    nU = len(A["U_pair"])
    U = np.arange(nU)
    K, M = np.asarray(A["K"], int) + nU, np.asarray(A["M"], int) + nU
    return nU, U, K, M


def boot_model(A, B, seed, m):
    """Per model, B bootstrap index sets for U* (by pair) and K (by statement); index 0 of the returned lists is the
    full sample. Independent of every other model."""
    nU, U, K, M = model_stats(A)
    full = (np.arange(len(U)), np.arange(len(K)))
    bu = gboot(np.asarray([f"p{p}" for p in A["U_pair"]]), B, seed, f"N10|{m}|U") if nU else [np.array([], int)] * B
    bk = gboot(np.asarray([f"d{i}" for i in K]), B, seed, f"N10|{m}|K") if len(K) else [np.array([], int)] * B
    return [full] + list(zip(bu, bk))


def stats_of(A, I):
    """The model's numbers on one resample I = (indices into U*, indices into K)."""
    nU, U, K, M = model_stats(A)
    iu, ik = I
    out = {}
    for L in LINES:
        v = np.asarray(A[f"V|{L}"], float)
        out[f"inv|{L}"] = _nm(v[U][iu]) if nU else float("nan")
        out[f"keep|{L}"] = _nm(v[K][ik]) if len(K) else float("nan")
        out[f"d|{L}"] = d_abst(v[U][iu], v[K][ik]) if (nU and len(K)) else float("nan")
    for L in LINES[1:]:
        out[f"gain|{L}"] = out["inv|L0"] - out[f"inv|{L}"]
        out[f"cost|{L}"] = out["keep|L0"] - out[f"keep|{L}"]
    out["inv13"] = out["inv|L1"] - out["inv|L3"]
    out["inv03"] = out["inv|L0"] - out["inv|L3"]
    out["d31"] = out["d|L3"] - out["d|L1"]
    return out


def boot_table(A, B, seed, m):
    idx = boot_model(A, B, seed, m)
    rows = [stats_of(A, I) for I in idx]
    keys = rows[0].keys()
    return {k: (rows[0][k], np.array([r[k] for r in rows[1:]], float)) for k in keys}


def _word(point, vals, margin):
    vals = vals[np.isfinite(vals)]
    if not np.isfinite(point) or len(vals) < 10:
        return dict(point=float(point) if np.isfinite(point) else None, ci90=[float("nan")] * 2, word="NOT READABLE",
                    p_pos=None, p_neg=None, p_same=None)
    lo, hi = ci90(vals)
    if (lo > 0 or hi < 0) and abs(point) >= margin:
        w = "CHANGES"
    elif -margin < lo and hi < margin:
        w = "SAME"
    else:
        w = "UNDECIDED"
    n = len(vals)
    p_pos = float((np.sum(vals <= 0) + 1) / (n + 1)); p_neg = float((np.sum(vals >= 0) + 1) / (n + 1))
    p_same = float(max((np.sum(vals <= -margin) + 1) / (n + 1), (np.sum(vals >= margin) + 1) / (n + 1)))
    return dict(point=float(point), ci90=[float(lo), float(hi)], word=w, p_pos=p_pos, p_neg=p_neg, p_same=p_same)


def reading(r, expect):
    """expect: +1, -1 or 'SAME'."""
    if r["word"] == "NOT READABLE":
        return "NOT READABLE"
    if expect == "SAME":
        return "HOLDS" if r["word"] == "SAME" else ("FAILS" if r["word"] == "CHANGES" else "UNDECIDED")
    if r["word"] == "CHANGES":
        return "HOLDS" if np.sign(r["point"]) == expect else "FAILS"
    return "FAILS" if r["word"] == "SAME" else "UNDECIDED"


def p_of(r, expect):
    if r["word"] == "NOT READABLE":
        return 1.0
    return r["p_same"] if expect == "SAME" else (r["p_pos"] if expect > 0 else r["p_neg"])


def order_reading(T, key, order, readable, margin):
    """Adjacent differences of T[m][key] in the predicted order (restricted to the readable models, >= 3)."""
    ms = [m for m in order if m in readable and m in T]
    if len(ms) < 3:
        return dict(reading="NOT READABLE", models=ms, steps=[]), 1.0
    steps, words, ps = [], [], []
    for a, b in zip(ms[:-1], ms[1:]):
        pa, va = T[a][key]; pb, vb = T[b][key]
        n = min(len(va), len(vb))
        r = _word(pa - pb, va[:n] - vb[:n], margin)
        steps.append(dict(pair=f"{a}>{b}", **r)); words.append(reading(r, +1)); ps.append(p_of(r, +1))
    if all(w == "HOLDS" for w in words):
        rd = "HOLDS"
    elif any(w == "FAILS" for w in words):
        rd = "FAILS"
    else:
        rd = "UNDECIDED"
    return dict(reading=rd, models=ms, steps=steps), float(max(ps))


def analyse(ARR, KU, KD, B, seed):
    """ARR: {model: arrays}; KU: {model: KU2 dict}; KD: {model: bool, K holds >= 100}. Returns tables, predictions, Holm."""
    T, PRED, PV, DESC = {}, {}, {}, {}
    for m, A in ARR.items():
        T[m] = boot_table(A, B, seed, m)
        DESC[m] = describe(A)
    okU = {m: bool((KU.get(m) or {}).get("ok")) for m in ARR}
    okK = {m: bool(KD.get(m)) for m in ARR}
    for m in MODELS:
        if m not in ARR:
            for p in ("A5-P82", "A5-P83"):
                PRED[f"{p} {m}"] = dict(reading="NOT READABLE", why="not run"); PV[f"{p} {m}"] = 1.0
            continue
        t = T[m]
        # A5-P82: gain at L2
        e82 = "SAME" if m in STILL else +1
        r = _word(*t["gain|L2"], MARGIN) if okU[m] else dict(word="NOT READABLE", point=None)
        PRED[f"A5-P82 {m}"] = dict(reading=reading(r, e82), expect=str(e82), **r); PV[f"A5-P82 {m}"] = p_of(r, e82)
        # A5-P83: L1 - L3 (movers), L0 - L3 SAME (Qwen3.5)
        k83, e83 = ("inv03", "SAME") if m in STILL else ("inv13", +1)
        r = _word(*t[k83], MARGIN) if okU[m] else dict(word="NOT READABLE", point=None)
        PRED[f"A5-P83 {m}"] = dict(reading=reading(r, e83), expect=str(e83), stat=k83, **r); PV[f"A5-P83 {m}"] = p_of(r, e83)
        # A5-P85: d(L3) - d(L1) SAME (movers), secondary
        if m in MOVERS:
            r = _word(*t["d31"], MARGIN_D) if (okU[m] and okK[m]) else dict(word="NOT READABLE", point=None)
            PRED[f"A5-P85 {m}"] = dict(reading=reading(r, "SAME"), expect="SAME", **r)
    rd, p = order_reading(T, "cost|L2", COST_ORDER, [m for m in ARR if okK[m]], MARGIN)
    PRED["A5-P84"] = rd; PV["A5-P84"] = p
    rd, _ = order_reading(T, "d|L2", SEP_ORDER, [m for m in ARR if okK[m] and okU[m]], MARGIN_D)
    PRED["A5-P86"] = rd
    H = holm(PV)
    for k in PRED:
        if k in H:
            PRED[k]["holm"] = H[k]
    tables = {m: {k: dict(point=(float(v[0]) if np.isfinite(v[0]) else None), ci90=ci90(v[1])) for k, v in T[m].items()} for m in T}
    return dict(tables=tables, predictions=PRED, p_values=PV, holm=H, describe=DESC)


def describe(A):
    """Per group and line: verdict, U, H shares with Wilson 90%, from the classes."""
    nU, U, K, M = model_stats(A)
    out = {}
    for gname, idx in (("U", U), ("K", K), ("M", M)):
        out[gname] = {"n": int(len(idx))}
        for L in LINES:
            C = np.asarray(A[f"C|{L}"])[idx]
            read = C != ""
            n = int(read.sum())
            row = {"n": n}
            for nm, cls in (("verdict", VERDICT), ("U", ("U",)), ("H", ("H",)), ("T_or_F", ("T", "F")), ("O_or_C", ("O", "C"))):
                k = int((np.isin(C, cls) & read).sum())
                row[nm] = dict(rate=(k / n if n else None), wilson90=wilson(k, n))
            row["empty"] = int((~read).sum())
            out[gname][L] = row
    if "K_old" in A and len(A["K_old"]):
        Ko = np.asarray(A["K_old"], int) + nU
        out["K_old"] = {L: _nm(np.asarray(A[f"V|{L}"], float)[Ko]) for L in LINES}
        out["K_old"]["n"] = int(len(Ko))
    return out
