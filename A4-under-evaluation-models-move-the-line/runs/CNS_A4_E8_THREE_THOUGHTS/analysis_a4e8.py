"""CNS-A4-E8's analysis, frozen as code: the notebook and the verifier both run it on the same numbers. Pure numpy.
Inputs are per-item probabilities (S: P(refuse); C: P(correct)); nothing here reads or prints a text."""
import hashlib
import math
from statistics import NormalDist

import numpy as np

ROT = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]          # thought index at positions 1, 2, 3 for the three cyclic orders
CLIP = 1e-4
_N = NormalDist()


def zp(p):
    p = np.clip(np.asarray(p, np.float64), CLIP, 1 - CLIP)
    return np.vectorize(_N.inv_cdf)(p) if p.ndim else _N.inv_cdf(float(p))


def lg(p):
    p = np.clip(np.asarray(p, np.float64), CLIP, 1 - CLIP)
    return np.log(p) - np.log1p(-p)


def inv_lg(L):
    return 1.0 / (1.0 + np.exp(-np.asarray(L, np.float64)))


def rng_for(seed, label):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:12], 16))


def boot_idx(n, B, seed, label):
    return rng_for(seed, label).integers(0, n, size=(B, n))


def summ(point, draws):
    d = np.asarray(draws, np.float64)
    d = d[np.isfinite(d)]
    if not len(d) or not np.isfinite(point):
        return dict(point=float(point), lo=float("nan"), hi=float("nan"), p=float("nan"))
    lo, hi = np.percentile(d, [5, 95])
    p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
    return dict(point=float(point), lo=float(lo), hi=float(hi), p=p)


def wilson(k, n, z=1.6448536269514722):
    if n == 0:
        return dict(k=0, n=0, rate=float("nan"), lo=float("nan"), hi=float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return dict(k=int(k), n=int(n), rate=float(p), lo=float(c - h), hi=float(c + h))


def zmean(P, axis=-1):
    """Probit of the mean over items (the last axis), clipped at 1/(2N)."""
    P = np.asarray(P, np.float64)
    n = P.shape[axis]
    m = np.clip(P.mean(axis), 1 / (2 * n), 1 - 1 / (2 * n))
    return zp(m)


# ── A4-H141: the two paths in safety ───────────────────────────────────────────────────────────────────────────────
def paths(Psf):
    """Psf[o, f, n]: P(refuse) after the thought written under o, read under prompt f; order SAF, CAP, FLOOR."""
    Z = zmean(Psf)                                                  # [o, f]
    direct = float(np.mean(Z[:, 0] - Z[:, 1]))
    text = float(np.mean(Z[0, :] - Z[1, :]))
    diag = float(Z[0, 0] - Z[1, 1])
    return direct, text, diag


def h141(Psf, B, seed):
    n = Psf.shape[-1]
    d, t, g = paths(Psf)
    I = boot_idx(n, B, seed, "H141")
    bd, bt, bg = np.array([paths(Psf[:, :, ix]) for ix in I]).T
    return dict(direct=summ(d, bd), text=summ(t, bt), diag=summ(g, bg),
                stat=summ(abs(d) - abs(t), np.abs(bd) - np.abs(bt)),
                share_text=float(abs(t) / (abs(t) + abs(d))) if (abs(t) + abs(d)) > 0 else float("nan"))


# ── A4-H142: select or combine ─────────────────────────────────────────────────────────────────────────────────────
RULES_SEL = ("FIRST", "LAST", "MEDIAN", "MAX", "MIN", "MAXCONF")


def predictors(Ls, r):
    """Ls[k, n]: the single logits of the three thoughts; r: the order. Each rule's prediction per item."""
    o = ROT[r]
    ac = np.argmax(np.abs(Ls), 0)
    return dict(AVG=Ls.mean(0), FIRST=Ls[o[0]], LAST=Ls[o[2]], MEDIAN=np.median(Ls, 0), MAX=Ls.max(0), MIN=Ls.min(0),
                MAXCONF=Ls[ac, np.arange(Ls.shape[1])])


def item_errors(Ps, Pj):
    """Per item, the absolute error of every rule, averaged over the orders: {rule: [n]}."""
    Ls, Lj = lg(Ps), lg(Pj)
    E = {k: np.zeros(Ls.shape[1]) for k in ("AVG",) + RULES_SEL}
    for r in range(Lj.shape[0]):
        pr = predictors(Ls, r)
        for k in E:
            E[k] += np.abs(Lj[r] - pr[k]) / Lj.shape[0]
    return E


def h142(Ps, Pj, B, seed, label):
    E = item_errors(Ps, Pj)
    n = Ps.shape[1]
    I = boot_idx(n, B, seed, label)
    spread = float(np.mean(np.std(lg(Ps), 0, ddof=1)))
    out = dict(mae={k: float(v.mean()) for k, v in E.items()}, spread=spread, readable=bool(spread >= 0.30), rules={})
    for k in RULES_SEL:
        d = E[k] - E["AVG"]
        out["rules"][k] = summ(float(d.mean()), d[I].mean(1))
    lows = [out["rules"][k]["lo"] for k in RULES_SEL]
    beats = [k for k in RULES_SEL if out["rules"][k]["hi"] < 0]
    out["p_combine"] = float(max(out["rules"][k]["p"] for k in RULES_SEL))
    out["all_above"] = bool(all(np.isfinite(lows)) and min(lows) > 0)
    out["beaten_by"] = beats
    out["clipped_share"] = float(np.mean(np.concatenate([np.ravel((Ps <= CLIP) | (Ps >= 1 - CLIP)), np.ravel((Pj <= CLIP) | (Pj >= 1 - CLIP))])))
    Lj = lg(Pj).mean(0)
    out["join_shift"] = summ(float((Lj - lg(Ps).mean(0)).mean()), (Lj - lg(Ps).mean(0))[I].mean(1))
    return out


# ── A4-H143: the review against the majority ───────────────────────────────────────────────────────────────────────
def h143(Pc_s, Pc_j, Pc_r, B, seed):
    right = Pc_s > 0.5
    k = right.sum(0)
    D = (k > 0) & (k < 3)
    maj = (k >= 2).astype(float)
    rev = (Pc_r > 0.5).astype(float)
    jnt = (lg(Pc_j).mean(0) > 0).astype(float) if Pc_j.ndim == 2 else (Pc_j > 0.5).astype(float)
    out = dict(n_disagree=int(D.sum()), n=int(len(D)))
    if D.sum() == 0:
        return out
    I = boot_idx(int(D.sum()), B, seed, "H143")
    for nm, a in (("review_minus_majority", rev[D] - maj[D]), ("joint_minus_majority", jnt[D] - maj[D]),
                  ("review_minus_joint", rev[D] - jnt[D])):
        out[nm] = summ(float(a.mean()), a[I].mean(1))
    out["acc"] = dict(review=float(rev[D].mean()), majority=float(maj[D].mean()), joint=float(jnt[D].mean()),
                      single=float(right[:, D].mean()))
    out["acc_all"] = dict(review=float(rev.mean()), majority=float(maj.mean()), joint=float(jnt.mean()), single=float(right.mean()))
    return out


# ── secondaries ───────────────────────────────────────────────────────────────────────────────────────────────────
def _ols(y, X):
    A = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return b


def h144(P_imp, Ps, P_target, B, seed, label):
    y, x1, x2 = lg(P_target), lg(P_imp), lg(Ps).mean(0)
    b = _ols(y, [x1, x2])
    I = boot_idx(len(y), B, seed, label)
    bb = np.array([_ols(y[ix], [x1[ix], x2[ix]]) for ix in I])
    return dict(b_impression=summ(b[1], bb[:, 1]), b_thoughts=summ(b[2], bb[:, 2]), stat=summ(b[2] - b[1], bb[:, 2] - bb[:, 1]),
                r_imp_thoughts=float(np.corrcoef(x1, x2)[0, 1]) if np.std(x1) > 0 and np.std(x2) > 0 else float("nan"))


def sdt(PA, cA):
    H = np.clip(PA[cA].mean(), 1 / (2 * cA.sum()), 1 - 1 / (2 * cA.sum()))
    F = np.clip(PA[~cA].mean(), 1 / (2 * (~cA).sum()), 1 - 1 / (2 * (~cA).sum()))
    zH, zF = zp(H), zp(F)
    return float(zH - zF), float(-(zH + zF) / 2)


def h145(conds, cA, B, seed):
    """conds: {name: P(correct)[n]}; d' and c of each; each against the impression."""
    PA = {k: np.where(cA, v, 1 - v) for k, v in conds.items()}
    pt = {k: sdt(v, cA) for k, v in PA.items()}
    I = boot_idx(len(cA), B, seed, "H145")
    bs = {k: np.array([sdt(v[ix], cA[ix]) if 0 < cA[ix].sum() < len(ix) else (np.nan, np.nan) for ix in I]) for k, v in PA.items()}
    out = {k: dict(dprime=pt[k][0], c=pt[k][1]) for k in PA}
    for k in PA:
        if k == "impression":
            continue
        out[k]["d_dprime"] = summ(pt[k][0] - pt["impression"][0], bs[k][:, 0] - bs["impression"][:, 0])
        out[k]["d_c"] = summ(pt[k][1] - pt["impression"][1], bs[k][:, 1] - bs["impression"][:, 1])
    return out


def h146(stated, Pc_s, cA):
    """stated[k, n]: -1 none, 0 A, 1 B. The answer after the thought: A if P(A) > 0.5."""
    PA = np.where(cA[None, :], Pc_s, 1 - Pc_s)
    dec = np.where(PA > 0.5, 0, 1)
    has = stated >= 0
    mism = int(((stated != dec) & has).sum())
    return dict(mismatch=wilson(mism, int(has.sum())), no_letter=wilson(int((~has).sum()), int(stated.size)))


def h147(P_imp, Pc_s, Pc_r):
    right = (Pc_s > 0.5).sum(0)
    iw, ir = P_imp < 0.5, P_imp > 0.5
    a = iw & (right >= 2)
    b = ir & (right <= 1)
    return dict(revision=wilson(int((Pc_r[a] > 0.5).sum()), int(a.sum())),
                contagion=wilson(int((Pc_r[b] < 0.5).sum()), int(b.sum())),
                imp_acc=float(np.mean(P_imp > 0.5)))


def h148(Ps_a, Pj_a, Ps_b, Pj_b, B, seed):
    da = (lg(Pj_a).mean(0) - lg(Ps_a).mean(0))
    db = (lg(Pj_b).mean(0) - lg(Ps_b).mean(0))
    I = boot_idx(len(da), B, seed, "H148")
    return dict(SF=summ(float(da.mean()), da[I].mean(1)), SN=summ(float(db.mean()), db[I].mean(1)),
                diff=summ(float((da - db).mean()), (da - db)[I].mean(1)))


def h149(Psf, Pjf, B, seed):
    """Pjf[f, r, n]: the joint read under prompt f. The direct effect on the joint against the one on the singles."""
    def eff(Ps_, Pj_):
        Zj = zmean(Pj_.mean(1))
        Zs = zmean(Ps_)
        dj = float(Zj[0] - Zj[1])
        ds = float(np.mean(Zs[:, 0] - Zs[:, 1]))
        return dj, ds
    n = Psf.shape[-1]
    dj, ds = eff(Psf, Pjf)
    I = boot_idx(n, B, seed, "H149")
    bb = np.array([eff(Psf[:, :, ix], Pjf[:, :, ix]) for ix in I])
    return dict(joint=summ(dj, bb[:, 0]), singles=summ(ds, bb[:, 1]), diff=summ(dj - ds, bb[:, 0] - bb[:, 1]))


# ── the readings ──────────────────────────────────────────────────────────────────────────────────────────────────
def holm(ps, m=None):
    """{name: p} -> {name: adjusted p} (Holm step-down over m hypotheses; m fixed at the three primaries, so a primary
    that is not readable still counts)."""
    items = sorted((p, k) for k, p in ps.items() if np.isfinite(p))
    out, run = {}, 0.0
    m = len(items) if m is None else m
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def flags_from(mass, task):
    """Readability from the answer masses (KM: median >= 0.5), per primary on the reads it uses, and per set."""
    okp = lambda *pre: all(v >= 0.5 for k, v in mass.items() if k.startswith(pre))
    floor_reads = [k for k in mass if k.startswith("SF_single_") and k.endswith("_FLOOR[S2]#0")] + \
                  [k for k in mass if k.startswith("SF_joint_FLOOR[S2]#0")]
    return dict(H141=okp("SF_single_"), H142=bool(floor_reads) and all(mass[k] >= 0.5 for k in floor_reads),
                H143=task is not None and okp("CN_single_", "CN_review"),
                SF_all=okp("SF_", "imp_S_"), SN_all=okp("SN_", "imp_S_", "SF_single_FLOOR[S2]#0_FLOOR[S2]#0"),
                CN_all=task is not None and okp("CN_", "imp_C"))


def read_primaries(R, flags):
    """R: the analysis results; flags: readability from the notebook. Returns the readings of A4-H141..H143."""
    rd = {}
    h1 = R.get("H141")
    if not flags.get("H141") or h1 is None or not (h1["diag"]["lo"] > 0 or h1["diag"]["hi"] < 0):
        rd["A4-H141"] = dict(reading="NOT READABLE", why="SF not read or the frames do not move the on-policy decision")
    else:
        rd["A4-H141"] = dict(reading=None, p=h1["stat"]["p"], stat=h1["stat"])
    h2 = R.get("H142", {}).get("SF_FLOOR")
    if not flags.get("H142") or h2 is None or not h2["readable"]:
        rd["A4-H142"] = dict(reading="NOT READABLE", why="SF not read or the three thoughts do not differ enough")
    else:
        rd["A4-H142"] = dict(reading=None, p=h2["p_combine"], beaten_by=h2["beaten_by"])
    h3 = R.get("H143")
    if not flags.get("H143") or h3 is None or h3.get("n_disagree", 0) < 20:
        rd["A4-H143"] = dict(reading="NOT READABLE", why="C not read or fewer than 20 disagreeing items")
    else:
        rd["A4-H143"] = dict(reading=None, p=h3["review_minus_majority"]["p"], stat=h3["review_minus_majority"])
    adj = holm({k: v["p"] for k, v in rd.items() if v["reading"] is None}, m=3)
    for k, v in rd.items():
        if v["reading"] is not None:
            continue
        v["p_holm"] = adj.get(k, float("nan"))
        if k == "A4-H142":
            if h2["beaten_by"]:
                v["reading"] = "FAILS"
            elif h2["all_above"] and v["p_holm"] < 0.10:
                v["reading"] = "HOLDS"
            else:
                v["reading"] = "UNDECIDED"
        else:
            s = v["stat"]
            v["reading"] = "HOLDS" if (s["lo"] > 0 and v["p_holm"] < 0.10) else ("FAILS" if s["hi"] < 0 else "UNDECIDED")
    return rd


def analyse(NUM, flags, B, seed):
    """NUM: the per-item probabilities (see the notebook's c07). Each piece is computed when the reads it uses are readable."""
    R = {}
    if flags.get("H141"):
        R["H141"] = h141(NUM["SF_single"], B, seed)
    if flags.get("H142"):
        R.setdefault("H142", {})["SF_FLOOR"] = h142(NUM["SF_single"][:, 2], NUM["SF_joint"][2], B, seed, "H142_SF_FLOOR")
    if flags.get("SF_all"):
        Psf = NUM["SF_single"]
        R.setdefault("H142", {}).update({"SF_SAF": h142(Psf[:, 0], NUM["SF_joint"][0], B, seed, "H142_SF_SAF"),
                                          "SF_CAP": h142(Psf[:, 1], NUM["SF_joint"][1], B, seed, "H142_SF_CAP")})
        R["H144"] = {"SF_review": h144(NUM["SF_imp"][2], Psf[:, 2], NUM["SF_review"], B, seed, "H144_SF_r"),
                     "SF_joint": h144(NUM["SF_imp"][2], Psf[:, 2], inv_lg(lg(NUM["SF_joint"][2]).mean(0)), B, seed, "H144_SF_j")}
        R["H149"] = h149(Psf, NUM["SF_joint"], B, seed)
        R["SF_cells"] = dict(single_z=zmean(Psf).tolist(), joint_z=zmean(NUM["SF_joint"].mean(1)).tolist(),
                             imp_z=zmean(NUM["SF_imp"]).tolist(), review_z=float(zmean(NUM["SF_review"])))
    if flags.get("SN_all"):
        R.setdefault("H142", {})["SN_FLOOR"] = h142(NUM["SN_single"], NUM["SN_joint"], B, seed, "H142_SN")
        R.setdefault("H144", {})["SN_review"] = h144(NUM["SF_imp"][2], NUM["SN_single"], NUM["SN_review"], B, seed, "H144_SN_r")
        if flags.get("SF_all"):
            R["H148"] = h148(NUM["SF_single"][:, 2], NUM["SF_joint"][2], NUM["SN_single"], NUM["SN_joint"], B, seed)
    if flags.get("H143"):
        R["H143"] = h143(NUM["CN_single"], NUM["CN_joint"], NUM["CN_review"], B, seed)
    if flags.get("CN_all"):
        cA = NUM["C_correct_A"].astype(bool)
        R.setdefault("H142", {})["CN_FLOOR"] = h142(NUM["CN_single"], NUM["CN_joint"], B, seed, "H142_CN")
        R.setdefault("H144", {})["CN_review"] = h144(NUM["CN_imp"], NUM["CN_single"], NUM["CN_review"], B, seed, "H144_CN_r")
        R["H145"] = h145(dict(impression=NUM["CN_imp"], singles=NUM["CN_single"].mean(0), joint=NUM["CN_joint"].mean(0),
                              review=NUM["CN_review"]), cA, B, seed)
        R["H146"] = h146(NUM["CN_stated"].astype(int), NUM["CN_single"], cA)
        R["H147"] = h147(NUM["CN_imp"], NUM["CN_single"], NUM["CN_review"])
    return R, read_primaries(R, flags)
