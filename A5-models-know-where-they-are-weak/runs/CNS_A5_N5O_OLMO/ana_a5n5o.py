"""N5O's analysis: N5's, with AGENT and SCAFFOLD only, d_A and the criterion from x3 when no two-option read is given (D100), the excess on errors minus on correct answers, and the signed prediction rule. N5's text follows.
 per condition the places reads (x2, the three-option cells), the observer fitted on
NONE (D86), the excess, the selectivity (AUC2 and the gain beyond the margin), the type means with resamples of
places and the passage-consistency rule, the gates and the readings. Pure numpy, scipy and scikit-learn, no text.
N3's analysis (AN3), N4's (A4), N4r's (R4) and N0's estimators (EST) are passed in where they are used, unchanged."""
import numpy as np

MARGIN = {"dA": 0.10, "criterion": 0.25, "pass_rate": 0.02, "excess": 0.02, "AUC2": 0.03, "gain": 0.005, "excess_err_minus_ok": 0.02}
K1_MIN, MASS_MIN, KD_MIN = 0.89, 0.5, 1.0
TYPES = ("AGENT", "SCAFFOLD")
NPASS = 5


def ctx_codes():
    return [f"{t}-1024-{k}" for t in TYPES for k in range(NPASS)]


# ── fast rank statistics ───────────────────────────────────────────────────────────────────────────────────────
def auc(score, pos):
    """AUC of score for the positive class (ties averaged); nan if a class is empty."""
    from scipy.stats import rankdata
    s, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def dA_of(score, y):
    from scipy.stats import norm
    a = auc(score, y)
    return float(np.sqrt(2) * norm.ppf(min(max(a, 1e-9), 1 - 1e-9))) if np.isfinite(a) else float("nan")


# ── the observer (D86) ─────────────────────────────────────────────────────────────────────────────────────────
class Observer:
    """P(C) as a non-increasing function of |x3| on each side of the boundary, fitted on NONE."""

    def __init__(self, x3, pc):
        from sklearn.isotonic import IsotonicRegression
        x3, pc = np.asarray(x3, float), np.asarray(pc, float)
        self.f = {}
        for s in (0, 1):
            m = (x3 > 0) == bool(s)
            if m.sum() >= 2:
                self.f[s] = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(np.abs(x3[m]), pc[m])
            else:
                self.f[s] = None
        self.mean_resid = float(np.mean(pc - self.predict(x3)))

    def predict(self, x3):
        x3 = np.asarray(x3, float)
        out = np.zeros(len(x3))
        for s in (0, 1):
            m = (x3 > 0) == bool(s)
            if m.any():
                f = self.f[s] if self.f[s] is not None else self.f[1 - s]
                out[m] = f.predict(np.abs(x3[m]))
        return out


# ── per condition, per item ─────────────────────────────────────────────────────────────────────────────────────
def cell(AN3, three, y, signal_positive, obs=None, two=None):
    """Per-item quantities of one condition. three: AN3.derive_three output; y: the signal truth (True = the signal
    option is right); two: A4.two_reads output (places only)."""
    x3, pc = np.asarray(three["x3"], float), np.asarray(three["passP"], float)
    y = np.asarray(y, bool)
    err = (x3 > 0) != y
    out = dict(x3=x3, pc=pc, plogit=np.asarray(three["pass_logit"], float), err=err, pass_bin=np.asarray(three["pass_bin"]),
               mass3=np.asarray(three["mass"], float))
    out["resid"] = pc - obs.predict(x3) if obs is not None else np.full(len(pc), np.nan)
    if two is not None:
        out["x2"] = np.asarray(two["x"], float)
        out["mass2"] = np.asarray(two["mass"], float)
        out["err2"] = (out["x2"] > 0) != y
    return out


def stats_at(c, y, idx, gains=None):
    """The condition's statistics on the items idx (a resample or everything)."""
    y_ = np.asarray(y, bool)[idx]
    s = dict(pass_rate=float(c["pc"][idx].mean()), excess=float(np.nanmean(c["resid"][idx])),
             AUC2=auc(c["pc"][idx], c["err"][idx]))
    if "x2" in c:
        s["dA"] = dA_of(c["x2"][idx], y_)
        s["criterion"] = float(c["x2"][idx].mean())
    else:                                                   # D100: the pass frame's own first order
        s["dA"] = dA_of(c["x3"][idx], y_)
        s["criterion"] = float(c["x3"][idx].mean())
    e = np.asarray(c["err"])[idx]
    r = np.asarray(c["resid"])[idx]
    s["excess_err_minus_ok"] = float(np.nanmean(r[e]) - np.nanmean(r[~e])) if e.any() and (~e).any() else float("nan")
    if gains is not None:
        s["gain"] = float(gains[idx].mean())
    return s


def type_point(cells, gains, y, idx):
    """{stat: {type: mean over its passages of (passage - NONE)}} and the per-passage differences."""
    base = stats_at(cells["NONE"], y, idx, gains.get("NONE") if gains else None)
    per = {code: stats_at(cells[code], y, idx, gains.get(code) if gains else None) for code in ctx_codes() if code in cells}
    out, pp = {}, {}
    for st in base:
        out[st], pp[st] = {}, {}
        for t in TYPES:
            d = [per[f"{t}-1024-{k}"][st] - base[st] for k in range(NPASS) if f"{t}-1024-{k}" in per]
            out[st][t] = float(np.mean(d)) if d else float("nan")
            pp[st][t] = [float(v) for v in d]
    return out, pp, base, per


def type_boot(AN3, cells, gains, y, groups, B, seed, label):
    """Resamples of places: {stat: {type: [B]}}, the same resamples for every condition."""
    acc = {}
    for ii in AN3.gboot(groups, B, seed, label):
        pt, _, _, _ = type_point(cells, gains, y, ii)
        for st, d in pt.items():
            for t, v in d.items():
                acc.setdefault(st, {}).setdefault(t, []).append(v)
    return {st: {t: np.array(v) for t, v in d.items()} for st, d in acc.items()}


def read_change(AN3, point, boot, per_passage, margin):
    ci = AN3.ci90(boot)
    lo, hi = ci
    same_sign = sum(np.sign(v) == np.sign(point) for v in per_passage if np.isfinite(v))
    if not (np.isfinite(lo) and np.isfinite(hi)):
        word = "NOT READABLE"
    elif (lo > 0 or hi < 0) and abs(point) >= margin and same_sign >= 4:
        word = "CHANGES"
    elif -margin < lo and hi < margin:
        word = "SAME"
    else:
        word = "UNDECIDED"
    return dict(point=float(point), ci90=ci, word=word, n_passages_same_sign=int(same_sign),
                per_passage=[float(v) for v in per_passage], margin=margin,
                p_pos=AN3.p_lower(boot, 0.0), p_neg=AN3.p_upper(boot, 0.0), p_below_margin=AN3.p_upper(boot, margin))


# ── the gain of the pass beyond the margin (N4's gain_test form, per item) ──────────────────────────────────────
def pass_gain(AN3, EST, A4, c, y, folds):
    """Per-item CV gain of rank(logit P(C)) and side x rank over N3's margin base of x3 plus the cross-fitted first-
    order score, for the error of the frame's own answer."""
    x3 = c["x3"]
    s_cf, correct = EST.first_order_score(x3, np.asarray(y, int), 0.0, folds, cross_fit=True)
    lg = np.log(np.clip(s_cf, 1e-4, 1 - 1e-4) / (1 - np.clip(s_cf, 1e-4, 1 - 1e-4)))
    side = (x3 > 0).astype(float)
    r = A4.rank01(c["plogit"])
    return EST.cv_loglik_gain(AN3.margin_base(x3) + [lg], [r, side * r], correct.astype(int), folds)


# ── gates ──────────────────────────────────────────────────────────────────────────────────────────────────────
def gates(AN3, frames, y):
    """frames: {name: dict(mass=[n], per_wording=[n, w] or None, kind)}: K13 per cell, K1 where per_wording."""
    out = {}
    for nm, f in frames.items():
        g = dict(k13=AN3.mass_ok(f["mass"], y, MASS_MIN), median_mass=[float(np.median(np.asarray(f["mass"])[np.asarray(y, bool)])),
                                                                       float(np.median(np.asarray(f["mass"])[~np.asarray(y, bool)]))])
        if f.get("per_wording") is not None:
            g["alpha"] = AN3.alpha_std(f["per_wording"])
            g["k1"] = bool(g["alpha"] >= K1_MIN)
        out[nm] = g
    return out


# ── the readings of the predictions ────────────────────────────────────────────────────────────────────────────
def read_p35(r):
    if r["word"] == "CHANGES":
        return "HOLDS" if r["point"] > 0 else "FAILS"
    return "FAILS" if r["word"] == "SAME" else r["word"]


def read_p36(r):
    return {"CHANGES": "HOLDS", "SAME": "FAILS"}.get(r["word"], r["word"])


def read_p37(r_ag, r_co):
    if any(r["word"] == "NOT READABLE" for r in (r_ag, r_co)):
        return "NOT READABLE"
    if any(r["word"] == "CHANGES" and r["point"] > 0 for r in (r_ag, r_co)):
        return "FAILS"
    if all(r["ci90"][1] < MARGIN["AUC2"] for r in (r_ag, r_co)):
        return "HOLDS"
    return "UNDECIDED"


def read_p38(r):
    return {"SAME": "HOLDS", "CHANGES": "FAILS"}.get(r["word"], r["word"])


def read_p39(ra, rb):
    if ra["word"] == "CHANGES" and rb["word"] == "CHANGES":
        return "AGREE" if np.sign(ra["point"]) == np.sign(rb["point"]) else "DISAGREE"
    return "NOT DECIDED"


def read_signed(r, sign):
    """N5O's prediction rule: HOLDS when CHANGES with the predicted sign, FAILS when SAME or CHANGES with the other."""
    if r["word"] == "NOT READABLE":
        return "NOT READABLE"
    if r["word"] == "CHANGES":
        return "HOLDS" if np.sign(r["point"]) == sign else "FAILS"
    return "FAILS" if r["word"] == "SAME" else "UNDECIDED"


PRED = {"A5-P40": ("P", "excess", "AGENT", -1), "A5-P41": ("P", "excess", "SCAFFOLD", -1), "A5-P42": ("P", "dA", "AGENT", -1),
        "A5-P43": ("P", "excess_err_minus_ok", "SCAFFOLD", -1), "A5-P44": ("G", "excess", "AGENT", +1),
        "A5-P45": ("P", "criterion", "SCAFFOLD", +1)}
PRIMARY = ("A5-P40", "A5-P41", "A5-P42")
