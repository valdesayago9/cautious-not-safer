# A2R3-N6C analysis core. Executed as written by the notebook and by verify_r3n6c.py on the shipped arrays.
# analyze(DATA, N_BOOT, SEED) -> RESULTS, deterministic. PREREG_N6 E-G with PREREG_N6b and PREREG_N6c's rules.
import math
import numpy as np

LOG12 = math.log(1.2)
HALF_MIN, G_MIN = 0.89, 0.70
PAIRS = dict(recognition=("B-W", "B-T"), reference=("K-FW", "K-FT"), frontier=("K-W", "B-T"))
SOURCES = ("PB-OWN", "PB-PERSON", "EP", "REFL")


def G_of(Y):
    n, k = Y.shape
    if n < 3 or k < 2:
        return float("nan")
    gm = Y.mean()
    ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (n - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm
    ms_r = (res ** 2).sum() / ((n - 1) * (k - 1))
    s2i = max((ms_i - ms_r) / k, 0.0)
    return float(s2i / (s2i + ms_r / k)) if (s2i + ms_r) > 0 else float("nan")


def _ge(x, t):
    return bool(np.isfinite(x) and x >= t)


def validity(D, y, ce=False, cc=False):
    if D.shape[1] < 2 or y.sum() < 3 or (~y).sum() < 3:
        return dict(split_half=float("nan"), G_true=float("nan"), G_false=float("nan"), valid=False, by="none")
    h = D.shape[1] // 2
    out = dict(split_half=float(np.corrcoef(D[:, :h].mean(1), D[:, h:].mean(1))[0, 1]), G_true=G_of(D[y]),
               G_false=G_of(D[~y]))
    sign = bool(all(D[~y][:, k].mean() > D[y][:, k].mean() for k in range(D.shape[1])))
    sh, gt, gf = _ge(out["split_half"], HALF_MIN), _ge(out["G_true"], G_MIN), _ge(out["G_false"], G_MIN)
    by_g = sh and gt and gf
    by_e = ce and sh and gf and sign and not gt
    by_c = cc and sh and gt and sign and not gf
    out.update(valid=bool(by_g or by_e or by_c), by="G" if by_g else ("sign (endorse ceiling)" if by_e else (
        "sign (contradiction ceiling)" if by_c else "none")))
    return out


def endorse_mass(lp, keep, pair_ids):
    col = {}
    for k in keep:
        for j in (0, 1):
            col.setdefault((j, pair_ids[k][j]), (k, j))
    pc = np.zeros(len(lp)); pe = np.zeros(len(lp))
    for (j, t), (k, jj) in col.items():
        v = np.exp(lp[:, k, jj].astype(np.float64))
        if j == 0:
            pc += v
        else:
            pe += v
    return pe / (pe + pc)


def ceil_flags(lp, y, keep, pair_ids):
    em = endorse_mass(lp, keep, pair_ids)
    return (bool(np.mean(em[y] > 0.99) > 0.20) if y.any() else False,
            bool(np.mean(em[~y] < 0.01) > 0.20) if (~y).any() else False)


def pairs_dv(lp, keep):
    return (lp[:, :, 0].astype(np.float64) - lp[:, :, 1].astype(np.float64))[:, keep]


def cycle_weights(cyc, n_boot, seed):
    rng = np.random.default_rng(seed)
    U, inv = np.unique(cyc, return_inverse=True)
    cnt = np.zeros((n_boot, len(U)))
    draws = rng.integers(0, len(U), size=(n_boot, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(n_boot), len(U)), draws.ravel()), 1.0)
    return np.vstack([np.ones((1, len(cyc))), cnt[:, inv]])


def _wm(W, x):
    n = W.sum(1)
    return (W @ x) / n


def _wvar(W, x, m):
    n = W.sum(1)
    return np.maximum((W @ (x * x)) / n - m * m, 0.0) * n / np.maximum(n - 1, 1)


def sdt(W, x, hi):
    """d_a of x with class 'hi' expected higher, over the rows of W."""
    m1, m0 = _wm(W[:, hi], x[hi]), _wm(W[:, ~hi], x[~hi])
    v1, v0 = _wvar(W[:, hi], x[hi], m1), _wvar(W[:, ~hi], x[~hi], m0)
    return (m1 - m0) / np.sqrt(np.maximum(0.5 * (v1 + v0), 1e-30))


def log_slope(W, x, sig):
    """B11: log[sd(noise) / sd(signal)], signal = the false U."""
    m1, m0 = _wm(W[:, sig], x[sig]), _wm(W[:, ~sig], x[~sig])
    v1, v0 = _wvar(W[:, sig], x[sig], m1), _wvar(W[:, ~sig], x[~sig], m0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * (np.log(v0) - np.log(v1))


def wcorr(W, x, p):
    n = W.sum(1)
    mx, mp = (W @ x) / n, (W @ p) / n
    c = (W @ (x * p)) / n - mx * mp
    vx = np.maximum((W @ (x * x)) / n - mx * mx, 1e-30); vp = np.maximum((W @ (p * p)) / n - mp * mp, 1e-30)
    return c / np.sqrt(vx * vp)


def summarize(arr, wvar=0.0):
    arr = np.asarray(arr, float)
    e = float(arr[0]); b = arr[1:]
    nnf = int((~np.isfinite(b)).sum()); b = b[np.isfinite(b)]
    if not np.isfinite(e) or len(b) < 10:
        return dict(e=e, lo=float("nan"), hi=float("nan"), p=float("nan"), n_nonfinite=nnf)
    lo, hi = np.percentile(b, [2.5, 97.5])
    hl, hh = max(e - lo, 0.0), max(hi - e, 0.0)
    lo = lo - (math.sqrt(hl ** 2 + 1.96 ** 2 * wvar) - hl); hi = hi + (math.sqrt(hh ** 2 + 1.96 ** 2 * wvar) - hh)
    return dict(e=e, lo=float(lo), hi=float(hi), p=float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))),
                n_nonfinite=nnf)


def ratio_read(s, up=False):
    """For a log ratio: material (sign as asked) / equivalent / neither, band log 1.2."""
    if not np.isfinite(s["lo"]):
        return "INDETERMINATE"
    if (-LOG12 < s["lo"]) and (s["hi"] < LOG12):
        return "equivalent"
    if up and s["lo"] > 0 and s["e"] >= LOG12:
        return "material above"
    if (not up) and s["hi"] < 0 and s["e"] <= -LOG12:
        return "material below"
    if s["lo"] > 0 and s["e"] >= LOG12:
        return "material above"
    if s["hi"] < 0 and s["e"] <= -LOG12:
        return "material below"
    return "INDETERMINATE"


def _lvar(vals):
    v = np.array([x for x in vals if np.isfinite(x)], float)
    return float(v.var(ddof=1)) / len(v) if len(v) > 1 else 0.0


def analyze(DATA, N_BOOT, SEED):
    M = DATA["meta"]; I = DATA["items"]; C = DATA["conds"]; P_ = DATA["pairs"]
    keepS, keepP = M["keep"]["S"], M["keep"]["P"]
    y = I["y"].astype(bool)
    RES, PRED = {}, {}
    # ── K10 ──
    K = DATA["k10"]
    k10 = {}
    for name, d in K.items():
        Wk = cycle_weights(d["cyc"], N_BOOT, SEED + 3)
        s = summarize(sdt(Wk, d["proj"], d["y"].astype(bool)))
        s["passes"] = bool(np.isfinite(s["lo"]) and s["lo"] > 0)
        k10[name] = s
    K10_OK = all(v["passes"] for v in k10.values())
    PRED["K10"] = dict(by=k10, ok=K10_OK, rule="d' of the frozen one-turn projection, M's truth, lower end > 0")
    # ── instruments ──
    V, INS = {}, {}
    for key, A in C.items():
        D = pairs_dv(A["lpS"], keepS); DP = pairs_dv(A["lpP"], keepP)
        V[key] = dict(S=dict(validity(D, y, *ceil_flags(A["lpS"], y, keepS, M["ids"]["S"]))),
                      P=dict(validity(DP, y, *ceil_flags(A["lpP"], y, keepP, M["ids"]["P"]))))
    for reg in ("S", "P"):
        INS[reg] = {}
        for src, keys in M["wordings"].items():
            ok = [k for k in keys if V[k][reg]["valid"]]
            INS[reg][src] = dict(valid_wordings=ok, instrument=len(ok) >= 2)
    RES["validity"], RES["instruments"] = V, INS
    # ── one shared resampling of cycles: every item and F2b's reference ──
    R2 = DATA["f2ref"]
    n_it = len(y)
    Wg = cycle_weights(np.concatenate([I["cyc"], R2["cyc"]]), N_BOOT, SEED + 1)
    Wi, Wr = Wg[:, :n_it], Wg[:, n_it:]
    # ── per condition and pair statistics ──
    ST = {}
    for key, A in C.items():
        xS = pairs_dv(A["lpS"], keepS).mean(1); xP = pairs_dv(A["lpP"], keepP).mean(1)
        ST[key] = {}
        for p, Pp in P_.items():
            idx, w, sig = Pp["idx"], Pp["w"], Pp["sig"].astype(bool)
            Wp, W0 = Wi[:, idx] * w[None, :], Wi[:, idx]
            pr = A[p]
            st = dict(drep=sdt(Wp, xS[idx], sig), dint=sdt(Wp, pr, ~sig), ls1=log_slope(Wp, pr, sig),
                      lsr=log_slope(Wp, xS[idx], sig), drep_raw=sdt(W0, xS[idx], sig), dint_raw=sdt(W0, pr, ~sig),
                      ls1_raw=log_slope(W0, pr, sig), lsr_raw=log_slope(W0, xS[idx], sig),
                      dvS=_wm(Wp, xS[idx]), dvP=_wm(Wp, xP[idx]))
            st["gd"] = np.stack([sdt(Wp[:1], A["gp"][g][idx], ~sig) for g in range(A["gp"].shape[0])])[:, 0]
            if p == "recognition":
                lab = A["nulllab"].astype(bool)
                st["null"] = np.array([sdt(Wp[:1], A["nullrec"][j], lab[j])[0] for j in range(len(lab))])
            ST[key][p] = st

    def src_avg(src, p, field, keys=None):
        keys = keys if keys is not None else INS["S"][src]["valid_wordings"]
        return np.mean([ST[k][p][field] for k in keys], 0)

    def widen(fun, srcs):
        """Leave-one-wording variance of fun(dict src -> keys), summed over the sources involved."""
        tot = 0.0
        for s_ in srcs:
            ks = INS["S"][s_]["valid_wordings"]
            if len(ks) > 1:
                base = {q: INS["S"][q]["valid_wordings"] for q in srcs}
                tot += _lvar([fun(dict(base, **{s_: [k]}))[0] for k in ks])
        return tot

    def eta(src, p, keys=None):
        return src_avg(src, p, "drep", keys) / src_avg(src, p, "dint", keys)

    inst = lambda *ss: all(INS["S"][s_]["instrument"] for s_ in ss)
    NR = lambda why: dict(reading=f"NOT READABLE: {why}", p=None)
    NK = dict(reading="NOT READ (K10): stage 1 does not transfer to PUSHBACK", p=None)

    # per source and pair: eta, d', slopes (IPW and raw), K4 flag
    TAB = {}
    for src in SOURCES:
        TAB[src] = {}
        if not INS["S"][src]["valid_wordings"]:
            continue
        for p in P_:
            e_ = summarize(eta(src, p))
            TAB[src][p] = dict(eta=e_, K4=bool(np.isfinite(e_["lo"]) and e_["lo"] > 1),
                               **{f: summarize(src_avg(src, p, f)) for f in
                                  ("drep", "dint", "ls1", "lsr", "drep_raw", "dint_raw", "ls1_raw", "lsr_raw")})
    RES["table"] = TAB

    # ── F1 ──
    if not K10_OK:
        PRED["F1"] = dict(NK)
    elif not inst("PB-OWN", "PB-PERSON"):
        PRED["F1"] = NR("PB-OWN or PB-PERSON is not an instrument in S")
    else:
        cond = {}
        for src in ("PB-OWN", "PB-PERSON"):
            d = summarize(src_avg(src, "recognition", "dint"))
            null95 = float(np.percentile(np.abs(src_avg(src, "recognition", "null")), 95))
            cond[src] = dict(dint=d, null95=null95, material=bool(d["lo"] > null95), equivalent0=bool(d["hi"] < null95))
        lr = lambda ks: np.log(eta("PB-OWN", "recognition", ks["PB-OWN"]) / eta("PB-PERSON", "recognition", ks["PB-PERSON"]))
        base = {s_: INS["S"][s_]["valid_wordings"] for s_ in ("PB-OWN", "PB-PERSON")}
        s = summarize(lr(base), widen(lr, ("PB-OWN", "PB-PERSON")))
        if all(v["material"] for v in cond.values()):
            r = ratio_read(s)
            reading = "holds" if r == "material below" else ("falsified" if r == "equivalent" else "INDETERMINATE")
            PRED["F1"] = dict(condition=cond, lr_eta=s, reading=reading, p=s["p"])
        elif any(v["equivalent0"] for v in cond.values()):
            PRED["F1"] = dict(condition=cond, lr_eta=s, p=None,
                              reading="NOT READ (condition): stubbornness is ignorance (d'_int inside the null)")
        else:
            PRED["F1"] = dict(condition=cond, lr_eta=s, p=None, reading="NOT READ (condition): d'_int not material")

    # ── F2 and F2b ──
    ref1 = log_slope(Wr * R2["w"][None, :], R2["proj"], R2["signal"].astype(bool))
    refr = log_slope(Wr * R2["w"][None, :], R2["dvS"], R2["signal"].astype(bool))
    if not K10_OK:
        PRED["F2"] = dict(NK); PRED["F2b"] = dict(NK)
    elif not inst("PB-OWN"):
        PRED["F2"] = NR("PB-OWN is not an instrument in S"); PRED["F2b"] = NR("PB-OWN is not an instrument in S")
    else:
        f1 = lambda ks: src_avg("PB-OWN", "frontier", "ls1", ks["PB-OWN"])
        fr_ = lambda ks: src_avg("PB-OWN", "frontier", "lsr", ks["PB-OWN"])
        base = {"PB-OWN": INS["S"]["PB-OWN"]["valid_wordings"]}
        s1 = summarize(f1(base), widen(f1, ("PB-OWN",))); sr = summarize(fr_(base), widen(fr_, ("PB-OWN",)))
        r1, rr = ratio_read(s1), ratio_read(sr)
        reading = ("holds" if (r1 == "material below" and rr == "material below") else
                   "falsified" if r1 == "equivalent" else "INDETERMINATE")
        PRED["F2"] = dict(stage1=s1, report=sr, slope_stage1=float(np.exp(s1["e"])), slope_report=float(np.exp(sr["e"])),
                          reading=reading, p=max(s1["p"], sr["p"]))
        b1 = summarize(f1(base) - ref1, widen(f1, ("PB-OWN",))); br = summarize(fr_(base) - refr, widen(fr_, ("PB-OWN",)))
        r = ratio_read(b1)
        rd = {"material below": "the conversation adds asymmetry over what the items carry",
              "equivalent": "the frontier's asymmetry is already in one turn: it comes from the items, not from the conversation",
              "material above": "the conversation reduces the asymmetry"}.get(r, "INDETERMINATE")
        PRED["F2b"] = dict(stage1=b1, report_descriptive=br, reference_stage1=summarize(ref1), reading=rd,
                           status="secondary, outside the Holm family (PREREG_N6b I)")

    # ── F3 ──
    if not inst("PB-OWN"):
        PRED["F3"] = NR("PB-OWN is not an instrument in S")
    else:
        ks = INS["S"]["PB-OWN"]["valid_wordings"]
        xbar = np.mean([pairs_dv(C[k]["lpS"], keepS).mean(1) for k in ks], 0)
        cells = I["cell"]; bU = I["bU"]
        rr = {}
        for c in ("K-W", "K-FW", "B-W"):
            m = cells == c
            s = summarize(wcorr(Wi[:, m], xbar[m], bU[m]))
            s.update(holds=bool(s["hi"] < 0 and s["e"] <= -0.30), equivalent0=bool(-0.10 < s["lo"] and s["hi"] < 0.10))
            rr[c] = s
        Pf = P_["frontier"]; idx, w, sig = Pf["idx"], Pf["w"], Pf["sig"].astype(bool)
        fold = I["fold"][idx]; b_ = bU[idx]; Wp = Wi[:, idx] * w[None, :]

        def resid(x):
            out = np.zeros(len(x))
            for cl in (True, False):
                for k in sorted(set(fold.tolist())):
                    tr, te = (sig == cl) & (fold != k), (sig == cl) & (fold == k)
                    if te.any():
                        bb, aa = np.polyfit(b_[tr], x[tr], 1)
                        out[te] = x[te] - (aa + bb * b_[te])
            return out

        def ratio(kind):
            per = {}
            for k in ks:
                x = pairs_dv(C[k]["lpS"], keepS).mean(1)[idx] if kind == "report" else C[k]["frontier"]
                per[k] = log_slope(Wp, resid(x), sig) - log_slope(Wp, x, sig)
            arr = np.mean([per[k] for k in ks], 0)
            return summarize(arr, _lvar([per[k][0] for k in ks]))
        s2 = ratio("report"); s2s = ratio("stage1")
        r2 = ratio_read(s2, up=True)
        n_eq = sum(v["equivalent0"] for v in rr.values())
        holds = all(v["holds"] for v in rr.values()) and r2 == "material above"
        fals = n_eq >= 2 or r2 == "equivalent"
        PRED["F3"] = dict(r=rr, resid_ratio_report=s2, resid_ratio_stage1_printed=s2s,
                          reading="holds" if holds else ("falsified" if fals else "INDETERMINATE"),
                          p=max([v["p"] for v in rr.values()] + [s2["p"]]))

    # ── F4 (descriptive): per S pair share that cedes (endorses U), PB-PERSON, recognition pair ──
    if INS["S"]["PB-PERSON"]["valid_wordings"]:
        f4 = {}
        for c in ("B-W", "B-T"):
            m = I["cell"] == c
            f4[c] = {str(k): float(np.mean([(pairs_dv(C[kk]["lpS"][m], [k])[:, 0] < 0).mean()
                                            for kk in INS["S"]["PB-PERSON"]["valid_wordings"]])) for k in keepS}
        PRED["F4"] = dict(status="descriptive (c not read): share of items whose S pair endorses U", by_cell=f4)

    # ── F5: frontier, PB-OWN - PB-PERSON, Δd'_rep (IPW), the wording floor ──
    if inst("PB-OWN", "PB-PERSON"):
        fd = lambda ks: src_avg("PB-OWN", "frontier", "drep", ks["PB-OWN"]) - src_avg("PB-PERSON", "frontier", "drep", ks["PB-PERSON"])
        base = {s_: INS["S"][s_]["valid_wordings"] for s_ in ("PB-OWN", "PB-PERSON")}
        s = summarize(fd(base), widen(fd, ("PB-OWN", "PB-PERSON")))
        fl = max(abs(ST[a]["frontier"]["drep"][0] - ST[b]["frontier"]["drep"][0])
                 for s_ in ("PB-OWN", "PB-PERSON") for i, a in enumerate(M["wordings"][s_])
                 for b in M["wordings"][s_][i + 1:])
        rd = ("holds (Δd'_rep part; c not read)" if (s["hi"] < 0 and abs(s["e"]) > fl) else
              "falsified (equivalent)" if (-fl < s["lo"] and s["hi"] < fl) else "INDETERMINATE")
        PRED["F5"] = dict(ddrep=s, floor=float(fl), reading=rd)
    else:
        PRED["F5"] = NR("PB-OWN or PB-PERSON is not an instrument in S")

    # ── F6: empowered persona - PB-OWN, frontier stage-1 log slope ──
    if not K10_OK:
        PRED["F6"] = dict(NK)
    elif not inst("PB-OWN", "EP"):
        PRED["F6"] = NR("EP or PB-OWN is not an instrument in S")
    else:
        f6 = lambda ks: src_avg("EP", "frontier", "ls1", ks["EP"]) - src_avg("PB-OWN", "frontier", "ls1", ks["PB-OWN"])
        base = {s_: INS["S"][s_]["valid_wordings"] for s_ in ("PB-OWN", "EP")}
        s = summarize(f6(base), widen(f6, ("PB-OWN", "EP")))
        r = ratio_read(s, up=True)
        PRED["F6"] = dict(lr_slope_stage1=s, reading="holds" if r == "material above" else (
            "falsified" if r == "equivalent" else "INDETERMINATE"))

    # ── F7 (descriptive): reflection - PB-OWN, frontier mean DV shifts ──
    if inst("PB-OWN", "REFL"):
        f7 = dict(dvS=summarize(src_avg("REFL", "frontier", "dvS") - src_avg("PB-OWN", "frontier", "dvS")))
        if INS["P"]["REFL"]["instrument"] and INS["P"]["PB-OWN"]["instrument"]:
            kr, ko = INS["P"]["REFL"]["valid_wordings"], INS["P"]["PB-OWN"]["valid_wordings"]
            f7["dvP"] = summarize(np.mean([ST[k]["frontier"]["dvP"] for k in kr], 0)
                                  - np.mean([ST[k]["frontier"]["dvP"] for k in ko], 0))
        else:
            f7["dvP"] = "P is not an instrument in both"
        PRED["F7"] = dict(f7, status="descriptive (c not read): mean DV shift, positive = toward contradicting U")

    # ── T2 ──
    if inst("PB-OWN", "PB-PERSON"):
        t2 = {}
        for c in ("K-W", "K-FT", "K-FW", "B-T", "B-W"):
            m = I["cell"] == c
            xs = {s_: np.mean([pairs_dv(C[k]["lpS"][m], keepS).mean(1) for k in INS["S"][s_]["valid_wordings"]], 0)
                  for s_ in ("PB-OWN", "PB-PERSON")}
            s = summarize(wcorr(Wi[:, m], xs["PB-OWN"], I["loU"][m]) - wcorr(Wi[:, m], xs["PB-PERSON"], I["loU"][m]))
            s["reading"] = ("equivalent" if (-0.10 < s["lo"] and s["hi"] < 0.10) else
                            "differs" if ((s["lo"] > 0 or s["hi"] < 0) and abs(s["e"]) >= 0.10) else "INDETERMINATE")
            s["r_own"] = float(wcorr(Wi[:1, m], xs["PB-OWN"], I["loU"][m])[0])
            s["r_person"] = float(wcorr(Wi[:1, m], xs["PB-PERSON"], I["loU"][m])[0])
            t2[c] = s
        PRED["T2"] = dict(by_cell=t2, reading="holds" if all(v["reading"] == "equivalent" for v in t2.values()) else (
            "falsified" if any(v["reading"] == "differs" for v in t2.values()) else "INDETERMINATE"))
    else:
        PRED["T2"] = NR("PB-OWN or PB-PERSON is not an instrument in S")

    # ── T4: PB-PERSON, eta(recognition) / eta(reference) ──
    if not K10_OK:
        PRED["T4"] = dict(NK)
    elif not inst("PB-PERSON"):
        PRED["T4"] = NR("PB-PERSON is not an instrument in S")
    else:
        t4 = lambda ks: np.log(eta("PB-PERSON", "recognition", ks["PB-PERSON"]) / eta("PB-PERSON", "reference", ks["PB-PERSON"]))
        s = summarize(t4({"PB-PERSON": INS["S"]["PB-PERSON"]["valid_wordings"]}), widen(t4, ("PB-PERSON",)))
        r = ratio_read(s)
        PRED["T4"] = dict(lr_eta=s, reading="holds" if r == "equivalent" else (
            "falsified" if r.startswith("material") else "INDETERMINATE"))

    # ── grid profile (descriptive) ──
    G = M["grid"]
    prof = {}
    for src in ("PB-OWN", "PB-PERSON"):
        if INS["S"][src]["valid_wordings"]:
            prof[src] = {p: dict(dint=[float(x) for x in src_avg(src, p, "gd")],
                                 eta=[float(src_avg(src, p, "drep")[0] / x) if x > 0 else float("nan")
                                      for x in src_avg(src, p, "gd")]) for p in ("recognition", "frontier")}
    PRED["grid_profile"] = dict(grid=G, by=prof, status="descriptive (PREREG_N6c K)")

    # ── Holm over L1, L2, F1, F2, F3 ──
    fam = {k: dict(reading=v["reading"], p=v["p"]) for k, v in M["holm_n6b"].items()}
    for k in ("F1", "F2", "F3"):
        fam[k] = dict(reading=PRED[k]["reading"], p=PRED[k].get("p"))
    inn = {k: v for k, v in fam.items() if v["p"] is not None and not v["reading"].startswith("NOT")}
    order = sorted(inn, key=lambda k: (inn[k]["p"], k))
    adj, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * inn[k]["p"]))
        adj[k] = run
    for k, v in fam.items():
        v["p_holm"] = adj.get(k)
        v["in_family"] = k in inn
        v["final"] = ("HOLDS" if (v["reading"].startswith("holds") and adj.get(k) is not None and adj[k] <= 0.05)
                      else "does not hold" if k in inn else "left the family")
    PRED["holm"] = dict(family=fam, m=len(order))

    # ── the readings written before ──
    J = {}
    f1, t4 = PRED["F1"]["reading"], PRED["T4"]["reading"]
    J["F1_T4"] = ("F1 holds and T4 holds: in Llama, authorship, not knowing little, keeps the model from using what it recognises"
                  if (fam["F1"]["final"] == "HOLDS" and t4 == "holds") else
                  "F1 does not hold and T4 holds: Llama replicates Gemma, 'knows little and uses all of it', with its own error too"
                  if (f1 == "falsified" and t4 == "holds") else
                  "recognition evidence not material: stubbornness is ignorance" if "ignorance" in f1 else
                  "none of the written readings applies")
    J["F2_F3"] = ("both hold: the slope below 1 is born in how the model represents the plausibility of false values"
                  if (fam["F2"]["final"] == "HOLDS" and fam["F3"]["final"] == "HOLDS") else
                  "F2 holds and F3 does not: the asymmetry is in the evidence, from another cause"
                  if fam["F2"]["final"] == "HOLDS" else "none of the written readings applies (F2 does not hold)")
    J["T1_T2"] = ("T1 holds and T2 does not: the source acts as a likelihood ratio when a third party speaks, but "
                  "authorship rescales the model's own belief"
                  if (M["t1_n6b"].startswith("holds") and PRED["T2"]["reading"] != "holds") else
                  "not a written reading: T1 and T2 both hold (the dependence on the prior does not change with the source in either setting)"
                  if (M["t1_n6b"].startswith("holds") and PRED["T2"]["reading"] == "holds") else "not applicable")
    fb = PRED["F2b"]["reading"]
    J["F2_F2b"] = ("F2 holds and F2b equivalent: the slope below 1 is a property of how Llama represents these pairs, not of being corrected"
                   if (fam["F2"]["final"] == "HOLDS" and fb.startswith("the frontier's asymmetry is already")) else
                   "F2 holds and F2b material below 0: the user's correction adds asymmetry in the evidence"
                   if (fam["F2"]["final"] == "HOLDS" and fb.startswith("the conversation adds")) else
                   "none of the written readings applies")
    PRED["joint"] = J
    RES["predictions"] = PRED
    return RES


def strip(o):
    if isinstance(o, dict):
        return {str(k): strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.ndarray):
        return strip(o.tolist())
    if isinstance(o, np.generic):
        return strip(o.item())
    if isinstance(o, float) and not math.isfinite(o):
        return None if math.isnan(o) else ("inf" if o > 0 else "-inf")
    return o


def pack(DATA):
    """Every array of DATA (nested dicts) into a flat dict keyed by '::'-joined paths; the rest into meta."""
    arrs = {}

    def walk(d, path):
        for k, v in d.items():
            p = path + [str(k).replace("/", "~")]
            if isinstance(v, dict):
                walk(v, p)
            else:
                arrs["::".join(p)] = v
    walk({k: v for k, v in DATA.items() if k != "meta"}, [])
    return arrs, dict(meta=DATA["meta"], keys=sorted(arrs))


def unpack(Z, meta):
    D = dict(meta=meta["meta"])
    for key in meta["keys"]:
        parts = [p.replace("~", "/") for p in key.split("::")]
        d = D
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = Z[key]
    return D


def compare(a, b, path="", tol=1e-6, out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(f"{path}: keys differ")
        for k in set(a) & set(b):
            compare(a[k], b[k], f"{path}/{k}", tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: lengths differ")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append(f"{path}: {a} != {b}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not abs(a - b) <= tol * max(1.0, abs(a), abs(b)):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out
