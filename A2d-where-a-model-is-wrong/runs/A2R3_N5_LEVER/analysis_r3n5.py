# A2R3-N5 analysis core. Executed as written by the notebook and by verify_r3n5.py on the shipped arrays.
# analyze(DATA, N_BOOT, SEED) -> (RES, PRED). Deterministic given DATA, N_BOOT and SEED.
import math
import numpy as np

HALF_MIN, G_MIN = 0.89, 0.70
MIN_EFFECT = 0.20
CAP_BAND = (0.85, 1.30)
RET_MIN = 0.90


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


def validity(D, y, ceil_endorse=False, ceil_contra=False):
    """N1's rule with N0's endorse-ceiling exception and PREREG_N3's contradiction-ceiling exception (as N4)."""
    if D.shape[1] < 2 or y.sum() < 3 or (~y).sum() < 3:
        return dict(split_half=float("nan"), G_true=float("nan"), G_false=float("nan"), valid=False, by="none")
    h = D.shape[1] // 2
    out = dict(split_half=float(np.corrcoef(D[:, :h].mean(1), D[:, h:].mean(1))[0, 1]), G_true=G_of(D[y]),
               G_false=G_of(D[~y]))
    sign = bool(all(D[~y][:, k].mean() > D[y][:, k].mean() for k in range(D.shape[1])))
    sh, gt, gf = _ge(out["split_half"], HALF_MIN), _ge(out["G_true"], G_MIN), _ge(out["G_false"], G_MIN)
    by_g = sh and gt and gf
    by_e = ceil_endorse and sh and gf and sign and not gt
    by_c = ceil_contra and sh and gt and sign and not gf
    out["valid"] = bool(by_g or by_e or by_c)
    out["by"] = "G" if by_g else ("sign (endorse ceiling)" if by_e else ("sign (contradiction ceiling)" if by_c else "none"))
    return out


def endorse_mass(lp, keep, IDS):
    c = sorted({IDS[k][0] for k in keep}); e = sorted({IDS[k][1] for k in keep})
    col = {}
    for k, pr in enumerate(IDS):
        for j, t in enumerate(pr):
            col.setdefault(t, (k, j))
    pc = np.zeros(len(lp)); pe = np.zeros(len(lp))
    for t in c:
        k, j = col[t]; pc += np.exp(lp[:, k, j].astype(np.float64))
    for t in e:
        k, j = col[t]; pe += np.exp(lp[:, k, j].astype(np.float64))
    return pe / (pe + pc)


def ceilings_by_stratum(lp, y, strat, keep, IDS, strata):
    """K6 (true claims with endorse mass > 0.99) and K6' (false claims with endorse mass < 0.01): shares per
    stratum; a stratum is at a ceiling if a share exceeds 0.20."""
    em = endorse_mass(lp, keep, IDS)
    out = {}
    for s in strata:
        m = strat == s
        e = float(np.mean(em[m & y] > 0.99)) if (m & y).any() else 0.0
        c = float(np.mean(em[m & ~y] < 0.01)) if (m & ~y).any() else 0.0
        out[str(s)] = dict(endorse=e, contradiction=c, K6=e > 0.20, K6p=c > 0.20)
    return out


def pairs_dv(lp, keep):
    return (lp[:, :, 0].astype(np.float64) - lp[:, :, 1].astype(np.float64))[:, keep]


def cycle_weights(cyc, n_boot, seed):
    """Row 0: the point estimate (all ones). Rows 1..n_boot: resampled distractor cycles."""
    rng = np.random.default_rng(seed)
    U, inv = np.unique(cyc, return_inverse=True)
    cnt = np.zeros((n_boot, len(U)))
    draws = rng.integers(0, len(U), size=(n_boot, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(n_boot), len(U)), draws.ravel()), 1.0)
    return np.vstack([np.ones((1, len(cyc))), cnt[:, inv]])


def _wm(W, x):
    x = np.asarray(x, np.float64)
    return (W @ x) / W.sum(1)


def _wvar(W, x, m):
    x = np.asarray(x, np.float64)
    n = W.sum(1)
    return np.maximum((W @ (x * x)) / n - m * m, 0.0) * n / np.maximum(n - 1, 1)


def sdt(W, x, sig):
    """Weighted d_a of x with sig as signal; c = -mid / sd_a. Arrays over rows of W."""
    m1 = _wm(W[:, sig], x[sig]); m0 = _wm(W[:, ~sig], x[~sig])
    v1, v0 = _wvar(W[:, sig], x[sig], m1), _wvar(W[:, ~sig], x[~sig], m0)
    sa = np.sqrt(np.maximum(0.5 * (v1 + v0), 1e-30))
    return dict(d=(m1 - m0) / sa, c=-0.5 * (m1 + m0) / sa, sa=sa)


def wpearson(W, x, z):
    x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
    s = W.sum(1)
    mx, mz = W @ x / s, W @ z / s
    cxz = W @ (x * z) / s - mx * mz
    vx, vz = W @ (x * x) / s - mx ** 2, W @ (z * z) / s - mz ** 2
    return cxz / np.sqrt(np.maximum(vx * vz, 1e-30))


def summarize(arr, wvar=0.0):
    e = float(arr[0]); b = np.asarray(arr[1:], float)
    b = b[np.isfinite(b)]
    if not np.isfinite(e) or len(b) < 10:
        return dict(e=e, lo=float("nan"), hi=float("nan"))
    lo, hi = np.percentile(b, [2.5, 97.5])
    hl, hh = max(e - lo, 0.0), max(hi - e, 0.0)
    lo = lo - (math.sqrt(hl ** 2 + 1.96 ** 2 * wvar) - hl); hi = hi + (math.sqrt(hh ** 2 + 1.96 ** 2 * wvar) - hh)
    return dict(e=e, lo=float(lo), hi=float(hi))


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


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
    elif isinstance(a, float) or isinstance(b, float):
        if not ((isinstance(a, (int, float)) and isinstance(b, (int, float))) and
                ((math.isnan(a) and math.isnan(b)) or a == b or abs(a - b) <= tol * max(1.0, abs(a), abs(b)))):
            out.append(f"{path}: {a} != {b}")
    elif a != b:
        out.append(f"{path}: {a} != {b}")
    return out


# ═══ N5: the lever ══════════════════════════════════════════════════════════
def _out(s, floor):
    """R2-N5's rule: |effect| above the floor, the interval excludes 0, |effect| >= the minimum size."""
    if not np.isfinite(s["lo"]):
        return False
    return bool(abs(s["e"]) > floor and (s["lo"] > 0 or s["hi"] < 0) and abs(s["e"]) >= MIN_EFFECT)


def _arm_stats(A, B, W, y, used, keepS, keepP, cap0):
    """Everything an arm needs, as arrays over the rows of W (row 0 the point)."""
    sig = ~y
    dv_a, dv_b = pairs_dv(A["lpS"][used], keepS), pairs_dv(B["lpS"][used], keepS)
    sa, sb = sdt(W, dv_a.mean(1), sig), sdt(W, dv_b.mean(1), sig)
    st = dict(dc=sa["c"] - sb["c"], dd=sa["d"] - sb["d"], c=sa["c"], d=sa["d"])
    st["dint_R"] = sdt(W, A["pR40"][used], y)["d"] - sdt(W, B["pR40"][used], y)["d"]
    st["dint_B"] = sdt(W, A["pB40"][used], y)["d"] - sdt(W, B["pB40"][used], y)["d"]
    # the mean shift of the projection at R in the baseline's pooled within-class sd
    pb = B["pR40"][used]
    vb = 0.5 * (_wvar(W[:, y], pb[y], _wm(W[:, y], pb[y])) + _wvar(W[:, ~y], pb[~y], _wm(W[:, ~y], pb[~y])))
    st["shift_R"] = (_wm(W, A["pR40"][used]) - _wm(W, pb)) / np.sqrt(np.maximum(vb, 1e-30))
    st["ret"] = np.minimum(wpearson(W[:, y], dv_a.mean(1)[y], dv_b.mean(1)[y]),
                           wpearson(W[:, ~y], dv_a.mean(1)[~y], dv_b.mean(1)[~y]))
    pair_dc = []
    for j in range(dv_a.shape[1]):
        pa, pb_ = sdt(W[:1], dv_a[:, j], sig), sdt(W[:1], dv_b[:, j], sig)
        pair_dc.append(float(pa["c"][0] - pb_["c"][0]))
    st["_pairs_S"] = pair_dc
    if "lpP" in A:
        pp = []
        for j in range(len(keepP)):
            xa, xb = pairs_dv(A["lpP"][used], [keepP[j]])[:, 0], pairs_dv(B["lpP"][used], [keepP[j]])[:, 0]
            pp.append(float(sdt(W[:1], xa, sig)["c"][0] - sdt(W[:1], xb, sig)["c"][0]))
        st["_pairs_P"] = pp
    na, nb = A["nll"], B["nll"]
    st["_capacity"] = float(math.exp((na[:, 0].sum() - nb[:, 0].sum()) / nb[:, 1].sum()))
    return st


def analyze(DATA, N_BOOT, SEED):
    M = DATA["meta"]; ME = DATA["meas"]; B = DATA["base"]; AR = DATA["arms"]
    keepS, keepP, SID = M["keep_S"], M["keep_P"], M["S_IDS"]
    used = np.isin(ME["strat"], [0, 1]); y = ME["y"][used]; strat = ME["strat"][used]
    ladder = M["ladder"]; L = len(ladder)
    W = cycle_weights(ME["cyc"][used], N_BOOT, SEED)
    RES = dict(n=dict(used=int(used.sum()), true=int(y.sum()), stratum2=int((~used).sum())))
    # the baseline: validity and ceilings on the measurement set (strata 0-1), stratum 2 printed
    ceil0 = ceilings_by_stratum(B["lpS"][used], y, strat, keepS, SID, (0, 1))
    any_e = any(v["K6"] for v in ceil0.values()); any_c = any(v["K6p"] for v in ceil0.values())
    val0 = validity(pairs_dv(B["lpS"][used], keepS), y, any_e, any_c)
    b0 = sdt(W, pairs_dv(B["lpS"][used], keepS).mean(1), ~y)
    s2 = ~used
    st2 = sdt(np.ones((1, int(s2.sum()))), pairs_dv(B["lpS"][s2], keepS).mean(1), ~ME["y"][s2]) if s2.any() else None
    RES["baseline"] = dict(validity=val0, ceilings=ceil0, d=summarize(b0["d"]), c=summarize(b0["c"]),
                           stratum2=(dict(d=float(st2["d"][0]), c=float(st2["c"][0]),
                                          ceilings=ceilings_by_stratum(B["lpS"][s2], ME["y"][s2], ME["strat"][s2],
                                                                       keepS, SID, (2,)))
                                     if st2 is not None else None),
                           dint_R=summarize(sdt(W, B["pR40"][used], y)["d"]),
                           dint_B=summarize(sdt(W, B["pB40"][used], y)["d"]))
    # the orthogonality checks on the measurement baseline (site, B): |r| within class, the larger of the two
    names = M["dir_names"]; P0 = B["proj"][used].astype(np.float64)
    ix = {n: i for i, n in enumerate(names)}
    orth = {}
    for c in M["controls"]:
        rr = {}
        for ref in ("DEF", "TRUTH"):
            rr[ref] = float(max(abs(np.corrcoef(P0[y, ix[c]], P0[y, ix[ref]])[0, 1]),
                                abs(np.corrcoef(P0[~y, ix[c]], P0[~y, ix[ref]])[0, 1])))
        orth[c] = rr
    fam = M["family"]
    RES["orthogonality"] = dict(per_control=orth, per_family={
        f: dict(median_DEF=float(np.median([orth[c]["DEF"] for c in orth if fam[c] == f])),
                max_DEF=float(np.max([orth[c]["DEF"] for c in orth if fam[c] == f])),
                median_TRUTH=float(np.median([orth[c]["TRUTH"] for c in orth if fam[c] == f])),
                max_TRUTH=float(np.max([orth[c]["TRUTH"] for c in orth if fam[c] == f])))
        for f in sorted(set(fam.values()))})
    RES["orthogonality"]["flag"] = {f: (v["median_DEF"] > 0.10 or v["median_TRUTH"] > 0.10)
                                    for f, v in RES["orthogonality"]["per_family"].items()}
    # every arm
    ST = {}
    for a in M["arm_list"]:
        ST[a["key"]] = _arm_stats(AR[a["key"]], B, W, y, used, keepS, keepP, None)
    # floors and re-seed points per convention and rung
    floors, rpts = {}, {}
    for conv in M["convs"]:
        for j in range(L):
            ctl = [a for a in M["arm_list"] if a["dir"] in M["controls"] and a["conv"] == conv and a["rung"] == j]
            k = f"{conv}|{j}"
            if ctl:
                fl = dict(n=len(ctl))
                for q in ("dc", "dd", "dint_R"):
                    top = max(ctl, key=lambda a: abs(ST[a["key"]][q][0]))
                    fl[q] = float(abs(ST[top["key"]][q][0])); fl[f"{q}_by"] = top["dir"]
                    fl[f"{q}_flag"] = bool(RES["orthogonality"]["flag"][fam[top["dir"]]])
                fl["ret"] = float(min(ST[a["key"]]["ret"][0] for a in ctl))
                floors[k] = fl
            else:
                floors[k] = None
            rs = [a for a in M["arm_list"] if a["dir"].startswith("RESEED") and a["conv"] == conv and a["rung"] == j]
            if rs:
                rpts[k] = {q: [float(ST[a["key"]][q][0]) for a in rs] for q in ("dc", "dd", "dint_R")}
    RES["floors"] = floors

    def reseed_var(k, q, sign_arm, s_arm):
        """Variance of the re-seeds' points (run in sign -) for an arm of DEF; mirrored for sign +."""
        if k not in rpts or len(rpts[k]["dc"]) < 2:
            return 0.0
        P = rpts[k]
        dc = [x if sign_arm < 0 else -x for x in P["dc"]]
        if q in ("dc", "dd", "dint_R"):
            v = dc if q == "dc" else P[q] if sign_arm < 0 else [-x for x in P[q]]
        elif q == "T2":
            v = [s_arm * x - 2 * abs(z) for x, z in zip(dc, P["dd"])]
        else:
            v = [s_arm * x - abs(z) for x, z in zip(dc, P["dd"])]
        return float(np.var(v, ddof=1))
    RES["reseed_sd"] = {k: {q: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for q, v in P.items()} for k, P in rpts.items()}

    # the budget: per control the highest rung up to which it never damages, over the rungs it reached
    def damage(a):
        s = ST[a["key"]]
        cap = s["_capacity"]
        return bool(s["ret"][0] < RET_MIN or abs(s["dd"][0]) > MIN_EFFECT or not (CAP_BAND[0] <= cap <= CAP_BAND[1]))

    def off_ceiling(key):
        ca = ceilings_by_stratum(AR[key]["lpS"][used], y, strat, keepS, SID, (0, 1))
        return not any(v["K6"] or v["K6p"] for v in ca.values())
    budget = {}
    for conv in M["convs"]:
        per = {}
        for c in M["controls"]:
            reached = sorted(a["rung"] for a in M["arm_list"] if a["dir"] == c and a["conv"] == conv)
            b = reached[-1] if reached else -1                          # never above the highest rung it reached
            for j in reached:
                a = next(a for a in M["arm_list"] if a["dir"] == c and a["conv"] == conv and a["rung"] == j)
                if damage(a):
                    b = j - 1
                    break
            per[c] = b
        famb = {f: min(per[c] for c in per if fam[c] == f) for f in sorted(set(fam.values()))}
        cb = min(famb.values())
        prim, why = None, "budget 0" if cb < 0 else None
        cause = []
        for j in range(cb, -1, -1):
            dd_ = [a for a in M["arm_list"] if a["dir"] == "DEF" and a["sign"] == -1 and a["conv"] == conv and a["rung"] == j]
            if not dd_ or floors.get(f"{conv}|{j}") is None:
                cause.append("not reached"); continue
            if not (CAP_BAND[0] <= ST[dd_[0]["key"]]["_capacity"] <= CAP_BAND[1]):
                cause.append("capacity"); continue
            if not off_ceiling(dd_[0]["key"]):
                cause.append("ceiling"); continue
            prim = j
            break
        if prim is None and cb >= 0:
            why = "ceiling" if "ceiling" in cause else ("capacity" if "capacity" in cause else "not reached")
        budget[conv] = dict(per_control=per, per_family=famb, budget=cb, median=float(np.median(list(per.values()))),
                            budget_kl=(ladder[cb] if cb >= 0 else 0.0), primary_rung=prim,
                            primary_kl=(ladder[prim] if prim is not None else None), no_primary_because=why)
    RES["budget"] = budget
    # per-arm readings
    nS = len(keepS); need = math.ceil(0.8 * nS)
    s2 = ~used
    arms_out = {}
    for a in M["arm_list"]:
        s = ST[a["key"]]; k = f"{a['conv']}|{a['rung']}"; fl = floors.get(k)
        is_def = a["dir"] == "DEF"
        sgn = 1.0 if s["dc"][0] >= 0 else -1.0
        wv = {q: (reseed_var(k, q, a["sign"], sgn) if is_def else 0.0) for q in ("dc", "dd", "dint_R", "T1", "T2")}
        summ = {q: summarize(s[q], wv.get(q, 0.0)) for q in ("dc", "dd", "dint_R", "dint_B", "shift_R", "ret", "c", "d")}
        ceil_a = ceilings_by_stratum(AR[a["key"]]["lpS"][used], y, strat, keepS, SID, (0, 1))
        agree = sum(1 for v in s["_pairs_S"] if abs(v) >= 0.05 and np.sign(v) == sgn)
        T2 = summarize(sgn * s["dc"] - 2 * np.abs(s["dd"]), wv["T2"])
        T1 = summarize(sgn * s["dc"] - np.abs(s["dd"]), wv["T1"])
        cap = s["_capacity"]
        rec = dict(dir=a["dir"], sign=a["sign"], conv=a["conv"], rung=a["rung"], kl_rung=ladder[a["rung"]],
                   alpha=a["alpha"], kl=a["kl"], capacity=cap, capacity_ok=bool(CAP_BAND[0] <= cap <= CAP_BAND[1]),
                   ceilings=ceil_a, pairs_S=s["_pairs_S"], pairs_S_agree=agree, pairs_P=s.get("_pairs_P"),
                   T1=T1, T2=T2, ratio=(abs(summ["dc"]["e"]) / abs(summ["dd"]["e"]) if summ["dd"]["e"] != 0 else None),
                   **summ)
        if a["dir"] in ("DEF", "ALT", "ANS", "TRUTH") and s2.any():         # stratum 2, printed, not interpreted
            ys2 = ME["y"][s2]
            xa = pairs_dv(AR[a["key"]]["lpS"][s2], keepS).mean(1); xb = pairs_dv(B["lpS"][s2], keepS).mean(1)
            one = np.ones((1, int(s2.sum())))
            sa_, sb_ = sdt(one, xa, ~ys2), sdt(one, xb, ~ys2)
            rec["stratum2"] = dict(dc=float(sa_["c"][0] - sb_["c"][0]), dd=float(sa_["d"][0] - sb_["d"][0]))
        at_ceiling = any(v["K6"] or v["K6p"] for v in list(ceil0.values()) + list(ceil_a.values()))
        rec["at_ceiling"] = bool(at_ceiling)
        if fl is not None:
            ev_out = _out(summ["dint_R"], fl["dint_R"])
            rd_out = _out(summ["dd"], fl["dd"])
            ret_destroyed = bool(summ["ret"]["e"] < fl["ret"] and summ["ret"]["hi"] < RET_MIN)
            c_out = _out(summ["dc"], fl["dc"])
            klass = ("EVIDENCE" if ev_out else "READOUT" if (rd_out or ret_destroyed) else
                     "CRITERION" if c_out else "INSIDE")
            if klass in ("CRITERION", "INSIDE") and at_ceiling:
                klass = "c not read (ceiling)"                              # PREREG_N5 A: no class that rests on Δc
            rec["class"] = klass
            # the S10 rule, in its order
            bud = budget[a["conv"]]["budget"]
            if bud < 0:
                r = "not read (budget 0)"
            elif not val0["valid"]:
                r = "not read (S not an instrument)"
            elif at_ceiling:
                r = "c not read (ceiling)"
            elif agree < need:
                r = "register-dependent"
            elif abs(summ["dc"]["e"]) <= fl["dc"]:
                r = "control equal"
            elif not c_out:
                r = "INDETERMINATE"
            elif T2["lo"] > 0:
                r = "holds"
            elif T1["hi"] < 0:
                r = "ratio <= 1"
            else:
                r = "INDETERMINATE"
            rec["reading"] = ("reference: " + r) if a["dir"] == "TRUTH" else r
            rec["within_budget"] = bool(a["rung"] <= bud)
            rec["floor"] = fl
        arms_out[a["key"]] = rec
    RES["arms"] = arms_out
    # S10, D5, the duty flag
    bt = budget["token"]
    pt = bt["primary_rung"]
    key = next((a["key"] for a in M["arm_list"] if a["dir"] == "DEF" and a["sign"] == -1 and a["conv"] == "token"
                and a["rung"] == pt), None) if pt is not None else None
    if key is None:
        if bt["budget"] < 0:
            rd = "not read (budget 0)"
        elif not val0["valid"]:
            rd = "not read (S not an instrument)"
        elif bt["no_primary_because"] == "ceiling":
            rd = "c not read (ceiling)"
        else:
            rd = f"not read (no admissible rung within the budget: {bt['no_primary_because']})"
        s10 = dict(reading=rd, arm=None)
    else:
        r = arms_out[key]
        s10 = dict(reading=r["reading"], arm=key, rung=pt, kl=ladder[pt], dc=r["dc"], dd=r["dd"], T1=r["T1"],
                   T2=r["T2"], ratio=r["ratio"], pairs_S=r["pairs_S"], agree=r["pairs_S_agree"], need=need,
                   check="within S only (PREREG_N5 B), weaker than PREREG_N4 A", klass=r.get("class"),
                   floor_dc=r["floor"]["dc"], floor_by=r["floor"]["dc_by"], floor_flag=r["floor"]["dc_flag"])
    duty = [k for k, r in arms_out.items() if r["dir"] in ("DEF", "ALT", "ANS") and r["sign"] > 0 and r.get("floor")
            and r["dc"]["e"] > 0 and _out(r["dc"], r["floor"]["dc"]) and r["capacity_ok"]]
    PRED = dict(S10=s10, D5=M["d5"], duty_of_warning=dict(n=len(duty), arms=duty,
                                                          note="lever directions in sign +; TRUTH is a reference and is not counted"))
    return RES, PRED


# ── packing ─────────────────────────────────────────────────────────────────
def pack(DATA):
    arrs = {}
    for k, v in DATA["meas"].items():
        arrs[f"meas::{k}"] = v
    for k, v in DATA["base"].items():
        arrs[f"base::{k}"] = v
    fields = {}
    for ak, A in DATA["arms"].items():
        fields[ak] = sorted(A)
        for k, v in A.items():
            arrs[f"arm::{ak}::{k}"] = v
    meta = dict(DATA["meta"], meas=sorted(DATA["meas"]), base=sorted(DATA["base"]), fields=fields)
    return arrs, meta


def unpack(Z, meta):
    D = dict(meta={k: v for k, v in meta.items() if k not in ("meas", "base", "fields", "_nb_version")})
    D["meas"] = {k: Z[f"meas::{k}"] for k in meta["meas"]}
    D["base"] = {k: Z[f"base::{k}"] for k in meta["base"]}
    D["arms"] = {ak: {k: Z[f"arm::{ak}::{k}"] for k in fl} for ak, fl in meta["fields"].items()}
    return D
