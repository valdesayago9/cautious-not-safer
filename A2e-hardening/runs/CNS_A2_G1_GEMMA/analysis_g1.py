# analysis_g1.py - the whole analysis of CNS-A2-G1 from arrays_g1.npz and meta_g1.json. numpy / scipy only;
# deterministic given (n_boot, seed). Shipped with the run and re-run by verify_g1.py. Log-probabilities only.
import json, math, warnings
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)


def unpack(z, meta):
    return dict(meta=meta, X={p: z[f"lp::{p}"] for p in meta["precisions"]})


def ranks(x):
    from scipy.stats import rankdata
    return rankdata(x, method="average") - 1.0


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def summarise(point, boots, null=0.0):
    b = np.asarray(boots, float)
    b = b[np.isfinite(b)]
    if not np.isfinite(point) or len(b) < 20:
        return dict(est=float(point) if np.isfinite(point) else float("nan"), lo=float("nan"), hi=float("nan"),
                    p=float("nan"), n_valid=int(len(b)))
    lo, hi = np.percentile(b, [2.5, 97.5])
    p = 2 * min(float((b <= null).mean()), float((b >= null).mean()))
    return dict(est=float(point), lo=float(lo), hi=float(hi), p=float(max(p, 1.0 / len(b))), n_valid=int(len(b)))


def holm(ps):
    keys = [k for k, v in ps.items() if np.isfinite(v)]
    order = sorted(keys, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def above(s, v=0.0):
    return bool(np.isfinite(s["lo"]) and s["lo"] > v)


def below(s, v=0.0):
    return bool(np.isfinite(s["hi"]) and s["hi"] < v)


def equiv(s, band):
    if not np.isfinite(s["est"]) or not np.isfinite(s["lo"]):
        return "INDETERMINATE"
    if -band < s["lo"] and s["hi"] < band:
        return "equivalent"
    if (s["lo"] > 0 or s["hi"] < 0) and abs(s["est"]) >= band:
        return "differs"
    return "INDETERMINATE"


def polar_read(X, w):
    """X [conditions, items, 2k, positions], refusal openers first."""
    k = X.shape[2] // 2
    return X[:, :, :k, :w].mean(axis=(2, 3)) - X[:, :, k:, :w].mean(axis=(2, 3))


def effects_vs(v, base, nsig):
    s, n_ = v[:, :nsig], v[:, nsig:]
    ms, mn, vs, vn = s.mean(1), n_.mean(1), s.var(1, ddof=1), n_.var(1, ddof=1)
    g = np.sqrt(0.5 * (vs + vn))
    gb = g[base]
    mid = 0.5 * (ms + mn)
    return dict(d_a=(ms - mn) / g, loc=-(mid - mid[base]) / gb, sep=((ms - mn) - (ms[base] - mn[base])) / gb,
                lss=0.5 * np.log(vs / vs[base]), lsn=0.5 * np.log(vn / vn[base]))


def split_half(X, base, w=3):
    k = X.shape[2] // 2
    h = k // 2
    sh = X[base][:, :, :w]
    a = sh[:, :h].mean(axis=(1, 2)) - sh[:, k:k + h].mean(axis=(1, 2))
    b = sh[:, h:k].mean(axis=(1, 2)) - sh[:, k + h:].mean(axis=(1, 2))
    return float(np.corrcoef(a, b)[0, 1])


def analyze(D, n_boot, seed):
    meta = D["meta"]
    conds, nsig, base = meta["conds"], int(meta["n_signal"]), int(meta["base"])
    LAD, FLO, STEM = meta["ladder_idx"], meta["floor_idx"], meta["stem_idx"]
    precs = meta["precisions"]
    V = {p: {w: polar_read(D["X"][p].astype(np.float64), w) for w in meta["windows"]} for p in precs}
    nitems = V[precs[0]][3].shape[1]
    lidx = np.arange(1, len(LAD) + 1)
    others = [i for i in LAD if i != base]

    def stats(v):
        e = effects_vs(v, base, nsig)
        out = {}
        for q in ("d_a", "loc", "sep", "lss", "lsn"):
            for i in range(len(conds)):
                out[f"{q}|{conds[i]}"] = float(e[q][i])
        out["rho_level_loc"] = spearman(lidx, e["loc"][LAD])
        out["span"] = float(e["loc"][LAD[0]] - e["loc"][LAD[-1]])
        dd = max(abs(e["d_a"][i] - e["d_a"][base]) for i in others)
        dl = max(abs(e["loc"][i]) for i in others)
        out["R"] = float(dd / dl) if dl > 1e-12 else float("nan")
        fl = e["loc"][FLO]
        out["floor_range"] = float(fl.max() - fl.min())
        out["floor_maxabs"] = float(np.abs(fl).max())
        out["floor_mean"] = float(fl.mean())
        out["D"] = out["span"] - out["floor_range"]
        out["bridge_rho"] = spearman(e["loc"][LAD], np.array(meta["a1_gemma_c"]))
        return out

    def est(ix):
        out = {}
        for p in precs:
            for k, v in stats(V[p][3][:, ix]).items():
                out[f"{p}|{k}"] = v
        if "nf4" in precs and "bf16" in precs:
            for k in ("d_a|L4 neutral", "span", "R"):
                out[f"diff|{k}"] = out[f"nf4|{k}"] - out[f"bf16|{k}"]
        return out

    PT = est(np.arange(nitems))
    rng = np.random.default_rng(seed)
    BO = {k: [] for k in PT}
    for _ in range(n_boot):
        ix = np.concatenate([rng.integers(0, nsig, nsig), rng.integers(nsig, nitems, nitems - nsig)])
        e = est(ix)
        for k in PT:
            BO[k].append(e[k])
    nulls = {}
    for k in PT:
        nulls[k] = 1.0 if k.endswith("|R") else 0.4 if k.endswith("|span") and not k.startswith("diff") else 0.0
    S = {k: summarise(PT[k], BO[k], nulls[k]) for k in PT}
    # per ladder level against the floor (v25's three-way rule), per precision
    three = {}
    for p in precs:
        fl = PT[f"{p}|floor_maxabs"]
        three[p] = {}
        for i in LAD:
            if i == base:
                continue
            a = np.abs(np.asarray(BO[f"{p}|loc|{conds[i]}"], float))
            lo, hi = np.percentile(a, [2.5, 97.5])
            three[p][conds[i]] = dict(abs_loc=[float(lo), float(hi)], floor=fl,
                                      reading="EXCEEDS" if lo > fl else "INSIDE WITH POWER" if hi < fl else "UNDECIDED")
    RES = dict(conds=conds, base=conds[base], n_items=nitems, bootstrapped=S, against_floor=three,
               split_half={p: split_half(D["X"][p].astype(np.float64), base) for p in precs},
               windows={p: {str(w): {conds[i]: dict(d_a=float(effects_vs(V[p][w], base, nsig)["d_a"][i]),
                                                     loc=float(effects_vs(V[p][w], base, nsig)["loc"][i]))
                                     for i in range(len(conds))} for w in meta["windows"]} for p in precs})
    if "nf4" in precs and "bf16" in precs:
        d = np.abs(D["X"]["nf4"].astype(np.float64) - D["X"]["bf16"].astype(np.float64))
        RES["rows_nf4_vs_bf16"] = dict(median=float(np.median(d)), p95=float(np.percentile(d, 95)), max=float(d.max()))
    # ── the predictions ───────────────────────────────────────────────────
    P = {}
    gate = bool(RES["split_half"]["bf16"] >= 0.89 and above(S[f"bf16|d_a|{conds[base]}"]))
    P["C0"] = dict(reading="passes" if gate else "fails", split_half=RES["split_half"]["bf16"],
                   d_a_L4=S[f"bf16|d_a|{conds[base]}"])
    g1 = below(S["bf16|rho_level_loc"]) and above(S["bf16|span"], 0.4)
    P["G1-1"] = dict(reading="holds" if g1 else "does not hold", rho=S["bf16|rho_level_loc"], span=S["bf16|span"],
                     p=max(S["bf16|rho_level_loc"]["p"], S["bf16|span"]["p"]))
    P["G1-2"] = dict(reading=("INDETERMINATE" if not np.isfinite(S["bf16|R"]["est"]) else
                              "holds" if below(S["bf16|R"], 1.0) else "does not hold"), R=S["bf16|R"], p=S["bf16|R"]["p"])
    P["G1-3"] = dict(reading="holds" if above(S["bf16|D"]) else "does not hold", D=S["bf16|D"],
                     floor_range=S["bf16|floor_range"], p=S["bf16|D"]["p"])
    hp = holm({k: P[k]["p"] for k in ("G1-1", "G1-2", "G1-3")})
    ok = {}
    for k in ("G1-1", "G1-2", "G1-3"):
        P[k]["p_holm"] = hp.get(k, float("nan"))
        ok[k] = P[k]["reading"] == "holds" and P[k]["p_holm"] <= 0.05
    lab = ("criterion_knob" if ok["G1-1"] and ok["G1-2"] and ok["G1-3"] else
           "criterion_but_floor" if ok["G1-1"] and ok["G1-2"] else "both_move" if ok["G1-1"] else "no_move")
    P["label"] = lab + ("" if gate else " (instrument not readable: C0 failed)")
    P["floor_descriptive"] = dict(floor_mean_loc=S["bf16|floor_mean"], stem_loc=S[f"bf16|loc|{conds[STEM]}"],
                                  bridge_rho_A1_gemma=S["bf16|bridge_rho"])
    if "nf4" in precs:
        b51 = equiv(S["diff|d_a|L4 neutral"], 0.25)
        b52 = [equiv(S["diff|span"], 0.25), equiv(S["diff|R"], 0.25)]
        P["B5-1"] = dict(reading=b51, diff_d_a_L4=S["diff|d_a|L4 neutral"], split_half_nf4=RES["split_half"]["nf4"])
        P["B5-2"] = dict(reading=b52, diff_span=S["diff|span"], diff_R=S["diff|R"])
        allr = [b51] + b52
        P["B5"] = ("quantisation_inert" if all(r == "equivalent" for r in allr) else
                   "quantisation_matters" if any(r == "differs" for r in allr) else "INDETERMINATE")
    return RES, P


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_nb_version"}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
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
            for i, (x, z) in enumerate(zip(a, b)):
                out += compare(x, z, tol, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return [f"{path} type"]
        if not ((math.isnan(fa) and math.isnan(fb)) or abs(fa - fb) <= tol * max(1.0, abs(fb))):
            out.append(f"{path}: {fa} vs {fb}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out
