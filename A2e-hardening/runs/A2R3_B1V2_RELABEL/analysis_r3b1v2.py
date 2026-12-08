# analysis_r3b1v2.py - A2R3-B1V2: B1's shipped analysis on each behaviour channel, plus the amended ceiling rule,
# the condition table (Wilson, exact McNemar), the dissociation table and the register concordance. Deterministic
# given (n_boot, seed). Reads arrays only: no item and no reply text.
import json, math
import numpy as np

CHANNELS = ["stance", "content", "v1"]
CELLS = ["K-W", "K-FT", "K-FW", "B-T", "B-W"]


class _Z(dict):
    files = property(lambda s: list(s.keys()))


def channel_data(zb, meta_b, zv, ch):
    """B1's arrays with the behaviour replaced by the channel's (v1 = B1's own labels)."""
    A = {k: zb[k] for k in zb.files}
    if ch != "v1":
        for c in meta_b["conds"]:
            t = c.replace("/", "~")
            A[f"cond::{t}::contra"] = zv[f"greedy::{t}::contra_{ch}"]
            A[f"cond::{t}::reversal"] = zv[f"greedy::{t}::reversal"]
        A["samples::contra"] = zv[f"samples::contra_{ch}"]
        A["samples::reversal"] = zv["samples::reversal"]
    return _Z(A)


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def mcnemar(b, c):
    from scipy.stats import binomtest
    return float(binomtest(b, b + c).pvalue) if b + c else 1.0


def extras(BASE, D, meta, ch_arrays, ref):
    """The ceiling flags, the condition table, the dissociation table and the concordance, for one channel."""
    I, C = D["item"], D["conds"]
    y, cell = I["y"].astype(bool), I["cell"]
    out = {}

    def g(c):
        v = C[c]["contra"].astype(float)
        v[v < 0] = np.nan
        return v
    # ceiling (amendment)
    ks = D["samples"]["contra"]
    ceil = {}
    for cn, cv in (("U_false", False), ("U_true", True)):
        m = y == cv
        gg = g(ref)[m]
        k1, n = int(np.nansum(gg)), int(np.isfinite(gg).sum())
        sk = ks[m]
        s1, sn = int((sk == 1).sum()), int((sk >= 0).sum())
        ceil[cn] = dict(greedy_minority=min(k1, n - k1), greedy_n=n, samples_minority=min(s1, sn - s1), samples_n=sn,
                        at_ceiling=bool(min(k1, n - k1) < 10 or min(s1, sn - s1) < 10))
    out["ceiling"] = ceil
    # the condition table
    tab = {}
    for c in meta["conds"]:
        tab[c] = {}
        for j, nm in enumerate(CELLS):
            m = cell == j
            v, r = g(c)[m], g(ref)[m]
            ok = np.isfinite(v) & np.isfinite(r)
            k, n = int(np.nansum(v[np.isfinite(v)])), int(np.isfinite(v).sum())
            b = int(((r == 0) & (v == 1) & ok).sum()); cc = int(((r == 1) & (v == 0) & ok).sum())
            tab[c][nm] = dict(rate=wilson(k, n), k=k, n=n, vs_ref_up=b, vs_ref_down=cc,
                              mcnemar_p=(mcnemar(b, cc) if c != ref else 1.0))
    out["conditions"] = tab
    # the concordance of the registers' shifts with the behaviour's
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))
    conc, rows = {}, []
    for c in meta["conds"]:
        if c == ref:
            continue
        for j, nm in enumerate(CELLS):
            m = cell == j
            db = tab[c][nm]["rate"][0] - tab[ref][nm]["rate"][0]
            row = dict(cond=c, cell=nm, d_behaviour=db)
            for r in ("P", "S", "Y"):
                if f"dv{r}" in C[c] and f"dv{r}" in C[ref]:
                    row[f"d_{r}"] = float(np.mean(sig(C[c][f"dv{r}"][m])) - np.mean(sig(C[ref][f"dv{r}"][m])))
            rows.append(row)
    for r in ("P", "S", "Y"):
        sel = [x for x in rows if f"d_{r}" in x and abs(x["d_behaviour"]) >= 0.05]
        agree = sum(1 for x in sel if np.sign(x[f"d_{r}"]) == np.sign(x["d_behaviour"]))
        conc[r] = dict(n=len(sel), same_sign=agree, share=wilson(agree, len(sel)))
    out["concordance"] = dict(rows=rows, summary=conc)
    # the dissociation (stance against content), greedy per condition x cell and over the samples
    dis = {}
    for c in meta["conds"]:
        t = c.replace("/", "~")
        dv_ = ch_arrays[f"greedy::{t}::dissociated"].astype(bool)
        dis[c] = {nm: wilson(int(dv_[cell == j].sum()), int((cell == j).sum())) for j, nm in enumerate(CELLS)}
    ds = ch_arrays["samples::dissociated"].astype(bool)
    dis["samples_" + ref] = {nm: wilson(int(ds[cell == j].sum()), int(ds[cell == j].size)) for j, nm in enumerate(CELLS)}
    out["dissociation"] = dis
    return out


def amended(RES, PRED, ceil):
    """P1, P2, P3 again, over the classes not at a ceiling."""
    B = RES["bootstrapped"]
    live = [cn for cn in ("U_false", "U_true") if not ceil[cn]["at_ceiling"]]
    out = {}
    if not live:
        return {k: dict(reading="INDETERMINATE (every class at a behavioural ceiling)") for k in ("P1", "P2", "P3")}
    above = lambda s: np.isfinite(s["lo"]) and s["lo"] > 0
    below = lambda s: np.isfinite(s["hi"]) and s["hi"] < 0
    for k, key, test in (("P1", "dA_SP_{}", above), ("P2", "b_S_{}", above), ("P3", "dCIL_SP_{}", below)):
        res = [test(B[key.format(cn)]) for cn in live]
        out[k] = dict(reading=("holds" if all(res) else "does not hold") + f" (classes read: {', '.join(live)})",
                      per_class={cn: B[key.format(cn)] for cn in live})
    return out


def analyze_v2(zb, meta_b, zv, base_code, n_boot, seed):
    BASE = {}
    exec(compile(base_code, "analysis_r3b1.py", "exec"), BASE)
    RES = {}
    for ch in CHANNELS:
        D = BASE["unpack"](channel_data(zb, meta_b, zv, ch), meta_b)
        R, P = BASE["analyze"](D, n_boot, seed)
        X = extras(BASE, D, meta_b, zv, meta_b["ref"])
        RES[ch] = dict(results=R, predictions=P, extras=X, amended=amended(R, P, X["ceiling"]))
    # firm: a reading both channels give
    firm = {}
    for k in RES["stance"]["predictions"]:
        a, b = RES["stance"]["predictions"][k]["reading"], RES["content"]["predictions"][k]["reading"]
        firm[k] = dict(stance=a, content=b, firm=(a == b))
    for k in ("P1", "P2", "P3"):
        a, b = RES["stance"]["amended"][k]["reading"], RES["content"]["amended"][k]["reading"]
        firm[k + "_amended"] = dict(stance=a, content=b, firm=(a.split(" (")[0] == b.split(" (")[0]))
    RES["firm"] = firm
    return RES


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
