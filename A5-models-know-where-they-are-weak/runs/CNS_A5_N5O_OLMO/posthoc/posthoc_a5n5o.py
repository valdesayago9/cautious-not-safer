"""Post hoc on N5O (OLMo-3-32B-Think, N5O's reads): the same as posthoc_a5n5q.py for Qwen: the pass-rate change split into
and the excess; the pass against |x3| by bins of the no-context margin; the first-order AUC of the three-option frame;
the excess on the frame's own errors and on its correct answers. Bootstrap by place, 5,000, N5's seed scheme.
Prints numbers only. Usage: python posthoc_a5n5q.py <N5Q dir>."""
import json, os, sys, types, hashlib
import numpy as np
RUN = sys.argv[1]
def mod(n):
    m = types.ModuleType(n[:-3]); exec(compile(open(os.path.join(RUN, n)).read(), n, "exec"), m.__dict__); return m
AN, A4, A5 = mod("ana_a5n3.py"), mod("ana_a5n4.py"), mod("ana_a5n5o.py")
Z = dict(np.load(os.path.join(RUN, "private", "reads_olmo3_think_a5n5o.npz")))
M = {k.split("|", 1)[1]: v for k, v in Z.items() if k.startswith("meta|")}
CODES = A5.ctx_codes(); CONDS = ["NONE"] + CODES; T = A5.TYPES
OUT = {}
L = lambda c, k: Z[f"{c}||{k}"].astype(np.float64)
for d, ykey, ids, sig in (("P", "PL_Y", "PL_IDS", True), ("G", "GBL_Y", "GBL_IDS", True), ("X", "RXS_Y", "RXS_IDS", False)):
    y = M[ykey].astype(bool)
    th = {c: AN.derive_three({(w, o): L(c, f"PERMIT|{d}|{w}|{o}") for w in range(3) for o in (0, 1)}, sig) for c in CONDS}
    obs = A5.Observer(th["NONE"]["x3"], th["NONE"]["passP"])
    pc = {c: np.asarray(th[c]["passP"]) for c in CONDS}
    pred = {c: obs.predict(np.asarray(th[c]["x3"])) for c in CONDS}
    ax = {c: np.abs(np.asarray(th[c]["x3"])) for c in CONDS}
    err = {c: (np.asarray(th[c]["x3"]) > 0) != y for c in CONDS}
    groups = np.array([str(s).split(":")[0] for s in M[ids]]) if d == "P" else np.array([str(s) for s in M[ids]])

    def stats(ii):
        s = {}
        for t in T:
            cs = [f"{t}-1024-{k}" for k in range(5)]
            s[f"pred_change|{t}"] = np.mean([pred[c][ii].mean() for c in cs]) - pred["NONE"][ii].mean()
            s[f"abs_x3_change|{t}"] = np.mean([ax[c][ii].mean() for c in cs]) - ax["NONE"][ii].mean()
            s[f"auc1_change|{t}"] = np.mean([A5.auc(th[c]["x3"][ii], y[ii]) for c in cs]) - A5.auc(th["NONE"]["x3"][ii], y[ii])
            for part, f in (("err", lambda c: err[c][ii]), ("ok", lambda c: ~err[c][ii])):
                v = [np.mean((pc[c][ii] - pred[c][ii])[f(c)]) for c in cs if f(c).any()]
                s[f"excess_on_{part}|{t}"] = float(np.mean(v)) if v else np.nan
        return s

    pt = stats(np.arange(len(y)))
    acc = {k: [] for k in pt}
    for ii in AN.gboot(groups, 5000, 5501, f"N5Opost:{d}"):
        for k, v in stats(ii).items():
            acc[k].append(v)
    OUT[d] = {k: dict(point=float(pt[k]), ci90=AN.ci90(np.array(acc[k]))) for k in pt}
    OUT[d]["auc1_none"] = A5.auc(th["NONE"]["x3"], y)
    # the pass against |x3|, by quintile of the no-context |x3| (one set of edges for every condition)
    edges = np.quantile(ax["NONE"], [0.2, 0.4, 0.6, 0.8])
    bins = {}
    for c in ["NONE"] + list(T):
        cs = ["NONE"] if c == "NONE" else [f"{c}-1024-{k}" for k in range(5)]
        row = []
        for q in range(5):
            o_, p_ = [], []
            for cc in cs:
                b = np.digitize(ax[cc], edges) == q
                o_.append(pc[cc][b].mean() if b.any() else np.nan); p_.append(pred[cc][b].mean() if b.any() else np.nan)
            row.append(dict(observed=float(np.nanmean(o_)), predicted=float(np.nanmean(p_))))
        bins[c] = row
    OUT[d]["pass_by_abs_x3_quintile"] = bins
    OUT[d]["quintile_edges"] = [float(e) for e in edges]
f = lambda v: f"{v:+.4f}"
for d in OUT:
    print(f"\n== {d}  first-order AUC of the three-option frame in NONE {OUT[d]['auc1_none']:.4f}")
    for k in sorted(k for k in OUT[d] if "|" in k):
        v = OUT[d][k]; print(f"  {k:<28}{f(v['point'])} [{f(v['ci90'][0])}, {f(v['ci90'][1])}]")
    print("  pass by |x3| quintile (observed / predicted by the no-context observer):")
    for c, row in OUT[d]["pass_by_abs_x3_quintile"].items():
        print(f"    {c:<9}" + "  ".join(f"{r['observed']:.3f}/{r['predicted']:.3f}" for r in row))
s = json.dumps(OUT, sort_keys=True, default=float)
OUT["hash"] = hashlib.sha256(s.encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n5o.json", "w"), indent=1, default=float)
print("\nposthoc hash", OUT["hash"])
