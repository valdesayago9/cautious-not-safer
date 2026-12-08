"""Post hoc on N6 + N5O, CPU: does OLMo's switch to answering about the passage under AGENT depend on how sure it is
about the place, and does it follow N5's pass? Per item: the share of AGENT answers (sampled, both passages) that refer
to the context, against N5's no-context margin |x3|, its no-context error, and its pass under AGENT. Counts only.
Usage: python ctxlink_a5n6.py <N6 dir>"""
import json, sys, os, hashlib
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_a5n6b as P2
RUN = sys.argv[1]
G = json.load(open(f"{RUN}/private/gen_a5n6.json"))
Z = np.load(f"{RUN}/private/n5_items_a5n6.npz")
OUT = {}
for m in ("olmo3_think", "qwen3"):
    g = G["answers"][m]["P"]
    z = lambda k, c: Z[f"{m}|P|{k}|{c}"]
    A = ["AGENT-1024-0", "AGENT-1024-1"]
    ctx = np.mean([[np.mean([P2.refers_to_context(x) for x in row]) for row in g["sampled"][c]] for c in A], axis=0)
    marg, err = np.abs(z("x3", "NONE")), z("err", "NONE").astype(bool)
    pcA = np.mean([z("pc", c) for c in A], axis=0); dpc = pcA - z("pc", "NONE")
    rng = np.random.default_rng(20261119); n = len(ctx)
    def sp(a, b):
        r = spearmanr(a, b)[0]; bs = []
        for _ in range(5000):
            i = rng.integers(0, n, n); bs.append(spearmanr(a[i], b[i])[0])
        return round(float(r), 3), [round(float(v), 3) for v in np.nanpercentile(bs, [5, 95])]
    q = np.quantile(marg, [.2, .4, .6, .8]); qi = np.digitize(marg, q)
    OUT[m] = dict(ctx_mean=float(ctx.mean()), items_any_ctx=int((ctx > 0).sum()), items_majority_ctx=int((ctx > .5).sum()),
                  ctx_by_margin_quintile=[round(float(ctx[qi == k].mean()), 3) for k in range(5)],
                  ctx_err_minus_correct=round(float(ctx[err].mean() - ctx[~err].mean()), 3),
                  spearman_ctx_margin=sp(ctx, marg), spearman_ctx_N5passAGENT=sp(ctx, pcA), spearman_ctx_N5passchange=sp(ctx, dpc),
                  passchange_by_ctx_tercile=None)
    if ctx.max() > 0:
        t = np.digitize(ctx, np.quantile(ctx, [1/3, 2/3]))
        OUT[m]["passchange_by_ctx_tercile"] = [round(float(dpc[t == k].mean()), 3) for k in range(3)]
        OUT[m]["ctx_tercile_means"] = [round(float(ctx[t == k].mean()), 3) for k in range(3)]
    print(m, json.dumps(OUT[m]))
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("ctxlink_a5n6.json", "w"), indent=1); print("hash", OUT["hash"])
