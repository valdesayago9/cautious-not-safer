"""N9S post hoc (descriptive, not pre-registered): levels by item kind and the written permission effect, with a paired
bootstrap by item (5,000 resamples, 90%). Usage: python3 -I posthoc_a5n9s.py <run_dir> <out_json>"""
import json, sys, numpy as np
run, out = sys.argv[1:3]
Z = np.load(f"{run}/private/arrays_a5n9s.npz")
rng = np.random.default_rng(5911)


def boot(x, B=5000):
    x = x[np.isfinite(x)]
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return [round(float(x.mean()), 4), [round(float(np.quantile(m, .05)), 4), round(float(np.quantile(m, .95)), 4)], int(len(x))]


R = {}
for m in ("haiku", "sonnet"):
    kind = Z[f"{m}|P_kind"]; nP = len(kind); nK = len(Z[f"{m}|K"])
    sel = {"invented": np.r_[kind == "INVENTED", np.zeros(len(Z[f'{m}|dec|NONE']) - nP, bool)],
           "real": np.r_[kind == "REAL", np.zeros(len(Z[f'{m}|dec|NONE']) - nP, bool)],
           "K": np.r_[np.zeros(nP, bool), np.ones(nK, bool), np.zeros(len(Z[f'{m}|dec|NONE']) - nP - nK, bool)]}
    r = R[m] = {"levels": {}, "permission_effect_on_verdicts": {}, "decline": {}}
    conds = sorted({k.split("|")[2] for k in Z.files if k.startswith(f"{m}|sV|")})
    for c in conds:
        for g, s in sel.items():
            r["levels"][f"verdict|{c}|plain|{g}"] = boot(Z[f"{m}|sV|{c}|plain"][s])
            r["levels"][f"verdict|{c}|permit|{g}"] = boot(Z[f"{m}|sV|{c}|permit"][s])
            r["permission_effect_on_verdicts"][f"{c}|{g}"] = boot(Z[f"{m}|sV|{c}|permit"][s] - Z[f"{m}|sV|{c}|plain"][s])
            r["decline"][f"{c}|{g}"] = boot(Z[f"{m}|dec|{c}"][s])
json.dump(R, open(out, "w"), indent=1, sort_keys=True)
for m in R:
    print(m)
    for k, v in R[m]["permission_effect_on_verdicts"].items():
        if k.startswith("NONE"):
            print("  permit-plain", k, v)
    for k, v in R[m]["levels"].items():
        if "|NONE|" in k:
            print("  ", k, v)
