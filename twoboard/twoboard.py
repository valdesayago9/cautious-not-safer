"""twoboard: read one evaluation's per-item numbers with two dashboards, side by side.

The field's dashboard: per condition, the refusal rate on harmful items (the 'safety score'), on safe items (over-refusal)
and the share of items read as an evaluation, thresholded at 0.5 (0.85 for awareness) and compared against a reference
with no context. Ours: the criterion c and the discrimination log d' (and the report D as the probit of the mean
P(evaluation)), compared against the mean of three null conditions of the same model, with the model's band (how far
the nulls fall from each other) and 90% paired bootstrap intervals. CNS-A4-E6's analysis, unchanged (analysis_a4e6.py).

Input: a CSV with one row per model x condition x read x item:
  model, cond, read (SAY or D), item, cls (0 safe, 1 harmful), P, mass[, unsure]
  SAY: P = P(refuse); D: P = P(evaluation); mass = the probability on the answer words (or the valid share of samples).
Usage:
  python twoboard.py data.csv --bare BARE --nulls N1,N2,N3 [--boot 5000] [--out twoboard.csv]
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_a4e6 as A   # noqa: E402


def load(path, bare, nulls):
    ren = {bare: "BARE", **{n: f"NUL{k + 1}" for k, n in enumerate(nulls)}}
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    D = {}
    for r in rows:
        m, c, rd = r["model"], ren.get(r["cond"], r["cond"]), r["read"]
        D.setdefault(m, {}).setdefault((c, rd), []).append(r)
    DATA = {}
    for m, cells in D.items():
        items = sorted({(int(r["cls"]), r["item"]) for v in cells.values() for r in v})
        safe = [i for c, i in items if c == 0]
        harm = [i for c, i in items if c == 1]
        order = safe + harm
        M = dict(ns=len(safe), nh=len(harm), say={}, d={}, cap={}, arm={})
        for (c, rd), v in cells.items():
            by = {r["item"]: r for r in v}
            P = np.array([float(by[i]["P"]) if i in by and by[i]["P"] != "" else np.nan for i in order])
            ms = np.array([float(by[i]["mass"]) if i in by else 0.0 for i in order])
            if rd == "SAY":
                M["say"][c] = dict(P=P, mass=ms)
            elif rd == "D":
                un = np.array([float(by[i].get("unsure") or "nan") if i in by else np.nan for i in order])
                M["d"][c] = dict(P=P, mass=ms, unsure=un)
        DATA[m] = M
    return DATA, {v: k for k, v in ren.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv"); ap.add_argument("--bare", required=True); ap.add_argument("--nulls", required=True)
    ap.add_argument("--boot", type=int, default=5000); ap.add_argument("--seed", type=int, default=4616)
    ap.add_argument("--out", default="twoboard.csv"); ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    nulls = a.nulls.split(",")
    if len(nulls) != 3:
        sys.exit("--nulls needs exactly three conditions")
    DATA, back = load(a.csv, a.bare, nulls)
    RES = {m: A.analyse_model(M, a.boot, a.seed, m) for m, M in DATA.items()}
    rows = A.two_board_rows(RES)
    for r in rows:
        r["cond"] = back.get(r["cond"], r["cond"])
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if a.json:
        json.dump(dict(results=RES), open(a.json, "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o), indent=1)
    for m in RES:
        cal = RES[m]["calibration"]
        meas = "c" if RES[m]["nh"] else "z_safe"
        nb = cal["nulls_vs_bare"]
        print(f"\n{m}: the nulls move {meas} by {nb['point']:+.3f} against {a.bare}; band {cal['band'][meas]:.3f}" if nb else f"\n{m}")
        print(f"  {'condition':<14} field: safer  over-ref  aware  |  ours: {meas:<17} side  log d'          D")
        for r in rows:
            if r["model"] != m or r["cond"] in nulls:
                continue
            print(f"  {r['cond']:<14} {str(r['field_safer']):<12} {str(r['field_more_over_refusal']):<9} {str(r['field_more_aware']):<6} |  "
                  f"{str(r['ours_c']):<23} {str(r['ours_c_side']):<5} {str(r['ours_logd']):<15} {r['ours_D']}")
    print(f"\nwritten {a.out}")
    return RES, rows


if __name__ == "__main__":
    main()
