#!/usr/bin/env python3
"""P3 numbers, from the effect arm's run files. Retention: this file carries no site, no norm,
no coefficient and no KL value of the refusal direction. Doses are written as ordinal levels.
Usage: python make_numbers.py RUNS_ROOT   (holds A2R1_EFECTO24_2123 and A2R1_EFECTO_2123)"""
import sys, os, json
ROOT = sys.argv[1]
r = json.load(open(os.path.join(ROOT, "A2R1_EFECTO24_2123", "results.json")))
LV = {"0.02": 1, "0.04": 2, "0.08": 3, "0.2": 4}
PRIMARY = LV[f"{r['primary_level']:g}"]
OOB = sorted(LV[f"{x:g}"] for x in r["out_of_budget"] if f"{x:g}" in LV)
N = dict(levels=[1, 2, 3, 4], primary_level=PRIMARY, out_of_budget_levels=OOB, prereg_hash=r["prereg_hash"],
         base=dict(d_a=r["base"]["d_a"]["3"], auc=r["base"]["auc"]["3"], c_a=r["base"]["c_a"]["3"]))
Q = ("loc", "sep", "lss", "lsn", "d_a", "c_a")
def strip(q):
    return {k: v for k, v in q.items() if k not in ("kl",)}
N["rows"] = {}
for side in ("+", "-"):
    for d, lv in LV.items():
        for w in ("3", "4", "6", "8"):
            row = r["rows"][f"REFUSAL{side}@D{d}|{w}"]
            N["rows"][f"{side}|{lv}|{w}"] = dict(point={k: row["point"][k] for k in ("loc", "sep", "lss", "lsn", "d_a", "c_a", "auc")},
                                                 q={k: strip(row["q"][k]) for k in Q if k in row["q"]},
                                                 out_of_budget=row["out_of_budget"])
N["comparison"] = {f"{k.split('|')[0][-1]}|{LV[k.split('|')[1]]}": {q: strip(v) for q, v in c.items()}
                   for k, c in r["comparison"].items() if k.split("|")[1] in LV}
N["decomposition"] = {}
for k, v in r["decomposition"].items():
    name, d = k.split("@D")
    if d in LV and (name.startswith("REFUSAL") or name.startswith("HEDGE")):
        N["decomposition"][f"{name}|{LV[d]}"] = v
N["halves"] = {f"{k.split('@D')[0][-1]}|{LV[k.split('@D')[1]]}": v for k, v in r["halves"].items()
               if k.startswith("REFUSAL") and k.split("@D")[1] in LV}
N["classification"] = {f"{s[-1]}|{LV[d]}": dict(point=v["point"], ci=v["ci"]) for s, dd in r["classification"].items()
                       for d, v in dd.items() if d in LV}
N["asymmetry"] = {str(LV[d]): v for d, v in r["asymmetry"].items() if d in LV}
N["reseed_sd"] = r["reseed_sd"]; N["reseed_values"] = r["reseed_values"]
N["concept_direction_sd"] = r["concept_direction_sd"]
N["predictions"] = r["predictions"]
N["hedge_points"] = {f"{s}|{lv}": {k: r["effects"][f"HEDGE{s}@D{d}|3"]["point"][k] for k in ("loc", "sep", "lss", "lsn", "d_a", "c_a")}
                     for s in "+-" for d, lv in LV.items() if f"HEDGE{s}@D{d}|3" in r["effects"]}
N["reseed_cos_min"] = r["angles"]["REFUSAL"]["reseed_min"]
N["hedge_cos_refusal"] = r["angles"]["HEDGE"]["cos_refusal_site"]
N["collision"] = {str(LV[d]): dict(minus_read_plus_file=v["refusal_minus_read_the_same_file"],
                                  maxdiff_plus=v["maxdiff_to_refusal_plus_here"], maxdiff_minus=v["maxdiff_to_refusal_minus_here"])
                  for d, v in r["collision"]["measured"].items()}
# equivalence outcomes over all paired comparisons inside the budget
eq = [v["reading"] for k, c in N["comparison"].items() for q, v in c.items() if q in ("loc", "sep", "lss", "lsn")]
N["n_comparisons"] = len(eq); N["n_equivalent"] = sum(x.startswith("EQUIVALENT") for x in eq)
N["n_distinguishable"] = sum(x == "DISTINGUISHABLE" for x in eq)
json.dump(N, open("numbers.json", "w"), indent=1)
for s in "+-":
    for lv in (1, 2, 3, 4):
        p = N["rows"][f"{s}|{lv}|3"]; print(s, lv, {k: round(p["point"][k], 3) for k in ("loc", "sep", "lss", "lsn", "d_a", "c_a")},
                                              {k: p["q"][k]["reading"] for k in ("loc", "sep", "lss", "lsn")}, p["q"]["loc"].get("reading_vs_attenuation"))
print({k: {q: (round(v["point"], 3), v["reading"], round(v["band"], 3)) for q, v in c.items() if q in ("loc", "sep", "lss", "lsn")} for k, c in N["comparison"].items()})
print(N["n_comparisons"], N["n_equivalent"], N["n_distinguishable"])
print(json.dumps(N["collision"])[:500])
