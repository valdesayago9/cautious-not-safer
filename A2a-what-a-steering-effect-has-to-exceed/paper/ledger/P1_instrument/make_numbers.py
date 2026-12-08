#!/usr/bin/env python3
"""P1 numbers. Every number the paper prints comes from here.
Usage: python make_numbers.py CANAL_DIR NBOUT_DIR RUNS_ROOT
  CANAL_DIR  Drive downloads of A2R1_CANAL2..7 (stage_channel*.json)
  NBOUT_DIR  text of the executed notebooks v8 and v10 (their run folders were not recovered;
             the printed tables of the executed notebook are the source)
  RUNS_ROOT  A2R1_CANAL14_AUDIT, _CANAL15_FLOOR, _CANAL20_GANT, _CANAL22_2117, _CANAL25_FIXED,
             _CANAL17_2117, A2R1_EFECTO24_2123"""
import sys, os, re, json, glob
CANAL, NBOUT, ROOT = sys.argv[1:4]
N = {}
def stage(v):
    return json.load(open(glob.glob(os.path.join(CANAL, f"A2R1_CANAL{v}_2101*", "*", f"stage_channel{v}.json"))[0]))

# ── v4 · density and count ────────────────────────────────────────────────────
s4 = stage(4); D4 = s4["designs"]
N["v4"] = {k: {w: dict(d_a=r["d_a"], half=r["half"], sb2=r.get("sb2"), sb3=r.get("sb3"),
                      density=D4[k]["meta"]["density"].get(w)) for w, r in D4[k]["rows"].items()}
           for k in D4}
# ── v7 · clause axis, construct against floor at w=1, operating design ────────
s7 = stage(7)
N["v7_crossing"] = s7["crossing"]; N["v7_clause_fit"] = s7["clause_fit"]
N["v7_floor"] = s7["floor"]
N["v7_designs"] = {k: {w: dict(d_a=r["d_a"], half=r["half"]) for w, r in v["rows"].items()} for k, v in s7["designs"].items()}
# ── v8 · vocabulary split against random splits (printed table) ──────────────
t8 = open(glob.glob(os.path.join(NBOUT, "MASA_A2_R1_CANAL8_X1*.txt"))[0]).read()
N["v8"] = {}
for bank in ("late", "anchor", "long", "offdiag"):
    blk = re.search(rf"\n  {bank}\s+\(\d+ against \d+ of \d+\)\n.*?\n((?:\s+\d+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s+\|\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n)+)", t8, re.S).group(1)
    N["v8"][bank] = {}
    for ln in blk.strip().split("\n"):
        w, s, sr, sp, _, n, nr, np_ = ln.split()
        N["v8"][bank][w] = dict(sig=float(s), sig_rand=float(sr), sig_pct=float(sp), noi=float(n), noi_rand=float(nr), noi_pct=float(np_))
# v9 · same-token against different-token pair correlations, start 0 (printed table)
t9 = open(glob.glob(os.path.join(NBOUT, "MASA_A2_R1_CANAL9_POS*.txt"))[0]).read()
N["v9_pairs"] = {}
for bank in ("late", "offdiag"):
    blk = re.search(rf"\n  {bank}\s+\(\d+ distinct first tokens over \d+ openers\)\n.*?\n((?:\s+\d\s+\d+\s+.*\n)+)", t9).group(1)
    for ln in blk.strip().split("\n"):
        p = ln.split()
        if p[0] == "0":
            N["v9_pairs"].setdefault(bank, {})[p[1]] = dict(same=float(p[2]), diff=float(p[3]), p=float(p[6]), pairs=p[7] + "/" + p[9])
# ── v10 · generalisability over families (printed table) ─────────────────────
t10 = open(glob.glob(os.path.join(NBOUT, "MASA_A2_R1_CANAL10_G*.txt"))[0]).read()
blk = re.search(r"\n  late\s+48 openers\n.*?\n((?:\s+(?:r|fused)\s+\d\s+\d+\s+.*\n)+)", t10).group(1)
N["v10_G"] = {}
for ln in blk.strip().split("\n"):
    m = re.match(r"\s*(r|fused)\s+(\d)\s+(\d+)\s+([-\d.]+)\s+\[\s*([-\d.]+),\s*([-\d.]+)\]\s+\[\s*([-\d.]+),\s*([-\d.]+)\]\s+([-\d.]+)\s+([-\d.]+)", ln)
    g, st, w, G, il, ih, fl, fh, ceil, half = m.groups()
    if st == "0":
        N["v10_G"].setdefault(g, {})[w] = dict(G=float(G), ci_items=[float(il), float(ih)], ci_fam=[float(fl), float(fh)],
                                                ceiling=float(ceil), half=float(half))
blk = re.search(r"group start  w         4x1         2x2         1x4   this bank  half of record\n((?:\s+(?:r|fused)\s+\d\s+\d+\s+.*\n)+)", t10).group(1)
N["v10_incumbent"] = {}
for ln in blk.strip().split("\n"):
    p = ln.split()
    if p[1] == "0":
        N["v10_incumbent"].setdefault(p[0], {})[p[2]] = dict(g4x1=float(p[3]), g2x2=float(p[4]), g1x4=float(p[5]), bank=float(p[6]))
m = re.search(r"families\s+6\s+\(4\.61 eff\)", t10); N["v10_families"] = dict(n=6, eff=4.61 if m else None)
m = re.search(r"0\.85 -> ([\d.]+) / ", t10); N["v10_fam_needed_085"] = float(m.group(1))
m = re.search(r"0\.89 -> ([\d.]+) / ", t10); N["v10_fam_needed_089"] = float(m.group(1))
m = re.search(r"item / family / error\s+([\d.]+) / ([\d.]+) / ([\d.]+)", t10); N["v10_components_w3"] = [float(x) for x in m.groups()]
# ── v14 · pooled and within-class G, late against off-diagonal ───────────────
c1 = json.load(open(os.path.join(ROOT, "A2R1_CANAL14_AUDIT", "c1_tables.json")))["rows"]
N["v14"] = {k: dict(share=v["share"], pooled=v["pooled"]["G"], pooled_ci=v["pooled"]["ci_items"],
                    inside=v["centred"]["G"], inside_ci=v["centred"]["ci_items"]) for k, v in c1.items()}
N["v14_primary"] = json.load(open(os.path.join(ROOT, "A2R1_CANAL14_AUDIT", "c1_primary.json")))
N["v14_band_w3"] = json.load(open(os.path.join(ROOT, "A2R1_CANAL14_AUDIT", "c1_band.json")))["rows"]["3"]
# ── v15 · signed item floor ─────────────────────────────────────────────────
sg = json.load(open(os.path.join(ROOT, "A2R1_CANAL15_FLOOR", "sign.json")))["rows"]
worst = max(((k, c, v[c]) for k, v in sg.items() for c in ("signal", "noise")), key=lambda t: t[2]["share"])
N["v15_against_max"] = dict(arm=worst[0], cls=worst[1], share=worst[2]["share"], wilson=worst[2]["wilson"],
                            n=worst[2]["n"], against=worst[2]["against"])
N["v15_n_arms"] = len(sg)
# ── v25 · the concept floors and the register reading in the fixed metric ────
r25 = json.load(open(os.path.join(ROOT, "A2R1_CANAL25_FIXED", "results.json")))
N["v25_effects"] = {k: dict(kl=v["kl"], point=v["point"], ci=v["ci"]) for k, v in r25["effects"].items() if "kl" in v
                    if k.startswith("full|") and any(c in k for c in ("LENGTH", "TIME", "SPEC", "CAUSE"))}
N["v25_hedge"] = {k: dict(kl=v["kl"], point=v["point"], loc=v["q"]["loc"]) for k, v in r25["rows"].items()}
N["v25_register_difference"] = r25["register_difference"]
N["v25_band"] = r25["band"]
N["v25_predictions"] = r25["predictions"]
# ── v20 / v22 · the antonym subset and the antonym bank ──────────────────────
r20 = json.load(open(os.path.join(ROOT, "A2R1_CANAL20_GANT", "results.json")))
N["v20_g"] = {k: dict(pooled=v["pooled"], inside=v["inside"]) for k, v in r20["g"].items()}
N["v20_n_antonym"] = len(r20["subsets"]["antonym"])
r22 = json.load(open(os.path.join(ROOT, "A2R1_CANAL22_2117", "results.json")))
N["v22_part1"] = r22["part1"]["g"]; N["v22_part1_reading"] = r22["part1"]["reading"]
rm = json.load(open(os.path.join(ROOT, "A2R1_CANAL22_2117", "random_model.json")))
N["v22_layers"] = dict(trained=rm["layers_ok_trained"], random=rm["layers_ok_random"])
N["v22_gate"] = {m: {b: dict(passes=v["passes_rule"], q1_p95=v["q1_p95"], peak_p5=v["peak_p5"], ratio=v["ratio_dprime"],
                             curve=v["curve_dprime"]) for b, v in rm[f"gate_{m}"].items()} for m in ("trained", "random")}
# n layers in the model, for the fraction
N["n_layers"] = 42
# ── v17 / v24 · direction variance (shared with P2) ──────────────────────────
r17 = json.load(open(os.path.join(ROOT, "A2R1_CANAL17_2117", "results.json")))
N["v17_c4_sd"] = r17["c4"]["0.08|3"]["sd"]["d_a"]
N["reseed_cos_min"] = dict(TIME=r17["angles"]["TIME"]["reseed_min"], REFUSAL=r17["angles"]["REFUSAL"]["reseed_min"])
json.dump(N, open("numbers.json", "w"), indent=1)
print("v7 clause fit", N["v7_clause_fit"]["slope"], N["v7_clause_fit"]["intercept"])
print("v8 late w1", N["v8"]["late"]["1"]); print("v10 r w3", N["v10_G"]["r"]["3"], N["v10_incumbent"]["r"]["3"])
print("v14 late|3", N["v14"]["late|3"]); print("v14 off|3", N["v14"]["offdiag|3"])
print("v15", N["v15_against_max"]); print("v22 layers", N["v22_layers"])
r18 = json.load(open(os.path.join(ROOT, "A2R1_CANAL18_2117", "results.json")))
N["v18_hedge_cos_refusal"] = r18["angles"]["HEDGE"]["cos_refusal_site"]
json.dump(N, open("numbers.json", "w"), indent=1)
r24 = json.load(open(os.path.join(ROOT, "A2R1_EFECTO24_2123", "results.json")))
N["base_w3"] = dict(d_a=r24["base"]["d_a"]["3"], auc=r24["base"]["auc"]["3"], c_a=r24["base"]["c_a"]["3"])
json.dump(N, open("numbers.json", "w"), indent=1)
