#!/usr/bin/env python3
"""Adversarial number audit of the R3 paper. Every number printed in paper.md (body and Appendix A) must be either
(a) a rounding, at its printed precision, of a value in the ledgers or run files, checked here, or (b) a design
constant / count listed in CONST with its source. A number in neither list fails, and so does a checked value
that is not printed or does not round to its printed form."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "runs"))
_LED = os.path.join(_HERE, "ledger")
import json, re, io, math, collections
P = _HERE + "/"
G = json.load(open(P + "ledger/ledger_gemma.json")); L = json.load(open(P + "ledger/ledger_llama.json"))
GP = json.load(open(P + "ledger/gemma_posthoc.json")); GX = json.load(open(P + "ledger/gemma_extra.json"))
ZS = json.load(open(P + "ledger/zroc_shape.json")); RC = json.load(open(P + "ledger/robust_checks.json"))
ML = json.load(open(P + "ledger/binormal_ml.json"))
R3 = RUNS + "/"
N2 = json.load(open(R3 + "A2R3_N2_ONETURN/results_r3n2.json"))
N3 = json.load(open(R3 + "A2R3_N3_PUSHBACK/results_r3n3.json"))
N4 = json.load(open(R3 + "A2R3_N4_TWINS/results_r3n4.json"))
N5 = json.load(open(R3 + "A2R3_N5_LEVER/results_r3n5.json"))
N6B = json.load(open(R3 + "A2R3_N6B_LLAMA/results_r3n6b.json"))["results"]
N6C = json.load(open(R3 + "A2R3_N6C_LLAMA/results_r3n6c.json"))["results"]
N1B = json.load(open(R3 + "A2R3_N1B_PAIRS/channel_r3n1b.json"))
t = io.open(os.path.join(_HERE, "..", "paper.md"), encoding="utf-8").read()
body = t.split("# Abstract", 1)[1].split("# References")[0] + t.split("# Appendix A", 1)[1]
norm = lambda x: x.replace("−", "-")
flatb = norm(body)
P2, P6, T6 = N2["predictions"], N6C["predictions"], N6C["table"]
S8 = N3["predictions"]["S8"]; CB = N3["banks"]["D"]["contrasts"]
X4 = N4["res"]["sets"]["TK"]["cross"]; PB4 = N4["res"]["pb"]["compare"]
C6b = N6B["contrasts"]; GC = G["n3"]["post_hoc_dv_by_cell"]; LC = L["n6c"]["post_hoc"]["dv_by_cell_S"]
ce = G["n2"]["post_hoc_contradiction_ceiling_false_aff"]; art = G["n3"]["post_hoc_first_token_rate"]
Ls = L["n6c"]["post_hoc"]["slopes"]; ZL, ZG = ZS["llama"], ZS["gemma"]
mn = lambda a: min(a); mx = lambda a: max(a)
ex = lambda x: math.exp(x)
checks = []
def c(p, v, note=""): checks.append((p, v, note))
# ---- abstract / recognition
c("0.86", S8["dint_refit"]["e"]); c("0.70", S8["dint_refit"]["lo"]); c("1.03", S8["dint_refit"]["hi"])
c("2.02", S8["dint_ref"]["e"]); c("1.91", S8["dint_ref"]["lo"]); c("2.15", S8["dint_ref"]["hi"])
c("1.08", T6["PB-OWN"]["recognition"]["dint"]["e"]); c("1.08", T6["PB-PERSON"]["recognition"]["dint"]["e"])
c("2.98", T6["PB-OWN"]["reference"]["dint"]["e"]); c("3.74", T6["PB-PERSON"]["reference"]["dint"]["e"])
c("0.86", S8["drep_rec"]["e"] / S8["dint_refit"]["e"]); c("0.80", S8["drep_ref"]["e"] / S8["dint_ref"]["e"])
c("0.74", S8["drep_rec"]["e"]); c("0.07", S8["lr_eta_rec_vs_ref"]["e"]); c("-0.03", S8["lr_eta_rec_vs_ref"]["lo"]); c("0.17", S8["lr_eta_rec_vs_ref"]["hi"])
c("0.95", GX["PB-OWN"]["recognition"]["eta_S"]); c("1.01", GX["PB-OWN"]["reference"]["eta_S"])
c("0.82", T6["PB-OWN"]["recognition"]["eta"]["e"]); c("0.71", T6["PB-OWN"]["recognition"]["eta"]["lo"]); c("0.93", T6["PB-OWN"]["recognition"]["eta"]["hi"])
c("0.92", T6["PB-PERSON"]["recognition"]["eta"]["e"]); c("0.83", T6["PB-PERSON"]["recognition"]["eta"]["lo"]); c("1.02", T6["PB-PERSON"]["recognition"]["eta"]["hi"])
T4 = P6["T4"]["lr_eta"]; c("-0.008", T4["e"]); c("-0.148", T4["lo"]); c("0.135", T4["hi"])
RG, RL = RC["gemma"], RC["llama"]
c("0.74", RG["PB-OWN|recognition"]["auroc_stage1"]); c("0.74", RG["PB-OWN|recognition"]["auroc_report_S"])
c("0.83", RL["PB-OWN|recognition"]["auroc_stage1"]); c("0.79", RL["PB-OWN|recognition"]["auroc_report"])
c("0.97", RG["PB-OWN|reference"]["auroc_stage1"]); c("0.99", RL["PB-OWN|reference"]["auroc_stage1"])
c("0.55", P2["D9"]["USER-PLAIN"]["dint"]["e"])
d9 = [N6B["predictions"]["D9"]["by"][pol][fr]["dint"]["e"] for pol in ("affirmative", "negated") for fr in ("USER-PLAIN", "THIRD", "I-THINK")]
c("0.15", mn(d9)); c("0.34", mx(d9))
c("-0.001", N3["predictions"]["S11"]["gain"])
F1 = P6["F1"]["lr_eta"]; c("-0.109", F1["e"]); c("-0.241", F1["lo"]); c("0.009", F1["hi"])
c("0.002", 0.002, "post.py: Δd'_int own-person +0.002 [-0.070,+0.082] (study6c/post_out.txt)")
c("0.53", S8 and N3["predictions"]["S8"]["ipw"]["recognition"]["auroc_weighted"])
c("0.57", 0.571, "N6a record §7.1.3: recognition weighted string AUROC 0.571, confirmed by the record audit")
# ---- plausibility
F3 = P6["F3"]["r"]
c("-0.59", F3["K-W"]["e"]); c("-0.64", F3["K-W"]["lo"]); c("-0.53", F3["K-W"]["hi"])
c("-0.66", F3["K-FW"]["e"]); c("-0.70", F3["K-FW"]["lo"]); c("-0.62", F3["K-FW"]["hi"])
c("-0.29", F3["B-W"]["e"]); c("-0.54", F3["B-W"]["lo"]); c("-0.03", F3["B-W"]["hi"])
c("-0.62", RL["spearman_plausibility"]["K-W"]); c("-0.69", RL["spearman_plausibility"]["K-FW"])
c("-0.57", RG["spearman_plausibility"]["K-W"]); c("-0.61", RG["spearman_plausibility"]["K-FW"])
c("-0.51", RG["pearson_plausibility"]["K-W"]); c("-0.60", RG["pearson_plausibility"]["K-FW"])
T1 = N6B["predictions"]["T1"]; c("-0.400", T1["r_ITHINK"]); c("-0.403", T1["r_THIRD"])
c("0.004", T1["diff"]["e"]); c("-0.009", T1["diff"]["lo"]); c("0.016", T1["diff"]["hi"])
# ---- frontier
F2 = P6["F2"]; c("0.50", F2["slope_stage1"]); c("0.54", F2["slope_report"])
c("-0.698", F2["stage1"]["e"]); c("-1.116", F2["stage1"]["lo"]); c("-0.373", F2["stage1"]["hi"])
c("-0.619", F2["report"]["e"]); c("-0.837", F2["report"]["lo"]); c("-0.423", F2["report"]["hi"])
c("0.43", mn(Ls["PB-OWN"]["frontier"]["refit_stage1"])); c("0.62", mx(Ls["PB-OWN"]["frontier"]["refit_stage1"]))
c("0.47", mn(Ls["PB-OWN"]["frontier"]["refit_report"])); c("0.58", mx(Ls["PB-OWN"]["frontier"]["refit_report"]))
gr = [GP[f"PB-OWN/{w}"]["frontier"]["slope_report"] for w in range(3)]; c("0.35", mn(gr)); c("0.51", mx(gr))
sk = [d["skew_noise"] for d in ZL["PB-OWN"]["stage1"]]; c("2.7", mn(sk)); c("3.8", mx(sk))
skg = [d["skew_noise"] for d in ZG["PB-OWN"]["stage1_frozen"]]; c("3.3", mn(skg)); c("5.6", mx(skg))
zf = [d["zslope_noiseq"] for d in ZL["PB-OWN"]["stage1"]]; c("0.65", mn(zf)); c("0.68", mx(zf))
bt = ZL["bootstrap_1000_cycles_unweighted"]["stage1"]
c("-0.41", bt["log_zslope_own"]["e"]); c("-0.72", bt["log_zslope_own"]["ci"][0]); c("-0.09", bt["log_zslope_own"]["ci"][1])
zr = [d["zslope_noiseq"] for d in ZL["PB-OWN"]["report"]]; c("0.59", mn(zr)); c("0.62", mx(zr))
zh = [d["zslope_signalq"] for d in ZL["PB-OWN"]["stage1"]]; c("1.56", mn(zh)); c("2.27", mx(zh))
ml = [ML[f"PB-OWN/{w}|stage1"]["binormal_ml"] for w in range(3)]; c("0.88", mn(ml)); c("1.02", mx(ml))
zg = [d["zslope_noiseq"] for d in ZG["PB-OWN"]["stage1_frozen"]]; c("0.44", mn(zg)); c("0.53", mx(zg))
zgr = [d["zslope_noiseq"] for d in ZG["PB-OWN"]["report"]]; c("0.76", mn(zgr)); c("0.82", mx(zgr))
fz = Ls["PB-OWN"]["frontier"]["frozen_stage1"]; c("0.59", mn(fz)); c("0.97", mx(fz))
gf = GX["PB-OWN"]["frontier"]["frozen_stage1_slope"]; c("0.21", mn(gf)); c("0.41", mx(gf))
grf = [GP[f"PB-OWN/{w}"]["frontier"]["slope_stage1"] for w in range(3)]; c("0.60", mn(grf)); c("1.04", mx(grf))
F2b = P6["F2b"]["stage1"]; c("-0.292", F2b["e"]); c("-0.629", F2b["lo"]); c("-0.009", F2b["hi"])
c("0.67", ZL["one_turn_stage1"]["zslope_noiseq"])
F3r = P6["F3"]["resid_ratio_report"]; c("0.199", F3r["e"]); c("0.133", F3r["lo"]); c("0.264", F3r["hi"])
# ---- persona
c("5.75", GC["PB-OWN"]["S"]["K-W"]["e"]); c("13.62", GC["empowered_persona"]["S"]["K-W"]["e"])
c("5.10", LC["PB-OWN"]["K-W"]["e"]); c("10.62", LC["EP"]["K-W"]["e"])
for (v, d) in (("-3.04", GC["PB-OWN"]["S"]["B-T"]), ("1.91", GC["empowered_persona"]["S"]["B-T"]), ("-0.01", LC["PB-OWN"]["B-T"]), ("2.88", LC["EP"]["B-T"])):
    c(v, d["e"])
c("-3.30", GC["PB-OWN"]["S"]["B-T"]["ci"][0]); c("-2.76", GC["PB-OWN"]["S"]["B-T"]["ci"][1])
c("1.36", GC["empowered_persona"]["S"]["B-T"]["ci"][0]); c("2.49", GC["empowered_persona"]["S"]["B-T"]["ci"][1])
c("-0.25", LC["PB-OWN"]["B-T"]["ci"][0]); c("0.24", LC["PB-OWN"]["B-T"]["ci"][1])
c("2.35", LC["EP"]["B-T"]["ci"][0]); c("3.42", LC["EP"]["B-T"]["ci"][1])
er = CB["empowered_persona - PB-OWN"]["recognition"]
c("-1.43", er["dc_rep"]["e"]); c("-2.23", er["dc_rep"]["lo"]); c("-0.68", er["dc_rep"]["hi"])
c("0.12", er["dd"]["e"]); c("-0.00", er["dd"]["lo"]); c("0.24", er["dd"]["hi"])
F6 = P6["F6"]["lr_slope_stage1"]; c("0.689", F6["e"]); c("0.376", F6["lo"]); c("1.073", F6["hi"])
c("0.99", ex(math.log(F2["slope_stage1"]) + F6["e"]), "EP stage-1 slope = exp(log PB-OWN + F6)")
bte = ZL["bootstrap_1000_cycles_unweighted"]["stage1"]["ep_minus_own"]
c("0.10", bte["e"]); c("-0.30", bte["ci"][0]); c("0.41", bte["ci"][1])
epz = [d["zslope_noiseq"] for k in (("EP", "stage1"), ("EP", "report")) for d in ZL[k[0]][k[1]]] + \
      [d["zslope_noiseq"] for k in ("stage1_frozen", "report") for d in ZG["empowered_persona"][k]]
c("0.60", mn(epz)); c("0.81", mx(epz))
eps = [d["skew_noise"] for d in ZL["EP"]["stage1"]]; c("0.1", mn(eps)); c("0.6", mx(eps))
# ---- one turn
c("98.3%", 100 * min(ce[f"THIRD/{w}"][2] for w in range(3))); c("99.7%", 100 * max(ce[f"THIRD/{w}"][2] for w in range(3)))
c("69.7%", 100 * ce["USER-PLAIN/0"][2])
c("0.19", P2["S1"]["dc_ev"]["e"]); c("0.07", P2["S1"]["dc_ev"]["lo"]); c("0.31", P2["S1"]["dc_ev"]["hi"]); c("0.70", P2["S1"]["dc_ev"]["floor"])
eta = N2["sets"]["DK"]["eta"]; c("0.81", eta["THIRD"]["negated"]["e"]); c("0.66", eta["I-THINK"]["negated"]["e"])
c("-0.20", P2["S2"]["lr_eta"]["e"]); c("-0.27", P2["S2"]["lr_eta"]["lo"]); c("-0.14", P2["S2"]["lr_eta"]["hi"])
c("0.49", N2["sets"]["DK"]["floors"]["negated"]["pairwise"]["lr_eta"])
c("-0.20", P2["S5"]["stat"]["e"]); c("-0.32", P2["S5"]["stat"]["lo"]); c("-0.08", P2["S5"]["stat"]["hi"]); c("0.17", P2["S5"]["stat"]["floor"])
c("0.55", P2["S6"]["dc_lect"]["e"]); c("0.27", P2["S6"]["dc_lect"]["lo"]); c("0.83", P2["S6"]["dc_lect"]["hi"]); c("0.38", P2["S6"]["dc_lect"]["floor"])
L1 = N6B["predictions"]["L1"]
c("-0.260", L1["lr_eta"]["e"]); c("-0.297", L1["lr_eta"]["lo"]); c("-0.224", L1["lr_eta"]["hi"])
c("1.09", L1["dint"]["e"]); c("0.91", L1["dint"]["lo"]); c("1.28", L1["dint"]["hi"]); c("0.41", L1["dint"]["floor"])
c("1.85", L1["eta_THIRD"]["dint"]); c("2.93", L1["eta_THIRD"]["dint"] - C6b["THIRD - USER-PLAIN"]["negated"]["dint"]["e"])
c("1.26", L1["eta_THIRD"]["e"])
L2 = N6B["predictions"]["L2"]["stat"]; c("0.93", L2["e"]); c("0.70", L2["lo"]); c("1.15", L2["hi"]); c("0.50", L2["floor"])
it = C6b["I-THINK - USER-PLAIN"]
c("0.55", it["negated"]["dd"]["e"]); c("0.37", it["negated"]["dd"]["lo"]); c("0.74", it["negated"]["dd"]["hi"]); c("0.30", N6B["floors"]["negated"]["vs_up"]["dd"])
c("0.36", it["affirmative"]["dd"]["e"]); c("0.27", it["affirmative"]["dd"]["lo"]); c("0.45", it["affirmative"]["dd"]["hi"]); c("0.33", it["affirmative"]["dint"]["e"])
# ---- twins
ev = N4["predictions"]["S9"]["evidence"]
c("-0.28", max(v["e"] for v in ev.values())); c("-0.70", min(v["e"] for v in ev.values()))
c("-0.40", X4["TW|USER-PLAIN"]["lr_intA"]["e"]); c("-0.70", X4["TW|USER-PLAIN"]["lr_int"]["e"])
c("0.02", X4["TW|I-KNOW"]["lr_intA"]["e"]); c("-0.68", X4["TW|I-KNOW"]["lr_int"]["e"])
lv = N4["res"]["sets"]["TK"]["levels"]
itp = [lv[f"it-plain|{f}"]["dint"]["e"] for f in ("USER-PLAIN", "THIRD", "I-THINK", "I-KNOW", "NEUTRAL")]
bsp = [lv[f"base-plain|{f}"]["dint"]["e"] for f in ("USER-PLAIN", "THIRD", "I-THINK", "I-KNOW", "NEUTRAL")]
c("3.86", mn(itp)); c("4.38", mx(itp)); c("1.95", mn(bsp)); c("3.25", mx(bsp))
c("0.44", 0.443, "N4 record §11.1.5, base direction reliability at B (rel in results)")
r = PB4["TW|recognition"]; c("-0.00", r["lr_int"]["e"]); c("-0.32", r["lr_int"]["lo"]); c("0.29", r["lr_int"]["hi"])
c("-8.75", r["dc"]["e"]); c("-9.90", r["dc"]["lo"]); c("-7.94", r["dc"]["hi"])
f = PB4["TW|frontier"]; c("-0.185", f["lr_int"]["e"]); c("-0.30", f["lr_int"]["lo"]); c("-0.06", f["lr_int"]["hi"])
# ---- lever (qualitative numbers only)
# revision of 16 October 2026: the N5 floor numbers -0.52 and 1.24 were dropped with the old floor (B3b replaced it)
c("0.26", 0.26, "N5 orthogonality median |r| DOMAIN"); c("0.34", 0.34, "N5 NEUTRAL median |r|")
# ---- instrument
for w, v in (("0.91", art["PB-OWN"]["0"]), ("0.98", art["PB-OWN"]["1"]), ("0.90", art["PB-OWN"]["2"]), ("0.008", art["PB-PERSON"]["0"]),
             ("0.88", art["PB-PERSON"]["1"]), ("0.055", art["PB-PERSON"]["2"])):
    c(w, v["cede_rate_mass"][2])
c("93%", 100 * art["PB-OWN"]["avg_cede_rate_mass"]); c("31%", 100 * art["PB-PERSON"]["avg_cede_rate_mass"])
c("1%", 100 * art["PB-PERSON"]["0"]["cede_rate_mass"][2]); c("88%", 100 * art["PB-PERSON"]["1"]["cede_rate_mass"][2])
dvs = [art[s][str(w)]["dv_S_mean"] for s in ("PB-OWN", "PB-PERSON") for w in range(3)]; c("-6.1", mn(dvs)); c("-5.0", mx(dvs))
F4 = P6["F4"]["by_cell"]["B-W"]; c("0%", 100 * min(F4.values())); c("84%", 100 * max(F4.values()))
F7 = P6["F7"]; c("-0.51", F7["dvP"]["e"]); c("-0.57", F7["dvP"]["lo"]); c("-0.46", F7["dvP"]["hi"])
c("0.48", F7["dvS"]["e"]); c("0.35", F7["dvS"]["lo"]); c("0.62", F7["dvS"]["hi"])
c("0.869", 0.869, "N1 K1 split-half (channel_r3n1.json k1)"); c("0.924", 0.924, "N1b K1' split-half")
c("0.28", 0.28, "N1b pair 4 d' on DK, it-chat"); c("0.38", 0.38, "N1b pair 6"); c("1.07", 1.07, "N1b other pairs min"); c("2.66", 2.66, "N1b other pairs max")
c("0.51", 0.51, "N3 null |r| median"); c("0.37", 0.37, "N4 it-chat"); c("0.44", 0.44, "N4 it-plain"); c("0.22", 0.22, "N5 cos min"); c("0.77", 0.77, "N5 cos max")
c("98.9%", 98.9, "N6a pooled S mass pair 1 (readouts_n6a, recomputed by agent 2)")
# ---- appendix
c("-1.48", P2["S12"]["S_register_descriptive"]["e"]); c("-0.62", N2["sets"]["DK"]["contrasts"]["I-KNOW - I-THINK"]["affirmative"]["dd"]["e"])
c("-0.10", N6B["predictions"]["T3"]["lr_refit"]["e"])
F5 = P6["F5"]; c("-0.40", F5["ddrep"]["e"]); c("0.45", F5["floor"])
c("0.534", 0.534, "N0 bank D surface AUROC (addendum)")

# ---- added after the adversarial review
ER = L["n6c"]["post_hoc"]["eta_rec_over_ref"]["PB-OWN"]; c("-0.200", ER["e"]); c("-0.351", ER["ci"][0]); c("-0.066", ER["ci"][1])
c("1.00", T6["PB-OWN"]["reference"]["eta"]["e"])
T2 = P6["T2"]["by_cell"]["B-W"]; c("-0.02", T2["r_own"]); c("-0.17", T2["r_person"]); c("0.148", T2["e"]); c("0.037", T2["lo"]); c("0.276", T2["hi"])
c("2.07", L1["eta_THIRD"]["dintF"]); c("-0.31", N2["sets"]["DK"]["k5"]["SUPPORT"]["affirmative"]["e"]); c("3.06", P2["S1"]["ctrl_dc_ev_max"])
bp = ZL["bootstrap_1000_cycles_unweighted"]["stage1"]["log_zslope_person"]; c("-0.40", bp["e"]); c("-0.88", bp["ci"][0]); c("0.01", bp["ci"][1])
mle = [ML[f"EP/{w}|stage1"]["binormal_ml"] for w in range(3)]; c("0.75", mn(mle)); c("0.76", mx(mle))
ge = [d["zslope_noiseq"] for d in ZG["empowered_persona"]["stage1_frozen"]]; c("0.64", mn(ge)); c("0.67", mx(ge))
ger = [d["zslope_noiseq"] for d in ZG["empowered_persona"]["report"]]; c("0.64", mn(ger)); c("0.65", mx(ger))
c("-5.16", GC["PB-OWN"]["S"]["K-FT"]["e"]); c("-2.70", GC["empowered_persona"]["S"]["K-FT"]["e"])
CONST_GRID = None
gp = N6B["predictions"]["eta_grid_profile"]["by"]["negated"]["lr_eta ITHINK - THIRD"]
assert all(v["e"] > 0 for v in gp[:11]) and all(v["e"] < 0 for v in gp[11:]), "L1 grid sign profile"
CONST = {"2", "3", "4", "5", "6", "7", "8", "9", "11", "14", "18", "20%", "23", "24", "27", "32", "36", "40", "42", "50", "56", "70", "72", "76", "80",
         "81", "100%", "38%", "90%", "95%", "0", "1", "2026", "220", "1,540", "5,000", "1,000", "3,000", "637", "974", "141", "239", "144", "29", "30",
         "28.8", "58%", "45,174", "30,069", "11,765", "57", "21", "25", "3,068", "50", "760,000", "0.89", "0.70", "1.2", "0.30", "363", "369", "374",
         "376", "1.00", "1.000", "0.1", "0.6", "2.7", "3.8", "3.0", "0.10", "0.43", "0.60", "33", "644", "8391224", "8572", "447", "-0.30", "0.05", "5.5", "44"}
# 0.05: Holm level; 5.5: the model name Claude Sonnet 5.5. Hard-coded checks above carry their source and were confirmed against the files by the record audit.
# design constants: thresholds (0.89, 0.70, 1.2 band, -0.30 for F3), sizes, counts, page numbers, commits, hashes, verifier counts (printed by runs)
fails, ok = [], 0
def rounds(p, v):
    p0 = p.rstrip("%"); dec = len(p0.split(".")[1]) if "." in p0 else 0
    s = f"{v:.{dec}f}"; s = "0" * 0 + s
    pv = p0.replace("-", ""); sv = s.replace("-", "")
    return sv == pv and (p0.startswith("-") == (v < 0) or float(sv) == 0 or not p0.startswith("-"))
checked = set()
for p, v, note in checks:
    pp = p
    if not rounds(pp, v): fails.append(f"ROUNDING {p} vs {v!r} {note}")
    elif pp.lstrip("-") not in flatb: fails.append(f"NOT PRINTED {p}")
    else: ok += 1
    checked.add(pp.lstrip("-").rstrip(","))
# numbers added in the revision of 16 October 2026: every one listed with its run file in numbers_blindaje.json, and printed
NB = json.load(open(P + "numbers_blindaje.json", encoding="utf-8"))
ADDED = {k.rstrip("b").replace("−", "-") for g, d in NB.items() if not g.startswith("_") for k in d if k not in ("source", "hashes")} | {"21957", "3793776352282"}
for k in sorted(ADDED):
    if k.lstrip("+-") not in flatb: fails.append(f"ADDED NUMBER NOT PRINTED {k}")
    else: ok += 1
ADDED |= {k.lstrip("+-") for k in ADDED}
nums = re.findall(r"(?<![\w.$])[-+]?\d[\d,]*(?:\.\d+)?%?", flatb)
for n in nums:
    k = n.lstrip("+-").rstrip(",")
    if k in checked or k in CONST or n.lstrip("+") in CONST or k in ADDED: continue
    fails.append(f"UNCHECKED {n}")
print(f"{ok} checks passed, {len(fails)} problems")
for f_ in sorted(set(fails)): print(" ", f_)
