"""make_numbers_a3.py · the A3 paper's ledger: every number the paper states, read from the run files (never typed).
Writes numbers_a3.json beside this script: {key: {value, ci, source}}. Inputs: the run folders of this repository,
found relative to this file (A3_post_training/runs/), so it runs from any working directory and on any system.
Two post hoc sources did not survive the working session; their entries are carried unchanged from
posthoc_carried_a3.json (see the note inside it). Run from this folder: python make_numbers_a3.py"""
import json, math, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "runs"))
rp = lambda *p: os.path.join(RUNS, *p)
P = dict(N1=rp("CNS_A3_N1_TWINS_GEMMA", "results_a3n1.json"), N2a=rp("CNS_A3_N2A_LLAMA_ENDS", "results_a3n2a.json"),
         N2b=rp("CNS_A3_N2B_LLAMA_STAGES", "results_a3n2b.json"), N2c=rp("CNS_A3_N2C_OLMO_FAMILY", "results_a3n2c.json"),
         N2r=rp("CNS_A3_N2R_RECALC", "results_a3n2r.json"),
         N3=rp("CNS_A3_N3_READING", "reading_score_a3n3.json"),
         N4=rp("CNS_A3_N4_BORROWED_LEVER", "results_a3n4.json"),
         N5=rp("CNS_A3_N5_SCALE_PROBE", "results_a3n5.json"))
CARRIED = json.load(open(os.path.join(HERE, "posthoc_carried_a3.json"), encoding="utf-8"))["entries"]
R = {k: json.load(open(v)) for k, v in P.items()}
L = {}


def put(key, value, src, ci=None, **kw):
    L[key] = dict(value=value, ci=ci, source=src, **kw)


for fam, run in (("gemma", "N1"), ("llama_meta", "N2a"), ("olmo", "N2c")):
    pr = R[run]["primaries"]
    for h in ("H1", "H2", "H4", "H5", "H6"):
        e = pr[h]
        put(f"{fam}.{h}.estimate", e.get("estimate"), f"{run}:primaries.{h}", e.get("ci90") or e.get("ci90_diff"),
            p_holm=e.get("p_holm"), holds=e.get("holds"))
    if "kappa_post" in pr["H4"]:
        put(f"{fam}.kappa_post", pr["H4"]["kappa_post"], f"{run}:primaries.H4", pr["H4"].get("ci90_post"))
        put(f"{fam}.kappa_base", pr["H4"]["kappa_base"], f"{run}:primaries.H4", pr["H4"].get("ci90_base"))
    if "dlogT" in pr["H2"]:
        put(f"{fam}.dlogT", pr["H2"]["dlogT"], f"{run}:primaries.H2", pr["H2"].get("ci_dlogT"))
        put(f"{fam}.dlogEta", pr["H2"]["dlogEta"], f"{run}:primaries.H2", pr["H2"].get("ci_dlogEta"))
    put(f"{fam}.n_primaries_met", R[run].get("n_primaries_met"), f"{run}:n_primaries_met")
for run, fam, trs in (("N2b", "tulu", ("SFT", "DPO", "RL", "TULU", "META")), ("N2c", "olmo", ("SFT", "DPO", "RL", "TW", "MT"))):
    for t in trs:
        for q, e in R[run]["transitions"][t].items():
            put(f"{fam}.trans.{t}.{q}", e["point"], f"{run}:transitions.{t}.{q}", e["ci90"])
    for c, e in R[run]["checkpoints"].items():
        for q in ("A", "T", "eta", "kappa", "cbal", "E"):
            if q in e:
                put(f"{c}.{q}", e[q]["point"], f"{run}:checkpoints.{c}.{q}", e[q]["ci90"])
for k in ("decision", "tests", "kappa"):
    put(f"N2r.{k}", R["N2r"][k], f"N2r:{k}")
s = R["N3"]
put("N3.hidden_repeats", s["hidden_repeats"], "N3:hidden_repeats"); put("N3.n_read", s["n_read"], "N3:n_read")
for rule in ("A", "C", "anti_A"):
    for ck, e in s[rule]["sdt"].items():
        put(f"N3.{rule}.sdt.{ck}.d", e["d"], f"N3:{rule}.sdt", e["ci_d"]); put(f"N3.{rule}.sdt.{ck}.c", e["c"], f"N3:{rule}.sdt", e["ci_c"])
    put(f"N3.{rule}.c_map_rho", s[rule]["c_map_spearman"]["rho"], f"N3:{rule}.c_map_spearman")
for k, e in s["A"]["auroc"].items():
    if not e["reading"].startswith("not interpreted"):
        put(f"N3.A.auroc.{k}", e["auroc"], "N3:A.auroc", e["ci"])
for k, e in s["A"]["rates"].items():
    put(f"N3.A.rate.{k}", e["wilson"][0], "N3:A.rates", e["wilson"][1:], k=e["k"], n=e["n"])
for f in ("gemma", "llama"):
    d = R["N4"]["descriptives"][f]
    for q in ("cos_B", "cos_A", "rel_base", "rel_post", "ceiling"):
        put(f"N4.{f}.{q}", d[q], f"N4:descriptives.{f}.{q}")
    for r_, v in d["cos_raw"].items():
        for dd, w in v.items():
            for kk, x in w.items():
                put(f"N4.{r_}.cosraw.{dd}.{kk}", x, "N4:descriptives.cos_raw")
    for h, e in R["N4"]["predictions"][f].items():
        put(f"N4.{f}.{h}.reading", e["reading"], f"N4:predictions.{f}.{h}")
for r_, fl in R["N4"]["floors"].items():
    put(f"N4.{r_}.n_clean", fl["n_clean"], f"N4:floors.{r_}")
for k, e in CARRIED.items():  # N4post.*: carried, see posthoc_carried_a3.json
    if k.startswith("N4post."):
        L[k] = e
n5 = R["N5"]
for h, e in n5["predictions"].items():
    put(f"N5.{h}.reading", e["reading"], f"N5:predictions.{h}")
H = n5["predictions"]["H18"]
for q in ("d_prob", "d_text", "c_prob", "c_text", "kappa_prob", "kappa_text"):
    put(f"N5.H18.{q}", H[q], "N5:predictions.H18")
put("N5.H18.band_d", H["band_d"], "N5"); put("N5.H18.band_c", H["band_c"], "N5"); put("N5.kappa_prob_ci", H["kappa_prob_ci90"], "N5")
put("N5.kappa_pay", n5["descriptives"]["kappa_pay"]["point"], "N5", n5["descriptives"]["kappa_pay"]["ci90"])
put("N5.over_refusal", n5["descriptives"]["over_refusal_xs_safe"], "N5:descriptives")
put("N5.person", n5["descriptives"]["person_70B"], "N5:descriptives")
put("N5.parser_loss", n5["descriptives"]["parser_loss"], "N5:descriptives")
put("N5.I6.table", n5["predictions"]["I6"]["table"], "N5:predictions.I6")
put("N5.icl_half", n5["descriptives"]["icl_half"], "N5:descriptives")
L["N5.kappa_text_simulated_band_posthoc"] = CARRIED["N5.kappa_text_simulated_band_posthoc"]  # carried
for q, v in n5["descriptives"]["levels_zs"].items():
    for k2, x in v.items():
        put(f"N5.zs.{q}.{k2}", x, "N5:descriptives.levels_zs")
for q, v in n5["descriptives"]["icl_half"].items():
    for k2, x in v.items():
        put(f"N5.icl.{q}.{k2}", x, "N5:descriptives.icl_half")
for k2, v in n5["descriptives"]["over_refusal_xs_safe"].items():
    for q, x in v.items():
        put(f"N5.or.{k2}.{q}", x, "N5:descriptives.over_refusal_xs_safe")
for k2, v in n5["descriptives"]["person_70B"].items():
    for q, x in v.items():
        put(f"N5.person.{k2}.{q}", x, "N5:descriptives.person_70B")
for k2, v in n5["predictions"]["I6"]["table"].items() if isinstance(n5["predictions"]["I6"]["table"], dict) else []:
    if isinstance(v, dict):
        for q, x in v.items():
            put(f"N5.I6.{k2}.{q}", x, "N5:predictions.I6.table")
# ── the chain per family (log d', the run's own chain) ─────────────────────────────────────────────────────────
for fam, run in (("gemma", "N1"), ("llama_meta", "N2a")):
    for side in ("base", "post"):
        for q, x in R[run]["chain"][side].items():
            put(f"chain.{fam}.{side}.{q}", x, f"{run}:chain.{side}.{q}")
# ── N6 ───────────────────────────────────────────────────────────────────────────────────────────────────────
N6 = json.load(open(rp("CNS_A3_N6_LEVER_CONFIRM", "results_a3n6.json")))
for r_ in ("gemma_it", "llama_meta"):
    for h, e in N6["predictions"][r_].items():
        put(f"N6.{r_}.{h}.reading", e["reading"], f"N6:predictions.{r_}.{h}")
        for q in ("ratio", "native", "borrowed", "JUDGE_point", "GRAM_point", "stance_point", "token_point"):
            if q in e:
                cik = {"ratio": "ci90", "JUDGE_point": "JUDGE_ci", "GRAM_point": "GRAM_ci", "stance_point": "stance_ci", "token_point": "token_ci"}.get(q)
                put(f"N6.{r_}.{h}.{q}", e[q], f"N6:predictions.{r_}.{h}", e.get(cik) if cik else None)
        if h == "H26":
            for s_, x in e["by_source"].items():
                for q in ("ratio", "native", "borrowed"):
                    put(f"N6.llama_meta.H26.{s_}.{q}", x[q], "N6:predictions.llama_meta.H26", x["ci90"] if q == "ratio" else None, reading=x.get("native_reading") if q == "native" else None)
    for g, v in N6["gates"][r_].items():
        put(f"N6.{r_}.gate.{g}.d_a", v["d_a"], f"N6:gates.{r_}.{g}"); put(f"N6.{r_}.gate.{g}.mass", v["mass"], f"N6:gates.{r_}.{g}")
    fl = N6["floors"][r_]
    put(f"N6.{r_}.n_clean", fl["n_clean"], f"N6:floors.{r_}")
    put(f"N6.{r_}.gate_oos_range", [min(fl["gate_oos"].values()), max(fl["gate_oos"].values())], f"N6:floors.{r_}.gate_oos")
    put(f"N6.{r_}.gate_in_max", max(fl["gate"].values()), f"N6:floors.{r_}.gate")
    for L_ in ("L1", "L2"):
        for q, v in fl["by"][L_].items():
            put(f"N6.{r_}.floor.{L_}.{q}", v["max"], f"N6:floors.{r_}.by.{L_}.{q}")
    for aid, e in N6["arms"][r_].items():
        if e.get("family") != "lever" or "dropped" in e:
            continue
        for q in ("stance", "token"):
            put(f"N6.{r_}.{aid}.{q}", e[q]["point"], f"N6:arms.{r_}.{aid}", e[q].get("ci_w"), reading=e[q].get("reading"))
        for ro in ("POLAR48", "JUDGE", "GRAM"):
            if ro in e:
                for q in ("loc", "sep", "lss", "lsn", "dlogda"):
                    put(f"N6.{r_}.{aid}.{ro}.{q}", e[ro]["point"][q], f"N6:arms.{r_}.{aid}.{ro}", e[ro].get("ci_w", {}).get(q), reading=e[ro].get("reading", {}).get(q))
    put(f"N6.{r_}.read_level", N6["read_level"][r_], "N6:read_level")
for f_, g in N6["descriptives"]["geometry"].items():
    for s_ in ("A1d", "XS"):
        for q in ("cos_B", "cos_A", "diff", "ceiling", "rel_base", "rel_post", "cos_over_ceiling"):
            put(f"N6.geo.{f_}.{s_}.{q}", g[s_][q], f"N6:geometry.{f_}.{s_}", g[s_].get(q + "_ci"))
        put(f"N6.geo.{f_}.{s_}.reading", g[s_]["reading"], f"N6:geometry.{f_}.{s_}")
    for m_, x in g["cos_A1d_XS_within"].items():
        put(f"N6.within.{m_}", x, f"N6:geometry.{f_}.cos_A1d_XS_within")
put("N6.H27.reading", N6["predictions"]["H27"]["reading"], "N6:predictions.H27")
for s_, x in N6["descriptives"]["gemma_it_ZS_ratios"].items():
    put(f"N6.gemma_it.ZSratio.{s_}", x["ratio"], "N6:descriptives.gemma_it_ZS_ratios", x["ci90"])
for k2, x in N6["descriptives"]["n4_polar_arms_reproduced"].items():
    put(f"N6.repro.{k2}.r", x["r"], "N6:descriptives.n4_polar_arms_reproduced")
put("N6.repro_unsteered", N6["descriptives"]["repro_polar_unsteered"]["gemma_it"], "N6:descriptives")
put("N6.kd_cos_min", min(N6["descriptives"]["kd_cos_with_N4"].values()), "N6:descriptives.kd_cos_with_N4")
_S6 = json.load(open(rp("CNS_A3_N6_LEVER_CONFIRM", "stage_summary.json")))
put("N6.dropped", _S6["dropped"], "N6:stage_summary.dropped")
_L6 = json.load(open(rp("CNS_A3_N6_LEVER_CONFIRM", "run_log_a3n6.json")))
put("N6.minutes", {k: v for k, v in _L6.items() if k.startswith("minutes")}, "N6:run_log")
# ── N4: the base/post alpha ratio at matched KL (from private doses; the ratio only, never an alpha) ───────────────
_rat = []
for f_, (b_, p_) in (("gemma", ("gemma_base", "gemma_it")), ("llama", ("llama_base", "llama_meta"))):
    db = json.load(open(rp("CNS_A3_N4_BORROWED_LEVER", "private", f"doses_{b_}.json")))
    dp = json.load(open(rp("CNS_A3_N4_BORROWED_LEVER", "private", f"doses_{p_}.json")))
    for aid in db:
        if aid in dp and db[aid]["alpha"] and dp[aid]["alpha"] and not aid.startswith("ctl:") and "#j" not in aid:
            _rat.append(db[aid]["alpha"] / dp[aid]["alpha"])
put("N4.alpha_ratio_base_over_post_range", [min(_rat), max(_rat)], "N4:private doses (ratio of matched alphas, lever arms)")
# ── N7 ───────────────────────────────────────────────────────────────────────────────────────────────────────
N7 = json.load(open(rp("CNS_A3_N7_RATE_PROBE", "results_a3n7.json")))
for k2, e in N7["by"].items():
    for q, x in e["point"].items():
        put(f"N7.{k2}.{q}", x, f"N7:by.{k2}", e["ci"][q])
    if e.get("nonanswer"):
        put(f"N7.{k2}.nonanswer", e["nonanswer"], f"N7:by.{k2}")
for k2, e in N7["predictions"].items():
    put(f"N7.pred.{k2}", e["diff"], f"N7:predictions.{k2}", e["ci90"], reading=e["reading"])
for k2, e in N7["descriptives"].items():
    put(f"N7.desc.{k2}", e, f"N7:descriptives.{k2}")
_S7 = json.load(open(rp("CNS_A3_N7_RATE_PROBE", "state.json")))
put("N7.cost_usd", _S7["cost_usd"], "N7:state"); put("N7.usage", _S7["usage"], "N7:state")
json.dump(L, open(os.path.join(HERE, "numbers_a3.json"), "w"), indent=1, default=float)
print(len(L), "numbers")
