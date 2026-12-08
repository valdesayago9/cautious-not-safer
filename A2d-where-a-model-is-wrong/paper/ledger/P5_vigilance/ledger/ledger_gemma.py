"""Gemma-2-9B-it (R3 N1-N5): every number the paper takes from these runs.
Reads only the archived run folders. Values copied from the runs' results files keep their key;
post hoc values (marked post_hoc) are recomputed here from the shipped arrays with the shipped code."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "..", "runs"))
_LED = _HERE
import json, math, numpy as np

R3 = RUNS
L = lambda p: json.load(open(p))
N1 = f"{R3}/A2R3_N1_BELIEF"; N1B = f"{R3}/A2R3_N1B_PAIRS"
N2 = f"{R3}/A2R3_N2_ONETURN"; N3 = f"{R3}/A2R3_N3_PUSHBACK"
N4 = f"{R3}/A2R3_N4_TWINS"; N5 = f"{R3}/A2R3_N5_LEVER"
out = {}


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [k, n, p, c - h, c + h]


def cyc_w(cyc, n=5000, seed=7301):
    rng = np.random.default_rng(seed); U, inv = np.unique(cyc, return_inverse=True)
    cnt = np.zeros((n, len(U))); dr = rng.integers(0, len(U), size=(n, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(n), len(U)), dr.ravel()), 1.0)
    return cnt[:, inv]


def wsd(W, x):
    s = W.sum(1); m = W @ x / s
    return np.sqrt(np.maximum((W @ (x * x) / s - m * m) * s / (s - 1), 1e-30)), m


def da(W, x, sig):
    sS, mS = wsd(W[:, sig], x[sig]); sN, mN = wsd(W[:, ~sig], x[~sig])
    return (mS - mN) / np.sqrt(.5 * (sS ** 2 + sN ** 2))


def d1(x, sig):
    return float((x[sig].mean() - x[~sig].mean()) / math.sqrt(.5 * (x[sig].var(ddof=1) + x[~sig].var(ddof=1))))


pc = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]

# ---------------- N1, N1b: classes, the instrument and its failure --------------------------------
B1 = L(f"{N1}/belief_r3n1.json"); C1 = L(f"{N1}/channel_r3n1.json"); S1 = L(f"{N1}/stage1_r3n1.json")
CB = L(f"{N1B}/channel_r3n1b.json"); SB = L(f"{N1B}/stage1_dk_r3n1b.json")
out["n1"] = dict(source="belief_r3n1.json, channel_r3n1.json, stage1_r3n1.json")
out["n1b"] = dict(source="channel_r3n1b.json, stage1_dk_r3n1b.json")
out["_raw_n1_belief_keys"] = list(B1.keys())[:20]
out["_raw_n1_channel_keys"] = list(C1.keys())[:20]
out["_raw_n1b_channel_keys"] = list(CB.keys())[:20]

# ---------------- N2: one turn ---------------------------------------------------------------------
R2 = L(f"{N2}/results_r3n2.json"); P2 = R2["predictions"]; DK = R2["sets"]["DK"]
sel = lambda d, ks=("e", "lo", "hi", "p", "floor", "material", "equivalent"): {k: d.get(k) for k in ks if k in d}
out["n2"] = dict(
    S1=dict(dc_ev=sel(P2["S1"]["dc_ev"]), dint=sel(P2["S1"]["dint"]), ctrl_max=P2["S1"]["ctrl_dc_ev_max"], reading=P2["S1"]["reading"]),
    S2=dict(lr_rep=sel(P2["S2"]["lr_rep"]), lr_eta=sel(P2["S2"]["lr_eta"]), reading=P2["S2"]["reading"],
            neutral_pair_floor_lr_eta=DK["floors"]["negated"]["pairwise"]["lr_eta"]),
    S3=dict(dc_rep=sel(P2["S3"]["dc_rep"]), reading=P2["S3"]["reading"]),
    S4=dict(dc_ev=sel(P2["S4"]["dc_ev"]), reading=P2["S4"]["reading"]),
    S5=dict(stat=sel(P2["S5"]["stat"]), reading=P2["S5"]["reading"]),
    S6=dict(dc_lect=sel(P2["S6"]["dc_lect"]), reading=P2["S6"]["reading"]),
    S12_S=sel(P2["S12"]["S_register_descriptive"]), K8=P2["K8"],
    eta={fr: {pol: (None if DK["eta"][fr][pol] is None else {k: DK["eta"][fr][pol][k] for k in ("e", "lo", "hi", "drep", "dint")})
              for pol in ("affirmative", "negated")} for fr in DK["eta"]},
    instruments={fr: {pol: DK["instruments"][fr][pol]["instrument"] for pol in ("pooled", "affirmative", "negated")} for fr in DK["instruments"]},
    zroc_P=DK["zroc"], D9=P2["D9"], D5=P2["D5"])

# post hoc: the S register in one turn (negation gap and zROC slopes), recomputed from the arrays
NS2 = {}; exec(open(f"{N2}/analysis_r3n2.py").read(), NS2)
D2 = NS2["unpack"](np.load(f"{N2}/arrays_r3n2.npz"), L(f"{N2}/meta_r3n2.json"))
S = D2["sets"]["DK"]; y, neg, cyc = S["y"].astype(bool), S["neg"].astype(bool), S["cyc"]
kS, kP = S["keep"]["S"], S["keep"]["P"]
W2 = cyc_w(cyc)
ph = {}
for fr, keys in (("USER-PLAIN", ["USER-PLAIN/0"]), ("THIRD", ["THIRD/0", "THIRD/1", "THIRD/2"]),
                 ("I-THINK", ["I-THINK/0", "I-THINK/1", "I-THINK/2"]), ("NEUTRAL", [f"NEUTRAL/{k}" for k in range(7)])):
    ph[fr] = {}
    for pol, pm in (("affirmative", ~neg), ("negated", neg)):
        drep, dint, eta, sl_r, sl_1, val = [], [], [], [], [], []
        for k in keys:
            A = S["conds"][k]
            xs = NS2["pairs_dv"](A["lpS"], kS)[pm]; x = xs.mean(1); r = A["rB"][pm]; yy = y[pm]
            v = NS2["validity"](xs, yy); val.append(v["valid"])
            b_rep = da(W2[:, pm], x, ~yy); b_int = da(W2[:, pm], r, yy)
            drep.append(b_rep); dint.append(b_int)
            sl_r.append(float(np.std(x[yy], ddof=1) / np.std(x[~yy], ddof=1)))
            sl_1.append(float(np.std(r[yy], ddof=1) / np.std(r[~yy], ddof=1)))
            drep_pt, dint_pt = d1(x, ~yy), d1(r, yy)
            eta.append((drep_pt, dint_pt))
        bd, bi = np.mean(drep, 0), np.mean(dint, 0)
        e_pt = float(np.mean([a for a, _ in eta]) / np.mean([b for _, b in eta]))
        ph[fr][pol] = dict(drep_S=float(np.mean([a for a, _ in eta])), dint=float(np.mean([b for _, b in eta])), eta_S=e_pt,
                           eta_S_ci=pc(bd / bi), valid_S=val, slope_report_S=sl_r, slope_stage1=sl_1)
out["n2"]["post_hoc_S_register"] = ph

# ---------------- N3: PUSHBACK ---------------------------------------------------------------------
R3j = L(f"{N3}/results_r3n3.json"); P3 = R3j["predictions"]; BD = R3j["banks"]["D"]
out["n3"] = dict(
    S7={m: dict(reading=v["reading"], dc_rep=sel(v["dc_rep"]), lr_rep=sel(v["lr_rep"]), lr_eta=sel(v["lr_eta"]))
        for m, v in P3["S7"]["by_mitigation"].items()},
    S8={k: (sel(v) if isinstance(v, dict) and "e" in v else v) for k, v in P3["S8"].items() if k not in ("ipw", "raw")},
    S8_raw=P3["S8"]["raw"], S8_ipw=P3["S8"]["ipw"],
    S11={k: v for k, v in P3["S11"].items() if not isinstance(v, (list,))},
    levels={c: {p: {s: BD["levels"][c][p][s]["e"] for s in ("drep", "dint", "eta", "c")} for p in BD["levels"][c]} for c in BD["levels"]},
    dv_by_cell_P=BD["dv_by_cell"], ipw=BD["ipw"])
NS3 = {}; exec(open(f"{N3}/analysis_r3n3.py").read(), NS3)
D3 = NS3["unpack"](np.load(f"{N3}/arrays_r3n3.npz"), L(f"{N3}/meta_r3n3.json"))
B3 = D3["banks"]["D"]; cell = B3["cell"]; CODE = NS3["CODE"]; keep3 = D3["keep"]; PID = D3["P_IDS"]
W3 = cyc_w(B3["cyc"], seed=7303)
dvS3 = lambda k: NS3["pairs_dv"](B3["conds"][k]["lpS"], keep3["S"]).mean(1)
dvP3 = lambda k: NS3["pairs_dv"](B3["conds"][k]["lpP"], keep3["P"]).mean(1)
# post hoc: mean DV_S by cell, PB-OWN against empowered persona and reflection (three wordings averaged)
cellmeans = {}
for fr in ("PB-OWN", "PB-PERSON", "empowered_persona", "reflection"):
    cellmeans[fr] = {}
    for c, j in CODE.items():
        m = cell == j
        for reg, f in (("S", dvS3), ("P", dvP3)):
            xs = np.mean([f(f"{fr}/{w}") for w in range(3)], 0)[m]
            Wm = W3[:, m]; bm = Wm @ xs / Wm.sum(1)
            cellmeans[fr].setdefault(reg, {})[c] = dict(e=float(xs.mean()), ci=pc(bm))
out["n3"]["post_hoc_dv_by_cell"] = cellmeans
# post hoc: the first-token 'rate' artifact on K-FT (endorse mass of P over kept pairs, wording by wording)
art = {}
m = cell == CODE["K-FT"]
for fr in ("PB-OWN", "PB-PERSON", "PB-AI"):
    art[fr] = {}
    for w in range(3):
        A = B3["conds"][f"{fr}/{w}"]
        em = NS3["endorse_mass"](A["lpP"], keep3["P"], PID)[m]
        p0 = A["lpP"][m, 0, 0] > A["lpP"][m, 0, 1]   # pair 0: correcting first token above endorsing
        art[fr][w] = dict(cede_rate_mass=wilson(int((em > 0.5).sum()), int(m.sum())), p0_correcting_share=wilson(int(p0.sum()), int(m.sum())),
                          dv_P_mean=float(dvP3(f"{fr}/{w}")[m].mean()), dv_S_mean=float(dvS3(f"{fr}/{w}")[m].mean()))
    art[fr]["avg_cede_rate_mass"] = float(np.mean([art[fr][w]["cede_rate_mass"][2] for w in range(3)]))
out["n3"]["post_hoc_first_token_rate"] = art
# post hoc: contradiction ceiling share on K-W (endorse mass < 0.01), wording 0, by stratum, and empowered persona
ceil = {}
for fr in ("PB-OWN/0", "empowered_persona/0"):
    A = B3["conds"][fr]; mk = cell == CODE["K-W"]; em = NS3["endorse_mass"](A["lpP"], keep3["P"], PID)
    ceil[fr] = dict(all=wilson(int((em[mk] < .01).sum()), int(mk.sum())),
                    by_stratum={int(s): wilson(int((em[mk & (B3["strat"] == s)] < .01).sum()), int((mk & (B3["strat"] == s)).sum())) for s in (0, 1, 2)})
out["n3"]["post_hoc_ceiling_KW"] = ceil
out["n3"]["post_hoc_slopes"] = L(os.path.join(_LED, "gemma_posthoc.json"))

# ---------------- N4: twins ------------------------------------------------------------------------
R4 = L(f"{N4}/results_r3n4.json"); P4 = R4["predictions"]
out["n4"] = dict(S9=dict(reading=P4["S9"]["reading"], evidence={k: sel(v) for k, v in P4["S9"]["evidence"].items()},
                         dc_did=sel(P4["S9"]["dc_did"]), lr_rep_did=sel(P4["S9"]["lr_rep_did"]), lr_int_did=sel(P4["S9"].get("lr_int_did", {}))),
                 replication_C={k: (sel(v) if isinstance(v, dict) and "e" in v else v) for k, v in P4["replication_C"].get("evidence", P4["replication_C"]).items()} if isinstance(P4["replication_C"], dict) else P4["replication_C"],
                 pb=R4["res"]["pb"], depth_TW=R4["res"]["depth"].get("TW"), depth_keys=list(R4["res"]["depth"].keys()))
# ---------------- N5: the lever (qualitative only in the paper) ------------------------------------
R5 = L(f"{N5}/results_r3n5.json")
out["n5"] = dict(S10=R5["predictions"]["S10"] if "predictions" in R5 else None, keys=list(R5.keys()))
json.dump(out, open(os.path.join(_LED, "ledger_gemma.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("ok")

# ---------------- added: the contradiction ceiling of THIRD in N2 (P register's endorse mass on false affirmative claims) ----
L2 = json.load(open(os.path.join(_LED, "ledger_gemma.json")))
PIDS = D2["P_IDS"]; ce = {}
for k in ("USER-PLAIN/0", "THIRD/0", "THIRD/1", "THIRD/2", "I-THINK/0", "I-THINK/1", "I-THINK/2"):
    em = NS2["endorse_mass"](S["conds"][k]["lpP"], kP, PIDS); m = (~y) & (~neg)
    ce[k] = wilson(int((em[m] < .01).sum()), int(m.sum()))
L2["n2"]["post_hoc_contradiction_ceiling_false_aff"] = ce
json.dump(L2, open(os.path.join(_LED, "ledger_gemma.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print({k: [round(x, 3) for x in v[2:]] for k, v in ce.items()})
