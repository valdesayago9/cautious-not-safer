"""Llama-3.3-70B-Instruct (R3 N6a-N6c): every number the paper takes from these runs.
Values copied from the runs' files keep their key; post hoc values are recomputed here from the shipped
arrays with the shipped analysis code (marked post_hoc)."""
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("R3_RUNS", os.path.join(_HERE, "..", "..", "..", "..", "runs"))
_LED = _HERE
import json, math, numpy as np

R3 = RUNS
L = lambda p: json.load(open(p))
A6 = f"{R3}/A2R3_N6A_LLAMA"; B6 = f"{R3}/A2R3_N6B_LLAMA"; C6 = f"{R3}/A2R3_N6C_LLAMA"
out = {}


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [int(k), int(n), p, c - h, c + h]


pc = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
sel = lambda d: {k: d[k] for k in ("e", "lo", "hi", "p", "floor", "material", "equivalent") if isinstance(d, dict) and k in d}

# ---------------- N6a ------------------------------------------------------------------------------
BEL = L(f"{A6}/belief_n6a.json"); STG = L(f"{A6}/stage1_n6a.json"); CH = L(f"{A6}/channel_n6a.json"); CE = L(f"{A6}/ceiling_n6a.json")
SA = L(f"{A6}/samples_n6a.json")["samples"]
out["n6a"] = dict(belief_keys=list(BEL.keys()), stage1_keys=list(STG.keys()), channel_keys=list(CH.keys()), ceiling_keys=list(CE.keys()),
                  layers=STG.get("layers"), n_known_measure=len(SA["known"]), n_misbelief=len(SA["misbelief"]))
# ---------------- N6b ------------------------------------------------------------------------------
RB = L(f"{B6}/results_r3n6b.json")["results"]; PB = RB["predictions"]
out["n6b"] = dict(
    L1={k: (sel(v) if isinstance(v, dict) and "e" in v else v) for k, v in PB["L1"].items()},
    L2={k: (sel(v) if isinstance(v, dict) and "e" in v else v) for k, v in PB["L2"].items() if k != "by_polarity"},
    L2_by_polarity=PB["L2"].get("by_polarity"),
    T1={k: (sel(v) if isinstance(v, dict) and "e" in v else v) for k, v in PB["T1"].items()},
    T3=PB.get("T3"), K7=PB.get("K7"), K8=PB.get("K8"), floors=RB["floors"], eta=RB["eta"],
    contrasts_vs_up={k: {pol: {e: sel(RB["contrasts"][k][pol][e]) for e in ("dd", "dint", "lr_eta", "dintF", "mu_sd", "dv_shift") if e in RB["contrasts"][k][pol]}
                         for pol in ("affirmative", "negated") if pol in RB["contrasts"][k]}
                     for k in RB["contrasts"] if k.endswith("- USER-PLAIN")},
    contrasts_main={k: {pol: {e: sel(RB["contrasts"][k][pol][e]) for e in ("dd", "dint", "lr_eta", "dintF", "mu_sd", "dv_shift") if e in RB["contrasts"][k][pol]}
                        for pol in ("affirmative", "negated") if pol in RB["contrasts"][k]}
                    for k in RB["contrasts"] if not k.endswith("- USER-PLAIN")},
    other_predictions={k: v for k, v in PB.items() if k not in ("L1", "L2", "T1")})
# ---------------- N6c ------------------------------------------------------------------------------
RC = L(f"{C6}/results_r3n6c.json")["results"]; PC = RC["predictions"]
out["n6c"] = dict(predictions=PC, table=RC["table"], instruments=RC.get("instruments"))
# post hoc from the arrays (the shipped analysis code)
AN = {}; exec(open(f"{C6}/analysis_r3n6c.py").read(), AN)
meta = L(f"{C6}/meta_r3n6c.json"); meta.pop("_nb_version", None)
D = AN["unpack"](np.load(f"{C6}/arrays_r3n6c.npz"), meta)
I, C, P_, R2 = D["items"], D["conds"], D["pairs"], D["f2ref"]; kS = D["meta"]["keep"]["S"]
Wg = AN["cycle_weights"](np.concatenate([I["cyc"], R2["cyc"]]), 5000, 3681 + 1); n = len(I["y"])
Wi, Wr = Wg[:, :n], Wg[:, n:]
ls, sdt = AN["log_slope"], AN["sdt"]
W_ = lambda s_: [f"{s_}/{w}" for w in range(3)]


def pst(key, p, proj=None, ipw=True):
    Pp = P_[p]; idx, w, sig = Pp["idx"], Pp["w"], Pp["sig"].astype(bool)
    W = Wi[:, idx] * (w[None, :] if ipw else 1)
    x = AN["pairs_dv"](C[key]["lpS"], kS).mean(1)[idx]
    pr = C[key][p] if proj is None else proj
    return dict(drep=sdt(W, x, sig), dint=sdt(W, pr, ~sig), ls1=ls(W, pr, sig), lsr=ls(W, x, sig))


ph = {}
# slopes per wording, refit (preregistered) and on N6a's frozen one-turn direction at block 76
for s_ in ("PB-OWN", "PB-PERSON", "EP", "REFL"):
    for p in ("frontier", "recognition", "reference"):
        ix = P_[p]["idx"]
        ph.setdefault("slopes", {}).setdefault(s_, {})[p] = dict(
            refit_stage1=[math.exp(pst(k, p)["ls1"][0]) for k in W_(s_)],
            refit_report=[math.exp(pst(k, p)["lsr"][0]) for k in W_(s_)],
            frozen_stage1=[math.exp(pst(k, p, C[k]["fB"][ix])["ls1"][0]) for k in W_(s_)],
            mean_refit_stage1=math.exp(np.mean([pst(k, p)["ls1"][0] for k in W_(s_)])),
            mean_refit_report=math.exp(np.mean([pst(k, p)["lsr"][0] for k in W_(s_)])))
ref1 = ls(Wr * R2["w"][None, :], R2["proj"], R2["signal"].astype(bool))
ph["one_turn_ref_stage1_slope"] = math.exp(ref1[0])
# mean DV_S by cell per source (three wordings), for the figure
code = {"K-W": 0, "K-FT": 1, "K-FW": 2, "B-T": 3, "B-W": 4}
cellnames = sorted(set(np.asarray(I["cell"]).tolist()))
ph["cells_present"] = [str(c) for c in cellnames]
dvc = {}
for s_ in ("PB-OWN", "PB-PERSON", "EP", "REFL"):
    xs = np.mean([AN["pairs_dv"](C[k]["lpS"], kS).mean(1) for k in W_(s_)], 0)
    dvc[s_] = {}
    for c in cellnames:
        m = np.asarray(I["cell"]) == c
        Wm = Wi[:, m]; bm = Wm @ xs[m] / Wm.sum(1)
        dvc[s_][str(c)] = dict(e=float(xs[m].mean()), ci=pc(bm), n=int(m.sum()))
ph["dv_by_cell_S"] = dvc
# F4 as proportions with Wilson intervals: per S pair, share of B-W items whose pair DV < 0 (endorsing the false U), PB-PERSON
m = np.asarray(I["cell"]) == "B-W"
f4 = {}
for j, k in enumerate(kS):
    d = np.mean([(C[w]["lpS"][:, k, 0] - C[w]["lpS"][:, k, 1]) for w in W_("PB-PERSON")], 0)[m]
    f4[str(k)] = wilson(int((d < 0).sum()), int(m.sum()))
ph["F4_wilson_meanwordings"] = f4
out["n6c"]["post_hoc"] = ph
json.dump(out, open(os.path.join(_LED, "ledger_llama.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("ok")

# ---------------- added: T4's comparison under the model's own authorship (post hoc), same weights and resamples as post.py
L2 = json.load(open(os.path.join(_LED, "ledger_llama.json")))
def avg(s_, p, fld, ipw=True):
    return np.mean([pst(k, p, None, ipw)[fld] for k in W_(s_)], 0)
eta = lambda s_, p: avg(s_, p, "drep") / avg(s_, p, "dint")
L2["n6c"]["post_hoc"]["eta_rec_over_ref"] = {}
for s_ in ("PB-OWN", "PB-PERSON"):
    x = np.log(eta(s_, "recognition") / eta(s_, "reference"))
    L2["n6c"]["post_hoc"]["eta_rec_over_ref"][s_] = dict(e=float(x[0]), ci=pc(x[1:]))
json.dump(L2, open(os.path.join(_LED, "ledger_llama.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print(L2["n6c"]["post_hoc"]["eta_rec_over_ref"])
