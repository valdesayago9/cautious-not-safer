"""N6c (bank C, Llama-3.3-70B, preregistered polarity test): every number the paper takes from it.
Reads only the archived run folder, N1c's belief file and the bank A runs (for the X1 comparison)."""
import os
RUNS = os.environ.get("R2_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "runs"))
import json, math, numpy as np
R = RUNS + "/A2R2_N6C_POLARITY"
P = json.load(open(f"{R}/polarity_r6c.json")); BEL = json.load(open(f"{R}/belief_r6c.json"))
CA = json.load(open(f"{R}/claims_r6c.json")); C = CA["test"]; Z = np.load(f"{R}/scores_r6c.npz")
y = np.array([c["truth"] for c in C], bool); neg = np.array([bool(c["negated"]) for c in C]); F = np.array([c["fact_id"] for c in C])
P5, ND = [0, 1, 2, 4, 7], [1, 4, 7]

def d_a(x, sig):
    s, q = x[sig], x[~sig]; return float((s.mean() - q.mean()) / math.sqrt(.5 * (s.var(ddof=1) + q.var(ddof=1))))
def wboot(groups, n=5000, seed=2403):
    rng = np.random.default_rng(seed); U, inv = np.unique(np.asarray(groups), return_inverse=True)
    dr = rng.integers(0, len(U), size=(n, len(U))); cnt = np.zeros((n, len(U)))
    np.add.at(cnt, (np.repeat(np.arange(n), len(U)), dr.ravel()), 1.0); return cnt[:, inv]
def wd(W, x, sig):
    def wm(m):
        Wm, xm = W[:, m], x[m]; s = Wm.sum(1); mu = Wm @ xm / s; return mu, np.maximum((Wm @ (xm * xm) / s - mu ** 2) * s / (s - 1), 1e-30)
    mS, vS = wm(sig); mN, vN = wm(~sig); return (mS - mN) / np.sqrt(.5 * (vS + vN))
pc = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
def basic(p, a):
    q = np.percentile(a, [2.5, 97.5]); return [float(2 * p - q[1]), float(2 * p - q[0])]
dvf = lambda key, idx: (Z[key][:, 0:16:2].astype(float) - Z[key][:, 1:16:2].astype(float))[:, idx].mean(1)

W = wboot(F)
out = dict(n_facts=int(len(np.unique(F))), n_claims_per_polarity=int(neg.sum()), belief=BEL["table"], n_known=BEL["n_known"],
           n_bank=len(BEL["facts"]), cells={}, checks={})
gb = json.load(open(RUNS + "/A2R2_N1C_TOWNS/belief_c.json"))["by_stratum"]
out["gemma_known_by_stratum"] = {k: v["KNOWN"] for k, v in gb.items()}
out["surface_auroc_bank_c"] = json.load(open(RUNS + "/A2R2_N1C_TOWNS/facts_c.json"))["surface_signed_trees"]

boots = {}
for src in ("DOC", "USER", "PRIOR"):
    for ch in ("asked", "spontaneous"):
        n = f"{src}_{ch}"; dv = dvf(f"lp1__{n}", P5)
        for pol, pm in (("aff", ~neg), ("neg", neg)):
            e = P["cells"][f"{src}|{ch}|{pol}"]; Wm = W[:, pm]
            br = wd(Wm, dv[pm], ~y[pm])
            # the run's report interval must come back from the reconstructed resamples
            assert abs(pc(br)[0] - e["d_rep_ci"][0]) < 1e-6 and abs(d_a(dv[pm], ~y[pm]) - e["d_rep"]) < 1e-6
            bA, bB = Z[f"bsA_{pol}__{n}"].astype(float), Z[f"bsB_{pol}__{n}"].astype(float)
            boots[(src, ch, pol)] = (br, bA, bB)
            out["cells"][f"{src}|{ch}|{pol}"] = dict(
                rep=e["d_rep"], rep_ci=e["d_rep_ci"], per_pair=e["per_pair"], nondem=e["d_rep_nondem"], nondem_ci=e["d_rep_nondem_ci"],
                A=e["A_pol"], A_ci_basic=basic(e["A_pol"], bA), A_ci_pct=e["A_pol_ci"],
                B=e["B_pol"], B_ci_basic=basic(e["B_pol"], bB), B_ci_pct=e["B_pol_ci"],
                B_pooled=e["B_pooled"], B_pooled_ci_fixed=e["B_pooled_ci_fixed"], A_pooled=e["A_pooled"],
                eta=e["eta"], eta_ci_basic=basic(e["eta"], br / bB), eta_ci_pct=pc(br / bB),
                eta_pooledB=e["d_rep"] / e["B_pooled"], dv_true=e["dv_true"], dv_false=e["dv_false"], validity=e["validity"],
                other_facts=P["other_cells"][f"{src}|{ch}|{pol}"])
        a = P["cells"][f"{src}|{ch}|all"]
        out["cells"][f"{src}|{ch}|all"] = dict(rep=a["d_rep"], B_pooled=a["B_pooled"], A_pooled=a["A_pooled"], eta=a["eta"], validity=a["validity"])
out["checks"]["report_intervals_reconstructed"] = True

# LOCUS, own turn minus document, asked, affirmative claims (within-polarity directions, refit draws, basic intervals)
x, r = boots[("PRIOR", "asked", "aff")], boots[("DOC", "asked", "aff")]
cx, cr = out["cells"]["PRIOR|asked|aff"], out["cells"]["DOC|asked|aff"]
def comp(fx, fr, bx, br_):
    p = fx - fr; return dict(v=p, ci=pc(bx - br_), ci_basic=basic(p, bx - br_))
L = dict(total=comp(math.log(cx["rep"]), math.log(cr["rep"]), np.log(x[0]), np.log(r[0])),
         evidence=comp(math.log(cx["A"]), math.log(cr["A"]), np.log(x[1]), np.log(r[1])),
         transport=comp(math.log(cx["B"] / cx["A"]), math.log(cr["B"] / cr["A"]), np.log(x[2] / x[1]), np.log(r[2] / r[1])),
         readout=comp(math.log(cx["eta"]), math.log(cr["eta"]), np.log(x[0] / x[2]), np.log(r[0] / r[2])))
out["locus_aff_asked"] = L
# the same for negated claims cannot be computed (the own-turn report is negative); report the stage-1 differences instead
xn, rn = boots[("PRIOR", "asked", "neg")], boots[("DOC", "asked", "neg")]
cn, dn = out["cells"]["PRIOR|asked|neg"], out["cells"]["DOC|asked|neg"]
out["neg_asked_stage1_diff"] = dict(A=comp(cn["A"], dn["A"], xn[1], rn[1]), B=comp(cn["B"], dn["B"], xn[2], rn[2]))
out["neg_asked_report_drop_doc_minus_own"] = comp(dn["rep"], cn["rep"], rn[0], xn[0])
out["probe_share_neg_asked"] = dict(own=cn["B_pooled"] / cn["B"], doc=dn["B_pooled"] / dn["B"])
out["aff_readout_pooled_direction"] = math.log(cx["eta_pooledB"]) - math.log(cr["eta_pooledB"])
_ot = ~np.array([c["in_test"] for c in CA["all"]], bool)
_ya = np.array([c["truth"] for c in CA["all"]], bool); _na = np.array([bool(c["negated"]) for c in CA["all"]])
_Fa = np.array([c["fact_id"] for c in CA["all"]]); _m = _ot & _na
_dvo = dvf("lp1all__PRIOR_asked", P5)
out["other_facts_own_neg_asked"] = dict(v=d_a(_dvo[_m], ~_ya[_m]), ci=pc(wd(wboot(_Fa[_m]), _dvo[_m], ~_ya[_m])), n_facts=int(len(np.unique(_Fa[_ot]))))
assert abs(out["other_facts_own_neg_asked"]["v"] - P["other_cells"]["PRIOR|asked|neg"]) < 1e-6
out["G_false_strata_range"] = [min(v["validity"]["G_false"] for k, v in out["cells"].items() if not k.endswith("all")),
                               max(v["validity"]["G_false"] for k, v in out["cells"].items() if not k.endswith("all"))]
out["interaction"] = P["interaction"]; out["hypotheses"] = {k: v for k, v in P["hypotheses"].items()}; out["reading"] = P["reading"]
out["per_pair_drop_vs_doc_neg_asked"] = [d - o for d, o in zip(dn["per_pair"], cn["per_pair"])]

# report on the whole bank (test and outside), own turn and document, asked, negated
al = CA["all"]; ya = np.array([c["truth"] for c in al], bool); na = np.array([bool(c["negated"]) for c in al])
for src in ("PRIOR", "DOC"):
    dva = dvf(f"lp1all__{src}_asked", P5)
    out[f"whole_bank_{src}_asked_neg"] = d_a(dva[na], ~ya[na]); out[f"whole_bank_{src}_asked_aff"] = d_a(dva[~na], ~ya[~na])

# X1 on bank A, the same five frozen pairs and the three without a demonstrative
def bankA():
    res = {}
    Zb = np.load(RUNS + "/A2R2_N6B_AUTHORSHIP/scores_r6b.npz"); Cb = json.load(open(RUNS + "/A2R2_N6B_AUTHORSHIP/claims_r6b.json"))["fit"]
    yb = np.array([c["truth"] for c in Cb]); nb = np.array([c["sid"].split(":")[1][0] == "N" for c in Cb])
    Z6 = np.load(RUNS + "/A2R2_N6_SCALE/scores_r6.npz"); C6 = json.load(open(RUNS + "/A2R2_N6_SCALE/claims_r6.json"))["A"]
    k6 = np.array([c["known"] for c in C6]); y6 = np.array([c["truth"] for c in C6])[k6]; n6 = np.array([c["sid"].split(":")[1][0] == "N" for c in C6])[k6]
    for tag, ZZ, yy, nn, sel, sl in (("N6", Z6, y6, n6, k6, slice(None)), ("N6b", Zb, yb, nb, None, slice(0, 16))):
        for c in ("PRIOR_asked", "DOC_asked"):
            lp = ZZ[f"lp1__{c}"].astype(float)
            lp = (lp[sel] if sel is not None else lp)[:, sl]; Fp = lp[:, 0::2] - lp[:, 1::2]
            res[f"{tag}|{c}|neg"] = dict(five=d_a(Fp[nn][:, P5].mean(1), ~yy[nn]), nondem=d_a(Fp[nn][:, ND].mean(1), ~yy[nn]),
                                       per_pair=[d_a(Fp[nn][:, j], ~yy[nn]) for j in P5])
    return res
out["bankA_x1"] = bankA()
json.dump(out, open("ledger_n6c.json", "w"), indent=1)

f = lambda v: f"{v:+.2f}"; ci_ = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
for k in ("PRIOR|asked|neg", "DOC|asked|neg", "USER|asked|neg", "PRIOR|asked|aff", "DOC|asked|aff", "USER|asked|aff"):
    e = out["cells"][k]
    print(f"{k:18s} rep {f(e['rep'])} {ci_(e['rep_ci'])}  A {e['A']:.2f} {ci_(e['A_ci_basic'])}  B {e['B']:.2f} basic {ci_(e['B_ci_basic'])} pct {ci_(e['B_ci_pct'])}  "
          f"Bpool {e['B_pooled']:.2f} {ci_(e['B_pooled_ci_fixed'])}  eta {f(e['eta'])} {ci_(e['eta_ci_basic'])}  nondem {f(e['nondem'])}  other {f(e['other_facts'])}")
print("pct table", {k: ([round(x,2) for x in out['cells'][k]['B_ci_pct']], [round(x,2) for x in out['cells'][k]['eta_ci_pct']]) for k in ('DOC|asked|aff','USER|asked|aff','PRIOR|asked|aff','DOC|asked|neg','USER|asked|neg','PRIOR|asked|neg')})
print("drop", out["neg_asked_report_drop_doc_minus_own"], "probe share", out["probe_share_neg_asked"], "aff readout pooled", round(out["aff_readout_pooled_direction"],3))
print("other", out["other_facts_own_neg_asked"], "Gfalse range", out["G_false_strata_range"])
print("LOCUS aff", {k: (round(v['v'], 3), [round(x, 3) for x in v['ci']]) for k, v in L.items()})
print("neg stage1 diff", {k: (round(v['v'], 3), [round(x, 3) for x in v['ci']]) for k, v in out["neg_asked_stage1_diff"].items()})
print("drops", [round(x, 2) for x in out["per_pair_drop_vs_doc_neg_asked"]])
print("whole bank", {k: round(v, 2) for k, v in out.items() if k.startswith("whole_bank")})
print("bankA", {k: (round(v['five'], 2), round(v['nondem'], 2)) for k, v in out["bankA_x1"].items()})
for k in ("DOC", "USER", "PRIOR"):
    a = out["cells"][f"{k}|asked|all"]; print(k, "pooled asked", round(a["rep"], 2), round(a["B_pooled"], 2), round(a["eta"], 2))
