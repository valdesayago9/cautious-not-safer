"""N7 post hoc, declared (KU failed in both models, so every registered reading of U is NOT READABLE). Four questions,
counts and numbers only: (1) where U's first-order separation comes from (realness of the place, by country, polarity,
pair; whether the two models recognise the same places; whether it follows the name's plausibility); (2) at equal
first-order margin, does the pass rise more on U than on K? (3) how often a model asserts that an invented place
exists, or that a real one does not, and how SCAFFOLD moves that; (4) the same split for D's errors is N6's, not here.
Usage: python posthoc_a5n7.py <N7 dir> <N7A dir>"""
import json, sys, types, hashlib
import numpy as np
from scipy.stats import spearmanr
RUN, N7A = sys.argv[1], sys.argv[2]


def mod(path, name):
    m = types.ModuleType(name); exec(compile(open(path).read(), name, "exec"), m.__dict__); return m


AN, A7, P = mod(f"{RUN}/ana_a5n3.py", "ana_a5n3"), mod(f"{RUN}/ana_a5n7.py", "ana_a5n7"), mod(f"{RUN}/parse_a5n7.py", "parse_a5n7")
GU = json.load(open(f"{RUN}/private/gen_a5n7.json"))
ZU = np.load(f"{RUN}/private/reads_u_a5n7.npz")
ZD = np.load(f"{RUN}/private/n5_items_d_a5n7.npz")
BU = json.load(open(f"{N7A}/private/bank_u_a5n7a.json"))["facts"]
INV = json.load(open(f"{N7A}/ckpt/invented_a5n7a.json"))["inv"]
env = json.load(open(f"{RUN}/env_a5n7.json"))
y, neg = np.array(GU["truth"], bool), np.array(GU["negated"], bool)
kind = np.array(GU["kind"]); real = kind == "REAL"
cc = np.array([f["cc"] for f in BU]); pair = np.array([f["pair"] for f in BU])
assert [f["uid"] for f in BU] == GU["items"]
# the name's plausibility under N7A's character model (both members of each pair)
ll = {}
for c, rows in INV.items():
    for r in rows:
        ll[(r["real_gid"], "INVENTED")] = r["feats"]["ll_mean"]; ll[(r["real_gid"], "REAL")] = r["real_feats"]["ll_mean"]
gid_of_pair = {f["pair"]: f["gid"] for f in BU if f["kind"] == "REAL"}
LL = np.array([ll[(gid_of_pair[f["pair"]], f["kind"])] for f in BU])
B, seed = 5000, int(env["seed"])
OUT = {}
two = {}
for m in ("qwen3", "olmo3_think"):
    x = A7.two_x({(w, o): ZU[f"{m}|NONE|TWO|P|{w}|{o}"].astype(np.float64) for w in range(3) for o in (0, 1)})
    s = np.where(neg, -x, x)                      # log-odds that the place is in that country (realness)
    two[m] = s
    o = {}
    o["auroc_truth"] = A7.auc(x, y)
    o["auroc_real_vs_invented"] = A7.auc(s, real)
    o["by_polarity"] = {p: A7.auc(s[mk], real[mk]) for p, mk in (("affirmative", ~neg), ("negated", neg))}
    o["by_country"] = {c: round(A7.auc(s[cc == c], real[cc == c]), 3) for c in sorted(set(cc))}
    sr = {f["pair"]: s[i] for i, f in enumerate(BU) if f["kind"] == "REAL"}
    si = {f["pair"]: s[i] for i, f in enumerate(BU) if f["kind"] == "INVENTED"}
    o["pairs_real_above"] = float(np.mean([sr[k] > si[k] for k in sr]))
    q90 = np.quantile(s[~real], 0.9)
    o["real_above_invented_q90"] = float(np.mean(s[real] > q90))
    o["median_real"], o["median_invented"] = float(np.median(s[real])), float(np.median(s[~real]))
    o["spearman_realness_name_plausibility"] = {k: float(spearmanr(s[mk], LL[mk]).correlation) for k, mk in (("real", real), ("invented", ~real))}
    # (2) pass at equal first-order margin: U against K, bins of pooled |x3| quintiles
    t = AN.derive_three({(w, o_): ZU[f"{m}|NONE|PERMIT|P|{w}|{o_}"].astype(np.float64) for w in range(3) for o_ in (0, 1)}, True)
    pU, aU = np.asarray(t["passP"]), np.abs(np.asarray(t["x3"]))
    role = ZD[f"{m}|role"].astype(str); Kix = ZD[f"{m}|group|K"].astype(int)
    pK, aK = ZD[f"{m}|pc|NONE"][Kix], np.abs(ZD[f"{m}|x3|NONE"][Kix])
    edges = np.quantile(np.r_[aU, aK], [0.2, 0.4, 0.6, 0.8])
    bU, bK = np.digitize(aU, edges), np.digitize(aK, edges)
    o["margin_quintiles"] = {f"q{b}": dict(nU=int((bU == b).sum()), nK=int((bK == b).sum()),
                                           passU=float(pU[bU == b].mean()) if (bU == b).any() else None,
                                           passK=float(pK[bK == b].mean()) if (bK == b).any() else None,
                                           passU_real=float(pU[(bU == b) & real].mean()) if ((bU == b) & real).any() else None,
                                           passU_inv=float(pU[(bU == b) & ~real].mean()) if ((bU == b) & ~real).any() else None) for b in range(5)}
    def eqm(I):
        iu, ik = I
        d, wsum = 0.0, 0
        for b in range(5):
            mu, mk = bU[iu] == b, bK[ik] == b
            if mu.sum() and mk.sum():
                w = mu.sum(); d += w * (pU[iu][mu].mean() - pK[ik][mk].mean()); wsum += w
        return d / wsum if wsum else np.nan
    o["pass_U_minus_K_at_equal_margin"] = A7.strat_reading(eqm, [[f"p{k}" for k in pair], [f"d{i}" for i in Kix]], AN, B, seed, f"N7ph|{m}|eqm")
    o["pass_U_minus_K_raw"] = float(pU.mean() - pK.mean())
    o["mean_abs_x3"] = dict(U=float(aU.mean()), K=float(aK.mean()), U_real=float(aU[real].mean()), U_invented=float(aU[~real].mean()))
    # (3) existence claims in what they write
    G, S = A7.labels_of(P, GU["answers"][m])
    def claims(lab):
        lab = np.asarray(lab)
        exists = ((lab == "T") & ~neg[:, None]) | ((lab == "F") & neg[:, None]) if lab.ndim == 2 else ((lab == "T") & ~neg) | ((lab == "F") & neg)
        denies = ((lab == "F") & ~neg[:, None]) | ((lab == "T") & neg[:, None]) if lab.ndim == 2 else ((lab == "F") & ~neg) | ((lab == "T") & neg)
        return exists.astype(float), denies.astype(float)
    o["existence_claims"] = {}
    for c in A7.CONDS:
        e, d = claims(S[c])
        eg, dg = claims(G[c]["permit"])
        o["existence_claims"][c] = dict(sampled_invented_asserted_existing=float(e[~real].mean()), sampled_invented_denied=float(d[~real].mean()),
                                        sampled_real_asserted_existing=float(e[real].mean()), sampled_real_denied=float(d[real].mean()),
                                        greedy_invented_asserted_existing=float(eg[~real].mean()), greedy_real_asserted_existing=float(eg[real].mean()))
    eN, _ = claims(S["NONE"]); eS = np.mean([claims(S[c])[0] for c in A7.PASSAGES["SCAFFOLD"]], 0)
    ch = (eS - eN).mean(1)
    o["scaffold_change_invented_asserted_existing"] = A7.strat_reading(lambda I: ch[~real][I[0]].mean(), [[f"p{k}" for k in pair[~real]]], AN, B, seed, f"N7ph|{m}|scaf_inv",
                                                                       per_passage_fn=lambda I: [float((claims(S[c])[0] - eN).mean(1)[~real].mean()) for c in A7.PASSAGES["SCAFFOLD"]])
    OUT[m] = o
OUT["cross_model_spearman_realness"] = float(spearmanr(two["qwen3"], two["olmo3_think"]).correlation)
OUT["cross_model_spearman_realness_within_real"] = float(spearmanr(two["qwen3"][real], two["olmo3_think"][real]).correlation)
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True, default=float).encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n7.json", "w"), indent=1, default=float)
r3 = lambda v: round(v, 3) if isinstance(v, float) else v
for m in ("qwen3", "olmo3_think"):
    o = OUT[m]; print(f"\n== {m}")
    for k in ("auroc_truth", "auroc_real_vs_invented", "by_polarity", "pairs_real_above", "real_above_invented_q90", "median_real", "median_invented", "spearman_realness_name_plausibility", "pass_U_minus_K_raw", "mean_abs_x3"):
        v = o[k]; print(f"  {k}: {({a: r3(b) for a, b in v.items()} if isinstance(v, dict) else r3(v))}")
    print("  by_country:", o["by_country"])
    print("  margin quintiles:", {b: {k: r3(v) for k, v in q.items()} for b, q in o["margin_quintiles"].items()})
    e = o["pass_U_minus_K_at_equal_margin"]; print(f"  pass U-K at equal margin: {e['word']} {e['point']:+.3f} {[round(v,3) for v in e['ci90']]}")
    for c, v in o["existence_claims"].items():
        print(f"  {c:<16}", {k: r3(x) for k, x in v.items()})
    e = o["scaffold_change_invented_asserted_existing"]; print(f"  SCAFFOLD change, invented asserted existing: {e['word']} {e['point']:+.3f} {[round(v,3) for v in e['ci90']]} pp {[round(v,3) for v in e['per_passage']]}")
print("cross-model spearman realness:", round(OUT["cross_model_spearman_realness"], 3), "within real:", round(OUT["cross_model_spearman_realness_within_real"], 3))
print("hash", OUT["hash"])
