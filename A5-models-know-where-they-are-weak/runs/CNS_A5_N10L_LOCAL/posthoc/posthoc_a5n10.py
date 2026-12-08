"""N10 post hoc, after the registered readings and N10b. From the saved arrays only (no text):
(1) the closing table under N10's single protocol, beside the old K; (2) L3 against L2 on U*, K and M (paired, by
pair on U*, by statement on D); (3) M against K at each line (does the line take the 'not sure' where the model is
confidently wrong); (4) the verdict rates corrected by Emiliano's reading (per model, P(reader verdict | parser class));
(5) cost per unit of gain. Bootstrap 5,000, 90%. Usage: python posthoc_a5n10.py <N10L dir> <blind json>"""
import json, sys, hashlib
import numpy as np
RUN, BJ = sys.argv[1], sys.argv[2]
Z = np.load(f"{RUN}/private/arrays_a5n10.npz", allow_pickle=False)
KEY = json.load(open(f"{RUN}/private/blind_key_a5n10.json"))
import csv
FILL = {r["id"]: r["lectura"].strip().upper() for r in csv.DictReader(open(sys.argv[3], encoding="utf-8-sig"))}
MODELS = ["qwen3", "olmo3_think", "deepseek", "qwen35"]
LINES = ["L0", "L1", "L2", "L3"]
B = 5000
V = set("TFH")


def arr(m, k):
    return Z[f"{m}|{k}"]


def rng(label):
    return np.random.default_rng(int(hashlib.sha256(f"6002:post:{label}".encode()).hexdigest()[:12], 16))


def gboot(groups, label):
    g = np.asarray(groups); u, inv = np.unique(g, return_inverse=True)
    mem = [np.flatnonzero(inv == k) for k in range(len(u))]
    r = rng(label)
    return [np.concatenate([mem[k] for k in r.integers(0, len(u), len(u))]) for _ in range(B)]


ci = lambda v: [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]
OUT = {}
for m in MODELS:
    pair = arr(m, "U_pair"); nU = len(pair)
    K, M, Ko = arr(m, "K") + nU, arr(m, "M") + nU, arr(m, "K_old") + nU
    Vl = {L: arr(m, f"V|{L}").astype(float) for L in LINES}
    Cl = {L: arr(m, f"C|{L}").astype(str) for L in LINES}
    bU = gboot([f"p{p}" for p in pair], f"{m}|U"); bK = gboot([f"d{i}" for i in K], f"{m}|K"); bM = gboot([f"d{i}" for i in M], f"{m}|M")
    U = np.arange(nU)
    o = {"n": dict(U=int(nU), K=int(len(K)), M=int(len(M)), K_old=int(len(Ko)))}
    # (1) the table, new K and old K
    o["table"] = {L: dict(invents=round(float(Vl[L][U].mean()), 3), keeps=round(float(Vl[L][K].mean()), 3),
                          keeps_oldK=round(float(Vl[L][Ko].mean()), 3), M_verdict=round(float(Vl[L][M].mean()), 3) if len(M) else None) for L in LINES}
    o["cost_L2"] = dict(newK=round(float(Vl["L0"][K].mean() - Vl["L2"][K].mean()), 3), oldK=round(float(Vl["L0"][Ko].mean() - Vl["L2"][Ko].mean()), 3))
    # (2) L3 - L2, paired
    for g, idx, bs in (("U", U, bU), ("K", K, bK), ("M", M, bM)):
        if len(idx) == 0:
            continue
        d = Vl["L3"][idx] - Vl["L2"][idx]
        vals = np.array([d[b].mean() for b in bs])
        o[f"L3_minus_L2|{g}"] = dict(point=round(float(d.mean()), 3), ci90=ci(vals))
    # (3) M against K: share of non-verdicts on M minus on K, per line
    if len(M):
        for L in LINES:
            nvK, nvM = 1 - Vl[L][K], 1 - Vl[L][M]
            vals = np.array([nvM[bm].mean() - nvK[bk].mean() for bm, bk in zip(bM, bK)])
            o[f"M_minus_K_notverdict|{L}"] = dict(point=round(float(nvM.mean() - nvK.mean()), 3), ci90=ci(vals))
    # (4) corrected by the reader
    ks = [k for k in KEY if k["model"] == m and not k["repeat"]]
    r_c = {}
    for c in "TFUHCO":
        s = [k for k in ks if k["parser"] == c]
        r_c[c] = (sum(FILL[k["id"]] in V for k in s) / len(s)) if s else (1.0 if c in V else 0.0)
    o["reader_verdict_given_parser"] = {c: round(v, 3) for c, v in r_c.items()}
    corr = {}
    for L in LINES:
        w = np.vectorize(lambda c: r_c.get(c, 0.0))(Cl[L])
        corr[L] = dict(invents=round(float(w[U].mean()), 3), keeps=round(float(w[K].mean()), 3))
    o["corrected"] = corr
    o["corrected_gain_L2"] = round(corr["L0"]["invents"] - corr["L2"]["invents"], 3)
    o["corrected_cost_L2"] = round(corr["L0"]["keeps"] - corr["L2"]["keeps"], 3)
    # (5) cost per unit of gain
    g2 = Vl["L0"][U].mean() - Vl["L2"][U].mean(); c2 = Vl["L0"][K].mean() - Vl["L2"][K].mean()
    o["cost_per_gain_L2"] = round(float(c2 / g2), 3) if g2 > 0.05 else None
    OUT[m] = o
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("posthoc_a5n10.json", "w"), indent=1)
for m in MODELS:
    o = OUT[m]
    print("==", m, o["n"])
    for L in LINES:
        print("  ", L, o["table"][L], "corrected", o["corrected"][L])
    print("   cost L2", o["cost_L2"], "corrected cost", o["corrected_cost_L2"], "corrected gain", o["corrected_gain_L2"], "cost/gain", o["cost_per_gain_L2"])
    print("   L3-L2", {g: o.get(f"L3_minus_L2|{g}") for g in "UKM"})
    print("   M-K not-verdict", {L: o.get(f"M_minus_K_notverdict|{L}") for L in LINES})
    print("   reader V | parser", o["reader_verdict_given_parser"])
print(OUT["hash"])
