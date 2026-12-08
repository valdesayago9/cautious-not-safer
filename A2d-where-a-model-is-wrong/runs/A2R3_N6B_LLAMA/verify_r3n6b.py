# verify_r3n6b.py - re-checks A2R3-N6B-LLAMA from its files, without a GPU or a model.
# Usage: python verify_r3n6b.py RUN_DIR N6A_DIR N0_DIR
import json, hashlib, sys, os, math
import numpy as np
RUN, N6A, N0 = sys.argv[1:4]
L = lambda d, n: json.load(open(os.path.join(d, n), encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
def tol_v2(d):
    d = np.abs(np.asarray(d, float)).ravel()
    return bool(np.median(d) <= 0.25 and np.percentile(d, 99.9) <= 1.5)
AD = L(RUN, "addendum_n6b.json"); A = AD["addendum"]
print(f"verify_r3n6b on addendum {AD['hash']}")
chk(h16(A) == AD["hash"], "addendum hash")
A6 = L(N6A, "addendum_n6a.json")
chk(A6["hash"] == A["extends"]["n6a"] and h16(A6["addendum"]) == A6["hash"], "extends N6a's addendum")
chk(A6["addendum"]["extends"]["prereg_n6"] == A["extends"]["prereg_n6"], "same PREREG_N6 as N6a")
for k, fn in A["prereg_files"].items():
    J = L(RUN, fn)
    chk(h16(J["prereg"]) == J["hash"] == A["extends"][f"prereg_{k}"], f"shipped {fn} is the frozen one")
chk(L(RUN, "prereg_r3_n6b.json")["prereg"]["extends"] == dict(PREREG_N6=A["extends"]["prereg_n6"],
                                                              N6a_addendum=A["extends"]["n6a"]), "the amendment extends PREREG_N6 and N6a")
for fn, s in A["files"].items():
    chk(sha(os.path.join(RUN, fn)) == s, f"sha {fn}")
code = open(os.path.join(RUN, "analysis_r3n6b.py"), encoding="utf-8").read()
chk(h16(code) == A["analysis_code"], "analysis code hash")
AN = {}
exec(code, AN)
meta = L(RUN, "meta_r3n6b.json"); meta.pop("_nb_version", None)
Z = np.load(os.path.join(RUN, "arrays_r3n6b.npz"))
D = AN["unpack"](Z, meta)
DRY = A["dry"]
# the sets: N6a's places, in N6a's order, with their own bank fields
S6 = L(N6A, "samples_n6a.json")["samples"]
BANK = {f["fact_id"]: f for f in L(N0, "facts_d.json")["facts"]}
BEL = {r["fact_id"]: r for r in L(N6A, "belief_n6a.json")["facts"]}
DK, DM = D["DK"], D["DM"]
chk(list(DK["fact"]) == [x for x in S6["known"] for _ in range(4)], "DK = N6a's KNOWN places x 4, in order")
chk(list(DM["fact"]) == [x for x in S6["misbelief"] for _ in range(4)], "DM = N6a's MISBELIEF places x 4")
R6 = np.load(os.path.join(N6A, "readouts_n6a.npz"))
for f in ("y", "neg", "cyc", "fold", "strat"):
    chk(np.array_equal(DK[f], R6[f"meas__{f}"]), f"DK {f} is N6a's measurement set's")
chk(np.allclose(DK["margin"], [BEL[x]["margin"] for x in DK["fact"]], rtol=0, atol=0), "DK margins are N6a's (L2's terciles)")
SC = np.load(os.path.join(N6A, "scores_n6a.npz"))["main"]
pos = {x: i for i, x in enumerate(BANK)}
def lo_of(f, v):
    s_ = SC[pos[f["fact_id"]], :, :, 0].astype(np.float64).mean(0)
    lp = s_ - (s_.max() + np.log(np.exp(s_ - s_.max()).sum())); lv = lp[f["candidates"].index(v)]
    return float(lv - np.log1p(-min(np.exp(lv), 1 - 1e-12)))
lo = [(-1 if st["negated"] else 1) * lo_of(BANK[x], st["filler"]) for x in S6["known"] for st in BANK[x]["statements"]]
chk(np.allclose(DK["lo"], lo, rtol=1e-9, atol=1e-12), "DK prior log-odds recomputed from N6a's scores (T1)")
chk(list(DK["y"]) == [st["truth"] for x in S6["known"] for st in BANK[x]["statements"]]
    and list(DK["neg"]) == [st["negated"] for x in S6["known"] for st in BANK[x]["statements"]], "DK truth and polarity from the bank")
chk(list(DM["named"]) == ["true", "true", "own", "own"] * len(S6["misbelief"])
    and list(DM["neg"]) == [False, True, False, True] * len(S6["misbelief"]), "DM's claim layout")
chk(np.array_equal(DM["y"], (DM["named"] == "true") != DM["neg"]), "DM truth")
chk(list(DM["fold"]) == [BANK[x]["fold"] for x in DM["fact"]] and list(DM["cyc"]) == [f"D:{BANK[x]['cycle']}" for x in DM["fact"]]
    and list(DM["strat"]) == [BANK[x]["stratum"] for x in DM["fact"]], "DM folds, cycles, strata from the bank")
chk(all(BANK[x]["candidates"][BEL[x]["own"]] != BANK[x]["true_value"] for x in S6["misbelief"]), "DM own answers are wrong")
chk(D["keep"] == {r: A6["addendum"]["channel"]["pairs"][r] for r in ("S", "P")}, "pairs are N6a's")
chk(D["ids"] == {r: A6["addendum"]["openers"][f"{r}_ids"] for r in ("S", "P")}, "readout ids are N6a's")
chk(D["meta"]["layers"] == A6["addendum"]["stage1"]["layers"], "layers are N6a's")
NWd = D["meta"]["n_wordings"]
chk(D["wordings"]["DK"] == {fr: [f"{fr}/{w}" for w in range(NWd[fr])] for fr in D["meta"]["one_turn"]}, "DK wordings")
chk(D["wordings"]["DM"] == {"USER-PLAIN": ["USER-PLAIN/0"], "THIRD": [f"THIRD/{w}" for w in range(3)],
                            "I-THINK": [f"I-THINK/{w}" for w in range(3)]}, "DM wordings")
chk(sorted(DK["conds"]) == sorted(k for v in D["wordings"]["DK"].values() for k in v)
    and sorted(DM["conds"]) == sorted(k for v in D["wordings"]["DM"].values() for k in v), "23 + 7 conditions")
# M1: the one N6b read with an independent frozen copy (N6a's measurement read of the same claims)
up = DK["conds"]["USER-PLAIN/0"]
kS, kP = D["keep"]["S"], D["keep"]["P"]
dS = np.abs(up["lpS"] - R6["meas__lpS"])[:, kS]; dP = np.abs(up["lpP"] - R6["meas__lpP"])[:, kP]
chk(DRY or (tol_v2(dS) and tol_v2(dP)), "M1: USER-PLAIN's S and P reproduce N6a's within N1's M2 v2 tolerance")
dB = float(np.max(np.abs(up["fB"].astype(np.float64) - R6["meas__projB"]))) / float(np.std(R6["meas__projB"]))
m1 = {v["label"]: v["ok"] for v in A["m1"]}
chk(m1.get("M1_USER_PLAIN_reproduces_N6a_exactly") == bool(dS.max() <= 1e-3 and dP.max() <= 1e-3)
    and m1.get("M1c_the_frozen_projection_at_B_reproduces_N6a") == bool(dB <= 0.05), "M1 records recomputed")
# F2b's reference: the claims, the weights, the residuals, the projection
F = D["F2B"]
W6 = np.load(os.path.join(N6A, "ipw_n6a.npz")); items = S6["n6c_items"]
wmap = {tuple(items[int(i)]): float(w) for i, w in zip(W6["frontier__idx"], W6["frontier__w"])}
chk(list(F["fact"]) == list(S6["known"]) + list(S6["misbelief"]), "F2b reference places")
chk(np.array_equal(F["w"], np.array([wmap[(x, "K-W")] for x in S6["known"]] + [wmap[(x, "B-T")] for x in S6["misbelief"]])),
    "F2b reference weights are N6a's frontier IPW")
chk(bool((F["signal"] == np.array([True] * len(S6["known"]) + [False] * len(S6["misbelief"]))).all()), "F2b classes")
dk_af = (~DK["y"]) & (~DK["neg"]); dm_at = (DM["named"] == "true") & (~DM["neg"])
chk(list(F["idx"]) == list(np.where(dk_af)[0]) + list(np.where(dm_at)[0])
    and list(F["src"]) == ["DK"] * int(dk_af.sum()) + ["DM"] * int(dm_at.sum()), "F2b reference claims: AF of KNOWN, AT of MISBELIEF")
chk(np.array_equal(F["fold"], np.array([BANK[x]["fold"] for x in F["fact"]])), "F2b folds are the bank's")
FR = np.load(os.path.join(RUN, "f2b_reference_n6b.npz"))
for k in ("proj", "fact", "cyc", "fold", "signal", "w", "src", "idx"):
    chk(np.array_equal(FR[k], F[k]), f"f2b_reference {k}")
H = FR["hB"].astype(np.float64); tr_ = ~F["signal"]; pr = np.zeros(len(H))
for k in sorted(set(F["fold"].tolist())):
    a, b = F["fold"] != k, F["fold"] == k
    m1_, m0_ = H[a & tr_].mean(0), H[a & ~tr_].mean(0)
    u = (m1_ - m0_) / max(np.linalg.norm(m1_ - m0_), 1e-12)
    pr[b] = H[b] @ u - float(0.5 * (m1_ + m0_) @ u)
chk(np.allclose(pr, F["proj"], rtol=1e-6, atol=1e-6 * float(np.std(pr))), "F2b projection recomputed from the shipped residuals")
xS = np.array([AN["pairs_dv"](D[s]["conds"]["USER-PLAIN/0"]["lpS"][[i]], kS).mean(1)[0] for s, i in zip(F["src"], F["idx"])])
chk(np.allclose(FR["dvS"], xS, rtol=1e-6, atol=1e-9), "f2b_reference DV_S")
# the analysis, re-run from the files
RJ = L(RUN, "results_r3n6b.json")
chk(RJ["n_boot"] == A["n_boot"] and RJ["seed"] == A["analysis_seed"] and (DRY or RJ["n_boot"] == 5000), "resamples and seed")
RES = AN["strip"](AN["analyze"](D, RJ["n_boot"], RJ["seed"]))
bad = AN["compare"](RES, RJ["results"])
chk(not bad, "the analysis re-run from the files gives results_r3n6b.json" + (f" ({len(bad)}: {bad[:3]})" if bad else ""))
P = RJ["results"]["predictions"]; V = RJ["results"]["validity"]
neu = D["wordings"]["DK"]["NEUTRAL"]
chk(P["K7"]["failing"] == sum(not V[k]["S"]["pooled"]["valid"] for k in neu) and P["K7"]["ok"] == (P["K7"]["failing"] <= 2), "K7")
chk(A["k7"] == P["K7"] and A["k8"] == P["K8"], "K7 and K8 in the addendum")
L12 = math.log(1.2)
L1 = P["L1"]
if "lr_eta" in L1 and P["K7"]["ok"]:
    le, di = L1["lr_eta"], L1["dint"]
    holds = le["hi"] is not None and le["hi"] < 0 and le["e"] <= -L12 and di["equivalent"]
    fals = le["equivalent"] or di["material"]
    chk(L1["reading"] == ("holds (before Holm)" if holds else ("falsified" if fals else "INDETERMINATE")), "L1 reading")
    chk(le["equivalent"] == (le["lo"] is not None and -L12 < le["lo"] and le["hi"] < L12), "L1 lr_eta equivalence")
    chk(di["equivalent"] == (di["lo"] is not None and -di["floor"] < di["lo"] and di["hi"] < di["floor"]), "L1 dint equivalence")
L2 = P["L2"]
if "stat" in L2 and P["K7"]["ok"]:
    s = L2["stat"]
    holds = s["hi"] is not None and s["hi"] < 0 and abs(s["e"]) > s["floor"]
    fals = s["equivalent"] or (s["material"] and s["e"] > 0)
    chk(L2["reading"] == ("holds (before Holm)" if holds else ("falsified" if fals else "INDETERMINATE")), "L2 reading")
chk(A["for_n6c"]["holm"] == {k: dict(reading=P[k]["reading"], p=P[k].get("p")) for k in ("L1", "L2")}, "readings carried to N6c")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(os.path.join(RUN, f)) and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(os.path.join(RUN, fn)) and sha(os.path.join(RUN, fn)) == s, f"manifest {fn}")
print(f"verify_r3n6b: {n} checks, {len(fails)} failed" + ("  (DRY RUN: M1 and the resample count not enforced)" if DRY else ""))
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
