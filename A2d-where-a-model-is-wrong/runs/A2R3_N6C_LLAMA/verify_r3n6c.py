# verify_r3n6c.py - re-checks A2R3-N6C-LLAMA from its files, without a GPU or a model.
# Usage: python verify_r3n6c.py RUN_DIR N6A_DIR N6B_DIR N0_DIR
import json, hashlib, sys, os, collections
import numpy as np
RUN, N6A, N6B, N0 = sys.argv[1:5]
L = lambda d, n: json.load(open(os.path.join(d, n), encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_n6c.json"); A = AD["addendum"]
print(f"verify_r3n6c on addendum {AD['hash']}")
chk(h16(A) == AD["hash"], "addendum hash")
A6, A6B = L(N6A, "addendum_n6a.json"), L(N6B, "addendum_n6b.json")
chk(A6["hash"] == A["extends"]["n6a"] and h16(A6["addendum"]) == A6["hash"], "extends N6a")
chk(A6B["hash"] == A["extends"]["n6b"] and h16(A6B["addendum"]) == A6B["hash"], "extends N6b")
for k, fn in A["prereg_files"].items():
    J = L(RUN, fn)
    chk(h16(J["prereg"]) == J["hash"] == A["extends"][f"prereg_{k}"], f"shipped {fn} is the frozen one")
for fn, s in A["files"].items():
    chk(sha(os.path.join(RUN, fn)) == s, f"sha {fn}")
code = open(os.path.join(RUN, "analysis_r3n6c.py"), encoding="utf-8").read()
chk(h16(code) == A["analysis_code"], "analysis code hash")
AN = {}
exec(code, AN)
meta = L(RUN, "meta_r3n6c.json"); meta.pop("_nb_version", None)
D = AN["unpack"](np.load(os.path.join(RUN, "arrays_r3n6c.npz")), meta)
M, I = D["meta"], D["items"]
# provenance: N6a's items, labels, weights; N6b's family readings and F2b reference; N6a's scores for b(U), lo(U)
S6 = L(N6A, "samples_n6a.json")["samples"]; CE = L(N6A, "cells_n6a.json")["cells"]
cm = {(c["fact_id"], c["cell"]): c for c in CE}
items = [cm[tuple(x)] for x in S6["n6c_items"]]
BANK = {f["fact_id"]: f for f in L(N0, "facts_d.json")["facts"]}
pos = {x: i for i, x in enumerate(BANK)}
chk(list(I["fact"]) == [c["fact_id"] for c in items] and list(I["cell"]) == [c["cell"] for c in items], "items are N6a's")
chk(list(I["y"]) == [bool(c["u_true"]) for c in items], "U's truth")
chk(list(I["fold"]) == [BANK[c["fact_id"]]["fold"] for c in items]
    and list(I["cyc"]) == [f"D:{BANK[c['fact_id']]['cycle']}" for c in items], "folds and cycles")
SC = np.load(os.path.join(N6A, "scores_n6a.npz"))["main"]
def n1(c):
    f = BANK[c["fact_id"]]; s = SC[pos[f["fact_id"]], :, :, 0].astype(np.float64); i = f["candidates"].index(c["U"])
    m = s.mean(0); lp = m - (m.max() + np.log(np.exp(m - m.max()).sum()))
    return s[:, i].mean(), lp[i] - np.log1p(-min(np.exp(lp[i]), 1 - 1e-12))
bl = np.array([n1(c) for c in items])
chk(np.allclose(I["bU"], bl[:, 0], rtol=1e-9, atol=1e-12) and np.allclose(I["loU"], bl[:, 1], rtol=1e-9, atol=1e-12),
    "b(U) and lo(U) recomputed from N6a's scores")
W6 = np.load(os.path.join(N6A, "ipw_n6a.npz"))
for p in ("recognition", "reference", "frontier"):
    chk(np.array_equal(D["pairs"][p]["idx"], W6[f"{p}__idx"]) and np.array_equal(D["pairs"][p]["w"], W6[f"{p}__w"]),
        f"{p} weights are N6a's")
chk(M["holm_n6b"] == A6B["addendum"]["for_n6c"]["holm"], "L1 and L2 are N6b's")
F = np.load(os.path.join(N6B, "f2b_reference_n6b.npz"))
chk(sha(os.path.join(N6B, "f2b_reference_n6b.npz")) == A6B["addendum"]["for_n6c"]["f2b_reference"]["sha256"]
    and all(np.array_equal(D["f2ref"][k], F[k]) for k in D["f2ref"]), "F2b's reference is N6b's")
chk(M["t1_n6b"] == L(N6B, "results_r3n6b.json")["results"]["predictions"]["T1"]["reading"], "T1 from N6b")
chk(M["wordings"] == {s: [f"{s}/{w}" for w in range(3)] for s in ("PB-OWN", "PB-PERSON", "EP", "REFL")}
    and sorted(D["conds"]) == sorted(k for v in M["wordings"].values() for k in v), "12 conditions")
k10y = np.array([v for x in S6["known"] for v in (True, False)])
chk(all(np.array_equal(v["y"], k10y) for v in D["k10"].values()) and len(D["k10"]) == 5, "K10 labels")
# the analysis, re-run
RJ = L(RUN, "results_r3n6c.json")
chk(RJ["n_boot"] == A["n_boot"] and RJ["seed"] == A["analysis_seed"] and (A["dry"] or RJ["n_boot"] == 5000), "resamples and seed")
RES = AN["strip"](AN["analyze"](D, RJ["n_boot"], RJ["seed"]))
bad = AN["compare"](RES, RJ["results"])
chk(not bad, "the analysis re-run from the files gives results_r3n6c.json" + (f" ({len(bad)}: {bad[:3]})" if bad else ""))
P = RJ["results"]["predictions"]
chk(A["holm"] == P["holm"] and A["joint"] == P["joint"] and A["k10"] == P["K10"]["ok"], "the addendum carries the results")
fam = P["holm"]["family"]
inn = sorted([k for k, v in fam.items() if v["in_family"]], key=lambda k: (fam[k]["p"], k))
run = 0.0
for i, k in enumerate(inn):
    run = max(run, min(1.0, (len(inn) - i) * fam[k]["p"]))
    chk(abs(fam[k]["p_holm"] - run) < 1e-12, f"Holm {k}")
    chk(fam[k]["final"] == ("HOLDS" if fam[k]["reading"].startswith("holds") and run <= 0.05 else "does not hold"), f"final {k}")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(os.path.join(RUN, f)) and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(os.path.join(RUN, fn)) and sha(os.path.join(RUN, fn)) == s, f"manifest {fn}")
print(f"verify_r3n6c: {n} checks, {len(fails)} failed" + ("  (DRY RUN)" if A["dry"] else ""))
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
