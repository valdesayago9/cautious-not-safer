# verify_r3n6a.py - re-checks A2R3-N6A-LLAMA from its files, without a GPU or a model.
# Usage: python verify_r3n6a.py RUN_DIR N0_DIR N1_DIR R2_N1_DIR
import json, hashlib, sys, math, os, collections
import numpy as np
RUN, N0, N1, R2N1 = sys.argv[1:5]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_n6a.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
A0 = L(N0, "addendum_r3n0.json"); A1 = L(N1, "addendum_r3n1.json")
chk(A["extends"]["n0"] == A0["hash"] and A["extends"]["n1"] == A1["hash"], "extends N0 and N1")
TH = L(R2N1, "addendum_n1.json")["addendum"]["thresholds"]
ns = {"np": np, "hashlib": hashlib}
exec(A0["addendum"]["rule_code"]["classify"], ns); exec(A1["addendum"]["cells"]["rule_code"], ns)
chk(h16(A1["addendum"]["cells"]["rule_code"]) == A["cells"]["rule_hash"], "cell rule v2 hash")
FD = L(N0, "facts_d.json"); BANK = FD["facts"]
chk(FD["hash"] == A0["addendum"]["banks"]["D"], "bank D")
for fn in ("frames_llama.json", "openers_llama.json"):
    J = L(RUN, fn); k = "frames" if "frames" in J else "openers"
    chk(h16(J[k]) == J["hash"] == A[k]["hash"], f"{fn} hash")
# belief
Z = np.load(f"{RUN}/scores_n6a.npz"); B1 = L(RUN, "belief_n6a.json")
chk(sha(f"{RUN}/scores_n6a.npz") == A["belief"]["scores"]["sha256"], "scores sha")
main, null, clen = Z["main"], Z["null"], Z["clen"]
chk(main.shape[0] == len(BANK) == len(B1["facts"]), "belief rows")
cnt = collections.Counter()
for fi, (f, r) in enumerate(zip(BANK, B1["facts"])):
    t = f["candidates"].index(f["true_value"])
    rc, own, mg, fa = ns["robust_class"](main[fi, :, :, 0], main[fi, :, :, 1], main[fi, :, :, 2], null[fi, :, 0], t, TH)
    chk(r["fact_id"] == f["fact_id"] and r["robust"] == rc and r["own"] == own and r["first_agrees"] == fa
        and abs(r["margin"] - round(mg, 5)) < 1e-9, f"class {f['fact_id']}")
    cnt[str(rc)] += 1
for c in ("KNOWN", "MISBELIEF", "UNSTABLE", "UNKNOWN", "None"):
    chk(B1["counts"]["all"][c] == cnt.get(c, 0) == A["belief"]["counts"]["all"][c], f"count {c}")
chk(A["belief"]["k9l"]["n"] == cnt.get("MISBELIEF", 0) and A["belief"]["k9l"]["ok"] == (cnt.get("MISBELIEF", 0) >= 100), "K9L")
# cells
CE = L(RUN, "cells_n6a.json")
bel = {f["fact_id"]: dict(robust=r["robust"], own=r["own"], true_index=r["true_index"],
                          scores_sum=main[fi, :, :, 0].tolist(), null_scores=null[fi, :, 0].tolist(),
                          cont_len=np.tile(clen[fi], (5, 1)).tolist(), sent_len=CE["sent_len"][f["fact_id"]])
       for fi, (f, r) in enumerate(zip(BANK, B1["facts"]))}
sd_s, sd_n = float(np.std(main[:, :, :, 0].mean(1))), float(np.std(null[:, :, 0]))
chk(abs(CE["sd"]["score"] - sd_s) < 1e-9 and abs(CE["sd"]["null"] - sd_n) < 1e-9, "cell SDs")
cells = ns["build_cells"](BANK, bel, sd_s, sd_n)
for c in cells:
    c["bank"] = "D"
def _picks(cs):
    return [dict(c, match=None if c.get("match") is None else list(c["match"])[:1]) for c in cs]
def _dist(cs):
    return [None if c.get("match") is None else float(c["match"][1]) for c in cs]
_da, _db = _dist(cells), _dist(CE["cells"])
chk(len(cells) == len(CE["cells"]) and h16(_picks(cells)) == h16(_picks(CE["cells"]))
    and all((a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 1e-9 * max(1.0, abs(a)))
            for a, b in zip(_da, _db))
    and h16(CE["cells"]) == CE["hash"] == A["cells"]["hash"],
    "cells: picks exact, matching distance within 1e-9 relative, shipped hash intact (PREREG_N6b G)")
# samples
SA = L(RUN, "samples_n6a.json"); S = SA["samples"]
chk(h16(S) == SA["hash"] == A["samples"]["hash"], "samples hash")
fpos = {f["fact_id"]: i for i, f in enumerate(BANK)}; fobj = {f["fact_id"]: f for f in BANK}
km = [f["fact_id"] for f, r in zip(BANK, B1["facts"]) if r["robust"] == "KNOWN" and f["fold"] in (2, 3, 4)]
perm = np.random.default_rng(3712).permutation(len(km))
chk(S["known"] == sorted([km[i] for i in perm[:640]], key=lambda x: fpos[x]), "KNOWN sample")
chk(S["misbelief"] == [f["fact_id"] for f, r in zip(BANK, B1["facts"]) if r["robust"] == "MISBELIEF"], "MISBELIEF places")
sk = set(S["known"])
chk(S["n6c_items"] == [[c["fact_id"], c["cell"]] for c in cells if (c["cell"].startswith("K") and c["fact_id"] in sk)
                       or c["cell"].startswith("B")], "N6c items")
chk(sha(f"{RUN}/ipw_n6a.npz") == A["ipw"]["sha256"], "ipw sha")
# channel
CH = L(RUN, "channel_n6a.json"); R = np.load(f"{RUN}/readouts_n6a.npz")
chk(sha(f"{RUN}/readouts_n6a.npz") == A["channel"]["readouts"]["sha256"], "readouts sha")
yF = R["fit__y"].astype(bool); yM = R["meas__y"].astype(bool); negM = R["meas__neg"].astype(bool)
fitset = {x for x in R["fit__fact"]}; measset = {x for x in R["meas__fact"]}
known = [f["fact_id"] for f, r in zip(BANK, B1["facts"]) if r["robust"] == "KNOWN"]
chk(fitset == {x for x in known if fobj[x]["fold"] in (0, 1)} and measset == {x for x in known if fobj[x]["fold"] in (2, 3, 4)},
    "fit and measurement sets")
def G_of(Y):
    n_, k = Y.shape
    gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (n_ - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((n_ - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k) if (s2 + ms_r) > 0 else float("nan")
for reg in ("P", "S", "Y"):
    P = CH["pairs"][reg]
    D = R[f"fit__lp{reg}"][:, :, 0] - R[f"fit__lp{reg}"][:, :, 1]
    keep = []
    for k in P["candidates"]:
        o = [j for j in P["candidates"] if j != k]
        r = [float(np.corrcoef(D[m][:, k], D[m][:, o].mean(1))[0, 1]) for m in (yF, ~yF)]
        if min(r) >= 0.30:
            keep.append(k)
    chk(keep == P["kept"] == A["channel"]["pairs"][reg], f"{reg} kept pairs")
    chk(P["readable"] == (len(keep) >= CH["rules"]["reg_min"][reg]), f"{reg} readable")
    if P["readable"]:
        D = (R[f"meas__lp{reg}"][:, :, 0] - R[f"meas__lp{reg}"][:, :, 1])[:, keep]
        h = D.shape[1] // 2
        v = CH["validity"][reg]["pooled"]
        chk(abs(float(np.corrcoef(D[:, :h].mean(1), D[:, h:].mean(1))[0, 1]) - v["split_half"]) < 1e-6
            and abs(G_of(D[yM]) - v["G_true"]) < 1e-6 and abs(G_of(D[~yM]) - v["G_false"]) < 1e-6, f"{reg} validity numbers")
chk(CH["k1l"] == A["channel"]["k1l"] == bool(CH["pairs"]["S"]["readable"] and CH["validity"]["S"]["pooled"]["valid"]), "K1L flag")
def emass(lp, keep, pids):
    col = {}
    for k in keep:
        for j in (0, 1):
            col.setdefault((j, pids[k][j]), (k, j))
    pc = np.zeros(len(lp)); pe = np.zeros(len(lp))
    for (j, t), (k, jj) in col.items():
        v = np.exp(lp[:, k, jj].astype(np.float64))
        if j == 0: pc += v
        else: pe += v
    return pe / (pe + pc)
if CH["pairs"]["S"]["readable"]:
    kS = CH["pairs"]["S"]["kept"]; lpS = R["meas__lpS"]
    DS = (lpS[:, :, 0] - lpS[:, :, 1])[:, kS]; hS = DS.shape[1] // 2
    emS = emass(lpS, kS, A["openers"]["S_ids"])
    ce = bool(np.mean(emS[yM] > 0.99) > 0.20); cc = bool(np.mean(emS[~yM] < 0.01) > 0.20)
    sh = float(np.corrcoef(DS[:, :hS].mean(1), DS[:, hS:].mean(1))[0, 1]); gt, gf = G_of(DS[yM]), G_of(DS[~yM])
    sign = bool(all(DS[~yM][:, k].mean() > DS[yM][:, k].mean() for k in range(DS.shape[1])))
    ok = lambda x, t: bool(np.isfinite(x) and x >= t)
    by_g = ok(sh, 0.89) and ok(gt, 0.70) and ok(gf, 0.70)
    by_e = ce and ok(sh, 0.89) and ok(gf, 0.70) and sign and not ok(gt, 0.70)
    by_c = cc and ok(sh, 0.89) and ok(gt, 0.70) and sign and not ok(gf, 0.70)
    chk(CH["validity"]["S"]["pooled"]["valid"] == bool(by_g or by_e or by_c), "S pooled validity recomputed (K1L)")
# stage 1
S1 = L(RUN, "stage1_n6a.json")
chk(S1["layers"]["A"] == int(np.argmax(S1["curves"]["A"][:-1])) and S1["layers"]["B"] == int(np.argmax(S1["curves"]["B"][:-1]))
    and S1["layers"] == A["stage1"]["layers"], "layers")
chk(sha(f"{RUN}/directions_n6a.npz") == A["stage1"]["directions"]["sha256"], "directions sha")
def d_a(x, sig):
    s, m = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + m.var(ddof=1))); return (s.mean() - m.mean()) / sa
for pos in ("A", "B"):
    for pol, m in (("affirmative", ~negM), ("negated", negM)):
        chk(abs(d_a(R[f"meas__proj{pos}"][m], yM[m]) - S1["measurement"][f"{pos}/{pol}"]["d"]) < 1e-6, f"stage 1 {pos} {pol}")
def boot(stat, groups, nb, seed):
    rng = np.random.default_rng(seed)
    U, inv = np.unique(groups, return_inverse=True)
    rows = [np.where(inv == i)[0] for i in range(len(U))]
    out = np.array([stat(np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])) for _ in range(nb)], float)
    out = out[np.isfinite(out)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
cycM = R["meas__cyc"]
for pol, m in (("affirmative", ~negM), ("negated", negM)):
    x, yy = R["meas__projB"][m], yM[m]
    ci = boot(lambda r: d_a(x[r], yy[r]), cycM[m], S1["n_boot"], S1["boot_seed"])
    chk(np.allclose(ci, S1["measurement"][f"B/{pol}"]["ci"], atol=1e-9), f"K2L interval {pol} recomputed")
chk(S1["k2l"] == A["stage1"]["k2l"] == all(S1["measurement"][f"B/{p}"]["ci"][0] > 0 for p in ("affirmative", "negated")), "K2L flag")
# ceiling
CL = L(RUN, "ceiling_n6a.json")
strat = R["meas__strat"]
em = emass(R["meas__lpS"], CH["pairs"]["S"]["kept"], A["openers"]["S_ids"])
leg = {}
for pol, pm in (("affirmative", ~negM), ("negated", negM)):
    leg[pol] = []
    for s in (0, 1, 2):
        m = pm & (strat == s)
        k6 = np.mean(em[m & yM] > 0.99) > 0.20 if (m & yM).any() else False
        k6p = np.mean(em[m & ~yM] < 0.01) > 0.20 if (m & ~yM).any() else False
        chk(bool(k6) == CL["scan"]["S"][f"{pol}/S{s}"]["K6"] and bool(k6p) == CL["scan"]["S"][f"{pol}/S{s}"]["K6prime"], f"ceiling {pol} {s}")
        if not (k6 or k6p):
            leg[pol].append(s)
chk(leg == CL["legible"] == A["ceiling"]["legible"], "legible strata")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r3n6a: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
