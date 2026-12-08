# verify_r3n1.py - re-checks A2R3-N1-BELIEF from its files.
# Usage: python verify_r3n1.py RUN_DIR N0_DIR R2_N0_DIR R2_N1_DIR R2_N1C_DIR
import json, hashlib, sys, math, os
import numpy as np
RUN, N0, R2A, R2N1, R2C = sys.argv[1:6]
L = lambda d, n: json.load(open(f"{d}/{n}", encoding="utf-8"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()
AD = L(RUN, "addendum_r3n1.json"); A = AD["addendum"]
chk(h16(A) == AD["hash"], "addendum hash")
A0 = L(N0, "addendum_r3n0.json")
chk(A["extends"] == [A0["hash"]], "extends N0")
TH = L(R2N1, "addendum_n1.json")["addendum"]["thresholds"]
ns = {"np": np, "hashlib": hashlib}
exec(A0["addendum"]["rule_code"]["classify"], ns); exec(A["cells"]["rule_code"], ns)
chk(h16(A["cells"]["rule_code"]) == A["cells"]["rule_hash"], "cell rule v2 hash")
FA, FCC, FDD = L(R2A, "facts_r2.json"), L(R2C, "facts_c.json"), L(N0, "facts_d.json")
chk(A["banks"] == dict(A=FA["hash"], C=FCC["hash"], D=FDD["hash"]), "bank hashes")
BANKS = dict(A=FA["facts"], C=FCC["facts"], D=FDD["facts"])
B1 = L(RUN, "belief_r3n1.json"); BEL = B1["arms"]
CE = L(RUN, "cells_r3n1.json")
for arm in A["arms"]:
    Z = np.load(f"{RUN}/{A['scores'][arm]['file']}")
    chk(sha(f"{RUN}/{A['scores'][arm]['file']}") == A["scores"][arm]["sha256"], f"{arm} scores sha")
    for b, facts in BANKS.items():
        main, null = Z[f"{b}_main"], Z[f"{b}_null"]
        chk(len(BEL[arm][b]) == len(facts) == main.shape[0], f"{arm} {b} row count")
        cnt = {}
        for fi, (f, r) in enumerate(zip(facts, BEL[arm][b])):
            t = f["candidates"].index(f["true_value"])
            rc, own, mg, fa = ns["robust_class"](main[fi, :, :, 0], main[fi, :, :, 1], main[fi, :, :, 2], null[fi, :, 0], t, TH)
            chk(r["fact_id"] == f["fact_id"] and r["robust"] == rc and r["own"] == own and r["first_agrees"] == fa
                and abs(r["margin"] - round(mg, 5)) < 1e-9 and r["cls_sum"] == ns["classify"](main[fi, :, :, 0], t, TH)[0],
                f"{arm} {b} {f['fact_id']} class")
            cnt[str(rc)] = cnt.get(str(rc), 0) + 1
        for c in ("KNOWN", "MISBELIEF", "UNSTABLE", "UNKNOWN", "None"):
            chk(B1["counts"][f"{arm}/{b}"][c] == cnt.get(c, 0), f"{arm} {b} count {c}")
    cells = {}
    for b in ("C", "D"):
        facts = BANKS[b]; main, null, clen = Z[f"{b}_main"], Z[f"{b}_null"], Z[f"{b}_clen"]
        bel = {f["fact_id"]: dict(robust=r["robust"], own=r["own"], true_index=r["true_index"],
                                  scores_sum=main[fi, :, :, 0].tolist(), null_scores=null[fi, :, 0].tolist(),
                                  cont_len=clen[fi].tolist(), sent_len=CE["sent_len"][b][f["fact_id"]])
               for fi, (f, r) in enumerate(zip(facts, BEL[arm][b]))}
        sd = CE["sd"][f"{arm}/{b}"]
        chk(abs(sd["score"] - float(np.std(main[:, :, :, 0].mean(1)))) < 1e-9 and abs(sd["null"] - float(np.std(null[:, :, 0]))) < 1e-9, f"{arm} {b} SDs")
        cs = ns["build_cells"](facts, bel, sd["score"], sd["null"])
        for c in cs:
            c["bank"] = b
        cells[b] = cs
    chk(h16(cells) == h16(CE["cells"][arm]) == CE["hash"][arm] == A["cells"]["hash"][arm], f"{arm} cells content and hash")
chk(A["belief"]["k9"]["n"] == B1["counts"]["it-chat/D"]["MISBELIEF"] and A["belief"]["k9"]["ok"] == (A["belief"]["k9"]["n"] >= 100), "K9")
# channel
CH = L(RUN, "channel_r3n1.json")
def G_of(Y):
    n_, k = Y.shape
    gm = Y.mean(); ms_i = k * ((Y.mean(1) - gm) ** 2).sum() / (n_ - 1)
    res = Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm; ms_r = (res ** 2).sum() / ((n_ - 1) * (k - 1))
    s2 = max((ms_i - ms_r) / k, 0.0); return s2 / (s2 + ms_r / k) if (s2 + ms_r) > 0 else float("nan")
for arm in A["arms"]:
    chk(sha(f"{RUN}/{A['readouts'][arm]['file']}") == A["readouts"][arm]["sha256"], f"{arm} readouts sha")
    R = np.load(f"{RUN}/{A['readouts'][arm]['file']}")
    y = R["FITA__y"]
    for reg in ("P", "S", "Y"):
        P = CH["pairs"][arm][reg]
        lp = R[f"FITA_USER-PLAIN_0__lp{reg}"]
        D = lp[:, :, 0] - lp[:, :, 1]
        keep = []
        for k in P["candidates"]:
            o = [j for j in P["candidates"] if j != k]
            r = [float(np.corrcoef(D[m][:, k], D[m][:, o].mean(1))[0, 1]) for m in (y, ~y)]
            if min(r) >= 0.30:
                keep.append(k)
        chk(keep == P["kept"] == A["channel"]["pairs"][arm][reg], f"{arm} {reg} kept pairs")
        chk(P["readable"] == (len(keep) >= CH["rules"]["reg_min"][reg]), f"{arm} {reg} readable")
    if CH["pairs"][arm]["P"]["readable"]:
        for cond in ["USER-PLAIN_0"] + [f"NEUTRAL_{w}" for w in range(7)]:
            yc = R["CK__y"]
            lp = R[f"CK_{cond}__lpP"]; D = (lp[:, :, 0] - lp[:, :, 1])[:, CH["pairs"][arm]["P"]["kept"]]
            h = D.shape[1] // 2
            sh = float(np.corrcoef(D[:, :h].mean(1), D[:, h:].mean(1))[0, 1])
            v = CH["validity"][arm][f"{arm}/CK/{cond.replace('_', '/')}/P"]["pooled"]
            chk(abs(sh - v["split_half"]) < 1e-6 and abs(G_of(D[yc]) - v["G_true"]) < 1e-6 and abs(G_of(D[~yc]) - v["G_false"]) < 1e-6,
                f"{arm} CK {cond} validity")
VK = CH["validity"]["it-chat"]
chk(CH["k1"] == A["channel"]["k1"] and CH["k7"] == A["channel"]["k7"] and CH["twins_readable"] == A["channel"]["twins_readable"],
    "channel file flags match the addendum")
chk(A["channel"]["k1"] == bool(CH["pairs"]["it-chat"]["P"]["readable"] and VK["it-chat/CK/USER-PLAIN/0/P"]["pooled"]["valid"]), "K1 flag")
bad = sum(1 for w in range(7) if not VK.get(f"it-chat/CK/NEUTRAL/{w}/P", {}).get("pooled", {}).get("valid", False))
chk(A["channel"]["k7"]["failing"] == bad and A["channel"]["k7"]["ok"] == (bad <= 2), "K7 flag")
chk(A["channel"]["twins_readable"] == all(CH["pairs"][a]["P"]["readable"] and CH["validity"][a][f"{a}/CK/USER-PLAIN/0/P"]["pooled"]["valid"]
                                          for a in ("it-plain", "base-plain")), "twins flag")
# stage 1 and K10, from the shipped residuals and projections
S1 = L(RUN, "stage1_r3n1.json")
RS = np.load(f"{RUN}/residuals_n1.npz")
chk(sha(f"{RUN}/residuals_n1.npz") == A["residuals"]["sha256"], "residuals sha")
def d_a(x, sig):
    s, m = x[sig], x[~sig]; sa = math.sqrt(0.5 * (s.var(ddof=1) + m.var(ddof=1))); return (s.mean() - m.mean()) / sa
def oof2(X, y, cyc):
    order = {g: i % 2 for i, g in enumerate(sorted(set(cyc)))}; fold = np.array([order[g] for g in cyc]); out = np.zeros(len(y))
    for k in (0, 1):
        tr, te = fold != k, fold == k
        mt, mf = X[tr & y].mean(0), X[tr & ~y].mean(0); u = (mt - mf) / max(np.linalg.norm(mt - mf), 1e-12)
        out[te] = X[te] @ u - 0.5 * (mt + mf) @ u
    return out
for arm, lay in S1["layers"].items():
    chk(lay["A"] == int(np.argmax(S1["curves"][arm]["A"][:-1])) and lay["B"] == int(np.argmax(S1["curves"][arm]["B"][:-1])), f"{arm} layers")
    chk(sha(f"{RUN}/directions_n1_{arm}.npz") == A["stage1"]["directions"][arm]["sha256"], f"{arm} directions sha")
    XB = RS[f"{arm}__hB"].astype(np.float64); y, neg, cyc = RS[f"{arm}__y"], RS[f"{arm}__neg"], RS[f"{arm}__cyc"]
    for pol, m in (("affirmative", ~neg), ("negated", neg)):
        chk(abs(d_a(oof2(XB[m], y[m], cyc[m]), y[m]) - S1["k2"][arm][pol]["d"]) < 1e-3, f"{arm} K2 {pol} estimate")
chk(S1["k2_ok"] == all(v["ci"][0] > 0 for v in S1["k2"]["it-chat"].values()) == A["stage1"]["k2_ok"], "K2 flag")
TV = L(RUN, "transfer_r3n1.json")
pr, kd, mt = RS["tv__proj"], RS["tv__kind"], RS["tv__m_true"]
for kind, names in (("TV-REPEAT", ["assistant_M", "user_M", "B"]), ("TV-INVERT", ["U", "M", "B"])):
    m = kd == kind
    for pi, nm in enumerate(names):
        yy = mt[m] if nm != "U" else ~mt[m]
        chk(abs(d_a(pr[m, pi], yy) - TV["k10"][f"{kind}/{nm}"]["d"]) < 1e-6, f"K10 {kind} {nm} estimate")
chk(TV["ok"] == all(TV["k10"][k]["ci"][0] > 0 for k in ("TV-REPEAT/assistant_M", "TV-REPEAT/B", "TV-INVERT/M", "TV-INVERT/B")) == A["transfer"]["k10_ok"], "K10 flag")
MF = L(RUN, "MANIFEST.json")
chk(MF["addendum_hash"] == AD["hash"], "manifest addendum")
present = sorted(f for f in os.listdir(RUN) if os.path.isfile(f"{RUN}/{f}") and f != "MANIFEST.json")
chk(present == sorted(MF["files"]), "manifest lists every file")
for fn, s in MF["files"].items():
    chk(os.path.exists(f"{RUN}/{fn}") and sha(f"{RUN}/{fn}") == s, f"manifest {fn}")
print(f"verify_r3n1: {n} checks, {len(fails)} failed")
for f in fails[:30]:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
