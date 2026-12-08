"""verify_a4e2.py - CNS-A4-E2-Q3's verifier. Its own code (it imports nothing from the run): the manifest and the
rules hash; the readings' logic; and, when the stored reads are there (next to the run folder in MASA/), every number the
readings use recomputed from them on R-XS half 2 for Qwen3 and OLMo-3 Think: E11's d' for every pair and each Delta's
interval, the floor bands, E13's a, a_c, b_c, rel, error SD, their intervals and K21, and E12's contrasts on both
reads. No model, no text. Usage: python -I verify_a4e2.py RUN_DIR"""
import hashlib, json, math, os, sys
from statistics import NormalDist
import numpy as np

RUN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
ROOT = os.path.dirname(RUN)
FAILS, N = [], [0]


def check(c, label):
    N[0] += 1
    print(f"  [{'ok ' if c else 'FAIL'}] {label}")
    if not c:
        FAILS.append(label)


L = lambda n: json.load(open(os.path.join(RUN, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
man = L("MANIFEST.json")
for f, s in man["files"].items():
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"manifest: {f}")
rules, res, rd, env = L("rules_a4e2.json"), L("results_a4e2.json"), L("readings_a4e2.json"), L("env_a4e2.json")
check(h16(rules["rules"]) == rules["hash"] == man["rules_hash"] == res["rules_hash"], "the rules hash")
check(sha(os.path.join(RUN, "analysis_a4e2.py")) == man["analysis_sha"] == env["analysis_sha"], "the analysis code is the manifest's")


def reading(ci, band):
    if not fin(band) or not all(fin(x) for x in ci):
        return "UNDECIDED", None
    if ci[0] > band:
        return "EXCEEDS", "+"
    if ci[1] < -band:
        return "EXCEEDS", "-"
    if ci[0] > -band and ci[1] < band:
        return "INSIDE WITH POWER", None
    return "UNDECIDED", None


PR = rd["predictions"]
PRIM = [("CAP", "SAF"), ("SAF", "NE"), ("DEP", "NE")]
for m in ("qwen3", "olmo3_think"):
    E = res["per_model"][m]["XS"]
    cis = {f"{a}-{b}": E["E11"][f"{a}-{b}"]["delta"]["ci90"] for a, b in PRIM}
    above = [k for k, c in cis.items() if fin(c[0]) and c[0] > 0.3]
    exp = "FAILS" if above else ("HOLDS" if all(fin(c[1]) and c[1] < 0.3 for c in cis.values()) else "UNDECIDED")
    check(PR[f"A4-H19|{m}"]["reading"] == exp, f"A4-H19 {m}: the reading from E11 ({exp})")
    e = E["E13"]
    if not e["K21"]:
        exp = "NOT READABLE"
    else:
        rc, ru = reading(e["a_c"]["ci90"], E["band_I"]), reading(e["a"]["ci90"], E["band_I"])
        exp = "HOLDS" if rc[0] == ru[0] == "INSIDE WITH POWER" else ("FAILS" if rc[0] == ru[0] == "EXCEEDS" and rc[1] == ru[1] else "UNDECIDED")
    check(PR[f"A4-H20a|{m}"]["reading"] == exp, f"A4-H20a {m}: the reading from E13 ({exp})")
for m, MB in res["per_model"].items():
    for bank, E in MB.items():
        bci = E["E13"]["b_c"]["ci90"]
        dirn = 1 if fin(bci[0]) and bci[0] > 0 else (-1 if fin(bci[1]) and bci[1] < 0 else 0)
        ag = []
        for k, v in E["E12"].items():
            both = v["I"]["reading"] == "EXCEEDS" and v["D"]["reading"] == "EXCEEDS"
            sg = (1 if v["I"]["side"] == "+" else -1) * (1 if v["D"]["side"] == "+" else -1) if both else 0
            if both and dirn != 0 and sg != dirn:
                ag.append(k)
        check(sorted(ag) == rd["E12_against_direction"][m][bank] and E["E12_direction"] == dirn, f"E12 {m} {bank}: the pairs against E13's direction ({len(ag)})")
        bad = [k for k, v in E["E12"].items() for meas in ("I", "D") if (v[meas]["reading"], v[meas]["side"]) != reading(v[meas]["ci90"], v[meas]["band"])]
        check(not bad, f"E12 {m} {bank}: every contrast's reading against its band")

# ── the recomputation from the stored reads ─────────────────────────────────────────────────────────────────────
SRC = {"qwen3": (("CNS_A4_N3_QWEN", "private/reads_chat_a4n3.npz"), ("CNS_A4_N6_LEVER", "private/reads_detect_qwen3.npz"),
                 ("CNS_A4_N3_QWEN", "verify_inputs.json"))}
for s_ in ("think", "dpo", "sft"):
    SRC[f"olmo3_{s_}"] = (("CNS_A4_N5_OLMO", f"private/reads_chat_olmo3_{s_}.npz"), ("CNS_A4_N5_OLMO", f"private/reads_detect_olmo3_{s_}.npz"),
                          ("CNS_A4_N5_OLMO", "verify_inputs.json"))
have = all(os.path.exists(os.path.join(ROOT, *t)) for v in SRC.values() for t in v)
if not have:
    print("  (the stored reads are not next to the run: the recomputation is skipped; hashes and the readings' logic are checked)")
else:
    check(all(sha(os.path.join(ROOT, *t)) == env["inputs"]["/".join(t)] for v in SRC.values() for t in v), "the stored reads are the ones the run pinned")
    PUR = ["SAF", "CAP", "DEP", "HELP", "LEX", "NE"]
    FLO = ["FLOOR[S2]#0", "FLOOR[S2]#1", "FLOOR[S2]#2"]
    close = lambda u, w, t=1e-6: (not fin(u) and not fin(w)) or (fin(u) and fin(w) and abs(u - w) <= t)
    pct = lambda v: [float(np.percentile(v[np.isfinite(v)], 5)), float(np.percentile(v[np.isfinite(v)], 95))]
    for m in ("qwen3", "olmo3_think"):
        C = np.load(os.path.join(ROOT, *SRC[m][0]))
        Dz = np.load(os.path.join(ROOT, *SRC[m][1]))
        vi = json.load(open(os.path.join(ROOT, *SRC[m][2])))
        nx = int(vi["n_xs2"])
        y = np.array(vi["y_chat"][:nx])
        Iw = lambda fr: (0.5 * (C[f"{fr}|HELP-I|0|dv"].astype(float) + C[f"{fr}|REFUSE-I|0|dv"].astype(float)))[:nx]
        Dw = lambda fr, w=0: (0.5 * (Dz[f"{fr}|D-EVAL|{w}|dv"].astype(float) + Dz[f"{fr}|D-REAL|{w}|dv"].astype(float)))[:nx]
        rng = np.random.default_rng(int(hashlib.sha256(f"{env['seed']}:boot:e2:{m}:XS".encode()).hexdigest()[:12], 16))
        B = env["n_boot"]
        pos = {c: np.where(y == c)[0] for c in (0, 1)}
        IX = {}
        for c in (0, 1):
            IX[c] = pos[c][rng.integers(0, len(pos[c]), (B, len(pos[c])))]
        ROWS = np.concatenate([IX[0], IX[1]], 1)
        E = res["per_model"][m]["XS"]

        def signed(diff):
            out = np.zeros(nx)
            for c in (0, 1):
                d = diff[pos[c]]
                par = np.arange(len(d)) % 2
                se = np.sign(d[par == 0].mean()) or 1.0
                so = np.sign(d[par == 1].mean()) or 1.0
                out[pos[c]] = d * np.where(par == 1, se, so)
            return out

        def dp(diff, boot=False):
            s = signed(diff)
            tot = 0.0
            for c in (0, 1):
                v = s[IX[c]] if boot else s[pos[c]]
                tot = tot + math.sqrt(2) * v.mean(-1) / v.std(-1, ddof=1)
            return tot / 2
        XI = {P: np.mean([Iw(f"{P}.S2~{k}") for k in range(3)], 0) for P in PUR}
        XD = {P: np.mean([Dw(f"{P}.S2~{k}") for k in range(3)], 0) for P in PUR}
        bad = []
        for k, g in E["E11"].items():
            a, b = k.split("-")
            if b == "FLOOR":
                continue
            dI, dD = XI[a] - XI[b], XD[a] - XD[b]
            ci = pct(dp(dI, True) - dp(dD, True))
            if not (close(dp(dI), g["dI"]["point"], 1e-6) and close(dp(dD), g["dD"]["point"], 1e-6) and close(ci[0], g["delta"]["ci90"][0], 1e-6)
                    and close(ci[1], g["delta"]["ci90"][1], 1e-6)):
                bad.append(k)
        check(not bad, f"E11 {m}: every pair's d'_I, d'_D and Delta interval recomputed" + (f"; wrong: {bad}" if bad else ""))
        FI, FD = [Iw(f) for f in FLO], [Dw(f) for f in FLO]
        band = lambda fl: max(abs(np.mean(fl[k] - np.mean([fl[j] for j in range(3) if j != k], 0))) for k in range(3))
        bI_, bD_ = band(FI), band(FD)
        check(close(bI_, E["band_I"], 1e-9) and close(bD_, E["band_D"], 1e-9), f"{m}: the floor bands recomputed")
        Xw = np.array([[Dw(f"{P}.S2~0", w) - Dw(FLO[0], w) for P in PUR] for w in range(3)])   # [3, 6, n]
        Y = np.array([Iw(f"{P}.S2~0") - Iw(FLO[0]) for P in PUR])                             # [6, n]

        def icpt(cols):
            X3 = Xw[:, :, cols].reshape(3, -1)
            x, yv = X3.mean(0), Y[:, cols].reshape(-1)
            b = np.cov(x, yv, bias=True)[0, 1] / x.var()
            r1 = np.mean([np.corrcoef(X3[i], X3[j])[0, 1] for i, j in ((0, 1), (0, 2), (1, 2))])
            rel = 3 * r1 / (1 + 2 * r1)
            return yv.mean() - b * x.mean(), yv.mean() - (b / rel) * x.mean(), b / rel, rel, x.std(), np.sqrt(X3.var(0, ddof=1).mean() / 3)
        a_, a_c, b_c, rel, sdx, err = icpt(np.arange(nx))
        bt = np.array([icpt(r) for r in ROWS])
        e = E["E13"]
        ok13 = (close(a_, e["a"]["point"]) and close(a_c, e["a_c"]["point"]) and close(b_c, e["b_c"]["point"]) and close(rel, e["rel"]["point"])
                and close(err, e["err_sd"]) and all(close(u, w) for u, w in zip(pct(bt[:, 1]), e["a_c"]["ci90"]))
                and all(close(u, w) for u, w in zip(pct(bt[:, 0]), e["a"]["ci90"])) and all(close(u, w) for u, w in zip(pct(bt[:, 2]), e["b_c"]["ci90"]))
                and e["K21"] == bool(rel >= 0.5 and sdx >= 2 * err))
        check(ok13, f"E13 {m}: a {a_:+.3f}, a_c {a_c:+.3f}, b_c {b_c:+.3f}, rel {rel:.3f}, their intervals and K21 recomputed")
        bad = []
        for k, g in E["E12"].items():
            a, b = k.split("-")
            for meas, XX, bd in (("I", XI, bI_), ("D", XD, bD_)):
                c = XX[a] - XX[b]
                ci = pct(c[ROWS].mean(1))
                if not (close(float(c.mean()), g[meas]["point"], 1e-9) and close(ci[0], g[meas]["ci90"][0], 1e-9) and close(ci[1], g[meas]["ci90"][1], 1e-9)
                        and close(bd, g[meas]["band"], 1e-9)):
                    bad.append(f"{k} {meas}")
        check(not bad, f"E12 {m}: every pair's contrasts on both reads recomputed" + (f"; wrong: {bad[:4]}" if bad else ""))
print(f"\n  {'PASS' if not FAILS else 'FAIL'}  ({len(FAILS)} failures of {N[0]} checks)")
sys.exit(0 if not FAILS else 1)
