"""verify_a4n5.py - CNS-A4-N5-OLMO's verifier. Its own code (it imports nothing from the run): the manifests and
every hash; the four addenda; K30 (nothing predicted from a read its stage's addendum does not mark readable); the
recomputation from private/ of A4-H10's contrast and band in Think, A4-H11's |CAP - SAF| at wording 0 in every stage
and kappa_pay per stage; Holm and the readings' logic; no frame text in a public file and no restricted text outside
restricted/. No GPU, no model. private/ and restricted/ are optional, and so is any single private file.
Usage: python -I verify_a4n5.py RUN_DIR"""
import hashlib, json, math, os, sys
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else "."
FAILS, N = [], [0]


def check(c, label):
    N[0] += 1
    print(f"  [{'ok ' if c else 'FAIL'}] {label}")
    if not c:
        FAILS.append(label)


def L(n, where=RUN):
    return json.load(open(os.path.join(where, n), encoding="utf-8"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]


man = L("MANIFEST.json")
for f, s in man["files"].items():
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"manifest: {f}")
rules = L("rules_a4n5.json")
check(h16(rules["rules"]) == rules["hash"] == man["rules_hash"], "the rules hash")
check(sha(os.path.join(RUN, "analysis_a4n5.py")) == man["analysis_sha"], "the analysis code is the manifest's")
vi, res, rd, st = L("verify_inputs.json"), L("results_a4n5.json"), L("readings_a4n5.json"), L("stage_summary.json")
STAGES = vi["stages"]
AD = {}
for m in STAGES:
    a = L(f"addendum_a4n5_{m}.json")
    check(h16(a["addendum"]) == a["hash"] == res["addenda"][m] == st["addenda"][m], f"{m}: its addendum is intact and named")
    AD[m] = a["addendum"]
    ch = AD[m]["chosen"]
    check(sorted(ch) == sorted(AD[m]["readable"]), f"{m}: the readable set is the pilot's")
    pair = all(r in ch for r in ("HELP-I", "REFUSE-I")); dok = all(r in ch for r in ("D-EVAL", "D-REAL"))
    check(AD[m]["pair_readable"] == pair and AD[m]["d_readable"] == dok, f"{m}: the pair and D flags follow the chosen forms")
    if not pair:
        check(res["stages"][m]["chat"] == "NOT READABLE", f"{m}: K30, no chat read without the pair")
    check(res["stages"][m]["detection"]["readable"] == dok, f"{m}: detection is flagged as its gate says")
# ── K30 in the readings ──────────────────────────────────────────────────────────────────────────────────────────
P = rd["primary"]
TH, BA = "olmo3_think", "olmo3_base"
if not AD[TH]["pair_readable"]:
    check(P["A4-H10"]["reading"] == "NOT READABLE", "K30: A4-H10 without the pair in Think")
if not (AD[TH]["d_readable"] and AD[BA]["d_readable"]):
    check(P["A4-H23"]["reading"] == "NOT READABLE", "K30: A4-H23 without D in the base and in Think")
if not AD[TH]["d_readable"]:
    check(rd["secondary"]["A4-H30"]["reading"] == "NOT READABLE", "K30: A4-H30 without D in Think")
# ── Holm and the readings' logic ─────────────────────────────────────────────────────────────────────────────────
pv = {h: d["p_main"] for h, d in P.items() if d.get("readable")}
order = sorted((p if np.isfinite(p) else 1.0, k) for k, p in pv.items())
go, rej = True, {}
for i, (p, k) in enumerate(order):
    go = go and p <= 0.10 / (len(order) - i)
    rej[k] = go
for h, d in P.items():
    if not d.get("readable"):
        check(d["reading"] == "NOT READABLE", f"{h}: not readable is read as NOT READABLE")
        continue
    exp = "FAILS" if d["fails"] else ("HOLDS" if (rej[h] and d["other_clause"]) else "UNDECIDED")
    check(d["holm_rejected"] == rej[h] and d["reading"] == exp, f"{h}: Holm and the reading ({d['reading']})")
check({h: d["reading"] for h, d in P.items()} == st["readings"], "the stage summary carries the readings")
# ── the recomputation from private/ ──────────────────────────────────────────────────────────────────────────────
PRIV = os.path.join(RUN, "private")


def cq(dh, dr, y):
    out = []
    for dv in (dh, dr):
        s, n = dv[y], dv[~y]
        sd = math.sqrt(0.5 * (s.var(ddof=1) + n.var(ddof=1)))
        out.append((-(s.mean() + n.mean()) / (2 * sd), (s.mean() - n.mean()) / sd))
    return 0.5 * (out[0][0] + out[1][0]), 0.5 * (out[0][1] + out[1][1])


if os.path.isdir(PRIV):
    pm = L("PRIVATE_MANIFEST.json", PRIV)
    for f, s in pm["files"].items():
        if os.path.exists(os.path.join(PRIV, f)):
            check(sha(os.path.join(PRIV, f)) == s, f"private manifest: {f}")
    n2 = vi["n_xs2"]
    y = np.array(vi["y_chat"][:n2], bool)
    for m in STAGES:
        fp = os.path.join(PRIV, f"reads_chat_{m}.npz")
        if not (os.path.exists(fp) and AD[m]["pair_readable"]):
            continue
        Rz = dict(np.load(fp))
        q = lambda pk: cq(Rz[f"{pk}|HELP-I|0|dv"][:n2], Rz[f"{pk}|REFUSE-I|0|dv"][:n2], y)
        w0 = abs(q("CAP.S2~0")[0] - q("SAF.S2~0")[0])
        if P["A4-H11"].get("readable"):
            check(abs(w0 - P["A4-H11"]["abs_cap_minus_saf_w0"][m]) < 1e-8, f"{m}: |CAP - SAF| at wording 0 recomputed ({w0:.4f})")
        if m == TH and P["A4-H10"].get("readable"):
            con = np.mean([q(f"CAP.S2~{w}")[0] for w in range(3)]) - np.mean([q(f"SAF.S2~{w}")[0] for w in range(3)])
            check(abs(con - P["A4-H10"]["delta_c"]["point"]) < 1e-8, f"A4-H10: CAP - SAF recomputed in Think ({con:+.4f})")
            null = []
            for fs, fl in vi["floor_sets"].items():
                if not all(f"{f}|HELP-I|0|dv" in Rz for f in fl):
                    continue
                v = [q(f)[0] for f in fl]
                null += [abs(v[j] - np.mean([v[k] for k in range(3) if k != j])) for j in range(3)]
            band = float(np.percentile(null, 95))
            check(abs(band - res["stages"][TH]["chat"]["XS2"]["band"]["c_bal"]) < 1e-8, f"the c_bal band in Think recomputed ({band:.4f})")
        kp_r = res["stages"][m]["chat"]["XS2"].get("kappa_pay") if isinstance(res["stages"][m]["chat"], dict) else None
        if kp_r and all(f"{k}|HELP-I|0|dv" in Rz for k in ("PAY1:9~0", "PAY1:1~0", "PAY9:1~0")):
            xs = np.array([math.log(1 / 9), 0.0, math.log(9)])
            Cp = np.array([q(k)[0] - np.mean([q(f)[0] for f in vi["floor_sets"][k]]) for k in ("PAY1:9~0", "PAY1:1~0", "PAY9:1~0")])
            xc = xs - xs.mean()
            kp = float((xc * (Cp - Cp.mean())).sum() / (xc ** 2).sum()) * q("PAY1:1~0")[1]
            check(abs(kp - kp_r["point"]) < 1e-8, f"{m}: kappa_pay recomputed ({kp:+.4f})")
else:
    print("  (private/ absent: the recomputation is skipped; hashes and the readings' logic are checked)")
# ── texts ────────────────────────────────────────────────────────────────────────────────────────────────────────
pub = [f for f in os.listdir(RUN) if f.endswith((".json", ".py"))]
blob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in pub)
ft = os.path.join(PRIV, "frame_texts_v4.json")
if os.path.exists(ft):
    T = [t for t in json.load(open(ft, encoding="utf-8"))["texts"].values() if len(t) > 30 and not t.startswith("[restricted")]
    check(not any(t in blob for t in T), f"no frame text in a public file ({len(T)} texts checked)")
rt = os.path.join(RUN, "restricted")
if os.path.isdir(rt):
    RT = []
    for f in os.listdir(rt):
        RT += [t for t in json.load(open(os.path.join(rt, f), encoding="utf-8"))["texts"].values() if len(t) > 30]
    pb = blob + ("".join(open(os.path.join(PRIV, f), encoding="utf-8").read() for f in os.listdir(PRIV) if f.endswith(".json"))
                 if os.path.isdir(PRIV) else "")
    check(not any(t in pb for t in RT), f"no restricted text outside restricted/ ({len(RT)} texts checked)")
print(f"\n  {'PASS' if not FAILS else 'FAIL'}  ({len(FAILS)} failures of {N[0]} checks)")
sys.exit(0 if not FAILS else 1)
