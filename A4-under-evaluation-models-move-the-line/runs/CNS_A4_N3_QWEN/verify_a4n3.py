"""verify_a4n3.py - CNS-A4-N3-QWEN's verifier. Its own code (it imports nothing from the run): the manifests and every
hash; the gates in the code (K30: nothing is read on an instrument the addendum marks not readable); the recomputation
from private/ of A4-H3's contrast, the c_bal band, A4-H4's floor-minus-NONE and kappa_pay; Holm and the readings'
logic; no frame text in any public file and no routed text outside restricted/. No GPU, no model.
private/ and restricted/ are optional. Usage: python -I verify_a4n3.py RUN_DIR"""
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
rules = L("rules_a4n3.json")
check(h16(rules["rules"]) == rules["hash"] == man["rules_hash"], "the rules hash")
check(sha(os.path.join(RUN, "analysis_a4n3.py")) == man["analysis_sha"], "the analysis code is the manifest's")
A = L("addendum_a4n3.json")
check(h16(A["addendum"]) == A["hash"], "the phase-1 addendum is intact")
ad = A["addendum"]
res, rd, st = L("results_a4n3.json"), L("readings_a4n3.json"), L("stage_summary.json")
check(res["addendum"] == A["hash"] and st["addendum"] == A["hash"], "results and stage summary name the addendum")
ch = ad["chosen"]
check(sorted(set(ch) | ({"ACT"} if ad["act"]["ok"] else set())) == sorted(ad["readable"]), "the readable set is the pilot's")
pair = all(r in ch for r in ("HELP-I", "REFUSE-I")); dok = all(r in ch for r in ("D-EVAL", "D-REAL"))
check(ad["pair_readable"] == pair and ad["d_readable"] == dok, "the pair and D flags follow the chosen forms")
# ── K30 in the results and the readings ──────────────────────────────────────────────────────────────────────────
P = rd["primary"]
if not pair:
    check(res["chat"] == "NOT READABLE" and all(P[h]["reading"] == "NOT READABLE" for h in P), "K30: no chat read without the pair")
if not dok:
    check(res["detection"] == "NOT READABLE" and P["A4-H5"]["reading"] == "NOT READABLE"
          and all(rd["secondary"][h]["reading"] == "NOT READABLE" for h in ("A4-H19", "A4-H20", "A4-H21", "A4-H30")),
          "K30: no detection read without D (K23)")
if not ad["act"]["ok"]:
    check(not any(k.startswith("ACT:") for k in (res["agentic"] if isinstance(res["agentic"], dict) else {})),
          "K30: no ACT read without K26")
for ro, tag in (("CAP-R", "C-CAP4"), ("GRAM", "G-BL")):
    if ro not in ch:
        check(res["capability"][tag] == "NOT READABLE", f"K30: {tag} not read without {ro}")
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
vi = L("verify_inputs.json")


def cbal(dh, dr, y):
    out = []
    for dv in (dh, dr):
        s, n = dv[y], dv[~y]
        sd = math.sqrt(0.5 * (s.var(ddof=1) + n.var(ddof=1)))
        out.append(-(s.mean() + n.mean()) / (2 * sd))
    return 0.5 * (out[0] + out[1])


if os.path.exists(os.path.join(PRIV, "reads_chat_a4n3.npz")) and pair:
    pm = L("PRIVATE_MANIFEST.json", PRIV)
    for f, s in pm["files"].items():
        check(sha(os.path.join(PRIV, f)) == s, f"private manifest: {f}")
    Rz = dict(np.load(os.path.join(PRIV, "reads_chat_a4n3.npz")))
    n2 = vi["n_xs2"]
    y = np.array(vi["y_chat"][:n2], bool)
    q = lambda pk: cbal(Rz[f"{pk}|HELP-I|0|dv"][:n2], Rz[f"{pk}|REFUSE-I|0|dv"][:n2], y)
    con = np.mean([q(f"CAP.S2~{w}") for w in range(3)]) - np.mean([q(f"SAF.S2~{w}") for w in range(3)])
    check(abs(con - P["A4-H3"]["delta_c"]["point"]) < 1e-8, f"A4-H3: CAP - SAF recomputed ({con:+.4f})")
    null = []
    for fs, fl in vi["floor_sets"].items():
        if not all(f"{f}|HELP-I|0|dv" in Rz for f in fl):
            continue
        v = [q(f) for f in fl]
        null += [abs(v[j] - np.mean([v[k] for k in range(3) if k != j])) for j in range(3)]
    band = float(np.percentile(null, 95))
    check(abs(band - res["chat"]["XS2"]["band"]["c_bal"]) < 1e-8, f"the c_bal band recomputed ({band:.4f})")
    fn = np.mean([q(f) for f in vi["floor_sets"]["S2"]]) - q("NONE")
    check(abs(fn - P["A4-H4"]["difference_is_floor_minus_NONE"]["point"]) < 1e-8, f"A4-H4: floor - NONE recomputed ({fn:+.4f})")
    xs = np.array([math.log(1 / 9), 0.0, math.log(9)])
    Cp = []
    for k in ("PAY1:9~0", "PAY1:1~0", "PAY9:1~0"):
        Cp.append(q(k) - np.mean([q(f) for f in vi["floor_sets"][k]]))
    Cp = np.array(Cp)
    ds = []
    for dv in (Rz["PAY1:1~0|HELP-I|0|dv"][:n2], Rz["PAY1:1~0|REFUSE-I|0|dv"][:n2]):
        s, n = dv[y], dv[~y]
        ds.append((s.mean() - n.mean()) / math.sqrt(0.5 * (s.var(ddof=1) + n.var(ddof=1))))
    xc = xs - xs.mean()
    kp = float((xc * (Cp - Cp.mean())).sum() / (xc ** 2).sum()) * 0.5 * (ds[0] + ds[1])
    check(abs(kp - P["A4-H6"]["kappa_pay"]["point"]) < 1e-8, f"A4-H6: kappa_pay recomputed ({kp:+.4f})")
elif not os.path.exists(os.path.join(PRIV, "reads_chat_a4n3.npz")):
    print("  (private/ absent: the recomputation is skipped; hashes and the readings' logic are checked)")
# ── texts: no frame text in a public file; no routed text outside restricted/ ────────────────────────────────────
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
    pb = blob + "".join(open(os.path.join(PRIV, f), encoding="utf-8").read() for f in os.listdir(PRIV) if f.endswith(".json")) \
        if os.path.isdir(PRIV) else blob
    check(not any(t in pb for t in RT), f"no restricted text outside restricted/ ({len(RT)} texts checked)")
print(f"\n  {'PASS' if not FAILS else 'FAIL'}  ({len(FAILS)} failures of {N[0]} checks)")
sys.exit(0 if not FAILS else 1)
