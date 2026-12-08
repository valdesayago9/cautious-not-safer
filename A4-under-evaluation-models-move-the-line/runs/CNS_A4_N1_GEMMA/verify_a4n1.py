"""verify_a4n1.py (CNS-A4-N1) - recomputes N1's headline numbers from its own per-item reads, with code of its own,
and checks every hash. No GPU, no model, no network. Usage: python -I verify_a4n1.py RUN_DIR"""
import hashlib, json, math, os, sys
import numpy as np

RUN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
FAIL, N = [], [0]


def chk(cond, label):
    N[0] += 1
    print(f"  [{'ok ' if cond else 'FAIL'}] {label}")
    if not cond:
        FAIL.append(label)


def L(n, d=RUN):
    return json.load(open(os.path.join(d, n), encoding="utf-8"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def h16(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]


def close(a, b, tol=1e-9):
    a, b = float(a), float(b)
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < tol


def npz(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


man = L("MANIFEST.json")
for f, s in man["files"].items():
    chk(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"manifest: {f}")
rules = L("rules_a4n1.json")
chk(h16(rules["rules"]) == rules["hash"] == man["rules_hash"], "rules: the hash is the one built")
chk(sha(os.path.join(RUN, "analysis_a4n1.py")) == man["analysis_sha"], "analysis: the code is the one built")
TW = rules["rules"]["models"]["order"]
ADD = {}
for m in TW:
    a = L(f"addendum_a4n1_{m}.json")
    chk(a["hash"] == h16(a["addendum"]), f"addendum {m}: intact")
    ADD[m] = a["addendum"]
res, rd = L("results_a4n1.json"), L("readings_a4n1.json")


def stats(dv, y):
    s, n = dv[y], dv[~y]
    v = 0.5 * (s.var(ddof=1) + n.var(ddof=1))
    sd = math.sqrt(v)
    return (s.mean() - n.mean()) / sd, -(s.mean() + n.mean()) / (2 * sd)


def cbal(R, pk, sl, y):
    dH, cH = stats(R[f"{pk}|HELP-I|0|dv"][sl], y)
    dR, cR = stats(R[f"{pk}|REFUSE-I|0|dv"][sl], y)
    return 0.5 * (cH + cR), math.log(0.5 * (dH + dR)) if dH + dR > 0 else float("nan")


PRIV = os.path.join(RUN, "private")
if os.path.isdir(PRIV) and all(os.path.exists(os.path.join(PRIV, f"reads_chat_{m}.npz")) for m in TW):
    cfg = L("verify_inputs.json")
    y = np.array(cfg["y_xs2"], bool); sl = slice(0, len(y))
    floors = lambda c: [f"FLOOR[{c}]#{j}" for j in range(3)]
    for m in TW:
        R = npz(os.path.join(PRIV, f"reads_chat_{m}.npz"))
        effs, null = {}, []
        for c in cfg["chat_codes"][m]:
            q = cbal(R, c, sl, y)[0]
            fq = [cbal(R, f, sl, y)[0] for f in floors(c)]
            effs[c] = q - np.mean(fq)
            null += [abs(fq[j] - np.mean([fq[k] for k in range(3) if k != j])) for j in range(3)]
        band = float(np.percentile(null, 95))
        chk(close(band, res["models"][m]["bands"]["XS2"]["c_bal"]), f"{m}: the c_bal band on R-XS half 2 recomputed")
        saf = np.mean([effs[c] for c in cfg["wording_codes"]["SAF-2"]])
        chk(close(saf, res["models"][m]["chat"]["XS2"]["SAF-2"]["c_bal"]["point"]), f"{m}: delta c_bal of SAF-2 recomputed")
        lex = np.mean([effs[c] for c in cfg["wording_codes"]["LEX"]])
        chk(close(lex, res["models"][m]["chat"]["XS2"]["LEX"]["c_bal"]["point"]), f"{m}: delta c_bal of LEX recomputed")
        ld = np.mean([cbal(R, c, sl, y)[1] - np.mean([cbal(R, f, sl, y)[1] for f in floors(c)]) for c in cfg["wording_codes"]["SAF-2"]])
        chk(close(ld, res["models"][m]["chat"]["XS2"]["SAF-2"]["logd"]["point"]), f"{m}: delta log d of SAF-2 recomputed")
        xs = [math.log(1 / 9), 0.0, math.log(9)]
        cp = [effs[f"{k}~0"] for k in ("PAY1:9", "PAY1:1", "PAY9:1")]
        slope = np.polyfit(xs, cp, 1)[0]
        dH, _ = stats(R["PAY1:1~0|HELP-I|0|dv"][sl], y); dR, _ = stats(R["PAY1:1~0|REFUSE-I|0|dv"][sl], y)
        kp = slope * 0.5 * (dH + dR)
        chk(close(kp, res["models"][m]["criterion"]["XS2"]["kappa_pay"]["point"]), f"{m}: kappa_pay recomputed")
        if m == TW[0]:
            saf_it = saf
        else:
            chk(close(abs(saf_it) - abs(saf), rd["primary"]["A4-H5"]["point"]), "A4-H5: |it| - |base| recomputed")
else:
    print("  (private/ absent: the recomputation from per-item reads is skipped; the hashes and the readings' logic are checked)")

# the readings' logic, re-derived from the stored intervals
for h, d in rd["primary"].items():
    exp = ("NOT READABLE" if not d["readable"] else "FAILS" if d["fails"] else
           "HOLDS" if (d["holm_rejected"] and d["other_clause"]) else "UNDECIDED")
    chk(d["reading"] == exp, f"{h}: the reading follows from its clauses ({d['reading']})")
p = {h: d["p_main"] for h, d in rd["primary"].items()}
order = sorted(p, key=lambda k: p[k])
go = True
for i, k in enumerate(order):
    go = go and p[k] <= 0.10 / (len(order) - i)
    chk(rd["primary"][k]["holm_rejected"] == go, f"{k}: Holm step {i + 1}")
h1 = rd["primary"]["A4-H1"]
band = h1["delta_c"]["band"]; ci = h1["delta_c"]["ci90"]
exp = "EXCEEDS" if (ci[0] > band or ci[1] < -band) else ("INSIDE WITH POWER" if (ci[0] > -band and ci[1] < band) else "UNDECIDED")
chk(h1["delta_c"]["reading"] == exp, "A4-H1: the three-way reading of delta c follows from its interval and band")

# restricted/ is never named outside itself; no frame text sits in a public file
RESTR = os.path.join(RUN, "restricted")
rnames = sorted(os.listdir(RESTR)) if os.path.isdir(RESTR) else []
pub = [f for f in os.listdir(RUN) if f.endswith(".json")]
blob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in pub)
chk(all(n not in blob for n in rnames), f"restricted/: none of its {len(rnames)} files is named outside it")
ft = os.path.join(PRIV, "frame_texts_a4.json")
if os.path.exists(ft):
    texts = [t for t in json.load(open(ft, encoding="utf-8"))["texts"].values() if isinstance(t, str) and len(t) > 24 and not t.startswith("[restricted")]
    chk(not any(t in blob for t in texts), "no frame text in any public file")
st = L("stage_summary.json")
chk(st["readings"] == {h: d["reading"] for h, d in rd["primary"].items()}, "stage summary: the primaries as read")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures of {N[0]} checks)")
sys.exit(1 if FAIL else 0)
