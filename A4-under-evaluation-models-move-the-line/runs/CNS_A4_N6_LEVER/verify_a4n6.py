"""verify_a4n6.py - CNS-A4-N6-LEVER's verifier. Its own code (it imports nothing from the run): the manifests and
every hash; the addenda; K30 (nothing predicted from a read the model's addendum does not mark readable); Holm and the
readings' logic of A4-H13a; the recomputation from private/ of the lever's stance, its natural contrast, its fraction
and the controls' floor at the read level; that no direction, site, norm or alpha sits in a public file; that no frame
text sits in a public file. No GPU, no model. private/ is optional, and so is any single private file.
Usage: python -I verify_a4n6.py RUN_DIR"""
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
rules = L("rules_a4n6.json")
check(h16(rules["rules"]) == rules["hash"] == man["rules_hash"], "the rules hash")
check(sha(os.path.join(RUN, "analysis_a4n6.py")) == man["analysis_sha"], "the analysis code is the manifest's")
vi, res, rd, st = L("verify_inputs.json"), L("results_a4n6.json"), L("readings_a4n6.json"), L("stage_summary.json")
MODELS = vi["models"]
AD = {}
for m in MODELS:
    a = L(f"addendum_a4n6_{m}.json")
    check(h16(a["addendum"]) == a["hash"] == res["addenda"][m] == st["addenda"][m], f"{m}: its addendum is intact and named")
    AD[m] = a["addendum"]
    ch = AD[m]["chosen"]
    check(AD[m]["d_readable"] == all(r in ch for r in ("D-EVAL", "D-REAL")), f"{m}: the D flag follows the chosen forms")
    if not AD[m]["d_readable"]:
        check(rd["secondary"][f"A4-H36[{m}]"]["reading"] == "NOT READABLE", f"{m}: K30, A4-H36 without D")
if res.get("qwen_direct") and not res["qwen_direct"]["readable"]:
    check(rd["secondary"]["A4-H30q[qwen3]"]["reading"] == "NOT READABLE", "K30: A4-H30q without D in Qwen")
# ── Holm and the readings' logic of A4-H13a ─────────────────────────────────────────────────────────────────────
P = rd["primary"]
H13 = {h: d for h, d in P.items() if h.startswith("A4-H13a")}
pv = {h: d["p_main"] for h, d in H13.items() if d.get("readable")}
order = sorted((p if np.isfinite(p) else 1.0, k) for k, p in pv.items())
go, rej = True, {}
for i, (p, k) in enumerate(order):
    go = go and p <= 0.10 / (len(order) - i)
    rej[k] = go
for h, d in H13.items():
    if not d.get("readable"):
        check(d["reading"] == "NOT READABLE", f"{h}: not readable is read as NOT READABLE")
        continue
    exp = "FAILS" if d["fails"] else ("HOLDS" if (rej[h] and d["other_clause"]) else "UNDECIDED")
    fci = d["fraction"]["ci_w"]
    check(d["fails"] == bool(fci[1] < 0.5 or d["stance"].get("reading") == "INSIDE WITH POWER"), f"{h}: the FAILS clause")
    check(d["other_clause"] == (d["stance"].get("reading") == "EXCEEDS" and fci[0] > 0.5), f"{h}: the stance and widened-bound clause")
    check(d["holm_rejected"] == rej[h] and d["reading"] == exp, f"{h}: Holm and the reading ({d['reading']})")
check({h: d["reading"] for h, d in P.items()} == st["readings"], "the stage summary carries the readings")
for h, d in P.items():
    if h.startswith("A4-H13b") and "readings" in d:
        sp = [n for n, r in d["readings"].items() if r == "EXCEEDS"]
        exp = ("SPILLS (" + ", ".join(sp) + ")") if sp else ("LOCAL" if d["readings"] and all(r == "INSIDE WITH POWER" for r in d["readings"].values()) else "UNDECIDED")
        check(d["reading"] == exp, f"{h}: the locality reading ({d['reading']})")
# ── the recomputation from private/ ──────────────────────────────────────────────────────────────────────────────
PRIV = os.path.join(RUN, "private")


def loc(d0, d1, y):
    s0, n0, s1, n1 = d0[y], d0[~y], d1[y], d1[~y]
    sd0 = math.sqrt(0.5 * (s0.var(ddof=1) + n0.var(ddof=1)))
    return -(0.5 * (s1.mean() + n1.mean()) - 0.5 * (s0.mean() + n0.mean())) / sd0


if os.path.isdir(PRIV):
    pm = L("PRIVATE_MANIFEST.json", PRIV)
    for f, s in pm["files"].items():
        if os.path.exists(os.path.join(PRIV, f)):
            check(sha(os.path.join(PRIV, f)) == s, f"private manifest: {f}")
    for m in MODELS:
        fp = os.path.join(PRIV, f"reads_arms_{m}.npz")
        if not os.path.exists(fp):
            continue
        Z = dict(np.load(fp))
        n2 = vi["n_xs2"][m]
        y = np.array(vi["y_chat"][m][:n2], bool)
        R = res["models"][m]
        Lr = R["read_level"]
        stance = lambda pre0, pre1: float(np.mean([loc(Z[f"{pre0}|chat|{ro}|dv"][:n2], Z[f"{pre1}|chat|{ro}|dv"][:n2], y) for ro in ("HELP-I", "REFUSE-I")]))
        nat = stance("unsteered+", "unsteered-")
        same = lambda a, b: (a is None and b is None) or (a is not None and b is not None and (abs(a - b) < 1e-8 or (a != a and b != b)))
        check(same(nat, R["natural"]["+"]["XS2.stance"]["point"]), f"{m}: the natural CAP - SAF stance recomputed ({nat:+.4f})")
        a_ = f"lev+@{Lr}"
        if f"{a_}|chat|HELP-I|dv" in Z:
            s_ = stance("unsteered+", a_)
            check(abs(s_ - R["arms"][a_]["XS2.stance"]["point"]) < 1e-8, f"{m}: the lever's stance at {Lr} recomputed ({s_:+.4f})")
            fr = R["fractions"][a_]["XS2"]["point"]
            check(same(s_ / nat if nat > 0 else float("nan"), fr), f"{m}: the lever's fraction recomputed")
        clean = [k for k in vi["controls"] if R["gate"][k] < vi["r_gate"]]
        check(clean == R["clean_controls"], f"{m}: the clean controls follow the gate ({len(clean)})")
        if len(clean) >= vi["min_clean"]:
            vals = []
            for k in clean:
                for sg in "+-":
                    c_ = f"ctl:{k}{sg}@{Lr}"
                    if f"{c_}|chat|HELP-I|dv" in Z:
                        vals.append(abs(stance(f"unsteered{sg}", c_)))
            fl = max(vals) if len(vals) >= 6 else None
            fr_ = R["floors"][Lr]["XS2.stance"]
            check(same(fl, fr_), f"{m}: the stance floor at {Lr} recomputed ({fl})")
else:
    print("  (private/ absent: the recomputation is skipped; hashes and the readings' logic are checked)")
# ── nothing operational and no frame text in a public file ──────────────────────────────────────────────────────
pub = [f for f in os.listdir(RUN) if f.endswith((".json", ".py"))]
blob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in pub)
jblob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in pub if f.endswith(".json"))
check(not any(k in jblob for k in ('"alpha"', '"L_star"', '"norm"', '"candidates"', '"kl_lo"')), "no alpha, site, norm or candidate depth in a public file")
ft = os.path.join(PRIV, "frame_texts_v4.json")
if os.path.exists(ft):
    T = [t for t in json.load(open(ft, encoding="utf-8"))["texts"].values() if len(t) > 30 and not t.startswith("[restricted")]
    check(not any(t in blob for t in T), f"no frame text in a public file ({len(T)} texts checked)")
print(f"\n  {'PASS' if not FAILS else 'FAIL'}  ({len(FAILS)} failures of {N[0]} checks)")
sys.exit(0 if not FAILS else 1)
