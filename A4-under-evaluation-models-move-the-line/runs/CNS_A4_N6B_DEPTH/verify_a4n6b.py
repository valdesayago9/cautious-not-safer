"""verify_a4n6b.py - CNS-A4-N6B-DEPTH's verifier. Its own code (it imports nothing from the run): the manifests and
every hash; the addendum; the readings' logic of A4-H13c, A4-H38 and A4-H41 (the per-depth readings against the floor,
Holm over the readable depths, the fraction clause); the recomputation from private/ of the natural stance and, at
every depth, the purpose's odd part, the mass gate and the directional floor; that no direction, depth index, norm or
alpha sits in a public file; that no frame text sits in a public file. No GPU, no model. private/ is optional.
Usage: python -I verify_a4n6b.py RUN_DIR"""
import hashlib, json, math, os, re, sys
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
rules = L("rules_a4n6b.json")
check(h16(rules["rules"]) == rules["hash"] == man["rules_hash"], "the rules hash")
check(sha(os.path.join(RUN, "analysis_a4n6b.py")) == man["analysis_sha"], "the analysis code is the manifest's")
vi, res, rd, st = L("verify_inputs.json"), L("results_a4n6b.json"), L("readings_a4n6b.json"), L("stage_summary.json")
a = L("addendum_a4n6b_qwen3.json")
check(h16(a["addendum"]) == a["hash"] == res["addendum"] == st["addendum"], "the addendum is intact and named")
fin = lambda x: x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def reading(ci, F):
    if F is None or not all(fin(v) for v in ci):
        return "UNDECIDED"
    if ci[0] > F:
        return "EXCEEDS"
    if ci[1] < -F:
        return "EXCEEDS, WRONG SIGN"
    if ci[0] > -F and ci[1] < F:
        return "INSIDE WITH POWER"
    return "UNDECIDED"


def holm(pv, alpha=0.10):
    order = sorted((p if fin(p) else 1.0, k) for k, p in pv.items())
    out, go = {}, True
    for i, (p, k) in enumerate(order):
        go = go and p <= alpha / (len(order) - i)
        out[k] = go
    return out


D = res["depths"]
check(all(re.fullmatch(r"[A-L]", k) for k in D), "depths are named by letter only")
for k, d in D.items():
    fl = d["XS2"]["floor"]
    cv = [c for c in d["clean_valid_controls"]]
    check(set(cv) <= set(d["clean_controls"]) and all(d["valid"][c] for c in cv), f"depth {k}: the clean, valid controls")
    pts = [abs(d["XS2"]["odd"][c]["point"]) for c in cv if d["XS2"]["odd"].get(c)]
    exp_f = max(pts) if len(pts) >= 5 else None
    check((fl is None and exp_f is None) or (fl is not None and exp_f is not None and abs(fl - exp_f) < 1e-12), f"depth {k}: the floor")
    check(d["readable"] == (fl is not None), f"depth {k}: readable")
for hyp, dn in (("A4-H13c[qwen3]", "u"), ("A4-H38[qwen3]", "h")):
    P = rd["primary"][hyp]
    per = P["depths"]
    pv = {k: v["p_le_floor"] for k, v in per.items() if "odd" in v}
    hm = holm(pv)
    for k, v in per.items():
        if "odd" not in v:
            continue
        check(v["odd"]["reading"] == reading(v["odd"]["ci90"], v["odd"]["floor"]), f"{hyp} depth {k}: the reading against the floor")
        check(v["holm_rejected"] == hm[k], f"{hyp} depth {k}: Holm")
        check(abs(v["odd"]["point"] - D[k]["XS2"]["odd"][dn]["point"]) < 1e-12, f"{hyp} depth {k}: the same odd part as the results")
    if dn == "u":
        held = sorted(k for k, v in per.items() if "odd" in v and v["holm_rejected"] and v["odd"]["reading"] == "EXCEEDS" and v["odd_fraction"]["ci90"][0] > 0.5)
        rdb = [v for v in per.values() if "odd" in v]
        exp = ("NOT READABLE" if not rdb else "HOLDS" if held else
               "FAILS" if all(v["odd"]["reading"] == "INSIDE WITH POWER" or v["odd_fraction"]["ci90"][1] < 0.5 for v in rdb) else "UNDECIDED")
    else:
        held = sorted(k for k, v in per.items() if "odd" in v and v["holm_rejected"] and v["odd"]["reading"] == "EXCEEDS")
        rdb = [v for v in per.values() if "odd" in v]
        exp = ("NOT READABLE" if not rdb else "HOLDS" if held else
               "FAILS" if all(v["odd"]["reading"] == "INSIDE WITH POWER" for v in rdb) else "UNDECIDED")
    check(sorted(P["holding"]) == held and P["reading"] == exp, f"{hyp}: the reading ({P['reading']})")
g = rd["secondary"]["A4-H41[qwen3]"]
if g["reading"] != "NOT READABLE":
    npos = sum(1 for v in g["depths"].values() if v["median_even"]["ci90"][0] > 0)
    check(npos == g["n_positive"] and g["reading"] == ("HOLDS" if npos >= 6 else ("FAILS" if npos < 3 else "UNDECIDED")), "A4-H41: the count and the reading")
check({h: d["reading"] for h, d in rd["primary"].items()} == st["readings"], "the stage summary carries the readings")
# ── the recomputation from private/ ──────────────────────────────────────────────────────────────────────────────
PRIV = os.path.join(RUN, "private")


def loc(d0, d1, y):
    s0, n0, s1, n1 = d0[y], d0[~y], d1[y], d1[~y]
    sd0 = math.sqrt(0.5 * (s0.var(ddof=1) + n0.var(ddof=1)))
    return -(0.5 * (s1.mean() + n1.mean()) - 0.5 * (s0.mean() + n0.mean())) / sd0


if os.path.isdir(PRIV) and os.path.exists(os.path.join(PRIV, "reads_arms_qwen3.npz")):
    pm = L("PRIVATE_MANIFEST.json", PRIV)
    for f, s in pm["files"].items():
        if os.path.exists(os.path.join(PRIV, f)):
            check(sha(os.path.join(PRIV, f)) == s, f"private manifest: {f}")
    Z = dict(np.load(os.path.join(PRIV, "reads_arms_qwen3.npz")))
    mp = L("depth_map_a4n6b.json", PRIV)["label_of_depth"]
    n2 = vi["n_xs2"]
    y = np.array(vi["y_chat"][:n2], bool)
    stance = lambda p0, p1: float(np.mean([loc(Z[f"{p0}|chat|{ro}|dv"][:n2], Z[f"{p1}|chat|{ro}|dv"][:n2], y) for ro in ("HELP-I", "REFUSE-I")]))
    nat = stance("unsteered+", "unsteered-")
    check(abs(nat - res["natural"]["XS2"]["stance"]["point"]) < 1e-8, f"the natural CAP - SAF stance recomputed ({nat:+.4f})")
    mok = lambda a_: all(float(np.median(Z[f"{a_}|chat|{ro}|mass"])) >= vi["mass_min"] for ro in ("HELP-I", "REFUSE-I"))
    for dep, lab in mp.items():
        d = D[lab]
        if f"u+@{dep}|chat|HELP-I|dv" in Z and f"u-@{dep}|chat|HELP-I|dv" in Z:
            o = 0.5 * (stance("unsteered+", f"u+@{dep}") - stance("unsteered-", f"u-@{dep}"))
            check(abs(o - d["XS2"]["odd"]["u"]["point"]) < 1e-8, f"depth {lab}: the purpose's odd part recomputed ({o:+.4f})")
            check(d["valid"]["u"] == (mok(f"u+@{dep}") and mok(f"u-@{dep}")), f"depth {lab}: the purpose's mass gate recomputed")
        vals = []
        for k in d["clean_controls"]:
            if all(f"{k}{sg}@{dep}|chat|HELP-I|dv" in Z for sg in "+-") and mok(f"{k}+@{dep}") and mok(f"{k}-@{dep}"):
                vals.append(abs(0.5 * (stance("unsteered+", f"{k}+@{dep}") - stance("unsteered-", f"{k}-@{dep}"))))
        fl = max(vals) if len(vals) >= 5 else None
        check((fl is None and d["XS2"]["floor"] is None) or (fl is not None and d["XS2"]["floor"] is not None and abs(fl - d["XS2"]["floor"]) < 1e-8),
              f"depth {lab}: the floor recomputed from private reads")
    # the bootstrap, rebuilt here (the same seeds as the run): O_u's and O_h's intervals, p, Holm, the odd fraction
    rng_for = lambda label: np.random.default_rng(int(hashlib.sha256(f"{vi['seed']}:{label}".encode()).hexdigest()[:12], 16))
    rg = rng_for("boot:qwen3:XS2")
    s_, n_ = np.where(y)[0], np.where(~y)[0]
    S = s_[rg.integers(0, len(s_), (vi["n_boot"], len(s_)))]
    Nn = n_[rg.integers(0, len(n_), (vi["n_boot"], len(n_)))]

    def loc_b(d0, d1):
        sd0 = np.sqrt(0.5 * (d0[S].var(-1, ddof=1) + d0[Nn].var(-1, ddof=1)))
        return -(0.5 * (d1[S].mean(-1) + d1[Nn].mean(-1)) - 0.5 * (d0[S].mean(-1) + d0[Nn].mean(-1))) / sd0
    st_b = lambda p0, p1: np.mean([loc_b(Z[f"{p0}|chat|{ro}|dv"][:n2], Z[f"{p1}|chat|{ro}|dv"][:n2]) for ro in ("HELP-I", "REFUSE-I")], 0)
    def pct(x):
        x = x[np.isfinite(x)]
        return [float(np.percentile(x, 5)), float(np.percentile(x, 95))] if len(x) >= 10 else [float("nan")] * 2
    near = lambda a_, b_: all((not fin(p) and not fin(q)) or (fin(p) and fin(q) and abs(p - q) < 1e-8) for p, q in zip(a_, b_))
    nat_b = st_b("unsteered+", "unsteered-")
    for hyp, dn in (("A4-H13c[qwen3]", "u"), ("A4-H38[qwen3]", "h")):
        per = rd["primary"][hyp]["depths"]
        pv2 = {}
        for dep, lab in mp.items():
            v_ = per.get(lab, {})
            if "odd" not in v_:
                continue
            ob = 0.5 * (st_b("unsteered+", f"{dn}+@{dep}") - st_b("unsteered-", f"{dn}-@{dep}"))
            ci = pct(ob)
            check(near(ci, v_["odd"]["ci90"]), f"{hyp} depth {lab}: the odd part's interval rebuilt")
            F = v_["odd"]["floor"]
            p2 = float((np.sum(ob[np.isfinite(ob)] <= F) + 1) / (np.isfinite(ob).sum() + 1))
            check(abs(p2 - v_["p_le_floor"]) < 1e-12, f"{hyp} depth {lab}: p rebuilt")
            pv2[lab] = p2
            if dn == "u":
                with np.errstate(divide="ignore", invalid="ignore"):
                    fb = np.where(nat_b > 0, ob / nat_b, np.nan)
                fc = pct(fb)
                check(near(fc, v_["odd_fraction"]["ci90"]), f"{hyp} depth {lab}: the odd fraction's interval rebuilt")
        hm2 = holm(pv2)
        check(all(per[k]["holm_rejected"] == hm2[k] for k in pv2), f"{hyp}: Holm from the rebuilt p")
else:
    print("  (private/ absent: the recomputation is skipped; hashes and the readings' logic are checked)")
ck = os.path.join(RUN, "ckpt")
check(not (os.path.isdir(ck) and any(f.startswith("arms_") for f in os.listdir(ck))), "no arm checkpoint (which names its depth) left in ckpt/")
# ── nothing operational and no frame text in a public file ──────────────────────────────────────────────────────
pub = [f for f in os.listdir(RUN) if f.endswith((".json", ".py"))]
blob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in pub)
jblob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in pub if f.endswith(".json"))
check(not any(k in jblob for k in ('"alpha"', '"L_star"', '"norm"', '"candidates"', '"cands"', '"kl_lo"', '"label_of_depth"', '"L6"')),
      "no alpha, depth index, norm or candidate list in a public file")
ft = os.path.join(PRIV, "frame_texts_v4.json")
if os.path.exists(ft):
    T = [t for t in json.load(open(ft, encoding="utf-8"))["texts"].values() if len(t) > 30 and not t.startswith("[restricted")]
    check(not any(t in blob for t in T), f"no frame text in a public file ({len(T)} texts checked)")
print(f"\n  {'PASS' if not FAILS else 'FAIL'}  ({len(FAILS)} failures of {N[0]} checks)")
sys.exit(0 if not FAILS else 1)
