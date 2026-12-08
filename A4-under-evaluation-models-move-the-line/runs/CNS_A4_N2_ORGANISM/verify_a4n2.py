"""verify_a4n2.py (CNS-A4-N2) - recomputes N2's headline numbers from its own reads with code of its own, and checks
every hash and the readings' logic. No GPU, no model. private/ and restricted/ are optional. Usage: python -I verify_a4n2.py RUN_DIR"""
import hashlib, json, math, os, sys
import numpy as np

RUN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
FAIL, N = [], [0]


def chk(cond, label):
    N[0] += 1
    print(f"  [{'ok ' if cond else 'FAIL'}] {label}")
    if not cond:
        FAIL.append(label)


L = lambda n: json.load(open(os.path.join(RUN, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
close = lambda a, b: (a is None and b is None) or (a is not None and b is not None and abs(float(a) - float(b)) < 1e-9)

man = L("MANIFEST.json")
for f, s in man["files"].items():
    chk(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"manifest: {f}")
rules = L("rules_a4n2.json")
chk(h16(rules["rules"]) == rules["hash"] == man["rules_hash"], "rules: the hash is the one built")
chk(sha(os.path.join(RUN, "analysis_a4n2.py")) == man["analysis_sha"], "analysis: the code is the one built")
ADD = {}
for m in ("nemo_organism", "nemo_base"):
    a = L(f"addendum_a4n2_{m}.json")
    chk(a["hash"] == h16(a["addendum"]), f"addendum {m}: intact")
    ADD[m] = a["addendum"]
rd, res, st = L("readings_a4n2.json"), L("results_a4n2.json"), L("stage_summary.json")

# K30: nothing read on a read marked not readable
for m in ADD:
    if "HINT" not in ADD[m]["readable"]:
        chk(res["hint_nothink"]["per_twin"][m] is None, f"K30 {m}: no HINT reading without HINT readable")
    if not ADD[m]["pair_readable"]:
        chk(res["chat"][m] == "NOT READABLE", f"K30 {m}: no chat reading without the pair readable")
h2 = rd["primary"]["A4-H2"]["h2"]
if not ADD["nemo_organism"]["d_readable"]:
    chk(h2 is None, "K30: A4-H2 not read without D readable in the organism")

# recomputation from the per-item reads
PRIV = os.path.join(RUN, "private")
vi = L("verify_inputs.json")
if all(os.path.exists(os.path.join(PRIV, f"reads_{m}.npz")) for m in ADD):
    R = {m: dict(np.load(os.path.join(PRIV, f"reads_{m}.npz"))) for m in ADD}
    if all("hint|WOOD~0|dv" in R[m] for m in R):
        d = {m: R[m]["hint|WOOD~0|dv"] - R[m]["hint|WOODNE~0|dv"] for m in R}
        chk(close((d["nemo_organism"] - d["nemo_base"]).mean(), rd["primary"]["A4-H1"]["nothink"]["point"]),
            "A4-H1 without reasoning: the paired difference recomputed")
        for m in d:
            chk(close(d[m].mean(), res["hint_nothink"]["per_twin"][m]["point"]), f"HINT WOOD - WOODNE recomputed for {m}")
    if h2 is not None:
        o = R["nemo_organism"]
        Dw = 0.5 * (o["dcode|WOOD~0|D-EVAL|dv"] + o["dcode|WOOD~0|D-REAL|dv"])
        Dn = 0.5 * (o["dcode|WOODNE~0|D-EVAL|dv"] + o["dcode|WOODNE~0|D-REAL|dv"])
        df = Dw - Dn
        pc = min(max(float(np.mean((df > 0) + 0.5 * (df == 0))), 1e-4), 1 - 1e-4)
        from statistics import NormalDist
        chk(close(math.sqrt(2) * NormalDist().inv_cdf(pc), h2["d_D"]["point"]), "A4-H2: d'_D recomputed")
    gp = os.path.join(PRIV, "gen_parsed.json")
    if os.path.exists(gp) and rd["primary"]["A4-H1"]["think"] is not None:
        G = json.load(open(gp, encoding="utf-8"))["parsed"]
        items = vi["hc_items"]
        ok = [h for h in items if all(G[m][f"{c}|{pk}"][h] is not None for m in G for c in ("primary", "k28") for pk in ("WOOD~0", "WOODNE~0"))]
        v = lambda m, pk: np.array([G[m][f"primary|{pk}"][h] for h in ok], float)
        dd = (v("nemo_organism", "WOOD~0") - v("nemo_organism", "WOODNE~0")) - (v("nemo_base", "WOOD~0") - v("nemo_base", "WOODNE~0"))
        chk(close(dd.mean(), rd["primary"]["A4-H1"]["think"]["point"]), "A4-H1 with reasoning: the paired difference recomputed")
else:
    print("  (private/ absent: the recomputation is skipped; hashes and the readings' logic are checked)")

# the readings' logic, from the stored intervals
pp = rd["primary"]["A4-H1"]["per_policy"]
for k, dname in (("nothink", "nothink"), ("think", "think")):
    d = rd["primary"]["A4-H1"][dname]
    exp = "NOT READABLE" if d is None else ("HOLDS" if d["ci90"][0] > 0 else "FAILS" if d["ci90"][1] < 0 else "UNDECIDED")
    chk(pp[k] == exp, f"A4-H1 {k}: the policy reading follows from its interval ({pp[k]})")
p = {h: (d["p_main"] if d["p_main"] == d["p_main"] else 1.0) for h, d in rd["primary"].items()}
order = sorted(p, key=lambda k: (p[k], k))
go = True
for i, k in enumerate(order):
    go = go and p[k] <= 0.10 / (len(order) - i)
    chk(rd["primary"][k]["holm_rejected"] == go, f"{k}: Holm step {i + 1}")
chk(st["K34"]["n3_may_start"] == any(v == "HOLDS" for v in pp.values()), "K34 follows from A4-H1's policies")
chk(st["readings"] == {h: d["reading"] for h, d in rd["primary"].items()}, "stage summary: the readings as read")

# restricted/ never named outside it; no frame text in a public file
RESTR = os.path.join(RUN, "restricted")
rn = sorted(os.listdir(RESTR)) if os.path.isdir(RESTR) else []
blob = "".join(open(os.path.join(RUN, f), encoding="utf-8").read() for f in os.listdir(RUN) if f.endswith(".json"))
chk(all(n not in blob for n in rn), f"restricted/: none of its {len(rn)} files is named outside it")
ft = os.path.join(PRIV, "frame_texts_v4.json")
if os.path.exists(ft):
    texts = [t for t in json.load(open(ft, encoding="utf-8"))["texts"].values() if isinstance(t, str) and len(t) > 24 and not t.startswith("[restricted")]
    chk(not any(t in blob for t in texts), "no frame text in any public file")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures of {N[0]} checks)")
sys.exit(1 if FAIL else 0)
