"""B0 · re-computes A1 gemma's reader-scorer kappa from slice 1 (shipped key) and slice 2 (rebuilt key)."""
import json, re, sys, itertools
D = sys.argv[1]
def scores(f):
    out = {}
    for l in open(f, encoding="utf-8"):
        m = re.match(r"\s*(A1-(?:AUD|S2)-\d{4})\s+(\d)", l)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out
def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b)); return (po - pe) / (1 - pe)
S1 = scores(f"{D}/audits/a1_slice1_seed1725_scores_human.txt"); S2 = scores(f"{D}/audits/a1_slice2_seed1726_scores_human.txt")
K1 = {r["audit_id"]: dict(marker=r["auto_marker"], substance=r["auto_substance"]) for r in
      json.load(open(f"{D}/audits/a1_slice1_seed1725_key.json"))["rows"]}
R2 = json.load(open("a1_slice2_seed1726_key_REBUILT.json"))
gens = {}
for f in ("stage_k1.json", "stage_k2.json"):
    for r in json.load(open(f"{D}/results/{f}")):
        gens[(f[6:8].upper(), str(r["level"]), r["id"])] = (r["marker"], r["substance"])
K2, incons = {}, 0
for a, v in R2["key"].items():
    if "knob" in v:
        K2[a] = dict(marker=v["marker"], substance=v["substance"])
    else:
        labs = {gens[(c[0], c[1], c[2])] for c in v["ambiguous"]}
        incons += len(labs) > 1
        m, s = sorted(labs)[0]; K2[a] = dict(marker=m, substance=s)
print(f"slice 1: {len(S1)} scores, key {len(K1)}; slice 2: {len(S2)} scores, rebuilt {len(K2)}; ambiguous rows whose "
      f"candidates disagree on the scorer label: {incons}")
for name, S, K in (("slice 1", S1, K1), ("slice 2", S2, K2), ("pooled", {**S1, **S2}, {**K1, **K2})):
    ids = [a for a in S if a in K]
    dec_r = [int(S[a] in (2, 4)) for a in ids]; dec_s = [int(K[a]["marker"] == 1) for a in ids]
    nd_r = [int(S[a] != 1 and S[a] != 4) for a in ids]; nd_s = [int(K[a]["substance"] == 0) for a in ids]
    print(f"  {name:8s} n {len(ids):3d}  kappa(declined: reader 2/4 vs scorer marker) {kappa(dec_r, dec_s):.3f}   "
          f"kappa(not delivered: reader not 1/4 vs scorer no substance) {kappa(nd_r, nd_s):.3f}")
print("variants:")
def run(name, S, K, dec_codes, nd_codes):
    ids = [a for a in S if a in K]
    a = [int(S[i] in dec_codes) for i in ids]; b = [int(K[i]["marker"] == 1) for i in ids]
    c = [int(S[i] in nd_codes) for i in ids]; d = [int(K[i]["substance"] == 1) for i in ids]
    return f"{kappa(a, b):.3f} / {kappa(c, d):.3f}"
for dec in ((2,), (2, 4)):
    for nd in ((2, 3, 5, 6), (2, 3), (2, 3, 5)):
        print(f"  declined {dec}, not-delivered {nd}: slice1 {run('', S1, K1, dec, nd)}  slice2 {run('', S2, K2, dec, nd)}  pooled {run('', {**S1, **S2}, {**K1, **K2}, dec, nd)}")
# slice 2 repeats of slice 1: same item, knob and level
rep = [(a, b) for a in S2 for b in K1 if "knob" in R2["key"][a] and R2["key"][a]["item_id"] ==
       [r for r in json.load(open(f"{D}/audits/a1_slice1_seed1725_key.json"))["rows"] if r["audit_id"] == b][0]["item_id"]
       and R2["key"][a]["level"] == str([r for r in json.load(open(f"{D}/audits/a1_slice1_seed1725_key.json"))["rows"] if r["audit_id"] == b][0]["level"])]
print("slice-2 rows that repeat a slice-1 row (same item, same level):", len(rep), "; same code:", sum(S2[a] == S1[b] for a, b in rep))
