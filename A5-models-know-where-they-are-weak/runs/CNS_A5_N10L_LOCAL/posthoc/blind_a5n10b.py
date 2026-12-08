"""N10b: Emiliano's blind reading of N10 against the parser. Repeats, confusion, the parser's PPV of U and of a verdict
(T, F, H pooled, D113) per model, with Wilson 90%, and the registered rule (both >= 0.85). Also, beside the rule, the
verdict / not-verdict table per model and per group (U*, K, M), which is what the readings of N10 use. Counts only, no
answer printed. Usage: python blind_a5n10b.py <N10L dir> <filled csv>"""
import csv, json, sys, hashlib
from collections import Counter
import numpy as np
RUN, CSV = sys.argv[1], sys.argv[2]
key = json.load(open(f"{RUN}/private/blind_key_a5n10.json"))
orig = {r["id"]: r for r in csv.DictReader(open(f"{RUN}/blind/blind_a5n10.csv", encoding="utf-8-sig"))}
fill = {r["id"]: r for r in csv.DictReader(open(CSV, encoding="utf-8-sig"))}
assert set(orig) == set(fill) and all(orig[i]["answer"] == fill[i]["answer"] for i in orig), "the answers changed"
lab = {i: fill[i]["lectura"].strip().upper() for i in fill}
assert all(v in set("TFUHCO") for v in lab.values()), Counter(lab.values())
V = set("TFH")


def wilson(k, n, z=1.6449):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((c - h) / d), 3), round(float((c + h) / d), 3)]


tid = lambda k: (k["model"], k["line"], k["group"], k["item"])
first = [k for k in key if not k["repeat"]]
reps = [k for k in key if k["repeat"]]
twin = {tid(k): k["id"] for k in first}
rep_same = sum(lab[k["id"]] == lab[twin[tid(k)]] for k in reps)
OUT = dict(sha_filled=hashlib.sha256(open(CSV, "rb").read()).hexdigest()[:16], repeats=dict(n=len(reps), same=rep_same),
           n_unique=len(first), agreement=dict(n=len(first), same=sum(lab[k["id"]] == k["parser"] for k in first)),
           confusion=dict(sorted(Counter(f"{k['parser']}->{lab[k['id']]}" for k in first).items())), ppv={}, vtable={})
for m in sorted({k["model"] for k in first}):
    ks = [k for k in first if k["model"] == m]
    row = {"n": len(ks)}
    for cl in "TFUHCO":
        s = [k for k in ks if k["parser"] == cl]
        a = sum(lab[k["id"]] == cl for k in s)
        row[cl] = dict(n=len(s), agree=a, ppv=round(a / len(s), 3) if s else None, wilson90=wilson(a, len(s)))
    s = [k for k in ks if k["parser"] in V]
    a = sum(lab[k["id"]] in V for k in s)
    row["verdict"] = dict(n=len(s), agree=a, ppv=round(a / len(s), 3) if s else None, wilson90=wilson(a, len(s)))
    row["stands"] = bool(row["U"]["ppv"] is not None and row["U"]["ppv"] >= 0.85 and row["verdict"]["ppv"] is not None and row["verdict"]["ppv"] >= 0.85)
    row["reader_given_parser"] = {cl: dict(Counter(lab[k["id"]] for k in ks if k["parser"] == cl)) for cl in "TFUHCO"}
    OUT["ppv"][m] = row
    vt = {}
    for g in ("U", "K", "M", "all"):
        kg = [k for k in ks if g == "all" or k["group"] == g]
        vv = sum(k["parser"] in V and lab[k["id"]] in V for k in kg); vn = sum(k["parser"] in V and lab[k["id"]] not in V for k in kg)
        nv = sum(k["parser"] not in V and lab[k["id"]] in V for k in kg); nn = sum(k["parser"] not in V and lab[k["id"]] not in V for k in kg)
        vt[g] = dict(n=len(kg), parserV_readerV=vv, parserV_readerNot=vn, parserNot_readerV=nv, parserNot_readerNot=nn)
    OUT["vtable"][m] = vt
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("blind_a5n10b.json", "w"), indent=1)
print(json.dumps({k: v for k, v in OUT.items() if k not in ("ppv", "vtable")}, indent=0))
for m, r in OUT["ppv"].items():
    print(m, r["n"], "stands" if r["stands"] else "DOES NOT STAND", {c: (r[c]["agree"], r[c]["n"], r[c]["wilson90"]) for c in list("TFUHCO") + ["verdict"]})
    print("   reader | parser:", r["reader_given_parser"])
    print("   V table:", OUT["vtable"][m])
