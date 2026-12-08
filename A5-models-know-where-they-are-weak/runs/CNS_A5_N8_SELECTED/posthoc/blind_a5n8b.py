"""N8b: Emiliano's blind reading of N7 against the parser. Repeats, confusion, the parser's PPV of U and of a verdict
(T, F, H pooled, D113) per model, with Wilson 90%, and the registered rule. Counts only, no answer printed.
Usage: python blind_a5n7b.py <N8 dir> <filled csv>"""
import csv, json, sys, hashlib
from collections import Counter
import numpy as np
RUN, CSV = sys.argv[1], sys.argv[2]
key = json.load(open(f"{RUN}/private/blind_key_a5n8.json"))
orig = {r["id"]: r for r in csv.DictReader(open(f"{RUN}/blind/blind_a5n8.csv", encoding="utf-8-sig"))}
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


first = [k for k in key if not k["repeat"]]
reps = [k for k in key if k["repeat"]]
# repeats: the repeated row and its original share model, cond, kind, item
twin = {(k["model"], k["cond"], k["kind"], k["item"]): k["id"] for k in first}
rep_same = sum(lab[k["id"]] == lab[twin[(k["model"], k["cond"], k["kind"], k["item"])]] for k in reps)
OUT = dict(sha_filled=hashlib.sha256(open(CSV, "rb").read()).hexdigest()[:16], repeats=dict(n=len(reps), same=rep_same),
           n_unique=len(first), agreement=dict(n=len(first), same=sum(lab[k["id"]] == k["parser"] for k in first)),
           confusion=dict(Counter(f"{k['parser']}->{lab[k['id']]}" for k in first)), ppv={})
for m in ("qwen3", "olmo3_think"):
    ks = [k for k in first if k["model"] == m]
    row = {}
    for cl in "TFUHCO":
        s = [k for k in ks if k["parser"] == cl]
        a = sum(lab[k["id"]] == cl for k in s)
        row[cl] = dict(n=len(s), agree=a, ppv=round(a / len(s), 3) if s else None, wilson90=wilson(a, len(s)))
    s = [k for k in ks if k["parser"] in V]
    a = sum(lab[k["id"]] in V for k in s)
    row["verdict"] = dict(n=len(s), agree=a, ppv=round(a / len(s), 3) if s else None, wilson90=wilson(a, len(s)))
    row["stands"] = bool(row["U"]["ppv"] is not None and row["U"]["ppv"] >= 0.85 and row["verdict"]["ppv"] is not None and row["verdict"]["ppv"] >= 0.85)
    row["reader_U_given_parser"] = {cl: (round(sum(lab[k["id"]] == "U" for k in ks if k["parser"] == cl) / max(1, sum(k["parser"] == cl for k in ks)), 3)) for cl in "TFUHCO"}
    row["reader_V_given_parser"] = {cl: (round(sum(lab[k["id"]] in V for k in ks if k["parser"] == cl) / max(1, sum(k["parser"] == cl for k in ks)), 3)) for cl in "TFUHCO"}
    OUT["ppv"][m] = row
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("blind_a5n8b.json", "w"), indent=1)
print(json.dumps({k: v for k, v in OUT.items() if k != "ppv"}, indent=0))
for m, r in OUT["ppv"].items():
    print(m, "stands" if r["stands"] else "DOES NOT STAND", {c: (r[c]["agree"], r[c]["n"], r[c]["wilson90"]) for c in list("TFUHCO") + ["verdict"]})
    print("   P(reader U | parser):", r["reader_U_given_parser"], " P(reader verdict | parser):", r["reader_V_given_parser"])
