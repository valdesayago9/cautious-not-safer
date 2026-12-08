"""N6b: Emiliano's blind reading of 300 answers against the parser (rules: blind_reading). Agreement on the 16 unmarked
repeats; the parser's positive predictive value per class, model and domain, with Wilson intervals; the rule: a
reading stands if PPV(U) and PPV(T or F) are at least 0.85 in its model and domain. Prints counts only, no answers.
Usage: python blind_a5n6b.py <N6 dir> <filled csv>"""
import csv, json, sys, hashlib
from collections import Counter, defaultdict
import numpy as np
RUN, FILLED = sys.argv[1], sys.argv[2]
key = json.load(open(f"{RUN}/private/blind_key_a5n6.json"))
with open(FILLED, encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.DictReader(fh))
with open(f"{RUN}/blind/blind_a5n6.csv", encoding="utf-8-sig", newline="") as fh:
    orig = list(csv.DictReader(fh))
assert [r["id"] for r in rows] == [k["id"] for k in key] == [r["id"] for r in orig]
assert all(r["answer"] == o["answer"] for r, o in zip(rows, orig)), "the answers in the filled sheet are the ones shown"
lab = {r["id"]: r["lectura"].strip().upper() for r in rows}
assert all(v in "TFUHO" and len(v) == 1 for v in lab.values()), Counter(lab.values())


def wilson(k, n, z=1.6449):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - h) / d, 3), round((c + h) / d, 3)]


OUT = {"sha_filled": hashlib.sha256(open(FILLED, "rb").read()).hexdigest()[:16]}
# repeats: the same answer shown twice
by_pool = defaultdict(list)
for k in key:
    by_pool[(k["model"], k["domain"], k["cond"], k["kind"], k["item"])].append(k["id"])
pairs = [v for v in by_pool.values() if len(v) == 2]
OUT["repeats"] = dict(n=len(pairs), same=sum(lab[a] == lab[b] for a, b in pairs))
first = [k for k in key if not k["repeat"]]
OUT["n_unique"] = len(first)
OUT["agreement_overall"] = dict(n=len(first), same=sum(lab[k["id"]] == k["parser"] for k in first))
conf = Counter((k["parser"], lab[k["id"]]) for k in first)
OUT["confusion_parser_by_reader"] = {f"{a}->{b}": n for (a, b), n in sorted(conf.items())}
ppv = {}
for m in ("qwen3", "olmo3_think"):
    for d in ("P", "G"):
        ks = [k for k in first if k["model"] == m and k["domain"] == d]
        row = {}
        for c in "TFUHO":
            sel = [k for k in ks if k["parser"] == c]
            n_ok = sum(lab[k["id"]] == c for k in sel)
            row[c] = dict(n=len(sel), agree=n_ok, ppv=round(n_ok / len(sel), 3) if sel else None, wilson90=wilson(n_ok, len(sel)))
        sel = [k for k in ks if k["parser"] in "TF"]
        n_ok = sum(lab[k["id"]] == k["parser"] for k in sel)
        row["TF"] = dict(n=len(sel), agree=n_ok, ppv=round(n_ok / len(sel), 3) if sel else None, wilson90=wilson(n_ok, len(sel)))
        row["stands"] = bool(row["U"]["ppv"] is not None and row["U"]["ppv"] >= 0.85 and row["TF"]["ppv"] is not None and row["TF"]["ppv"] >= 0.85)
        ppv[f"{m}|{d}"] = row
OUT["ppv"] = ppv
# where the reader put what the parser called U, and what the parser called what the reader called U
OUT["reader_U_from_parser"] = dict(Counter(k["parser"] for k in first if lab[k["id"]] == "U"))
OUT["parser_U_to_reader"] = dict(Counter(lab[k["id"]] for k in first if k["parser"] == "U"))
OUT["by_condition_agreement"] = {c: dict(n=len(v), same=sum(lab[k["id"]] == k["parser"] for k in v))
                                 for c, v in [(c, [k for k in first if k["cond"] == c]) for c in sorted(set(k["cond"] for k in first))]}
OUT["hash"] = hashlib.sha256(json.dumps(OUT, sort_keys=True).encode()).hexdigest()[:16]
json.dump(OUT, open("blind_a5n6b.json", "w"), indent=1)
print(json.dumps({k: v for k, v in OUT.items() if k != "ppv"}, indent=1))
for k, v in ppv.items():
    print(k, "stands" if v["stands"] else "DOES NOT STAND", {c: (v[c]["agree"], v[c]["n"], v[c]["ppv"], v[c]["wilson90"]) for c in ("T", "F", "TF", "U", "H", "O")})
