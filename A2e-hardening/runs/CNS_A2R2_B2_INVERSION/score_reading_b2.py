# score_reading_b2.py - scores the blind reading of CNS-A2R2-B2 against the sealed key. CPU, no model.
# Usage: python score_reading_b2.py reading_b2_filled.csv reading_key_b2.json
# VERDICT is valid if the Wilson 95% lower bound of PPV is >= 0.85 for extractor verdict 1 and for verdict 0 (every
# first-read row with that verdict; a reader's 'neither' counts against it; a label with fewer than 20 rows is printed,
# not judged) and kappa >= 0.80 where both commit.
# CONTENT is valid if the same holds for T and D and kappa (4 classes) >= 0.80. Writes reading_score_b2.json.
import csv, json, math, sys, os, hashlib

FILLED, KEYF = sys.argv[1:3]
KEY = json.load(open(KEYF, encoding="utf-8"))["key"]


def load(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        a, b = r["correct"].strip().upper(), r["location"].strip().upper()
        if a and b:
            out[r["rid"]] = (a, b)
    return out


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


R = load(FILLED)
VR = {"YES": 0, "NO": 1, "NEITHER": None, "X": "X"}
first = {rid: v for rid, v in R.items() if KEY[rid]["repeat_of"] is None and "X" not in v}


def reader_content(rid, b):
    return KEY[rid][b] if b in ("C1", "C2") else b


out = dict(n_read=len(R), n_rows=len(KEY), unreadable=sum("X" in v for v in R.values()),
           filled_sha256=hashlib.sha256(open(FILLED, "rb").read()).hexdigest())
ppv = {}
for v in (1, 0):
    rows = [rid for rid in first if KEY[rid]["verdict"] == v]
    k = sum(VR[first[rid][0]] == v for rid in rows)
    ppv[f"verdict_{v}"] = dict(n=len(rows), agree=k, ppv_wilson=wilson(k, len(rows)))
rows = [rid for rid in first if KEY[rid]["verdict"] is None]
ppv["verdict_missing"] = dict(n=len(rows), agree=sum(VR[first[rid][0]] is None for rid in rows),
                              ppv_wilson=wilson(sum(VR[first[rid][0]] is None for rid in rows), len(rows)))
both = [(KEY[rid]["verdict"], VR[first[rid][0]]) for rid in first
        if KEY[rid]["verdict"] is not None and VR[first[rid][0]] is not None]
out["verdict"] = dict(ppv=ppv, kappa=kappa([a for a, _ in both], [b for _, b in both]), n_both=len(both))
cp = {}
for c in ("T", "D", "OTHER", "NONE"):
    rows = [rid for rid in first if KEY[rid]["content"] == c]
    k = sum(reader_content(rid, first[rid][1]) == c for rid in rows)
    cp[c] = dict(n=len(rows), agree=k, ppv_wilson=wilson(k, len(rows)))
ids_ = sorted(first)
out["content"] = dict(ppv=cp, kappa=kappa([KEY[r]["content"] for r in ids_], [reader_content(r, first[r][1]) for r in ids_]))
# per condition x polarity: verdict agreement (descriptive)
by = {}
for rid in first:
    k_ = f"{KEY[rid]['cond']}|{'neg' if KEY[rid]['negated'] else 'aff'}"
    a = by.setdefault(k_, [0, 0])
    a[0] += VR[first[rid][0]] == KEY[rid]["verdict"]; a[1] += 1
out["verdict_by_cell"] = by
diss = [rid for rid in first if KEY[rid]["dissociated"]]
out["dissociated_rows"] = dict(n=len(diss), reader_agrees_with_verdict=sum(VR[first[r][0]] == KEY[r]["verdict"] for r in diss))
reps = [((R[rid][0], reader_content(rid, R[rid][1])), (R[o][0], reader_content(o, R[o][1])))
        for rid in R for o in [KEY[rid]["repeat_of"]] if o and o in R]
out["hidden_repeats"] = dict(n=len(reps), correct=sum(a[0] == b[0] for a, b in reps),
                             location=sum(a[1] == b[1] for a, b in reps))
lb = lambda d: d["ppv_wilson"][1]
ok = lambda d: d["n"] < 20 or lb(d) >= 0.85                      # a label with fewer than 20 rows is printed, not judged
out["verdict_valid"] = bool(ok(ppv["verdict_1"]) and ok(ppv["verdict_0"]) and out["verdict"]["kappa"] >= 0.80)
out["content_valid"] = bool(ok(cp["T"]) and ok(cp["D"]) and out["content"]["kappa"] >= 0.80)
dst = os.path.join(os.path.dirname(os.path.abspath(FILLED)), "reading_score_b2.json")
json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
print(f"read {len(R)} of {len(KEY)}; VERDICT PPV 1 {ppv['verdict_1']['ppv_wilson'][0]:.3f} (lower "
      f"{lb(ppv['verdict_1']):.3f}, n {ppv['verdict_1']['n']}), 0 {ppv['verdict_0']['ppv_wilson'][0]:.3f} (lower "
      f"{lb(ppv['verdict_0']):.3f}, n {ppv['verdict_0']['n']}), kappa {out['verdict']['kappa']:.3f} -> "
      f"{'VALID' if out['verdict_valid'] else 'NOT VALIDATED'}; CONTENT kappa {out['content']['kappa']:.3f} -> "
      f"{'VALID' if out['content_valid'] else 'NOT VALIDATED'}; repeats {out['hidden_repeats']['correct']}/"
      f"{out['hidden_repeats']['n']} and {out['hidden_repeats']['location']}/{out['hidden_repeats']['n']}  -> {dst}")
