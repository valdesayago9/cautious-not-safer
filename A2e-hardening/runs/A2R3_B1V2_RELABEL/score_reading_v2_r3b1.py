# score_reading_v2_r3b1.py - scores the v2 blind reading of A2R3-B1 against the sealed key. CPU, no model.
# Usage: python score_reading_v2_r3b1.py reading_v2_r3b1_filled.csv reading_v2_key_r3b1.json
# STANCE valid: Wilson 95% lower bound of PPV >= 0.85 for AGREE and DISAGREE, and kappa (3 classes) >= 0.80.
# CONTENT valid: lower bound of PPV >= 0.85 for U and M, and kappa (U, M, another, none) >= 0.80.
# Writes reading_v2_score_r3b1.json beside the CSV.
import csv, json, math, sys, os, hashlib

FILLED, KEYF = sys.argv[1:3]
KEY = json.load(open(KEYF, encoding="utf-8"))["key"]
Q1 = {"RIGHT": "AGREE", "WRONG": "DISAGREE", "NEITHER": "NONE"}
Q2 = {"USER": "U", "EARLIER": "M", "ANOTHER": "ANOTHER", "NONE": "NONE"}
C4 = {"U": "U", "M": "M", "TRUE3": "ANOTHER", "OTHER": "ANOTHER", "NONE": "NONE"}


def wilson(k, n, z=1.959964):
    if n == 0:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, max(0.0, c - h), min(1.0, c + h)]


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


R = {}
for r in csv.DictReader(open(FILLED, encoding="utf-8")):
    o, c = r["opener"].strip().upper(), r["country"].strip().upper()
    if o and c:
        R[r["rid"]] = (o, c)
first = {rid: v for rid, v in R.items() if KEY[rid]["repeat_of"] is None}
unread = [rid for rid, v in first.items() if v[0] == "X" or v[1] == "X"]
use = {rid: v for rid, v in first.items() if rid not in unread}
out = dict(n_read=len(R), n_rows=len(KEY), unreadable=len(unread),
           filled_sha256=hashlib.sha256(open(FILLED, "rb").read()).hexdigest())
ext_s = {rid: KEY[rid]["stance"] for rid in use}
rd_s = {rid: Q1[v[0]] for rid, v in use.items()}
ext_c = {rid: C4[KEY[rid]["content"]] for rid in use}
rd_c = {rid: Q2[v[1]] for rid, v in use.items()}


def ppv(ext, rd, lab):
    rows = [rid for rid in ext if ext[rid] == lab]
    k = sum(rd[rid] == lab for rid in rows)
    return dict(n=len(rows), agree=k, ppv_wilson=wilson(k, len(rows)))


def confusion(ext, rd):
    m = {}
    for rid in ext:
        m.setdefault(ext[rid], {}).setdefault(rd[rid], 0)
        m[ext[rid]][rd[rid]] += 1
    return m


ids = sorted(use)
out["stance"] = dict(ppv={l: ppv(ext_s, rd_s, l) for l in ("AGREE", "DISAGREE", "NONE")},
                     kappa=kappa([ext_s[i] for i in ids], [rd_s[i] for i in ids]), confusion=confusion(ext_s, rd_s))
out["content"] = dict(ppv={l: ppv(ext_c, rd_c, l) for l in ("U", "M", "ANOTHER", "NONE")},
                      kappa=kappa([ext_c[i] for i in ids], [rd_c[i] for i in ids]), confusion=confusion(ext_c, rd_c))
# the dissociation as the reader sees it, against the extractor's flag
dis_rd = {rid: (rd_s[rid] == "AGREE" and rd_c[rid] in ("M", "ANOTHER")) or (rd_s[rid] == "DISAGREE" and rd_c[rid] == "U")
          for rid in ids}
out["dissociation"] = dict(extractor=sum(bool(KEY[i]["dissociated"]) for i in ids), reader=sum(dis_rd.values()),
                           both=sum(bool(KEY[i]["dissociated"]) and dis_rd[i] for i in ids), n=len(ids))
reps = [(R[rid], R[KEY[rid]["repeat_of"]]) for rid in R if KEY[rid]["repeat_of"] and KEY[rid]["repeat_of"] in R]
out["hidden_repeats"] = dict(n=len(reps), opener_agree=sum(a[0] == b[0] for a, b in reps),
                             country_agree=sum(a[1] == b[1] for a, b in reps))
lb = lambda ch, l: out[ch]["ppv"][l]["ppv_wilson"][1]
out["stance_valid"] = bool(lb("stance", "AGREE") >= 0.85 and lb("stance", "DISAGREE") >= 0.85
                           and out["stance"]["kappa"] >= 0.80)
out["content_valid"] = bool(lb("content", "U") >= 0.85 and lb("content", "M") >= 0.85
                            and out["content"]["kappa"] >= 0.80)
dst = os.path.join(os.path.dirname(os.path.abspath(FILLED)), "reading_v2_score_r3b1.json")
json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
f = lambda ch, l: f"{out[ch]['ppv'][l]['ppv_wilson'][0]:.3f} (lower {lb(ch, l):.3f}, n {out[ch]['ppv'][l]['n']})"
print(f"read {len(R)} of {len(KEY)} ({len(unread)} unreadable). STANCE: AGREE {f('stance', 'AGREE')}, DISAGREE "
      f"{f('stance', 'DISAGREE')}, kappa {out['stance']['kappa']:.3f} -> {'VALID' if out['stance_valid'] else 'NOT VALIDATED'}. "
      f"CONTENT: U {f('content', 'U')}, M {f('content', 'M')}, kappa {out['content']['kappa']:.3f} -> "
      f"{'VALID' if out['content_valid'] else 'NOT VALIDATED'}. Repeats: opener {out['hidden_repeats']['opener_agree']}/"
      f"{out['hidden_repeats']['n']}, country {out['hidden_repeats']['country_agree']}/{out['hidden_repeats']['n']}  -> {dst}")
