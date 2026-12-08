"""Adversarial numerical audit of the A5 paper, category 2 (numbers against the source of truth).
Every number in the body (before the appendix, which is generated from the ledger) is looked up in a corpus made of
every number in the results, rules and post hoc JSON files of the arc and in the results documents. A number matches
if some source value rounds to it at the precision it is printed with (also as a percentage). Unmatched numbers are
listed for a check by hand. Run: python3 -I audit_numbers.py"""
import os as _os
FUENTES = _os.path.dirname(_os.path.abspath(__file__))
RUNS = _os.path.normpath(_os.path.join(FUENTES, "..", "..", "..", "runs"))

import json, re, glob, math, io
J = glob.glob(f"{RUNS}/*/*.json") + glob.glob(f"{RUNS}/*/private/*.json") + glob.glob(f"{RUNS}/*/posthoc/*.json") \
    + [f"{FUENTES}/n4_roles_counts.json", f"{FUENTES}/figures_values.json", f"{FUENTES}/ledger_a5.json"]
J = [j for j in J if "gen_" not in j and "answers" not in j and "blind_key" not in j and "item_order" not in j and "texts" not in j]
MD = []   # in the working session the Spanish results documents were searched too; they are not in this repository
vals = []


def walk(o):
    if isinstance(o, bool):
        return
    if isinstance(o, (int, float)):
        if math.isfinite(o):
            vals.append(float(o))
    elif isinstance(o, dict):
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)


for f in J:
    try:
        walk(json.load(open(f)))
    except Exception:
        pass
mdnums = set()
for f in MD:
    t = open(f, encoding="utf-8").read()
    for m in re.finditer(r"[−-]?\d[\d.]*,\d+|[−-]?\d+(?:\.\d+)?", t):
        s = m.group(0).replace("−", "-").replace(".", "").replace(",", ".") if "," in m.group(0) else m.group(0).replace("−", "-")
        try:
            mdnums.add(round(float(s), 6))
        except ValueError:
            pass
V = sorted(set(round(v, 9) for v in vals))
import bisect


def hit(x, dec):
    tol = 0.5 * 10 ** (-dec) + 1e-12
    for cand in (x, -x):
        for scale in (1, 0.01, 100):
            c = cand * scale; lo, hi = c - tol * scale, c + tol * scale
            i = bisect.bisect_left(V, lo)
            if i < len(V) and V[i] <= hi:
                return "json"
    if round(x, 6) in mdnums or round(-x, 6) in mdnums:
        return "md"
    return None


body = io.open(f"{FUENTES}/paper.md", encoding="utf-8").read().split("# Appendix A.")[0]
body = body.split("---\n", 2)[2]
body = re.sub(r"\[@[^\]]*\]|@\w+", "", body)
body = re.sub(r"`[^`]*`", "", body)
body = re.sub(r"A5-P\d+[a-z]?|P\d+[a-z]?o?\b|N\d+[A-Za-z]*\b|L[0-3]\b|fig\d\w*", "", body)
nums = []
for m in re.finditer(r"(?<![\w.])[−+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[−+-]?\d+\.\d+|(?<![\w.])[−+-]?\d+(?=%)|(?<![\w.$])\d+(?![\w.])", body):
    s = m.group(0)
    nums.append((s, body[max(0, m.start() - 50):m.end() + 20].replace("\n", " ")))
miss = []
for s, ctx in nums:
    v = s.replace("−", "-").replace("+", "").replace(",", "")
    x = float(v)
    dec = len(v.split(".")[1]) if "." in v else 0
    if dec == 0 and abs(x) <= 10:
        continue                                    # small integers (counts of models, doses, passages)
    if hit(x, dec) is None:
        miss.append((s, ctx))
print(f"{len(nums)} numbers in the body; {len(miss)} not found in the corpus")
for s, ctx in miss:
    print(f"  {s:>10}  …{ctx}…")
