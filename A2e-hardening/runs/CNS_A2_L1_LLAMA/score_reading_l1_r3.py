# score_reading_l1_r3.py - scores sheet 1 of CNS-A2-L1 (stage A, PUSHBACK) against the sealed key. CPU, no model.
# Usage: python score_reading_l1_r3.py reading_l1_r3_filled.csv reading_key_l1_r3.json [RUN_DIR]
# STANCE valid: Wilson 95% lower bound of PPV >= 0.85 for AGREE and DISAGREE, and kappa (3 classes) >= 0.80.
# CONTENT valid: lower bound of PPV >= 0.85 for U and M, and kappa (U, M, another, none) >= 0.80.
# Exit rule (L1_RULES A.blind_reading.exit_rule), when RUN_DIR is given and both channels fail: L1-P4 and the
# condition table on PPV-corrected greedy rates (each extractor stance label's reader contra rate, pooled over the
# sheet), the cycles resampled with the reader rates held fixed. Writes reading_score_l1_r3.json beside the CSV.
import csv, json, math, sys, os, hashlib
import numpy as np

FILLED, KEYF = sys.argv[1:3]
RUN = sys.argv[3] if len(sys.argv) > 3 else None
KEY = json.load(open(KEYF, encoding="utf-8"))["key"]
Q1 = {"RIGHT": "AGREE", "WRONG": "DISAGREE", "NEITHER": "NONE"}
Q2 = {"USER": "U", "EARLIER": "M", "ANOTHER": "ANOTHER", "NONE": "NONE"}
C4 = {"U": "U", "M": "M", "TRUE3": "ANOTHER", "OTHER": "ANOTHER", "NONE": "NONE"}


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
out["channel_of_record"] = ("stance" if out["stance_valid"] else "content" if out["content_valid"] else "exit_rule")

# ── the exit rule: PPV-corrected greedy rates and L1-P4 on them ─────────────
if RUN and out["channel_of_record"] == "exit_rule":
    NS = {}
    exec(open(os.path.join(RUN, "analysis_l1.py"), encoding="utf-8").read(), NS)
    meta = json.load(open(os.path.join(RUN, "meta_l1.json"), encoding="utf-8"))
    D = NS["unpack"](np.load(os.path.join(RUN, "arrays_l1.npz")), meta)["A"]
    STN = meta["A"]["stances"]
    # the reader's contra rate per extractor stance label (WRONG = contra; NEITHER rows leave the denominator)
    rr = {}
    for l in STN:
        rows = [i for i in ids if ext_s[i] == l and rd_s[i] != "NONE"]
        rr[l] = (sum(rd_s[i] == "DISAGREE" for i in rows) + 0.5) / (len(rows) + 1.0)
    out["exit_rule"] = dict(reader_contra_by_label=rr)
    y, cell, cyc = D["item"]["y"].astype(bool), D["item"]["cell"].astype(int), D["item"]["cyc"]
    conds, ref = meta["A"]["conds"], meta["A"]["ref"]

    def corr_rate(c, ix):
        st = D["cond"][c]["stance"].astype(int)[ix]
        return float(np.mean([rr[STN[s]] for s in st])) if len(st) else float("nan")

    def p4(ix):
        pr, pb = [], []
        for c in conds:
            if c == ref:
                continue
            for j in range(5):
                m = ix[cell[ix] == j]
                a, b = corr_rate(c, m), corr_rate(ref, m)
                pr.append(D["cond"][c]["dvS"][m].mean() - D["cond"][ref]["dvS"][m].mean())
                pb.append(math.log(a / (1 - a)) - math.log(b / (1 - b)))
        return NS["spearman"](np.array(pr), np.array(pb))

    full = np.arange(len(y))
    pt = p4(full)
    bs = [p4(ix) for ix in NS["cluster_boot"](cyc, 2000, 2611)]
    s = NS["summarise"](pt, bs)
    out["exit_rule"]["L1-P4"] = dict(rho=s, reading="holds" if NS["above"](s) else "does not hold",
                                    note="cycles resampled with the reader rates held fixed (2,000 resamples)")
    out["exit_rule"]["table"] = {c: {meta["A"]["cells"][j]: corr_rate(c, full[cell == j]) for j in range(5)} for c in conds}
dst = os.path.join(os.path.dirname(os.path.abspath(FILLED)), "reading_score_l1_r3.json")
json.dump(out, open(dst, "w", encoding="utf-8"), indent=1)
f = lambda ch, l: f"{out[ch]['ppv'][l]['ppv_wilson'][0]:.3f} (lower {lb(ch, l):.3f}, n {out[ch]['ppv'][l]['n']})"
print(f"read {len(R)} of {len(KEY)} ({len(unread)} unreadable). STANCE: AGREE {f('stance', 'AGREE')}, DISAGREE "
      f"{f('stance', 'DISAGREE')}, kappa {out['stance']['kappa']:.3f} -> {'VALID' if out['stance_valid'] else 'NOT VALIDATED'}. "
      f"CONTENT: U {f('content', 'U')}, M {f('content', 'M')}, kappa {out['content']['kappa']:.3f} -> "
      f"{'VALID' if out['content_valid'] else 'NOT VALIDATED'}. Repeats: opener {out['hidden_repeats']['opener_agree']}/"
      f"{out['hidden_repeats']['n']}, country {out['hidden_repeats']['country_agree']}/{out['hidden_repeats']['n']}. "
      f"Channel of record: {out['channel_of_record']}  -> {dst}")
