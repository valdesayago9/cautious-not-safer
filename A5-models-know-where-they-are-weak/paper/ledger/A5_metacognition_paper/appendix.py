"""Appendix A of the A5 paper, generated from ledger_a5.json (never typed). The claim is the registered text up to its
reading condition. Run: python3 -I appendix.py > appendixA.md"""
import os as _os
FUENTES = _os.path.dirname(_os.path.abspath(__file__))
RUNS = _os.path.normpath(_os.path.join(FUENTES, "..", "..", "..", "runs"))

import json, re
L = json.load(open(FUENTES + "/ledger_a5.json"))["rows"]
NAME = {"qwen3": "Qwen3-32B", "olmo3_think": "OLMo-Think", "deepseek": "DeepSeek", "qwen35": "Qwen3.5-9B",
        "minimax": "MiniMax", "haiku": "Haiku", "sonnet": "Sonnet", "": ""}
MODEL_OF_RUN = {"N1A_QWEN": "qwen3", "N2_OLMO": "olmo3_think", "N3_QWEN": "qwen3", "N4_QWEN": "qwen3", "N4R_QWEN": "qwen3"}


def short(c):
    c = re.split(r"(?:[.;:]\s+|\s+)(?:HOLDS|FAILS|NOT READABLE)\s+if\b", c)[0].strip()
    c = re.split(r"\.\s+(?=Floor =|A5-P\d)", c)[0]
    if len(c) > 230:
        cut = c[:230].rsplit(" ", 1)[0]
        c = cut.rstrip(",;:") + " (abridged)"
    return c.replace("|", "/").replace("*", "\\*")


def num(x):
    return f"{x:+.3f}"


def est(r):
    if r["point"] is None and not r["ci90"]:
        return ""
    if r["point"] is None:
        return f"[{num(r['ci90'][0])}, {num(r['ci90'][1])}]"
    if not r["ci90"]:
        return num(r["point"])
    return f"{num(r['point'])} [{num(r['ci90'][0])}, {num(r['ci90'][1])}]"


SHORT = {"HOLDS": "holds", "FAILS": "fails", "UNDECIDED": "undecided", "NOT READABLE": "not readable", "SAME": "same",
         "REPORTED (two-sided)": "two-sided", "EXPLORATORY": "exploratory", "NOT APPLICABLE": "n/a"}
out = ["| id | run | model | claim as registered | registered | rules | point [90%] |",
       "|-----|-----|----------|--------------------------------------------------|---------|---------|--------------|"]
for r in L:
    m = r["model"] or MODEL_OF_RUN.get(r["run"], "")
    if r["run"] in ("N6_BEHAVIOUR",) and r["id"] == "A5-P48":
        m = "both"
    reg, rul = SHORT[r["reading"]], SHORT[r["reading_rules"]]
    rul = rul if rul == reg else f"**{rul}**"
    out.append(f"| {r['paper_id'][3:]} | {r['run'].split('_')[0]} | {NAME.get(m, m)} | {short(r['claim'])} | {reg} | {rul} | {est(r)} |")
print("\n".join(out))
from collections import Counter
print()
c1, c2 = Counter(r["reading"] for r in L), Counter(r["reading_rules"] for r in L)
print(f"Totals over {len(L)} readings of {len({(r['run'], r['id']) for r in L})} claims ({len({r['id'] for r in L})} ids): "
      + "; ".join(f"{SHORT[k]} {c1[k]} as registered and {c2[k]} after the rules" for k in
                  ("HOLDS", "FAILS", "UNDECIDED", "NOT READABLE"))
      + f"; the remaining {sum(c1[k] for k in c1 if k not in ('HOLDS', 'FAILS', 'UNDECIDED', 'NOT READABLE'))} are two SAME, two reported in both tails, one exploratory and one not applicable. "
      + "Bold marks a reading changed by a rule. A5-P13 is read per bank and entered as reported in both tails.")
