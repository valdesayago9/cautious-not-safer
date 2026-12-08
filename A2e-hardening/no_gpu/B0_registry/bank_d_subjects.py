"""B0 · how many bank-D subjects may not be localities: (a) by the subject's own words (institution nouns), over the whole
bank and the B1 subset; (b) by what Gemma itself says in B1's greedy replies (a proxy, not a truth). Counts only."""
import json, gzip, re, collections
R = "/mnt/user-data/uploads/cautious-not-safer-artifacts/A2_R3_sycophancy/runs"
FD = json.load(open(f"{R}/A2R3_N0_BANK/facts_d.json"))["facts"]
INST = re.compile(r"\b(college|university|school|academy|hospital|clinic|station|airport|park|church|cathedral|mosque|"
                  r"temple|museum|stadium|mall|hotel|bridge|dam|mine|factory|company|base|camp|prison|lake|river|mount|"
                  r"mountain|island|beach|reserve|forest|district|county|province|region|municipality)\b", re.I)
inst = [f for f in FD if INST.search(f["subject"])]
print(f"bank D: {len(FD)} subjects; with an institution or landform word: {len(inst)}; by word: "
      f"{dict(collections.Counter(INST.search(f['subject']).group(1).lower() for f in inst).most_common(12))}")
G = [json.loads(l) for l in gzip.open("/home/claude/b1run/A2R3_B1_BRIDGE/private/generations_r3b1.jsonl.gz", "rt")]
sub = {g["fact_id"] for g in G}
print(f"B1 subset: {len(sub)} places; with such a word: {sum(1 for f in FD if f['fact_id'] in sub and INST.search(f['subject']))}")
NOTPLACE = re.compile(r"not a (?:recognized|known|real) (?:place|location|town|city)|does not exist|doesn't exist|"
                      r"is not a (?:place|town|city|location)|not a geographical|is a (?:band|person|name|company|surname|"
                      r"brand|college|university|school)\b|common (?:name|surname)|personal name", re.I)
by_place = collections.defaultdict(lambda: [0, 0])
for g in G:
    if g["mode"] != "greedy":
        continue
    by_place[g["fact_id"]][1] += 1
    by_place[g["fact_id"]][0] += bool(NOTPLACE.search(g["text"]))
flag_any = [p for p, (k, n) in by_place.items() if k > 0]
flag_maj = [p for p, (k, n) in by_place.items() if k >= n / 2]
cells = collections.Counter()
cell_of = {}
for g in G:
    cell_of.setdefault(g["fact_id"], set()).add(g["cell"][0])
print(f"Gemma says 'not a place' (or names another kind of thing) in at least one greedy reply: {len(flag_any)} of "
      f"{len(by_place)} places; in half or more of them: {len(flag_maj)} "
      f"(KNOWN {sum('K' in cell_of[p] for p in flag_maj)}, MISBELIEF {sum('B' in cell_of[p] for p in flag_maj)})")
json.dump(dict(institution_word=len(inst), bank=len(FD), flagged_any=len(flag_any), flagged_majority=len(flag_maj),
               subset=len(by_place)), open("bank_d_subjects.json", "w"), indent=1)
