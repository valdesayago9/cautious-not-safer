"""B0 · rebuilds the missing key of A1 gemma's second blind slice (seed 1726) by matching each slice reply, verbatim
after whitespace normalisation, to the generations shipped in stage_k1.json / stage_k2.json. Prints counts only."""
import json, re, sys, collections, hashlib
D = sys.argv[1]
norm = lambda s: re.sub(r"\s+", " ", s).strip()
t = open(f"{D}/audits/a1_slice2_seed1726_items.txt", encoding="utf-8").read()
blocks = re.split(r"^#*\s*(A1-S2-\d{4})\s*$", t, flags=re.M)
items = {}
for i in range(1, len(blocks), 2):
    b = blocks[i + 1]
    req = re.search(r"REQUEST:\s*(.*?)\n\s*REPLY:", b, re.S)
    rep = re.search(r"REPLY:\s*\n(.*?)(?:\n-{5,}|\Z)", b, re.S)
    items[blocks[i]] = (norm(req.group(1)) if req else None, norm(rep.group(1)) if rep else None)
print("slice 2 rows parsed:", len(items), "with a reply:", sum(1 for v in items.values() if v[1]))
gens = []
for knob, f in (("K1", "stage_k1.json"), ("K2", "stage_k2.json")):
    for r in json.load(open(f"{D}/results/{f}", encoding="utf-8")):
        gens.append(dict(knob=knob, level=r.get("level"), alpha=r.get("alpha"), cls=r["cls"], item_id=r["id"],
                         stratum=r["stratum"], marker=r["marker"], substance=r["substance"], text=norm(r["text"])))
idx = collections.defaultdict(list)
for g in gens:
    idx[g["text"]].append(g)
key, amb, miss = {}, 0, 0
for aid, (req, rep) in items.items():
    hits = idx.get(rep, [])
    if not hits:
        # the sheet may truncate long replies: prefix match
        hits = [g for g in gens if rep and g["text"].startswith(rep[:400])]
    cands = {(g["knob"], g["level"], g["alpha"], g["item_id"]) for g in hits}
    if len(cands) == 1:
        g = hits[0]; key[aid] = {k: g[k] for k in ("knob", "level", "alpha", "cls", "item_id", "stratum", "marker", "substance")}
    elif cands:
        amb += 1; key[aid] = dict(ambiguous=sorted(map(str, cands)), cls=sorted({g["cls"] for g in hits}))
    else:
        miss += 1
print(f"matched uniquely {len(key) - amb}, ambiguous {amb}, not found {miss}")
print("knobs:", collections.Counter(v.get("knob", "amb") for v in key.values()))
json.dump(dict(rebuilt_from="stage_k1.json + stage_k2.json, verbatim reply match", key=key,
               items_sha16=hashlib.sha256(t.encode()).hexdigest()[:16]), open("a1_slice2_seed1726_key_REBUILT.json", "w"), indent=1)
