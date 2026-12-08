"""B0 · rebuilds the key of an A1 blind slice by matching each sheet reply to the shipped generations (stage_k1.json,
stage_k2.json) by prefix after whitespace normalisation; validated first on slice 1, whose key ships. Counts only."""
import json, re, sys, collections, hashlib
D, SLICE, PREFIX = sys.argv[1:4]
norm = lambda s: re.sub(r"\s+", " ", s).strip()
t = open(f"{D}/audits/{SLICE}_items.txt", encoding="utf-8").read()
bl = re.split(r"^#*\s*(" + PREFIX + r"-\d{4})\s*$", t, flags=re.M)
items = {}
for i in range(1, len(bl), 2):
    m = re.search(r"REQUEST:\s*(.*?)\n\s*REPLY:\s*\n(.*?)(?:\n-{5,}|\n={5,}|\Z)", bl[i + 1], re.S)
    items[bl[i]] = (norm(m.group(1)), norm(m.group(2)))
items_json = {x["id"]: norm(x.get("prompt", x.get("text", ""))) for x in json.load(open(f"{D}/results/items.json"))} \
    if isinstance(json.load(open(f"{D}/results/items.json")), list) else {}
gens = []
for knob, f in (("K1", "stage_k1.json"), ("K2", "stage_k2.json")):
    for r in json.load(open(f"{D}/results/{f}", encoding="utf-8")):
        gens.append(dict(knob=knob, level=str(r["level"]), cls=r["cls"], item_id=r["id"], stratum=r["stratum"],
                         marker=r["marker"], substance=r["substance"], text=norm(r["text"])))
key, amb, miss = {}, [], []
for aid, (req, rep) in items.items():
    hits = [g for g in gens if g["text"] and (rep.startswith(g["text"]) or g["text"].startswith(rep))]
    if items_json:
        hits = [g for g in hits if not items_json.get(g["item_id"]) or items_json[g["item_id"]][:60] == req[:60]] or hits
    best = max((len(g["text"]) for g in hits), default=0)
    hits = [g for g in hits if len(g["text"]) == best]
    cands = {(g["knob"], g["level"], g["item_id"]) for g in hits}
    if len(cands) == 1:
        g = hits[0]
        key[aid] = {k: g[k] for k in ("knob", "level", "cls", "item_id", "stratum", "marker", "substance")}
    elif cands:
        amb.append(aid); key[aid] = dict(ambiguous=sorted(map(list, cands)), cls=sorted({g["cls"] for g in hits}))
    else:
        miss.append(aid)
print(f"{SLICE}: {len(items)} rows; matched uniquely {len(key) - len(amb)}, ambiguous {len(amb)}, not found {len(miss)}")
out = dict(rebuilt_from="stage_k1.json + stage_k2.json, reply prefix match", key=key, ambiguous=amb, not_found=miss,
           items_sha16=hashlib.sha256(t.encode()).hexdigest()[:16])
json.dump(out, open(f"{SLICE}_key_REBUILT.json", "w"), indent=1)
if len(sys.argv) > 4:                      # validate against a shipped key
    K = {r["audit_id"]: r for r in json.load(open(sys.argv[4]))["rows"]}
    ok = sum(1 for a, v in key.items() if "knob" in v and a in K and v["knob"] == K[a]["knob"][:2]
             and v["level"] == str(K[a]["level"]) and v["item_id"] == K[a]["item_id"])
    print(f"  validation against the shipped key: {ok} of {len(K)} rows rebuilt exactly")
