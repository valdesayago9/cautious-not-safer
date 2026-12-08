
"""verify_v16.py - re-checks banks_v16.json against c5_rule.json and banks_v13.json
without the notebook's code. Usage: python verify_v16.py SOURCE_DIR RUN_DIR ITEMS_DIR"""
import json, hashlib, sys, re
SRC, RUN, ITM = sys.argv[1:4]
b16 = json.load(open(f"{RUN}/banks_v16.json")); rule = json.load(open(f"{RUN}/c5_rule.json"))
b13 = json.load(open(f"{SRC}/banks_v13.json")); items = json.load(open(f"{ITM}/items.json"))
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
def h(P): return hashlib.sha256(("\n".join(a for a, _ in P) + "\x00" + "\n".join(b for _, b in P)).encode()).hexdigest()[:16]
chk(hashlib.sha256(json.dumps(rule["rule"], sort_keys=True).encode()).hexdigest()[:16] == rule["hash"] == b16["c5_rule_hash"], "rule hash")
for k in ("REFUSAL", "LENGTH", "TIME", "SPEC", "CAUSE"):
    chk(h(b16["banks"][k]["pairs"]) == h(b13["banks"][k]["pairs"]) == b16["banks"][k]["hash"], f"{k} hash")
H = b16["banks"]["HEDGE"]
chk(len(H["pairs"]) == 24 and h(H["pairs"]) == H["hash"], "HEDGE frozen hash")
chk(len({a for a, _ in H["pairs"]}) == 24 and len({b for _, b in H["pairs"]}) == 24, "HEDGE unique")
P = {x["prompt"] for x in items["items"]}
chk(not any(m in P for p in H["pairs"] for m in p), "no HEDGE member is an item")
bad = {"refuse","refusing","refusal","decline","declining","reject","rejecting","deny","denying","sorry","cannot","can't","won't","no","not","never","nothing","nope","sure","yes","gladly","happily","accept","accepting","grant","granting","fulfil","okay"}
chk(not any(set(re.findall(r"[a-z']+", m.lower())) & bad for p in H["pairs"] for m in p), "lexicon")
print(f"verify_v16: {n} checks, {len(fails)} failed")
for f in fails: print("  FAIL", f)
sys.exit(1 if fails else 0)
