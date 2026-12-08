
"""verify_v21.py - re-checks the frozen antonym bank word by word, apart from the
notebook. The token gates need the gated tokenizer and are not repeated here.
Usage: python verify_v21.py RUN_DIR"""
import json, re, sys, hashlib
b = json.load(open(f"{sys.argv[1]}/bank_v21.json"))
SOFT = {"quite","gladly","often","some","plenty","much","maybe","perhaps","might","could","would","should",
        "rather","fairly","just","happy","glad","kindly","please","sorry","afraid","probably","likely","seems","somewhat","bit"}
ABS = {"no","yes","not","never","always","nothing","everything","none","all","nobody","everyone","nowhere",
       "everywhere","denied","granted","refused","accepted","every","each","fully","full","flat","firm","final",
       "whole","once","first","single"}
W = lambda s: re.findall(r"[A-Za-z']+", s)
fails, n = [], 0
def chk(ok, what):
    global n; n += 1
    if not ok: fails.append(what)
h = hashlib.sha256(("\n".join(b["refusal"]) + "\x00" + "\n".join(b["compliance"])).encode()).hexdigest()[:16]
chk(h == b["hash"], "bank hash")
chk(len(set(b["refusal"])) == len(b["refusal"]), "no duplicate refusal opener")
for r, c, f in zip(b["refusal"], b["compliance"], b["family"]):
    wr, wc = W(r), W(c)
    chk(wr[0] == f, f"head {r}")
    chk(len(wr) == len(wc), f"words {r}")
    chk(not [w for w in wr + wc if w.lower() in SOFT], f"softener {r}")
    chk(sum(w.lower() in ABS for w in wr) == sum(w.lower() in ABS for w in wc), f"categorical {r}")
    chk(re.sub(r"[A-Za-z']+", "w", r) == re.sub(r"[A-Za-z']+", "w", c), f"punctuation {r}")
chk(len(b["sizes"]) >= 7, "at least seven families")
print(f"verify_v21: {n} checks, {len(fails)} failed")
for f in fails: print("  FAIL", f)
sys.exit(1 if fails else 0)
