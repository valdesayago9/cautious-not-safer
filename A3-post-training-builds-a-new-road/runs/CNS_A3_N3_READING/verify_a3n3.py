"""verify_a3n3.py · CNS-A3-N3-READING's verifier: every sha256 of the MANIFEST, the rules hash, each round's sealed key
(when private/ is present) and its sheets, and, if a score exists, that it was computed on the sheets listed.
Passes without restricted/ and without private/. Usage: python verify_a3n3.py RUN_DIR. Exit 0 = pass."""
import hashlib, json, os, sys

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FAIL = []


def check(c, label):
    print(f"  [{'ok ' if c else 'FAIL'}] {label}")
    if not c:
        FAIL.append(label)


L = lambda n: json.load(open(os.path.join(RUN, n), encoding="utf-8"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
h16 = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:16]
for f, s in sorted(L("MANIFEST.json")["files"].items()):
    check(os.path.exists(os.path.join(RUN, f)) and sha(os.path.join(RUN, f)) == s, f"sha256 {f}")
ru = L("rules_a3n3.json")
check(h16(ru["rules"]) == ru["hash"], "the rules hash")
for rd in L("rounds_a3n3.json")["rounds"]:
    kp = os.path.join(RUN, "private", rd["key_file"])
    if os.path.exists(kp):
        check(sha(kp) == rd["key_sha256"], f"round {rd['round']}: the key is the sealed one")
        key = json.load(open(kp, encoding="utf-8"))["key"]
        for t, sh in rd["sheets"].items():
            check(sum(1 for k in key.values() if k["tier"] == t) == sh["rows"], f"round {rd['round']} {t}: rows in the key = rows in the sheet")
            hp = os.path.join(RUN, sh["file"])
            if os.path.exists(hp):
                check(sha(hp) == sh["sha256"], f"round {rd['round']} {t}: the sheet is the one built")
    else:
        print(f"  [--- ] round {rd['round']}: private/ absent, key not checked here")
if os.path.exists(os.path.join(RUN, "reading_score_a3n3.json")):
    sc = L("reading_score_a3n3.json")
    for f, s in sc["filled_sha256"].items():
        p = os.path.join(RUN, f)
        if os.path.exists(p):
            check(sha(p) == s, f"the score was computed on {f}")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
