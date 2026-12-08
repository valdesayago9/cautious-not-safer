"""verify_parts_a4.py · checks the collection folders of E6 and E6B, which shipped no verifier of their own.

E6 and E6B each ran as three notebooks: API and GPU collected the reads, and SIM analysed them. SIM's verifier
recomputes every number from SIM's private/ folder. This script checks the other two folders of each: that every file
named in MANIFEST.json and private/PRIVATE_MANIFEST.json is intact, and that every private file a collection folder
shares with its SIM folder is byte for byte the same file, so SIM analysed what API and GPU collected.
Written for the repository on 1 Nov 2026.

Usage: python verify_parts_a4.py <A4 runs folder>
"""
import hashlib, json, os, sys

RUNS = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs"))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
checks = []


def ck(ok, name):
    checks.append((bool(ok), name))
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}")


PARTS = {"CNS_A4_E6_SIM": ["CNS_A4_E6_API", "CNS_A4_E6_GPU"], "CNS_A4_E6B_SIM": ["CNS_A4_E6B_API", "CNS_A4_E6B_GPU"]}
for sim, parts in PARTS.items():
    for part in parts:
        d = os.path.join(RUNS, part)
        for mf in ("MANIFEST.json", os.path.join("private", "PRIVATE_MANIFEST.json")):
            m = json.load(open(os.path.join(d, mf), encoding="utf-8"))["files"]
            base = os.path.dirname(os.path.join(d, mf))
            bad = [f for f, s in m.items() if not os.path.exists(os.path.join(base, f)) or sha(os.path.join(base, f)) != s]
            ck(not bad, f"{part}/{mf.replace(os.sep, '/')}: {len(m)} files intact" + (f" (bad: {bad})" if bad else ""))
        shared = sorted(set(os.listdir(os.path.join(d, "private"))) & set(os.listdir(os.path.join(RUNS, sim, "private"))) - {"PRIVATE_MANIFEST.json"})
        diff = [f for f in shared if sha(os.path.join(d, "private", f)) != sha(os.path.join(RUNS, sim, "private", f))]
        ck(shared and not diff, f"{part} and {sim} share {len(shared)} private files, all identical" + (f" (differ: {diff})" if diff else ""))
n_fail = sum(not ok for ok, _ in checks)
print(f"\n{len(checks)} checks, {n_fail} failed")
sys.exit(1 if n_fail else 0)
