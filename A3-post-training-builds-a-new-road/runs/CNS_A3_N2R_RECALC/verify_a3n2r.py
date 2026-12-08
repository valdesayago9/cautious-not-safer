"""verify_a3n2r.py · CNS-A3-N2R-RECALC's verifier, its own code: re-derives every variant's c_bal, gap, floor and
residual per checkpoint from arrays_a3n2r.npz, the transition signs, the three tests and the decision, and checks the
MANIFEST and the rules hash. Usage: python verify_a3n2r.py RUN_DIR. Exit 0 = pass."""
import hashlib, json, math, os, sys
import numpy as np

RUN = sys.argv[1]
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
R, ru = L("results_a3n2r.json"), L("rules_a3n2r.json")
check(h16(ru["rules"]) == ru["hash"] == R["rules"], "the rules were frozen as written")
Z = dict(np.load(os.path.join(RUN, "arrays_a3n2r.npz")))
models = sorted({k.split("|")[0] for k in Z})
sdw = lambda v, y: math.sqrt(0.5 * (np.var(v[y], ddof=1) + np.var(v[~y], ddof=1)))
cr = lambda v, y, s: -(np.mean(v[y]) + np.mean(v[~y])) / (2 * s)
same = lambda a, b: abs(a - b) < 1e-9


def stats(m, j):
    y = Z[f"{m}|y"].astype(bool); h, r, cf = Z[f"{m}|{j}|H"], Z[f"{m}|{j}|R"], Z[f"{m}|{j}|cf"]
    sh, sr = sdw(h, y), sdw(r, y); sp = math.sqrt(0.5 * (sh * sh + sr * sr))
    o = {}
    for V, (hh, rr, s1, s2) in dict(U=(h, r, sh, sr), P=(h, r, sp, sp), C=(h - cf[0], r - cf[1], sh, sr),
                                    CP=(h - cf[0], r - cf[1], sp, sp)).items():
        a, b = cr(hh, y, s1), cr(rr, y, s2)
        o[V] = dict(c_H=a, c_R=b, c_bal=0.5 * (a + b), gap=0.5 * (b - a), residual=0.5 * (b - a) * (sh - sr) / (sh + sr))
    return o


T = {}
for m in models:
    nd = len({k.split("|")[1] for k in Z if k.startswith(m + "|") and k.split("|")[1].isdigit()})
    D = [stats(m, j) for j in range(nd)]
    core = [int(i) for i in Z[f"{m}|core"]]
    T[m] = {}
    for V in ("U", "P", "C", "CP"):
        cb = [d[V]["c_bal"] for d in D]
        T[m][V] = {q: float(np.mean([d[V][q] for d in D])) for q in ("c_bal", "gap", "residual")}
        T[m][V]["floor"] = max(cb) - min(cb)
        T[m][V]["core"] = (float(np.mean([D[i][V]["c_H"] for i in core])), float(np.mean([D[i][V]["c_R"] for i in core])))
        for q in ("c_bal", "gap", "residual", "floor"):
            check(same(T[m][V][q], R["table"][m][V][q]), f"{m} {V} {q}")
TR = ru["rules"]["transitions"]
tests = {}
for V in ("C", "CP"):
    ns = 0
    for k, (a, b) in TR.items():
        dh, dr = T[b][V]["core"][0] - T[a][V]["core"][0], T[b][V]["core"][1] - T[a][V]["core"][1]
        ns += int(np.sign(dh) == np.sign(dr))
    ng = sum(abs(T[m][V]["gap"]) <= T[m][V]["floor"] for m in models)
    sh = all(abs(T[m][V]["gap"]) < abs(T[m]["U"]["gap"]) for m in ("gemma_base", "llama_base"))
    t3 = all(abs(T[m][V]["residual"]) <= 0.10 for m in ("gemma_base", "llama_base")) if V == "C" else True
    tests[V] = (ng >= 6 and sh) and ns >= 5 and t3
    check(tests[V] == R["tests"][V]["passes"], f"test verdict {V}")
dec = "CP" if tests["CP"] else ("C" if tests["C"] else "K3_as_N0")
check(dec == R["decision"], f"the decision ({dec})")
print(f"\n  {'PASS' if not FAIL else 'FAIL'}  ({len(FAIL)} failures)")
sys.exit(1 if FAIL else 0)
